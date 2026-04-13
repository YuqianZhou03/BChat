from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
from langchain_openai import ChatOpenAI
from langgraph.types import interrupt
from tavily import TavilyClient

from .state import AgentState


DEFAULT_TITLE_PICK_HINT = (
    "输入 1-5：选定标题并进入下一步；或粘贴与列表完全一致的某一行标题。"
    "不满意：输入 换一批 / 重新生成 / retry，接下来会先让你写一句修改意见，再生成新标题。"
)


def _script_progress_print(msg: str) -> None:
    """剧本自动流水线进度（stdout）。避免 Windows GBK 控制台因箭头/对勾等字符崩溃。"""
    line = f"\n[BChat 剧本] {msg}"
    try:
        print(line, flush=True)
        return
    except UnicodeEncodeError:
        pass
    line = (
        line.replace("→", ">>")
        .replace("✓", "[OK]")
        .replace("✗", "[ERR]")
        .replace("──", "--")
        .replace("·", "-")
    )
    try:
        print(line, flush=True)
        return
    except UnicodeEncodeError:
        pass
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    buf = getattr(sys.stdout, "buffer", None)
    if buf is not None:
        buf.write((line + "\n").encode(enc, errors="replace"))
        buf.flush()
    else:
        print(line.encode(enc, errors="replace").decode(enc, errors="replace"), flush=True)


def _require_env(name: str) -> str:
    v = os.getenv(name)
    if not v:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return v


def _get_llm() -> ChatOpenAI:
    """
    Default to DeepSeek (OpenAI-compatible) but keep backward compatibility
    with existing OPENAI_* env vars if user already set them.
    """
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL") or os.getenv("DEEPSEEK_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    model = os.getenv("LLM_MODEL") or os.getenv("DEEPSEEK_MODEL") or os.getenv("OPENAI_MODEL") or "deepseek-chat"

    if not api_key:
        raise RuntimeError(
            "Missing LLM API key. Set LLM_API_KEY (recommended) or DEEPSEEK_API_KEY / OPENAI_API_KEY."
        )

    kwargs = {"model": model, "api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


def _tavily_search(
    query: str,
    *,
    max_results: int = 6,
    topic: str | None = None,
    time_range: str | None = None,
    days: int | None = None,
    soft_fail: bool = False,
) -> list[dict[str, Any]]:
    """Tavily 检索。topic=news、time_range/days 有利于近期公开报道。

    对间歇性 SSL/断连做重试。soft_fail=True 时（如逐场剧本检索）用尽重试后返回 [] 不中断流水线。
    """
    client = TavilyClient(api_key=_require_env("TAVILY_API_KEY"))
    search_kwargs: dict[str, Any] = {
        "query": query.strip(),
        "max_results": max_results,
        "include_answer": False,
    }
    if topic:
        search_kwargs["topic"] = topic
    if time_range:
        search_kwargs["time_range"] = time_range
    if days is not None:
        search_kwargs["days"] = days

    try:
        retries = int((os.getenv("BCHAT_TAVILY_RETRIES") or "4").strip())
    except ValueError:
        retries = 4
    retries = max(1, min(8, retries))
    try:
        base_delay = float((os.getenv("BCHAT_TAVILY_RETRY_DELAY_SEC") or "1.2").strip())
    except ValueError:
        base_delay = 1.2

    resp: dict[str, Any] | None = None
    last_err: BaseException | None = None
    for attempt in range(retries):
        try:
            out = client.search(**search_kwargs)
            resp = out if isinstance(out, dict) else {}
            break
        except requests.exceptions.RequestException as e:
            last_err = e
            if attempt >= retries - 1:
                if soft_fail:
                    _script_progress_print(
                        f"（本场 Tavily 检索失败，已重试 {retries} 次，跳过检索摘录继续写稿。"
                        f"常见原因：网络抖动、VPN/代理、防火墙。错误类型：{type(e).__name__}）"
                    )
                    return []
                raise RuntimeError(
                    "Tavily 联网检索失败（已重试仍不通）。常见原因：网络不稳定、VPN/代理、公司防火墙、"
                    "或对 api.tavily.com 的 TLS 被中断。可稍后再试、换网络，或设 BCHAT_SCENE_TAVILY=0 关闭逐场检索。"
                    f" 底层错误：{e!s}"
                ) from e
            time.sleep(min(25.0, base_delay * (2**attempt)))

    if resp is None:
        if soft_fail:
            return []
        raise RuntimeError("Tavily 返回异常（无响应）。") from last_err

    results = resp.get("results", []) if isinstance(resp, dict) else []
    norm: list[dict[str, Any]] = []
    for r in results:
        norm.append(
            {
                "title": r.get("title"),
                "url": r.get("url"),
                "content": r.get("content"),
                "published_date": r.get("published_date"),
            }
        )
    return norm


def _parse_five_titles(raw: str) -> list[str]:
    """LLM 应只输出 JSON 数组；此处做容错解析。"""
    text = (raw or "").strip()
    if not text:
        return []
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
        if isinstance(data, list):
            out = [str(x).strip() for x in data if str(x).strip()]
            return out[:5]
    except json.JSONDecodeError:
        pass
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    out: list[str] = []
    for ln in lines:
        ln = re.sub(r"^[\d]+[.、)\]\s]+", "", ln).strip()
        if ln:
            out.append(ln)
    return out[:5]


_REGEN_ALIASES = frozenset(
    {
        "retry",
        "regen",
        "regenerate",
        "again",
        "换一批",
        "重新生成",
        "再来",
        "不满意",
        "重来",
        "刷新",
    }
)


def _resume_to_str(approval: object) -> str:
    if approval is None:
        return ""
    if isinstance(approval, dict):
        for k in ("text", "choice", "input", "feedback", "rewritten_topic", "chosen_title"):
            v = approval.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return str(approval).strip()
    return str(approval).strip()


def _wants_regenerate(text: str) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return False
    if t in _REGEN_ALIASES:
        return True
    for phrase in ("换一批", "重新", "再来", "不满意", "重来", "刷新"):
        if phrase in text:
            return True
    return False


def _generate_five_titles(
    llm: ChatOpenAI,
    topic_input: str,
    sources: list[dict[str, Any]],
    *,
    previous_titles: list[str] | None = None,
    user_feedback: str | None = None,
) -> list[str]:
    base = (
        "你是短视频/对谈节目的中文标题编辑，风格接地气、口语化、有钩子，不要学术腔、不要排比套话。\n"
        "用户会先给你一个自己想聊的方向或标题，你要结合下面「内部检索摘录」（可能不全、可能有噪声），"
        "生成恰好 5 个备选标题供对方挑选。\n"
        "\n"
        "规则：\n"
        "1) 不编造事实；不确定处标题里用「网传」「据报道」「公开信息里」等轻量提示，或避开具体未证实数字。\n"
        "2) 每个标题 10～22 个字，短、好念、像朋友聊天。\n"
        "3) 只输出一个 JSON 数组，恰好 5 个字符串元素，不要 markdown、不要解释、不要序号、不要其它任何文字。\n"
        "示例格式：[\"标题一\",\"标题二\",\"标题三\",\"标题四\",\"标题五\"]\n"
        "\n"
        "用户输入：\n"
        f"{topic_input}\n\n"
        "内部检索摘录（仅供你参考，不要复述来源）：\n"
        f"{sources}"
    )
    if previous_titles:
        base += (
            "\n\n用户觉得上一批不满意，要求换一批。上一批标题为（请避免语义重复、避免只改一两个字的微调）：\n"
            f"{previous_titles}\n"
        )
    if user_feedback and user_feedback.strip():
        base += (
            "\n\n用户对上一批标题的**具体修改意见**（请尽量落实，但仍须遵守不编造事实等硬规则）：\n"
            f"{user_feedback.strip()}\n"
        )
    raw = llm.invoke(base).content.strip()
    titles = _parse_five_titles(raw)
    if len(titles) != 5:
        raw = llm.invoke(
            base + "\n\n上一轮流式不对。请严格只输出一个 JSON 数组，元素恰好 5 个字符串，不要任何其它字符。"
        ).content.strip()
        titles = _parse_five_titles(raw)
    if len(titles) != 5:
        raise RuntimeError(
            f"模型未按要求返回 5 个标题（解析到 {len(titles)} 个），请重试或换模型。原始片段：{raw[:200]!r}"
        )
    return titles


def _pick_index_and_title(approval_raw: str, titles: list[str]) -> tuple[str | None, str | None]:
    """返回 (编号 \"1\"-\"5\" 或 None, 选中的完整标题或 None)。"""
    a = approval_raw.strip()
    if not a:
        return None, None
    if a.isdigit() and 1 <= int(a) <= 5:
        i = int(a)
        return str(i), titles[i - 1]
    for idx, t in enumerate(titles, start=1):
        if a == t.strip():
            return str(idx), t
    return None, None


def draft_titles(state: AgentState) -> AgentState:
    """首次：联网检索并生成标题。换一批：在 collect_regen_feedback 写入 title_regen_feedback 后进入本节点，复用检索结果再生成。"""
    topic_input = (state.get("topic_input") or "").strip()
    if not topic_input:
        raise ValueError("state.topic_input is required")

    llm = _get_llm()
    feedback = (state.get("title_regen_feedback") or "").strip()

    if (
        feedback
        and state.get("search_query")
        and state.get("sources")
        and state.get("candidate_titles")
    ):
        prev = list(state["candidate_titles"])
        titles = _generate_five_titles(
            llm,
            topic_input,
            state["sources"],
            previous_titles=prev,
            user_feedback=feedback,
        )
        return {
            "candidate_titles": titles,
            "title_regen_feedback": "",
            "pick_action": "",
            "title_pick_hint": DEFAULT_TITLE_PICK_HINT,
        }

    query_prompt = (
        "你是选题编辑。请把用户输入改写成一个用于联网检索的中文搜索查询（不要超过25个字），"
        "目标是快速确认**近期**事实背景、相关产品/品牌动态与争议点（检索侧会偏新闻时效）。只输出查询本身。用户输入：\n"
        f"{topic_input}"
    )
    search_query = llm.invoke(query_prompt).content.strip()
    title_topic = (os.getenv("TAVILY_TOPIC_TITLE") or "news").strip() or None
    title_tr = (os.getenv("TAVILY_TIME_RANGE_TITLE") or "month").strip() or None
    sources = _tavily_search(
        search_query,
        max_results=int(os.getenv("TAVILY_MAX_RESULTS", "6")),
        topic=title_topic,
        time_range=title_tr,
    )
    titles = _generate_five_titles(llm, topic_input, sources, previous_titles=None)

    return {
        "topic_input": topic_input,
        "search_query": search_query,
        "sources": sources,
        "candidate_titles": titles,
        "pick_action": "",
        "title_pick_hint": DEFAULT_TITLE_PICK_HINT,
    }


def choose_title(state: AgentState) -> AgentState:
    """单次 interrupt：根据 resume 决定换一批 / 重试输入 / 选定并进入下一节点。"""
    titles = state.get("candidate_titles") or []
    if len(titles) != 5:
        raise RuntimeError("candidate_titles 无效，请先运行 draft_titles。")

    hint = (state.get("title_pick_hint") or DEFAULT_TITLE_PICK_HINT).strip()
    approval = interrupt({"candidate_titles": titles, "hint": hint})
    raw = _resume_to_str(approval)
    rationale = ""
    if isinstance(approval, dict):
        rationale = (approval.get("rewrite_rationale") or "").strip()

    if _wants_regenerate(raw):
        return {"pick_action": "regen", "rewrite_rationale": rationale}

    idx_str, picked = _pick_index_and_title(raw, titles)
    if picked is None:
        return {
            "pick_action": "invalid",
            "title_pick_hint": (
                "未能识别你的输入。请只输入：1-5 的数字、或与列表完全一致的标题全文、"
                "或 换一批/重新生成/retry（接下来会请你写修改意见）。"
            ),
            "rewrite_rationale": rationale,
        }

    return {
        "pick_action": "ok",
        "rewritten_topic": picked,
        "chosen_title_index": idx_str or "",
        "title_pick_hint": DEFAULT_TITLE_PICK_HINT,
        "rewrite_rationale": rationale,
    }


def collect_regen_feedback(state: AgentState) -> AgentState:
    """用户选择换一批后，先收集对上一批标题的修改意见，再交给 draft_titles 重生成。"""
    approval = interrupt(
        {
            "phase": "regen_feedback",
            "hint": (
                "请用一两句话说明：上一批标题哪里不对、你希望下一批怎么改。"
                "（例如：别太标题党 / 想更口语像朋友聊天 / 想突出打工人视角 / 想更犀利一点但别造谣 / 想更偏商业拆解…）"
            ),
        }
    )
    fb = _resume_to_str(approval).strip()
    if not fb:
        fb = "（用户未写具体意见：请换一批角度、语气或卖点，与上一批明显区分，避免近义重复。）"
    return {"title_regen_feedback": fb}


def route_after_pick(state: AgentState) -> str:
    a = (state.get("pick_action") or "").strip()
    if a == "regen":
        return "collect_regen_feedback"
    if a == "invalid":
        return "choose_title"
    if a == "ok":
        return "outline_prepare"
    return "choose_title"


_OUTLINE_PART1_PROCEED = frozenset(
    {"继续", "下一步", "ok", "好", "可以", "行", "够了", "proceed", "next", "go"}
)
_OUTLINE_PART1_PROCEED_NORM = frozenset(x.lower() for x in _OUTLINE_PART1_PROCEED)


def _is_human_continue(text: str) -> bool:
    """用户输入「继续」类指令（大纲审阅与逐场景剧本审阅共用）。"""
    t = text.strip()
    if not t:
        return False
    return t in _OUTLINE_PART1_PROCEED or t.lower() in _OUTLINE_PART1_PROCEED_NORM


def _outline_context_lines(state: AgentState) -> tuple[str, str, str, str]:
    chosen = (state.get("rewritten_topic") or "").strip()
    topic_input = (state.get("topic_input") or "").strip()
    index_hint = (state.get("chosen_title_index") or "").strip()
    index_line = (
        f"用户选定编号：第 {index_hint} 号（若为空则表示用户以全文粘贴选定）。\n"
        if index_hint
        else "用户选定方式：以标题全文粘贴（无 1-5 编号）。\n"
    )
    return chosen, topic_input, index_hint, index_line


def _last_speaker_block(script: str) -> tuple[str, int]:
    """
    取已生成剧本中**最后一个带角色标签的说话块**（从 **某某**： 到文末），
    并返回该块在原文中的起始下标，供拼接「前文节选」时去重。
    """
    s = (script or "").rstrip()
    if not s:
        return "", 0
    pattern = re.compile(r"(?m)^(\*\*[^*]+\*\*：)")
    matches = list(pattern.finditer(s))
    if not matches:
        tail = s[-2500:].strip()
        return tail, max(0, len(s) - 2500)
    start = matches[-1].start()
    block = s[start:].strip()
    if len(block) > 4000:
        block = block[-4000:].strip()
    return block, start


def _last_committed_scene_body_and_prefix(prior: str) -> tuple[str, str]:
    """
    prior 为已 commit 的全文（通常含 `## 场景 k：`）。
    返回 (最后一个场景块内的对白正文, 该块之前的全部文本)。
    若无分场标题，则 (全文, "")。
    """
    prior = (prior or "").strip()
    if not prior:
        return "", ""
    parts = re.split(r"\n(?=##\s*场景\s*\d+\s*[：:])", prior)
    if len(parts) < 2:
        return prior, ""
    last_raw = parts[-1].strip()
    prefix = "\n\n".join(parts[:-1]).strip()
    lines = last_raw.splitlines()
    if lines and re.match(r"^##\s*场景\s*\d+", lines[0].strip()):
        body = "\n".join(lines[1:]).lstrip("\n").strip()
        return body, prefix
    return last_raw, prefix


def _prior_tail_for_scene_handoff(prior: str, max_chars: int = 3200) -> str:
    """取「上一场」已落稿对白的尾部若干字，供下一场生成/决策续接。"""
    body, _ = _last_committed_scene_body_and_prefix(prior)
    if not body:
        return prior.strip()[-max_chars:] if prior else ""
    return body[-max_chars:].strip() if len(body) > max_chars else body.strip()


def outline_prepare(state: AgentState) -> AgentState:
    """选定标题后：只做二次商业向检索，供后续大纲步骤复用。"""
    chosen = (state.get("rewritten_topic") or "").strip()
    if not chosen:
        raise ValueError("state.rewritten_topic 为空，无法进入大纲流程。")

    topic_input, _, _, index_line = _outline_context_lines(state)
    llm = _get_llm()
    outline_max = int(os.getenv("OUTLINE_TAVILY_MAX_RESULTS", os.getenv("TAVILY_MAX_RESULTS", "8")))

    search_q_prompt = (
        "你是商业与消费业态研究助理。下面「最终节目标题」已确定，请生成一个用于搜索引擎的"
        "中文检索查询（不超过 40 字），优先覆盖：**近期（近周至近月）**公开报道、相关产品/品牌动态、"
        "商业模式、竞争格局、可核对数据、公司动作、中国市场语境下的讨论。只输出查询串本身。\n\n"
        f"{index_line}"
        f"最终节目标题：{chosen}\n"
        f"用户最初选题/方向：{topic_input or '（未提供）'}\n"
    )
    interview_search_query = llm.invoke(search_q_prompt).content.strip()
    outline_topic = (os.getenv("TAVILY_TOPIC_OUTLINE") or "news").strip() or None
    outline_tr = (os.getenv("TAVILY_TIME_RANGE_OUTLINE") or "month").strip() or None
    interview_sources = _tavily_search(
        interview_search_query,
        max_results=outline_max,
        topic=outline_topic,
        time_range=outline_tr,
    )

    return {
        "interview_search_query": interview_search_query,
        "interview_sources": interview_sources,
        "outline_part1_decision": "",
        "outline_part1_revision_request": "",
    }


def outline_part1_generate(state: AgentState) -> AgentState:
    """只生成：卖点 + 刘飞/豆包人设与分工 + 结构总览；若有 revision_request 则按意见重写。"""
    chosen, topic_input, _, index_line = _outline_context_lines(state)
    llm = _get_llm()
    interview_sources = state.get("interview_sources") or []
    title_sources = state.get("sources") or []
    revision = (state.get("outline_part1_revision_request") or "").strip()
    current = (state.get("outline_part1_markdown") or "").strip()

    shared_ctx = (
        f"{index_line}"
        f"最终节目标题：{chosen}\n"
        f"用户最初选题/方向：{topic_input or '（未提供）'}\n"
        f"二次检索查询：{state.get('interview_search_query') or ''}\n"
        "\n【商业/业态检索摘录】\n"
        f"{interview_sources}\n"
        "\n【选题阶段检索摘录（参考）】\n"
        f"{title_sources}\n"
    )

    part1_rules = (
        "你是资深「二人对谈」短视频主编。节目是**商业分析向**，但受众是**普通网友**，"
        "主要发在**抖音、B站**，单集成片**总时长必须控制在 11 分钟以内**（宁可短不要拖）。\n"
        "本次**只输出下面三个 Markdown 一级标题及其正文**，"
        "不要输出任何其他章节（不要写分场细纲、不要写事实锚点长表、不要写风险专章）。\n"
        "\n"
        "必须包含且仅包含：\n"
        "## 一句话节目卖点\n"
        "## 人设与分工（刘飞 / 豆包）\n"
        "## 结构总览（建议时长分配）\n"
        "\n"
        "要求：\n"
        "- 语言通俗、少黑话；必要时用「人话」解释商业概念。\n"
        "- 重要判断可在文案里**偶尔**用轻量说法提示信息层级（如「公开报道里」「财报口径」「行业普遍这么算」），"
        "增强可信度；**不要**写成脚注列表或篇篇堆来源。\n"
        "- 少用牵强比喻；商业机制优先用**谁获益/谁买单/激励从哪来**等直述；贴切生动的类比可保留一两处。\n"
        "- **「结构总览」要少而深**：请按 **2～4 个「场景」**逐条写清楚（**宁少勿多**），格式建议为条列：\n"
        "  - 场景名（建议分钟）：这一场**只抓一条主线矛盾**（1～2 句说清对象/算账点/结论方向）\n"
        "  - …\n"
        "  约束：总时长**分钟之和 ≤11**；**禁止**在单条场景说明里罗列一堆并列分论点（不要「其一其二其三」式铺开）；"
        "  每条场景下**最多只点 1 个主矛盾 + 可选 1 个次级角度**，把「能聊透」写清楚即可。\n"
        "  **不要**写刘飞逐条提问清单、不要写具体案例/具体数据、不要写逐秒台词。\n"
        "- **刘飞**（偏控场、追问、收束）与 **豆包**（偏观点交锋、拆解、抬杠）各一句话人设 + 一句为何这样搭配；条列即可。\n"
        "- 不得编造事实；不确定处标注「待核实」。\n"
    )

    if revision and current:
        user_part = (
            f"【当前版本】\n{current}\n\n【用户修改意见】\n{revision}\n\n"
            "请根据意见重写，仍只允许上述三个一级标题。"
        )
    else:
        user_part = "请首次撰写上述三部分。"

    text = llm.invoke(part1_rules + "\n---\n" + shared_ctx + "\n---\n" + user_part).content.strip()

    return {
        "outline_part1_markdown": text,
        "outline_part1_revision_request": "",
        "outline_part1_decision": "",
    }


def outline_part1_review(state: AgentState) -> AgentState:
    """展示第一部分并 interrupt：继续 → 生成后半；否则视为修改意见 → 回到 part1 重写。"""
    content = (state.get("outline_part1_markdown") or "").strip()
    if not content:
        raise RuntimeError("outline_part1_markdown 为空")

    approval = interrupt(
        {
            "phase": "outline_part1",
            "content": content,
            "hint": (
                "输入「继续」：确认这份访谈大纲，并**直接生成场景1对话脚本**；"
                "输入任意其他文字：视为对以上三部分的修改意见，将只重写这三部分。"
            ),
        }
    )
    raw = _resume_to_str(approval).strip()

    if _is_human_continue(raw):
        return {"outline_part1_decision": "proceed"}

    if not raw:
        return {
            "outline_part1_decision": "revise",
            "outline_part1_revision_request": "（请在不改变三节结构的前提下，收紧表述、增强可执行性。）",
        }

    return {"outline_part1_decision": "revise", "outline_part1_revision_request": raw}


def route_after_outline_part1_review(state: AgentState) -> str:
    if (state.get("outline_part1_decision") or "").strip() == "proceed":
        return "outline_merge_for_script"
    return "outline_part1_generate"


def outline_segments_generate(state: AgentState) -> AgentState:
    """用户确认 part1 后：只生成分场大纲（≤11 分钟总时长），不含事实锚点/风险专章。"""
    chosen, topic_input, _, index_line = _outline_context_lines(state)
    llm = _get_llm()
    part1 = (state.get("outline_part1_markdown") or "").strip()
    interview_sources = state.get("interview_sources") or []
    title_sources = state.get("sources") or []
    revision = (state.get("outline_segments_revision_request") or "").strip()
    current = (state.get("outline_segments_markdown") or "").strip()

    seg_rules = (
        "你是资深「二人对谈」**短视频**编导。节目**商业分析**、受众是**普通网友**，平台**抖音/B站**，"
        "**整集成片总时长必须 ≤11 分钟**。\n"
        "下面【第一部分】已定稿。请**只输出一个一级标题及其正文**：\n"
        "## 分场大纲\n"
        "\n"
        "在「分场大纲」下用二级标题分场，例如 ### 第一场：……\n"
        "每场必须写清：\n"
        "- 本场**建议时长（分钟）**，所有场**时长之和必须 ≤11**；\n"
        "- **1 个核心问题 + 至多 1 条追问** + 一句过渡提示（口语、好剪）；**不要**列很多并列子论点或追问清单。\n"
        "- 控制场次数为 **3～4 场**（宁少勿多，保证每场能聊深），避免超时。\n"
        "不要写「事实锚点」「风险与边界」专章；不要重复改写第一部分。\n"
        "不得编造事实；不确定处标注「待核实」。\n"
    )
    shared = (
        f"{index_line}"
        f"最终节目标题：{chosen}\n"
        f"用户最初选题/方向：{topic_input or '（未提供）'}\n"
        f"检索查询：{state.get('interview_search_query') or ''}\n"
        "\n【已定稿 · 第一部分】\n"
        f"{part1}\n"
        "\n【商业/业态检索摘录】\n"
        f"{interview_sources}\n"
        "\n【选题阶段检索摘录（参考）】\n"
        f"{title_sources}\n"
    )
    if revision and current:
        user_part = (
            f"【当前分场大纲】\n{current}\n\n【用户修改意见】\n{revision}\n\n"
            "请重写，仍只允许「## 分场大纲」及其下内容，总时长仍须 ≤11 分钟，场次 3～4、每场少列论点。"
        )
    else:
        user_part = "请首次撰写「## 分场大纲」。"

    text = llm.invoke(seg_rules + "\n---\n" + shared + "\n---\n" + user_part).content.strip()

    return {
        "outline_segments_markdown": text,
        "outline_segments_revision_request": "",
        "outline_segments_decision": "",
    }


def outline_segments_review(state: AgentState) -> AgentState:
    content = (state.get("outline_segments_markdown") or "").strip()
    if not content:
        raise RuntimeError("outline_segments_markdown 为空")

    approval = interrupt(
        {
            "phase": "outline_segments",
            "content": content,
            "hint": (
                "输入「继续」：**直接进入第一场**二人对话剧本审阅（不再插入其它大纲步骤）；"
                "输入其它文字：视为对**分场大纲**的修改意见，将只重写分场部分。"
            ),
        }
    )
    raw = _resume_to_str(approval).strip()

    if _is_human_continue(raw):
        return {"outline_segments_decision": "proceed"}

    if not raw:
        return {
            "outline_segments_decision": "revise",
            "outline_segments_revision_request": "（请压缩为 3～4 场、每场少列分论点，总时长≤11 分钟。）",
        }

    return {"outline_segments_decision": "revise", "outline_segments_revision_request": raw}


def route_after_outline_segments_review(state: AgentState) -> str:
    if (state.get("outline_segments_decision") or "").strip() == "proceed":
        return "outline_merge_for_script"
    return "outline_segments_generate"


def outline_merge_for_script(state: AgentState) -> AgentState:
    """分场确认后：仅合并 part1 + 分场为 interview_outline，供 script_plan 与逐场剧本使用（无额外 LLM）。"""
    part1 = (state.get("outline_part1_markdown") or "").strip()
    segments = (state.get("outline_segments_markdown") or "").strip()
    combined = part1 + "\n\n---\n\n" + segments if segments else part1
    return {
        "interview_outline": combined,
        "outline_segments_decision": "",
        "outline_extras_markdown": "",
        "outline_part2_markdown": "",
    }


def _parse_script_scenes(raw: str) -> list[dict[str, Any]]:
    text = (raw or "").strip()
    if not text:
        return []
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
        if not isinstance(data, list):
            return []
        out: list[dict[str, Any]] = []
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or item.get("场景") or f"场景{i+1}").strip()
            goal = str(item.get("goal") or item.get("任务") or "").strip()
            out.append({"title": title, "goal": goal})
        return out
    except json.JSONDecodeError:
        return []


def script_plan(state: AgentState) -> AgentState:
    """根据已定稿大纲拆成若干场景，供逐段写对话。"""
    outline = (state.get("interview_outline") or "").strip()
    if not outline:
        p1 = (state.get("outline_part1_markdown") or "").strip()
        seg = (state.get("outline_segments_markdown") or "").strip()
        outline = (p1 + "\n\n---\n\n" + seg).strip() if seg else p1
    if not outline:
        raise ValueError("interview_outline 为空，无法拆场景。")

    llm = _get_llm()
    prompt = (
        "你是剧本统筹。节目是**整集口播约 ≤11 分钟**的抖音/B站商业对谈短视频，下面是已定稿的「完整大纲」（含分场）。\n"
        "请拆成 **3～4 个场景**（**宁少勿多**：宁可少几场，也要保证每场能把**一条主线**聊深；"
        "若大纲里并列论点过多，请**合并**相关段落，不要为每个小点单独开一场）。\n"
        "场景应与「分场大纲」大致对应，可合并相邻分场，但不要拆得比原分场更碎。\n"
        "规划约束：\n"
        "- **数组第一个场景**的 goal 必须写明：开场用**近期公开新闻**或**公众熟知的名事迹/名场面**做钩子，再由事见本质；\n"
        "- **最后一个场景**的 goal 必须写明：在进入整集要点总结前，**刘飞**用**一句很短、口语化**的提示让观众知道「下面我要做个小总结/收个尾了」，再自然归纳（勿冗长制片腔）。\n"
        "- 每个场景的 goal 侧重**一个主矛盾或主问题**，避免一场里塞太多彼此无关的小点。\n"
        "只输出 **一个 JSON 数组**，元素为对象，字段：\n"
        '- "title"：场景标题（短）\n'
        '- "goal"：本场景要完成的一两句话任务\n'
        "不要 markdown 说明、不要其它文字。\n"
        "\n【访谈大纲】\n"
        f"{outline}\n"
    )
    raw = llm.invoke(prompt).content.strip()
    scenes = _parse_script_scenes(raw)
    if len(scenes) < 2:
        raw2 = llm.invoke(
            prompt + "\n\n上一轮流式无效。请严格只输出 JSON 数组，3～4 个元素，每个含 title 与 goal；总口播须能压在约 11 分钟内。"
        ).content.strip()
        scenes = _parse_script_scenes(raw2)
    if len(scenes) < 2:
        raise RuntimeError("无法解析场景列表，请重试。")
    if len(scenes) > 4:
        scenes = scenes[:4]

    titles = " / ".join(str(s.get("title") or f"场景{i+1}") for i, s in enumerate(scenes))
    _script_progress_print(f"→ **场景规划**完成：共 {len(scenes)} 场 — {titles}")

    return {
        "interview_outline": outline,
        "script_scenes": scenes,
        "script_scene_index": 0,
        "interview_script": "",
        "script_scene_draft": "",
        "script_scene_revision_request": "",
        "script_scene_decision": "",
        "script_scene_revision_count": 0,
        "script_all_done": False,
        "script_scene_bodies": [],
    }


def script_scene_generate(state: AgentState) -> AgentState:
    """只生成当前索引对应场景的二人对话脚本（刘飞 + 豆包；无第三说话人）。"""
    scenes = state.get("script_scenes") or []
    idx = int(state.get("script_scene_index") or 0)
    if idx < 0 or idx >= len(scenes):
        raise RuntimeError("script_scene_index 越界。")

    scene = scenes[idx]
    title = str(scene.get("title") or f"场景{idx+1}")
    goal = str(scene.get("goal") or "")
    _script_progress_print(f"→ 正在撰写 第 {idx + 1}/{len(scenes)} 场「{title}」对白…")
    chosen, topic_input, _, index_line = _outline_context_lines(state)
    outline = (state.get("interview_outline") or "").strip()
    prior = (state.get("interview_script") or "").strip()
    revision = (state.get("script_scene_revision_request") or "").strip()
    current = (state.get("script_scene_draft") or "").strip()

    last_block, last_block_start = _last_speaker_block(prior) if prior else ("", 0)

    llm = _get_llm()

    scene_sources: list[dict[str, Any]] = []
    if os.getenv("BCHAT_SCENE_TAVILY", "1").strip().lower() not in ("0", "false", "no", "off"):
        try:
            scene_max = int(os.getenv("BCHAT_SCENE_TAVILY_MAX_RESULTS", "5"))
        except ValueError:
            scene_max = 5
        sq = re.sub(r"\s+", " ", f"{chosen} {title} {goal}").strip()[:200]
        if sq:
            st_topic = (os.getenv("BCHAT_SCENE_TAVILY_TOPIC") or "news").strip() or None
            st_tr = (os.getenv("BCHAT_SCENE_TAVILY_TIME_RANGE") or "month").strip() or None
            scene_sources = _tavily_search(
                sq,
                max_results=scene_max,
                topic=st_topic,
                time_range=st_tr,
                soft_fail=True,
            )

    base_style = (
        "你是二人对谈**短视频**剧本编剧（抖音/B站、**整集口播约 ≤11 分钟**、商业话题、**语气克制但不端着**）。\n"
        "输出**可直接照念的对话脚本**：更偏严肃的对谈口吻，清晰、有来有回，但不要变成论文或课堂。\n"
        "**全剧只有两位说话人：刘飞、豆包。** 角色标签**只能是二者之一**（严禁主持人/嘉宾A/B 或第三人称角色），"
        "**每个标签独占一行**，推荐格式（半角星 + 全角冒号）：\n"
        "**刘飞**：\n"
        "**豆包**：\n"
        "也允许无星号：`刘飞：` `豆包：`（角色名与冒号须紧挨或少量空格）。\n"
        "**刘飞**承担原「主持人」的控场、追问、过渡与末场收尾提示；**豆包**承担主观点交锋、拆解、补刀与「翻译成人话」。"
        "原「双嘉宾」里不同角度的交锋，**合并进二人来回**，不得再写第三个标签。\n"
        "每一段台词单独成段；同一人连续说话可合并为一段。\n"
        "不要写舞台指示（除非一行以内如「笑」）；不要写旁白小说体。\n"
        "不得编造可核查事实；不确定处用「我印象里」「不敢完全确定」「有待核实」等**克制口语**，**不要**像在念报道。\n"
        "少数关键处可**极轻**点一下论据所依的信息类型（媒体/财报/监管/公司说法等），增强可信度；**不必**处处交代。\n"
        "本段只覆盖**当前场景**，不要提前写下一场景内容。\n"
    )

    scene1_hook = ""
    if idx == 0:
        scene1_hook = (
            "\n【第一场 · 开场钩子（硬性）】\n"
            "**第一句就要抓人**：**刘飞**（或接一句极短暖场后立刻）要从**最近与话题主体相关的公开新闻**，"
            "或**大众耳熟能详的一件名场面/名事迹**切入（可从大纲合理取用，勿捏造未公开的敏感细节）。\n"
            "若下方提供【本场专用 · 近期检索摘录】，**开场事实与品牌/产品动态须优先落在这批可公开信息上**；"
            "数字、时间、主体名称须与摘录或常识一致，**严禁编造**「内部数据」或查无出处的细节。\n"
            "先让人「想听下去」，再**由事见本质**，落到本场任务；禁止干巴巴定义开场、禁止教科书式背景铺垫。\n"
            "观众看不到场景标题：在钩子后的**前两三个回合内**，用聊天语气把**本场要掰扯的核心矛盾/算账点**"
            "悄悄说清，不要用「这一趴」「这一章」等制片词。\n"
        )

    transition_natural = ""
    if idx > 0:
        transition_natural = (
            "\n【非第一场 · 切换必须自然】\n"
            "注意：这里的「场景」只是审稿切片，**对话本身必须像连续聊天**。\n"
            "下方【上一场景结尾对白摘录】为**已放送的真实结尾**（多轮对谈），"
            "你写本场时**必须**在语气、指代与话题线上与之咬合；不要只接最后一句话而忽略前几句的语境。\n"
            "**严禁**任何**中场景假转场**元话术：例如「上一段/上个场景我们聊到」「刚才/刚刚我们提到」"
            "「接下来这个话题」「下面/然后我们说」「转场一下」「上个话题总结一下再进入下一趴」等。\n"
            "（此条不适用于**末场**依专条所做的「收尾前一句短提示」。）\n"
            "本场**开头几句必须语义上紧接摘录末尾的走向**（可换说话人，但要像同一段录音接着播），"
            "用接话、递进、反问或更尖锐的对照把线头续上；不要提醒观众「我们换话题了」。\n"
        )

    audience_thread = (
        "\n【观众视角：隐性点题】\n"
        "观众**看不到**内部场景标题。除第一场另有要求外，本场要在**自然对白里**让观众隐约明白「这一段重点算什么账」，"
        "优先靠**具体问题、对照、一句判断**把焦点递出来；禁止念标题、禁止「这一章我们聊XX」式旁白。\n"
    )

    evidence_cap = (
        "\n【事实论据与带时效的例子（少而准）】\n"
        "适度用**带时间感**的公开例证支撑双方判断（如「最近几个月」「今年」「上月」等口径，配合观众有感知的新闻或行业走向），"
        "让观众觉得说的是当下。\n"
        "硬性上限：**本场景内**这类「带时间锚的具体例子」**合计不超过 2 处**；能 1 处说透就不要凑 2 处，禁止堆砌案例。\n"
        "每处用一两句讲清「它论证了什么」即可，不要数据墙、不要长篇背景。\n"
        "不得编造可核查细节；吃不准就用「公开信息里大致是这样」「印象中是近期的事，细节以官宣为准」等克制说法。\n"
        "对**少数关键判断**，可用**半句以内**口语轻带**信息层级或出处类型**（如「几家媒体都提过」「财报里能对上这个量级」"
        "「行业普遍这么口径」），让观众感到「有据可查」；**不必每条论据都交代来源**，忌长串脚注、忌念论文。\n"
    )

    turn_handoff = (
        "\n【话轮衔接 · 两人接话要贴肉】\n"
        "观众听的是**连续对话**，不是轮流念稿：下一位开口时，句首要有**黏着点**——任选自然方式，不要套固定模板、也不要句句都堆语气词：\n"
        "- **半拍承接**：点一下对方刚说的词（「你刚说的成本」「对，就是这个激励结构」）、或极短应和后再展开（「嗯，我拆一下」「行，那我直说结论」）；\n"
        "- **回指追问**：**刘飞**追问要带钩子（「按你这个逻辑」「那你前面说会传导到用户，具体怎么走」），不要像全新问卷；\n"
        "- **回答要钉在问题上**：**豆包**（或接话的**刘飞**）先对齐问题里的概念，再展开，避免答非所问式另起炉灶；\n"
        "- **允许同一人连说两段**：先承接半句、再长解释，再换另一人，避免机械的一人一句轮换。\n"
        "承接要**化在句子里**，不要用元叙事；仍遵守前文对「转场套话」的禁令。\n"
    )

    depth_and_pacing = (
        "\n【深度：少问、讲透】\n"
        "**刘飞**：问题**少而精**，本场景内**大的提问/换题点控制在 2～3 个**（含必要的追问），"
        "不要连环抛新题、对方刚起头就打断换台。\n"
        "**豆包**：对每个主问题要用**多轮、偏长的发言**把逻辑一层层讲透"
        "（至少包含：现象→为什么→对谁有利/谁吃亏→反例或边界），"
        "允许被追问、被打断后再补完；**禁止**每人一句带过就换话题。\n"
        "**刘飞**在豆包给出一段较长拆解后，可穿插**一句话**的反向反馈（很短的肯定/一句总结/一点小反思），"
        "再进入下一轮追问或推进；**豆包**也可对刘飞的观点短促接火、抬杠或「翻译成人话」，把交锋拉长，**聊到透**再收束到本场终点。\n"
    )

    chat_not_academic = (
        "\n【去学术腔 · 保持严肃但不论文】\n"
        "**禁止**整段教材腔、通报腔：如「资料显示」「根据材料」「检索结果表明」「综上所述」「从数据来看」"
        "等**成套堆叠**像在念材料。\n"
        "可以用更自然但不油的说法，比如「讲清楚一点」「直说结论」「关键在这儿」「我们把账算明白」。\n"
        "与上条不矛盾：在**关键判断**上允许**极短、口语化**的出处或层级提示（「几家报道里说过大意」「财报能对上」"
        "「监管那次披露过」），**一两句带过**即可，用来抬可信度；**不要**像在汇报文献、不要长串引用。\n"
    )

    metaphor_and_logic = (
        "\n【比喻与商业逻辑】\n"
        "比喻、类比**宁少勿滥**；每一处都要**经得起听众用常识对照**：映射关系清楚、不偷换概念。\n"
        "若某比喻**牵强、只为好玩或押韵**，删掉或改成人话、**直接讲商业逻辑**（谁付钱、谁获益、激励从哪来、钱/流量怎么转一手）。\n"
        "对例子要**讲透「为什么」**：至少用一两句把机制说具体，不要用一个远比喻糊弄过去。\n"
        "若某比喻**贴切生动**、能帮外行秒懂复杂点，**保留**，并可极轻点一句「说白了就像……」类收束，勿长篇展开。\n"
    )

    oral_softeners = (
        "\n【语气助词（硬性：决策节点会审）】\n"
        "本场对白里，**刘飞与豆包**台词**整体上**须出现**自然、少量**的口语黏着（如「嗯」「对」「其实」「吧」「呢」"
        "「你看」「说白了」「怎么说呢」「唉」「行」等），**分散在不同说话块**即可，忌固定模板、忌句句堆砌。\n"
        "若通篇过于干净、像在念通稿，**视为不合格**（后续自动审阅会据此打回）。\n"
    )

    closing_summary_cue = ""
    if idx == len(scenes) - 1:
        closing_summary_cue = (
            "\n【末场 · 总结前给观众的小提示（硬性）】\n"
            "在进入整集要点归纳、给观众「能带走的一句」之前，**刘飞必须先说一句很短的口语打底**，"
            "让观众明确感觉到「好，下面我要做个小总结了/帮大家收个尾」，例如："
            "「聊到这儿我帮大家捋一下」「我用半分钟把今天这点事收个尾」「先跟各位打个底，下面我简单总结几句」等，"
            "**一句即可**，不要制片腔长篇；说完这句**立刻进入**总结性内容，总结仍要像聊天、不要报告体。\n"
        )

    concrete_support = (
        "\n【适度数据与具体例子（别干讲）】\n"
        "在关键判断、对比、算账处，**酌情**插入 **一两句** 能让观众「有抓手」的**公开口径**信息："
        "可以是**数量级/区间**、**时间锚**、或**公众熟知的一例**（公司名/产品档/城市线级等），用口语点到为止；\n"
        "**不得编造可核查数字**；拿不准就说「量级上」「公开报道里大致」「印象里是」；"
        "仍遵守本场景「带时间锚的具体例子」合计不超过 2 处，宁少勿多。\n"
        "若某处数字或结论**值得信**，可**顺势多带半句**说明依据大类（媒体报道 / 财报披露 / 监管文件 / 公司公开说法等），"
        "增强商业分析可信度；**不要**每条都报、更不要列书名刊名页码。\n"
    )

    oral_budget = (
        "\n【口播总时长】\n"
        f"全剧共 {len(scenes)} 场，目标：**全部对白录完约 ≤11 分钟**。当前为第 {idx + 1} 场，"
        "请控制本场景篇幅：句子紧凑、少废话；不要为了「显得专业」而拉长。\n"
    )

    style_rules = (
        base_style
        + scene1_hook
        + transition_natural
        + audience_thread
        + evidence_cap
        + concrete_support
        + metaphor_and_logic
        + oral_softeners
        + closing_summary_cue
        + oral_budget
        + turn_handoff
        + depth_and_pacing
        + chat_not_academic
    )

    ctx = (
        f"{index_line}"
        f"节目标题：{chosen}\n"
        f"用户最初选题：{topic_input or '（未提供）'}\n"
        f"当前场景：第 {idx+1}/{len(scenes)} 场 —— {title}\n"
        f"场景任务：{goal}\n"
        "\n【完整大纲（事实边界与话题方向，勿照搬书面语到台词里）】\n"
        f"{outline[:12000]}\n"
    )
    if scene_sources:
        ctx += (
            "\n【本场专用 · 近期检索摘录（优先采用其中可公开核对的事实；无合适条目时再依大纲克制发挥）】\n"
            f"{scene_sources}\n"
        )
    if prior:
        if idx > 0:
            scene_tail = _prior_tail_for_scene_handoff(prior, max_chars=3200)
            if scene_tail.strip():
                ctx += (
                    "\n【上一场景结尾对白摘录（已落稿、多轮；本场须无缝续写，禁止元叙事转场）】\n"
                    f"{scene_tail}\n"
                )
            elif last_block.strip():
                ctx += (
                    "\n【上一场景结尾台词（末段说话块；本场须自然续接）】\n"
                    f"{last_block}\n"
                )
            _, prefix_prev = _last_committed_scene_body_and_prefix(prior)
            if prefix_prev.strip():
                cap = 4500
                sn = prefix_prev[-cap:] if len(prefix_prev) > cap else prefix_prev
                ctx += (
                    "\n【更早已放送对白节选（仅供事实边界与语气；勿重复上一场景摘录中已出现的句子）】\n"
                    f"{sn}\n"
                )
            elif not scene_tail.strip() and not last_block.strip():
                ctx += (
                    "\n【前文已发生的对话】（连续对谈；**不要**写回顾/转场套话；直接接话继续）\n"
                    f"{prior[-6000:]}\n"
                )
        else:
            ctx += (
                "\n【前文已发生的对话】（连续对谈；**不要**写回顾/转场套话）\n"
                f"{prior[-6000:]}\n"
            )

    if revision and current:
        user_part = (
            f"【当前版本】\n{current}\n\n【决策节点修改要点】\n{revision}\n"
            "请重写本场景全文，仍遵守上述全部规则。"
        )
    else:
        user_part = "请撰写本场景完整对话。"

    text = llm.invoke(style_rules + "\n---\n" + ctx + "\n---\n" + user_part).content.strip()

    _script_progress_print(
        f"✓ 第 {idx + 1}/{len(scenes)} 场「{title}」初稿已生成（约 {len(text)} 字），送决策节点审阅…"
    )

    return {
        "script_scene_draft": text,
        "script_scene_revision_request": "",
        "script_scene_decision": "",
    }


def _strip_outer_md_fence(text: str) -> str:
    t = (text or "").strip()
    if not t.startswith("```"):
        return t
    lines = t.splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    while lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _parse_scene_agent_decision(raw: str) -> tuple[str, str, str]:
    """解析决策节点 JSON，返回 (proceed|revise, revision_brief, ruthless_note)。"""
    text = _strip_outer_md_fence(raw)
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return "proceed", "", ""
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return "proceed", "", ""
    if not isinstance(obj, dict):
        return "proceed", "", ""
    d = str(obj.get("decision") or "").strip().lower()
    brief = str(obj.get("revision_brief") or "").strip()
    ruthless = str(obj.get("ruthless_note") or "").strip()
    if d == "revise":
        if not brief:
            brief = (
                "请收紧口语、去掉报告腔与念稿感，补强事实钩子与交锋；在自然位置补上少量语气助词（嗯/对/其实/吧/呢等）；"
                "角色标签仅 **刘飞**： / **豆包**：，勿写主持人或嘉宾A/B。"
            )
        return "revise", brief, ruthless
    return "proceed", "", ruthless


def script_scene_agent_decide(state: AgentState) -> AgentState:
    """
    总制片人式决策节点：逐场审阅草稿，判定放行或打回重写（无人工 interrupt）。
    单场上因「打回重写」触发的编剧返工轮数上限由 BCHAT_SCRIPT_AGENT_MAX_ROUNDS_PER_SCENE 控制（默认 2）。
    """
    draft = (state.get("script_scene_draft") or "").strip()
    if not draft:
        raise RuntimeError("script_scene_draft 为空")

    scenes = state.get("script_scenes") or []
    idx = int(state.get("script_scene_index") or 0)
    if idx < 0 or idx >= len(scenes):
        raise RuntimeError("script_scene_index 越界。")

    rev_count = int(state.get("script_scene_revision_count") or 0)
    try:
        max_r = int((os.getenv("BCHAT_SCRIPT_AGENT_MAX_ROUNDS_PER_SCENE") or "2").strip())
    except ValueError:
        max_r = 2
    if max_r < 1:
        max_r = 1
    if rev_count >= max_r:
        _script_progress_print(
            f"── 决策审阅 第 {idx + 1}/{len(scenes)} 场「{scenes[idx].get('title') or f'场景{idx+1}'}」──\n"
            f"已达到本场重写上限（{max_r} 次），**强制放行**（不再调用模型审阅）。"
        )
        return {
            "script_scene_decision": "proceed",
            "script_scene_revision_request": "",
        }

    st = scenes[idx]
    title = str(st.get("title") or f"场景{idx+1}")
    goal = str(st.get("goal") or "")
    outline = (state.get("interview_outline") or "").strip()[:10000]
    prior = (state.get("interview_script") or "").strip()
    if idx == 0:
        prior_for_handoff = "（第一场，无前文）"
    else:
        ht = _prior_tail_for_scene_handoff(prior, max_chars=3600)
        prior_for_handoff = ht if ht.strip() else "（未能从已落稿中切出上一场结尾，请结合大纲判断衔接）"

    llm = _get_llm()
    last_scene_decide = ""
    if idx == len(scenes) - 1:
        last_scene_decide = (
            "3c）**末场收尾（本场为最后一场）**：**刘飞**进入整集要点总结前，须有**一句很短**的口语，"
            "让观众感到「下面要收个尾/做个小总结了」；若完全缺失 → revise。\n"
        )
    prompt = (
        "你是节目**总制片人兼总撰稿**，决策要**果断、有魄力**：该砍就砍，该重写就重写，不要勉强放行。\n"
        "你只审查**当前这一场**对白草稿，对照「场景任务」与大纲里的事实边界。\n"
        "只有当你认为**已达到可录制标准**（仅极小口癖级问题）时，才允许放行。\n"
        "另须注意：**整集口播目标约 ≤11 分钟**；若本场明显过长、信息重复，应打回要求压缩。\n\n"
        "【劣汰与打回标准（命中任一类严重问题，应倾向 revise）】\n"
        "1）**吸引力**：节奏拖、信息密度低、缺钩子或交锋、车轱辘废话多，观众易走神。\n"
        "2）**事实与数据**：关键判断缺可公开口径的支撑；或只会堆数字、像在念研报；"
        "或该用**一两句量级/例子**钉住观众的地方却空讲概念；"
        "或**重要论断完全悬空**、从不见半点「这话大体依据哪类信息」的口头暗示——可 revise 要求补 **一两处极轻的出处口语**"
        "（说明媒体/财报/监管/公司公开说法等**类型**即可，不必列全名文献）。\n"
        "3）**不像真人在聊天**：若**成套、长串**使用「根据公开信息」「公开资料显示」「综上所述」「有数据表明」"
        "「据观察」「材料显示」等**通稿式连缀**，像在念材料；或**刘飞**像在采访机而非聊天搭子 → **一般应 revise**。\n"
        "（**不**因此打回：零星、口语化的出处交代，如「几家财经报提过」「财报里能看到个区间」。）\n"
        "3a）**语气助词与口语黏着（每场必查）**：若整场几乎**没有**自然口语助词/承接（如「嗯」「对」「其实」「吧」「呢」"
        "「你看」「说白了」「怎么说呢」等合理点缀），听感**偏念稿、AI 味重** → **应 revise**；"
        "要求在多段台词里**少量、自然**补上（勿堆砌、勿每人每句都加、勿套固定口头禅）。\n"
        "3b）**比喻与商业逻辑**：牵强、偷换概念的类比；该讲清利益链/算账却用大空话比喻糊弄；"
        "或该具体展开的例子一笔带过。**贴切生动的比喻可保留。**\n"
        + last_scene_decide
        + "4）**格式**：每场对白必须以 **刘飞** 或 **豆包** 之一开头且**独占行首**（推荐 `**刘飞**：` / `**豆包**：`；"
        "也允许无星号 `刘飞：` / `豆包：`）。**严禁**第三标签或旧称「主持人/嘉宾A/B」。\n\n"
        "只输出 **一个 JSON 对象**（不要 markdown 代码围栏、不要其它说明），字段：\n"
        '- "decision": 字符串 "proceed" 或 "revise"\n'
        '- "revision_brief": 当 revise 时写 3～12 条**可执行**修改要点（中文，编剧能直接照改）；proceed 时为 ""\n'
        '- "ruthless_note": 可选，一两句你对这场戏的硬评价（可为空字符串）\n\n'
        f"【场次】第 {idx + 1}/{len(scenes)} 场 —— {title}\n"
        f"【场景任务】{goal}\n"
        "【大纲节选（事实边界；勿把书面语原样搬进台词）】\n"
        f"{outline}\n\n"
        "【已落稿的上一场结尾对白摘录（供判断本场开头是否自然续接；非第一场必填上下文）】\n"
        f"{prior_for_handoff}\n\n"
        "【本场对白草稿】\n"
        f"{draft}\n"
    )
    raw = llm.invoke(prompt).content.strip()
    dec, brief, ruthless = _parse_scene_agent_decision(raw)

    rev_hint = (
        f"本场此前因打回已重写 {rev_count} 次（单场上限 {max_r}）。"
        if rev_count
        else "本场为首次模型审阅（尚未因打回重写）。"
    )
    lines = [
        f"── 决策审阅 第 {idx + 1}/{len(scenes)} 场「{title}」──",
        rev_hint,
        f"模型结论：**{'放行 proceed' if dec == 'proceed' else '打回重写 revise'}**",
    ]
    if ruthless:
        lines.append(f"硬评：{ruthless}")
    if dec == "revise":
        lines.append("修改要点：")
        for para in brief.splitlines():
            p = para.strip()
            if p:
                lines.append(f"  · {p}")
    _script_progress_print("\n".join(lines))

    if dec == "revise":
        return {
            "script_scene_decision": "revise",
            "script_scene_revision_request": brief,
            "script_scene_revision_count": rev_count + 1,
        }
    return {
        "script_scene_decision": "proceed",
        "script_scene_revision_request": "",
    }


def route_after_script_scene_agent_decide(state: AgentState) -> str:
    if (state.get("script_scene_decision") or "").strip() == "proceed":
        return "script_scene_commit"
    return "script_scene_generate"


def script_scene_commit(state: AgentState) -> AgentState:
    """将审定后的当前场景拼入 interview_script，索引 +1。"""
    draft = (state.get("script_scene_draft") or "").strip()
    scenes = state.get("script_scenes") or []
    idx = int(state.get("script_scene_index") or 0)
    if idx < 0 or idx >= len(scenes):
        raise RuntimeError("commit 时 script_scene_index 越界。")

    st = scenes[idx]
    title = str(st.get("title") or f"场景{idx+1}")
    block = f"\n\n## 场景 {idx + 1}：{title}\n\n{draft}"
    new_script = ((state.get("interview_script") or "").strip() + block).strip()
    bodies = list(state.get("script_scene_bodies") or [])
    bodies.append(draft)

    _script_progress_print(
        f"✓ 第 {idx + 1}/{len(scenes)} 场「{title}」**已定稿**并入全稿（全剧进度 {idx + 1}/{len(scenes)} 场）。"
    )

    return {
        "interview_script": new_script,
        "script_scene_index": idx + 1,
        "script_scene_draft": "",
        "script_scene_revision_request": "",
        "script_scene_decision": "",
        "script_scene_revision_count": 0,
        "script_scene_bodies": bodies,
    }


def route_after_script_scene_commit(state: AgentState) -> str:
    scenes = state.get("script_scenes") or []
    idx = int(state.get("script_scene_index") or 0)
    if idx < len(scenes):
        return "script_scene_generate"
    return "script_finalize"


def script_finalize(state: AgentState) -> AgentState:
    n = len(state.get("script_scenes") or [])
    chosen = (state.get("rewritten_topic") or "").strip()
    full = (state.get("interview_script") or "").strip()
    return {
        "interview_script": full,
        "interview_script_pre_polish": full,
        "next_state_note": f"全部 {n} 个场景对话已定稿。节目标题：{chosen}",
    }


def _split_full_script_to_bodies(full: str) -> list[str]:
    """按「## 场景」标题切成每场正文（不含标题行）。"""
    text = (full or "").strip()
    if not text:
        return []
    blocks = re.split(r"\n(?=##\s*场景\s*\d+\s*[：:])", text)
    out: list[str] = []
    for b in blocks:
        b = b.strip()
        if not b:
            continue
        lines = b.splitlines()
        if lines and re.match(r"^##\s*场景\s*\d+", lines[0].strip()):
            body = "\n".join(lines[1:]).lstrip("\n").strip()
            if body:
                out.append(body)
        else:
            out.append(b)
    return out


def script_final_whole_review(state: AgentState) -> AgentState:
    """
    全部场景经决策节点放行并拼稿后：再由同一套「总制片人」标准做**通篇终审定稿**（无 interrupt）。
    强化整体流畅度、吸引力、事实口述化；产出替换 interview_script 与 script_scene_bodies。
    """
    full = (state.get("interview_script") or "").strip()
    if not full:
        raise RuntimeError("interview_script 为空，无法终审定稿。")
    scenes = state.get("script_scenes") or []
    n = len(scenes)
    _script_progress_print(
        f"→ **通篇终审定稿**开始（共 {n} 场、约 {len(full)} 字）；"
        f"**仅调用一次模型**做终稿修订（无二次返工），目标口播约 ≤11 分钟…"
    )
    titles_block = "\n".join(
        f"- 第{i + 1}场标题须保留为行首：`## 场景 {i + 1}：{scenes[i].get('title') or f'场景{i+1}'}`"
        for i in range(n)
    )
    llm = _get_llm()
    prompt = (
        "你是节目**总制片人兼终审定稿编辑**，决策要**果断**：该删的删、该改的改，目标是**一整条听下来像一场连贯直播**。\n"
        "下面是一份已分场的「**刘飞 × 豆包**」二人短视频剧本文稿（含 `## 场景 N：…` 标题行）。请输出**可直接送录音棚的终稿**。\n"
        "**重要**：这是**唯一一次**终稿模型修订机会（不会再有第二轮），请一次做到位。\n\n"
        "【结构硬约束】\n"
        "1）**场景数量与顺序不变**：必须恰好保留 **"
        + str(n)
        + "** 个场景块；每场第一行必须是 `## 场景 k：…`（k 从 1 递增），不得合并两场、不得删场。\n"
        "2）**台词格式**：每段对白前单独一行，角色标签须为 **刘飞** 或 **豆包**，"
        "推荐 `**刘飞**：` / `**豆包**：`，也允许无星号；不要旁白、不要小标题、不要制片套话；**严禁**第三说话人或旧标签。\n\n"
        "【通篇流畅与吸引力】\n"
        "3）**跨场景衔接**：删掉「上一段/刚才我们聊到」等元叙事；用自然接话、递进、对照把线续上。\n"
        "4）**整体信息节奏**：若某段讨论明显拖沓、重复或与整场「算账主线」关系弱，**敢于压缩对白**；"
        "若某处缺「观众想听的那一刀」——缺关键对照、缺一句人话结论——**补上**，但不要堆案例墙。\n\n"
        "【事实与口述感】\n"
        "5）关键判断要有**可公开口径**的支撑（时间范围、不确定性要说人话点到为止）；**不得编造可核查细节**。\n"
        "   通篇可在**少数高 stakes 判断**处，自然加**一句以内**的出处层级（媒体报道/财报/监管披露/公司公开说法等），"
        "增强可信度；**不必**处处罗列来源。\n"
        "6）**严禁成套报告腔**：长串「根据公开信息……综上所述……有数据表明……」通报体一律拆成口语；"
        "零星、短的出处口风可保留。**刘飞**不要像采访机。\n"
        "7）**口播总时长**：按正常口播语速估计，**整稿读完约 ≤11 分钟**；必要时删并句、压缩车轱辘，但**不得删场次**。\n"
        "8）**适度论据**：关键判断处若过「干」，可**酌情**补 **一两句** 可公开口径的小数据/小例子（忌堆墙）；不得编造可核查细节；"
        "必要时可**轻带一句**依据大类（不必条条有据）。\n"
        "9）**比喻与类比**：删改牵强、偷换概念的喻体；**保留**贴切生动、能帮观众秒懂的；"
        "该讲商业链条/算账处若只有空比喻，改成**具体人话**（谁获益、钱怎么转）。\n"
        "10）**末场总结前提示**：最后一个场景块内，**刘飞**进入整集归纳前，须有**一句很短**的口语让观众感到「下面收个尾/做个小总结」；"
        "若缺失则**自然补上**，勿写成制片长篇。\n"
        "11）**语气助词**：若终稿整体仍偏念稿、缺少自然口语黏着（嗯/对/其实/吧/呢…），在**刘飞与豆包**台词里**少量、分散**补上，忌堆砌。\n\n"
        "**只输出终稿完整正文**（从 `## 场景 1` 起到最后一场结束），不要前言或说明。\n\n"
        "【各场标题约束】\n"
        f"{titles_block}\n\n"
        "【当前全文】\n"
        f"{full}\n"
    )
    polished = _strip_outer_md_fence(llm.invoke(prompt).content)
    bodies = _split_full_script_to_bodies(polished)
    if n and len(bodies) != n:
        _script_progress_print(
            "（提示：终稿仅允许一次模型修订，未检出完整分场标题块；将尽量用首版输出做后续拆分/回退。）"
        )

    out_script = (polished or full).strip()
    bodies_final = _split_full_script_to_bodies(out_script)
    if n and len(bodies_final) != n:
        stripped = "\n".join(
            ln
            for ln in out_script.splitlines()
            if not re.match(r"^##\s*场景\s*\d+", (ln or "").strip())
        ).strip()
        bodies_final = [stripped] if stripped else list(state.get("script_scene_bodies") or [])

    base = (state.get("next_state_note") or "").strip()
    note = base + "\n（终稿整体决策审校已完成，即将生成语音）" if base else "（终稿整体决策审校已完成，即将生成语音）"

    _script_progress_print(
        f"✓ **通篇终审定稿**结束：终稿约 {len(out_script)} 字；"
        f"分场正文块数 {len(bodies_final)}（用于后续 TTS）。即将进入语音合成。"
    )

    return {
        "interview_script": out_script,
        "script_scene_bodies": bodies_final,
        "next_state_note": note,
    }


def _sanitize_path_component(name: str, max_len: int = 96) -> str:
    s = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", (name or "").strip(), flags=re.UNICODE)
    s = re.sub(r"_+", "_", s).strip("_")
    return (s or "untitled")[:max_len]


_TTS_ROLE_HEAD = re.compile(
    r"^\s*(?:[-*]\s+)?\*{0,2}\s*(主持人|嘉宾\s*A|嘉宾\s*B|刘飞|豆包)\s*\*{0,2}\s*[：:]\s*(.*)$"
)


def _tts_transition_check_enabled() -> bool:
    v = (os.getenv("BCHAT_TTS_TRANSITION_CHECK") or "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _tts_transition_llm_fix_enabled() -> bool:
    v = (os.getenv("BCHAT_TTS_TRANSITION_LLM_FIX") or "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _extract_last_nonempty_turn_line(body: str) -> str:
    """取「上一场」最后一句带角色的台词行（用于衔接检查）。"""
    last = ""
    for line in (body or "").splitlines():
        s = line.strip()
        if not s:
            continue
        if re.match(r"^##\s*场景\s*\d+", s):
            continue
        if _TTS_ROLE_HEAD.match(s):
            last = s
    return last


def _extract_first_nonempty_turn_line(body: str) -> str:
    """取「本场」首句带角色的台词行。"""
    for line in (body or "").splitlines():
        s = line.strip()
        if not s:
            continue
        if re.match(r"^##\s*场景\s*\d+", s):
            continue
        m = _TTS_ROLE_HEAD.match(s)
        if m:
            return s
    return ""


def _tokenize_cn(s: str) -> list[str]:
    s2 = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", " ", (s or "").lower())
    return [t for t in s2.split() if len(t) >= 2]


def _jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / max(union, 1)


def _evaluate_scene_transition(prev_body: str, body: str) -> tuple[bool, str]:
    """
    轻量「决策前评估」：检查上一场结尾 vs 本场开头是否自然、是否明显重复同义复述。
    返回 (ok, reason_if_not_ok)。
    """
    prev_line = _extract_last_nonempty_turn_line(prev_body)
    cur_line = _extract_first_nonempty_turn_line(body)
    if not cur_line:
        return False, "missing_first_role_line"

    if not prev_line:
        # 第一场或上一场解析失败：放行
        return True, ""

    # Hard reset phrases at the beginning of a new scene (often causes "剪辑感")
    cur0 = re.sub(r"^\s*(?:[-*]\s+)?\*{0,2}\s*(?:刘飞|豆包)\s*\*{0,2}\s*[：:]\s*", "", cur_line).strip()
    bad_openers = (
        "话说回来",
        "我们换个话题",
        "进入下一话题",
        "接下来我们聊",
        "另起炉灶",
        "先总结一下",
        "总结一下",
        "回到正题",
    )
    if any(cur0.startswith(x) for x in bad_openers):
        return False, "abrupt_scene_reset_opener"

    # Repetition / near-duplicate: compare last host/guest utterance content vs first utterance
    def _utterance_text(line: str) -> str:
        m = _TTS_ROLE_HEAD.match(line.strip())
        if not m:
            return line.strip()
        return (m.group(2) or "").strip()

    a = _utterance_text(prev_line)
    b = _utterance_text(cur_line)
    if a and b:
        if a == b:
            return False, "verbatim_repeat_first_turn"
        # High overlap on tokens => likely re-explains the same point
        ta, tb = _tokenize_cn(a), _tokenize_cn(b)
        if len(ta) >= 6 and len(tb) >= 6 and _jaccard(ta, tb) >= 0.55:
            return False, "high_overlap_repeat"

    return True, ""


def _llm_fix_scene_transition(prev_body: str, body: str, *, scene_title: str) -> str:
    """
    在不改变事实信息的前提下，主要改写「本场开头 1-3 个 turn」让口播更顺接上一场。
    输出必须是完整本场正文（保持 **刘飞**： / **豆包**： 行首格式）。
    """
    llm = _get_llm()
    prev_tail = "\n".join((prev_body or "").splitlines()[-18:]).strip()
    prompt = (
        "你是中文双人访谈节目的「口播剪辑师」。下面给你「上一场结尾」与「本场全文」。\n"
        "你的任务：如果本场开头与上一场结尾出现重复讲同一件事、或出现明显「换话题硬切/元叙事转场」，"
        "请改写本场开头（通常 1-3 个 **角色**：段落即可），让语气自然续接，但**不要编造新事实**、**不要新增数据**。\n"
        "硬规则：\n"
        "- 全文仍只用 **刘飞**： / **豆包**： 作为说话人行首标签；不要写主持人/嘉宾A/B。\n"
        "- 不要输出任何解释/前言/JSON；只输出改写后的「本场完整正文」。\n"
        "- 不要新增「## 场景」标题。\n"
        "- 尽量保留本场后段内容；如必须调整，优先动开头。\n\n"
        f"【本场标题】{scene_title}\n\n"
        "【上一场结尾摘录】\n"
        f"{prev_tail}\n\n"
        "【本场原文】\n"
        f"{body.strip()}\n"
    )
    fixed = _strip_outer_md_fence(llm.invoke(prompt).content).strip()
    return fixed if fixed else body


def _scene_bodies_for_export(state: AgentState) -> list[str]:
    """与 script_scenes 对齐的每场正文；缺省时从 interview_script 按「## 场景」切块。"""
    scenes = state.get("script_scenes") or []
    bodies = state.get("script_scene_bodies") or []
    if bodies and len(bodies) == len(scenes):
        return list(bodies)
    full = (state.get("interview_script") or "").strip()
    if not full or not scenes:
        return []
    out = _split_full_script_to_bodies(full)
    return out if len(out) == len(scenes) else []


def script_export_and_tts(state: AgentState) -> AgentState:
    """
    全部场景审完后：落盘完整稿与分场 txt，并按场调用豆包 V3 TTS（可整轨拼接）。
    目录：环境变量 BCHAT_ARTIFACT_ROOT（默认 artifacts）/ 时间戳_节目标题/
    跳过语音：BCHAT_SKIP_TTS=1
    整轨拼接：优先 ffmpeg（可设 BCHAT_FFMPEG_DIR）；否则自动回退为字节级 MP3 直连。
    """
    from .audio_concat import concat_mp3_tracks, prepend_ffmpeg_dir_to_path

    prepend_ffmpeg_dir_to_path()
    full = (state.get("interview_script") or "").strip()
    scenes = state.get("script_scenes") or []
    chosen = (state.get("rewritten_topic") or "episode").strip()
    base_note = (state.get("next_state_note") or "").strip()

    root = Path(os.getenv("BCHAT_ARTIFACT_ROOT", "artifacts"))
    slug = _sanitize_path_component(chosen)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = (root / f"{stamp}_{slug}").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _script_progress_print(f"→ **语音合成 / 落盘** 开始，目录：\n  {out_dir}")

    (out_dir / "interview_script.txt").write_text(full, encoding="utf-8")
    pre_polish = (state.get("interview_script_pre_polish") or "").strip()
    if pre_polish and pre_polish != full:
        (out_dir / "interview_script_pre_polish.txt").write_text(pre_polish, encoding="utf-8")

    bodies = _scene_bodies_for_export(state)
    skip_tts = (os.getenv("BCHAT_SKIP_TTS", "") or "").strip().lower() in ("1", "true", "yes", "on")
    tts_ok: list[str] = []
    tts_err: list[str] = []
    scene_mp3_paths: list[Path] = []
    transition_notes: list[str] = []

    if bodies:
        for i, body in enumerate(bodies):
            st = scenes[i] if i < len(scenes) else {}
            title = str(st.get("title") or f"场景{i + 1}")
            base_fn = _sanitize_path_component(f"{i + 1:02d}_{title}", max_len=100)
            body_for_tts = body
            if i > 0 and _tts_transition_check_enabled():
                prev_body = bodies[i - 1] or ""
                ok, reason = _evaluate_scene_transition(prev_body, body_for_tts)
                if not ok:
                    note = f"{base_fn}: transition_check_fail={reason}"
                    transition_notes.append(note)
                    _script_progress_print(f"  ·（TTS 前评估）{note}")
                    if _tts_transition_llm_fix_enabled():
                        try:
                            fixed = _llm_fix_scene_transition(prev_body, body_for_tts, scene_title=title)
                            ok2, reason2 = _evaluate_scene_transition(prev_body, fixed)
                            if ok2:
                                body_for_tts = fixed
                                transition_notes.append(f"{base_fn}: llm_fix_ok")
                                _script_progress_print(f"  ·（TTS 前修订）{base_fn}：已自动顺接改写开头")
                            else:
                                transition_notes.append(f"{base_fn}: llm_fix_still_fail={reason2}")
                                _script_progress_print(
                                    f"  ·（TTS 前修订）{base_fn}：自动改写后仍不理想（{reason2}），将用改写版继续 TTS"
                                )
                                body_for_tts = fixed
                        except Exception as e:  # noqa: BLE001
                            transition_notes.append(f"{base_fn}: llm_fix_error={e}")
                            _script_progress_print(f"  ·（TTS 前修订）{base_fn}：LLM 修订失败，沿用原文：{e}")

            (out_dir / f"{base_fn}.txt").write_text(body_for_tts, encoding="utf-8")
            if skip_tts:
                continue
            try:
                from .scene_tts import synth_scene_audio

                mp3_path = out_dir / f"{base_fn}.mp3"
                _script_progress_print(f"  · 第 {i + 1}/{len(bodies)} 段 TTS：{base_fn}.mp3 …")
                synth_scene_audio(body_for_tts, out_path=mp3_path)
                scene_mp3_paths.append(mp3_path)
                tts_ok.append(str(mp3_path.name))
                _script_progress_print(f"  · 完成 {mp3_path.name}")
            except Exception as e:  # noqa: BLE001
                tts_err.append(f"{base_fn}.mp3: {e}")
                _script_progress_print(f"  ✗ 失败 {base_fn}.mp3：{e}")

        if not skip_tts and scene_mp3_paths:
            full_mp3 = out_dir / "interview_full.mp3"
            ok_full, detail = concat_mp3_tracks(scene_mp3_paths, full_mp3)
            if ok_full:
                tts_ok.append(f"interview_full.mp3（{detail}）")
                _script_progress_print(f"  · 整轨 interview_full.mp3（{detail}）")
            else:
                tts_err.append(f"interview_full.mp3 拼接: {detail}")
                _script_progress_print(f"  ✗ 整轨拼接失败：{detail}")

    elif full:
        (out_dir / "interview_script_only.txt").write_text(full, encoding="utf-8")
        if not skip_tts:
            stripped = "\n".join(
                ln
                for ln in full.splitlines()
                if not re.match(r"^##\s*场景\s*\d+", (ln or "").strip())
            ).strip()
            if stripped:
                try:
                    from .scene_tts import synth_scene_audio

                    synth_scene_audio(stripped, out_path=out_dir / "interview_full.mp3")
                    tts_ok.append("interview_full.mp3（整稿，无分场缓存时）")
                except Exception as e:  # noqa: BLE001
                    tts_err.append(f"interview_full.mp3: {e}")

    extra_lines = [f"脚本与分场文件已保存：{out_dir}"]
    if skip_tts:
        extra_lines.append("已设置 BCHAT_SKIP_TTS，跳过语音合成。")
    elif tts_ok:
        extra_lines.append("语音：" + ", ".join(tts_ok))
    if transition_notes:
        (out_dir / "tts_transition_report.txt").write_text("\n".join(transition_notes), encoding="utf-8")
        extra_lines.append("TTS 衔接评估：详见 tts_transition_report.txt")
    if tts_err:
        err_path = out_dir / "tts_errors.txt"
        err_path.write_text("\n".join(tts_err), encoding="utf-8")
        extra_lines.append(f"部分步骤失败，详见 {err_path.name}")

    note = base_note + "\n" + "\n".join(extra_lines) if base_note else "\n".join(extra_lines)

    return {
        "next_state_note": note,
        "script_artifact_dir": str(out_dir),
        "script_all_done": True,
        "interview_script": full,
    }
