from __future__ import annotations

import json
import os
import sys
import tkinter as tk
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from langgraph.types import Command

SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))

from bchat_agent.graph import build_graph  # noqa: E402

# 在「你的选择 / 修改意见 / 继续」等任意提示下输入其一，即结束交互（不再向图发送 resume）
_QUIT_INPUTS_RAW = frozenset({"退出", "不玩了", "结束", "再见", "拜拜"})
_QUIT_INPUTS_LOWER = frozenset({"quit", "exit", "q", "bye", "stop"})


def _is_quit_command(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    if t in _QUIT_INPUTS_RAW:
        return True
    return t.lower() in _QUIT_INPUTS_LOWER


def _prompt_topic_with_gui() -> str:
    root = tk.Tk()
    root.title("选题输入")
    root.geometry("560x200")
    root.resizable(True, True)

    result: dict[str, str | None] = {"text": None}

    frm = tk.Frame(root, padx=12, pady=12)
    frm.pack(fill=tk.BOTH, expand=True)

    tk.Label(frm, text="先输入你想聊的方向或自拟标题（会据此联网并生成 5 个备选标题）：", anchor="w").pack(
        fill=tk.X
    )
    entry = tk.Text(frm, height=4, wrap=tk.WORD, font=("Microsoft YaHei UI", 10))
    entry.pack(fill=tk.BOTH, expand=True, pady=(8, 8))
    entry.focus_set()

    def on_ok() -> None:
        result["text"] = entry.get("1.0", tk.END).strip()
        root.destroy()

    def on_cancel() -> None:
        result["text"] = None
        root.destroy()

    btn_row = tk.Frame(frm)
    btn_row.pack(fill=tk.X)
    tk.Button(btn_row, text="确定", width=10, command=on_ok).pack(side=tk.RIGHT, padx=(8, 0))
    tk.Button(btn_row, text="取消", width=10, command=on_cancel).pack(side=tk.RIGHT)

    root.protocol("WM_DELETE_WINDOW", on_cancel)
    root.mainloop()

    if not result["text"]:
        raise SystemExit("已取消：未输入选题。")
    return str(result["text"])


def _interrupt_payload(event: object) -> dict | None:
    if not isinstance(event, dict):
        return None
    intr = event.get("__interrupt__")
    if not intr:
        return None
    for item in intr:
        val = getattr(item, "value", None)
        if val is None and isinstance(item, dict):
            val = item
        if isinstance(val, dict):
            return val
    return None


def _print_candidate_titles_only(payload: dict) -> None:
    titles = payload.get("candidate_titles")
    if isinstance(titles, list) and titles:
        print("\n五个备选标题（请选一个）：")
        for i, t in enumerate(titles, 1):
            print(f"  {i}. {t}")
        hint = payload.get("hint")
        if hint:
            print(f"\n{hint}")
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


def _print_regen_feedback_prompt(payload: dict) -> None:
    print("\n--- 换一批：请说明你对上一批标题的修改意见 ---")
    h = payload.get("hint")
    if h:
        print(h)


def _print_outline_part1(payload: dict) -> None:
    print("\n--- 访谈大纲 · 第 1 步（卖点 / 嘉宾 A·B / 结构总览，≤11 分钟短视频）---\n")
    c = payload.get("content")
    if isinstance(c, str) and c.strip():
        print(c.strip())
    h = payload.get("hint")
    if h:
        print(f"\n{h}")


def _consume_graph_stream(
    graph, stream_input: dict | Command, config: dict
) -> tuple[str, str | None]:
    """
    返回 (status, interrupt_kind):
    - status: done | interrupt | idle
    - done 仅在整段流水线结束（script_all_done）时出现
    - interrupt_kind: titles | regen_feedback | outline_part1 | None
    """
    saw_interrupt = False
    interrupt_kind: str | None = None
    done_note: str | None = None
    script_all_done = False

    for event in graph.stream(stream_input, config=config):
        payload = _interrupt_payload(event)
        if payload is not None:
            saw_interrupt = True
            phase = payload.get("phase")
            if phase == "regen_feedback":
                interrupt_kind = "regen_feedback"
                _print_regen_feedback_prompt(payload)
            elif phase == "outline_part1":
                interrupt_kind = "outline_part1"
                _print_outline_part1(payload)
            elif payload.get("candidate_titles"):
                interrupt_kind = "titles"
                _print_candidate_titles_only(payload)
            else:
                interrupt_kind = "titles"
                _print_candidate_titles_only(payload)
        if isinstance(event, dict):
            for _node, data in event.items():
                if not isinstance(data, dict):
                    continue
                if data.get("script_all_done"):
                    script_all_done = True
                    done_note = data.get("next_state_note")
                    # 终稿经润色后直接送 TTS，默认不在终端重复打印全文；需要时可设 BCHAT_PRINT_FINAL_SCRIPT=1
                    if (os.getenv("BCHAT_PRINT_FINAL_SCRIPT", "") or "").strip().lower() in (
                        "1",
                        "true",
                        "yes",
                    ):
                        full = data.get("interview_script")
                        if isinstance(full, str) and full.strip():
                            print("\n--- 完整二人访谈对话脚本（终稿） ---\n")
                            print(full.strip())
                art = data.get("script_artifact_dir")
                if isinstance(art, str) and art.strip():
                    print(f"\n--- 脚本与语音已写入 ---\n{art.strip()}")
                # 不在终端重复打印完整 interview_outline（已在各 interrupt 步骤看过 part1/分场）

    if script_all_done:
        if done_note:
            print(f"\n{done_note}")
        return ("done", None)
    if saw_interrupt:
        return ("interrupt", interrupt_kind)
    return ("idle", None)


def main():
    load_dotenv()
    graph = build_graph()

    thread_id = os.getenv("THREAD_ID", str(uuid4()))
    config = {"configurable": {"thread_id": thread_id}}
    resume_env = os.getenv("RESUME_TEXT", "").strip()
    force_batch = os.getenv("BATCH_MODE", "").strip().lower() in ("1", "true", "yes")

    print(f"thread_id={thread_id}")

    # 非交互 / 自动化：仍可用 RESUME_TEXT 单次提交（或与 BATCH_MODE 配合）
    if resume_env:
        print("\n--- 环境变量 RESUME_TEXT 模式（非交互）---")
        status, _kind = _consume_graph_stream(graph, Command(resume=resume_env), config)
        if status == "idle":
            print("（未收到新的 interrupt 或结束状态；若你在等新标题，可再运行一次并检查 thread_id）")
        elif status == "interrupt" and _kind == "regen_feedback":
            print(
                "\n提示：你刚选了「换一批」。下一次请再运行本脚本，"
                "用 RESUME_TEXT=你的修改意见（一两句话），同一 THREAD_ID。"
            )
        elif status == "interrupt" and _kind == "outline_part1":
            print(
                "\n提示：当前是大纲第 1 步。下一次请设置 RESUME_TEXT："
                "填「继续」**直接生成场景1脚本**；或填你对卖点/嘉宾/结构的修改意见（同一 THREAD_ID）。"
            )
        return

    env_topic = os.getenv("TOPIC_INPUT", "").strip()
    if env_topic:
        topic_input = env_topic
    else:
        topic_input = _prompt_topic_with_gui()

    print("\n--- 生成 5 个备选标题（后台检索，终端不展示检索细节）---")
    status, kind = _consume_graph_stream(graph, {"topic_input": topic_input}, config)
    if status != "interrupt":
        if status == "done":
            return
        raise SystemExit("未进入选标题环节（未收到 interrupt）。请检查 API 与网络后重试。")

    use_terminal_pick = sys.stdin.isatty() and not force_batch
    if not use_terminal_pick:
        print(
            "\n当前不是交互式终端（或已设置 BATCH_MODE=1）。"
            "请用环境变量 RESUME_TEXT，并保持同一 THREAD_ID。"
            "选「换一批」需两步：先 RESUME_TEXT=换一批，再 RESUME_TEXT=你的修改意见。"
        )
        return

    last_kind: str | None = kind or "titles"

    print(
        "\n—— 终端操作 ——\n"
        "• 输入 1-5 或完整标题：进入下一步；\n"
        "• 输入 换一批 / 重新生成 / retry：会先问你「修改意见」，再生成新标题；\n"
        "• 选好标题后：先确认「访谈大纲」（卖点/嘉宾/结构总览），「继续」→ **自动逐场写剧本并由决策节点审校**（无需你再审每场）；\n"
        "• 全部场景与终稿通篇审校完成后会自动合成语音；\n"
        "• **退出整个交互**：直接**回车**（空输入），或输入 **退出** / **quit** / **exit** / **q** 等；\n"
        "  （图可能停在某次 interrupt，续跑需同一 THREAD_ID + RESUME_TEXT。）"
    )

    while True:
        if last_kind == "regen_feedback":
            prompt = "\n修改意见 > "
        elif last_kind == "outline_part1":
            prompt = "\n「继续」或修改意见 > "
        else:
            prompt = "\n你的选择 > "
        try:
            raw = input(prompt).strip()
        except EOFError:
            print("\n（已 EOF 退出）")
            break
        if not raw:
            print("已退出（空输入）。若要续跑请使用同一 thread_id 并设置 RESUME_TEXT。")
            break
        if _is_quit_command(raw):
            print("已退出。若要续跑请使用同一 thread_id 并设置 RESUME_TEXT。")
            break

        status, new_kind = _consume_graph_stream(graph, Command(resume=raw), config)
        if status == "done":
            break
        if status == "interrupt":
            last_kind = new_kind or "titles"
            continue
        print("（未收到预期响应；若已出错请检查上方输出，或重试。）")


if __name__ == "__main__":
    main()
