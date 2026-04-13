from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    topic_input: str
    search_query: str
    sources: list[dict[str, Any]]
    candidate_titles: list[str]
    # draft_titles / choose_title 路由：regen | invalid | ok
    pick_action: str
    title_pick_hint: str
    # 换一批时：用户通过 collect_regen_feedback 填写的修改意见，供 draft_titles 再生成标题
    title_regen_feedback: str
    rewritten_topic: str
    # 用户若用 1-5 选择，记录编号字符串 "1".."5"；若粘贴全文则尽量反查编号
    chosen_title_index: str
    rewrite_rationale: str
    # 大纲阶段：二次检索 + 分步生成（先卖点/嘉宾/结构，经 interrupt 收意见后再分场等）
    interview_search_query: str
    interview_sources: list[dict[str, Any]]
    outline_part1_markdown: str
    outline_part1_revision_request: str
    outline_part1_decision: str
    # 分场大纲（单独审阅后再生成事实锚点等）
    outline_segments_markdown: str
    outline_segments_revision_request: str
    outline_segments_decision: str
    outline_extras_markdown: str
    outline_part2_markdown: str
    interview_outline: str
    next_state_note: str
    # 对话剧本：按场景生成；逐场与终稿由决策节点（LLM）审校，无人工 interrupt
    script_scenes: list[dict[str, Any]]
    script_scene_index: int
    script_scene_draft: str
    script_scene_revision_request: str
    script_scene_decision: str
    # 当前场景内决策节点已发起的重写轮数（用于上限，避免死循环）
    script_scene_revision_count: int
    interview_script: str
    script_all_done: bool
    # 每场审定后追加的正文（无「## 场景」标题），供落盘与 TTS
    script_scene_bodies: list[str]
    # 定稿导出：脚本 + 语音写入的根目录（绝对路径字符串）
    script_artifact_dir: str
    # 全部场景 commit 后、LLM 润色前的拼稿（可选，供排查）
    interview_script_pre_polish: str

