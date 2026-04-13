from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from .nodes import (
    choose_title,
    collect_regen_feedback,
    draft_titles,
    outline_merge_for_script,
    outline_part1_generate,
    outline_part1_review,
    outline_prepare,
    route_after_outline_part1_review,
    route_after_pick,
    route_after_script_scene_commit,
    route_after_script_scene_agent_decide,
    script_finalize,
    script_final_whole_review,
    script_plan,
    script_scene_commit,
    script_scene_generate,
    script_scene_agent_decide,
    script_export_and_tts,
)
from .state import AgentState


def build_graph():
    builder = StateGraph(AgentState)
    builder.add_node("draft_titles", draft_titles)
    builder.add_node("choose_title", choose_title)
    builder.add_node("collect_regen_feedback", collect_regen_feedback)
    builder.add_node("outline_prepare", outline_prepare)
    builder.add_node("outline_part1_generate", outline_part1_generate)
    builder.add_node("outline_part1_review", outline_part1_review)
    builder.add_node("outline_merge_for_script", outline_merge_for_script)
    builder.add_node("script_plan", script_plan)
    builder.add_node("script_scene_generate", script_scene_generate)
    builder.add_node("script_scene_agent_decide", script_scene_agent_decide)
    builder.add_node("script_scene_commit", script_scene_commit)
    builder.add_node("script_finalize", script_finalize)
    builder.add_node("script_final_whole_review", script_final_whole_review)
    builder.add_node("script_export_and_tts", script_export_and_tts)

    builder.set_entry_point("draft_titles")
    builder.add_edge("draft_titles", "choose_title")
    builder.add_conditional_edges(
        "choose_title",
        route_after_pick,
        {
            "collect_regen_feedback": "collect_regen_feedback",
            "choose_title": "choose_title",
            "outline_prepare": "outline_prepare",
        },
    )
    builder.add_edge("collect_regen_feedback", "draft_titles")
    builder.add_edge("outline_prepare", "outline_part1_generate")
    builder.add_edge("outline_part1_generate", "outline_part1_review")
    builder.add_conditional_edges(
        "outline_part1_review",
        route_after_outline_part1_review,
        {
            "outline_part1_generate": "outline_part1_generate",
            "outline_merge_for_script": "outline_merge_for_script",
        },
    )
    builder.add_edge("outline_merge_for_script", "script_plan")
    builder.add_edge("script_plan", "script_scene_generate")
    builder.add_edge("script_scene_generate", "script_scene_agent_decide")
    builder.add_conditional_edges(
        "script_scene_agent_decide",
        route_after_script_scene_agent_decide,
        {
            "script_scene_commit": "script_scene_commit",
            "script_scene_generate": "script_scene_generate",
        },
    )
    builder.add_conditional_edges(
        "script_scene_commit",
        route_after_script_scene_commit,
        {
            "script_scene_generate": "script_scene_generate",
            "script_finalize": "script_finalize",
        },
    )
    builder.add_edge("script_finalize", "script_final_whole_review")
    builder.add_edge("script_final_whole_review", "script_export_and_tts")
    builder.add_edge("script_export_and_tts", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)
