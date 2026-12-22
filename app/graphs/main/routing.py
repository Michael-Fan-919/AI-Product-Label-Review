"""Routing decisions for the main compliance review workflow."""

from typing import Literal

from app.config import get_retriever_mode
from app.graphs.main.state import ReviewItemState


def route_after_item_evaluation(
    state: ReviewItemState,
) -> Literal["rewrite_query", "compliance_review"]:
    result = state.get("regulation_result", {})
    if (
        get_retriever_mode(state.get("regulation_retriever_mode")) != "disabled"
        and not result.get("retry_exhausted")
        and result.get("need_retry", False)
        and result.get("retry_count", 0) < result.get("max_retries", 2)
    ):
        return "rewrite_query"
    return "compliance_review"


def route_after_rewrite_query(
    state: ReviewItemState,
) -> Literal["retrieve", "compliance_review"]:
    if state["regulation_result"].get("retry_exhausted"):
        return "compliance_review"
    return "retrieve"
