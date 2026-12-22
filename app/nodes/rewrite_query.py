"""Rewrite insufficient regulation queries with per-item retry limits."""

import json

from app.config import get_retriever_mode
from app.graphs.main.state import OCRState
from app.models.deepseek import get_chat_model
from app.prompts.rewrite_query import rewrite_query_prompt
from app.schemas.rewrite_query import RewrittenQuery


def rewrite_query_node(state: OCRState) -> dict:
    if get_retriever_mode(state.get("regulation_retriever_mode")) == "disabled":
        return {}

    profile = state.get("product_profile", {})
    rewritten_results = []
    for result in state.get("regulation_results", []):
        updated = dict(result)
        if (
            result.get("evidence_status") not in {"INSUFFICIENT", "NOT_APPLICABLE"}
            or result.get("retry_exhausted")
            or result.get("retry_count", 0) >= result.get("max_retries", 2)
        ):
            rewritten_results.append(updated)
            continue

        history = result.get("query_history", [])
        current_query = result["query"]["query"]
        messages = rewrite_query_prompt.format_messages(
            review_item=result["query"]["review_item"],
            product_category=profile.get("category", "unknown"),
            product_subcategory=profile.get("subcategory") or "未知",
            current_query=current_query,
            query_history=json.dumps(history, ensure_ascii=False),
            retrieval_feedback=json.dumps(
                result.get("missing_information", []), ensure_ascii=False
            ) or "未检索到可用或适用的法规证据。",
        )
        rewritten = get_chat_model().with_structured_output(RewrittenQuery).invoke(messages)
        new_query = rewritten.query.strip()
        if not new_query or new_query in history or new_query == current_query:
            updated["retry_exhausted"] = True
            updated["need_retry"] = False
            rewritten_results.append(updated)
            continue

        updated["query"] = {**result["query"], "query": new_query}
        updated["retry_count"] = result.get("retry_count", 0) + 1
        updated["query_history"] = [*history, current_query]
        updated["evidence"] = []
        updated["evidence_status"] = "INSUFFICIENT"
        rewritten_results.append(updated)

    return {"regulation_results": rewritten_results}
