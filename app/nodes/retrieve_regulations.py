"""Retrieve configured regulation evidence for generated review items."""

from datetime import date

from app.config import get_retriever_mode
from app.graphs.main.state import OCRState
from app.schemas.regulation import RegulationQuery, RegulationRetrievalResult
from app.tools.regulation_retriever import IndexNotReadyError, get_regulation_retriever


def retrieve_regulations_node(state: OCRState) -> dict:
    mode = get_retriever_mode(state.get("regulation_retriever_mode"))
    retriever = None
    profile = state.get("product_profile", {})
    results = []

    previous = {item["item_id"]: item for item in state.get("regulation_results", [])}
    for item in state.get("review_items", []):
        old_result = previous.get(item["item_id"])
        query = RegulationQuery.model_validate(old_result["query"]) if old_result else RegulationQuery(
            item_id=item["item_id"],
            product_category=str(profile.get("category", "unknown")),
            product_subcategory=profile.get("subcategory"),
            review_item=item["item_name"],
            query=(
                f"{profile.get('subcategory') or profile.get('category', '商品')} "
                f"{item['item_name']} {item['review_question']}"
            ),
            jurisdiction=state.get("jurisdiction", "CN"),
            review_date=state.get("review_date") or date.today().isoformat(),
        )
        retrieval_error = None
        unavailable = None
        try:
            if retriever is None:
                retriever = get_regulation_retriever(
                    mode, state.get("provided_regulation_evidence", [])
                )
            evidence = retriever.retrieve(query)[:5]
            evidence_status = "available" if evidence else "insufficient_evidence"
        except IndexNotReadyError as error:
            evidence = []
            evidence_status = "insufficient_evidence"
            unavailable = str(error)
        except Exception as error:
            evidence = []
            evidence_status = "retrieval_error"
            retrieval_error = str(error)
        results.append(
            RegulationRetrievalResult(
                item_id=item["item_id"],
                query=query,
                evidence=evidence,
                evidence_status=evidence_status,
                retrieval_error=retrieval_error,
                retry_count=old_result.get("retry_count", 0) if old_result else 0,
                max_retries=old_result.get("max_retries", 2) if old_result else 2,
                query_history=old_result.get("query_history", []) if old_result else [],
                retry_exhausted=old_result.get("retry_exhausted", False) if old_result else False,
            ).model_dump()
        )

        results[-1]["retriever_mode"] = mode
        if unavailable:
            results[-1].update(retry_exhausted=True, missing_information=[unavailable],
                               retrieval_warning=unavailable)

    return {"regulation_results": results, "regulation_retriever_mode": mode}
