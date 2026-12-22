"""Compliance subgraph with an isolated state and retry loop per review item."""

from datetime import date

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.config import get_retriever_mode
from app.graphs.main.routing import route_after_item_evaluation, route_after_rewrite_query
from app.graphs.main.state import ComplianceState, ReviewItemState
from app.nodes.compliance_review import compliance_review_node
from app.nodes.evaluate_evidence import evaluate_evidence_node
from app.nodes.retrieve_regulations import retrieve_regulations_node
from app.nodes.rewrite_query import rewrite_query_node
from app.nodes.validate_compliance import validate_compliance_node
from app.schemas.compliance import ComplianceStatus


def _batch_state(state: ReviewItemState) -> dict:
    return {
        "image_path": state["image_path"],
        "crop_box": state.get("crop_box"),
        "ocr_results": state["ocr_results"],
        "structured_text": state["structured_text"],
        "product_profile": state["product_profile"],
        "review_items": [state["review_item"]],
        "review_date": state["review_date"],
        "jurisdiction": state["jurisdiction"],
        "provided_regulation_evidence": state.get("provided_regulation_evidence", []),
        "regulation_retriever_mode": get_retriever_mode(state.get("regulation_retriever_mode")),
        "regulation_results": [state["regulation_result"]]
        if state.get("regulation_result") else [],
    }


def retrieve_one_node(state: ReviewItemState) -> dict:
    result = retrieve_regulations_node(_batch_state(state))["regulation_results"][0]
    return {
        "regulation_result": result,
        "query": result["query"]["query"],
        "query_history": result["query_history"],
        "retry_count": result["retry_count"],
        "max_retries": result["max_retries"],
        "retrieved_evidence": result["evidence"],
        "evidence_status": result["evidence_status"],
    }


def evaluate_one_node(state: ReviewItemState) -> dict:
    result = evaluate_evidence_node(_batch_state(state))["regulation_results"][0]
    evidence_by_id = {entry["evidence_id"]: entry for entry in result.get("evidence", [])}
    return {
        "regulation_result": result,
        "applicable_evidence": [
            evidence_by_id[key]
            for key in result.get("applicable_evidence_ids", [])
            if key in evidence_by_id
        ],
        "evidence_status": result["evidence_status"],
    }


def rewrite_one_node(state: ReviewItemState) -> dict:
    result = rewrite_query_node(_batch_state(state))["regulation_results"][0]
    return {
        "regulation_result": result,
        "query": result["query"]["query"],
        "query_history": result["query_history"],
        "retry_count": result["retry_count"],
        "max_retries": result["max_retries"],
    }


def compliance_one_node(state: ReviewItemState) -> dict:
    findings = compliance_review_node(_batch_state(state))["compliance_findings"]
    return {"review_result": findings[0]}


def validate_one_node(state: ReviewItemState) -> dict:
    batch_state = _batch_state(state)
    batch_state["compliance_findings"] = [state["review_result"]]
    findings = validate_compliance_node(batch_state)["compliance_findings"]
    return {"review_result": findings[0]}


def build_review_item_graph():
    builder = StateGraph(ReviewItemState)
    builder.add_node("retrieve", retrieve_one_node)
    builder.add_node("evaluate", evaluate_one_node)
    builder.add_node("rewrite_query", rewrite_one_node)
    builder.add_node("compliance_review", compliance_one_node)
    builder.add_node("validate", validate_one_node)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "evaluate")
    builder.add_conditional_edges(
        "evaluate",
        route_after_item_evaluation,
        {"rewrite_query": "rewrite_query", "compliance_review": "compliance_review"},
    )
    builder.add_conditional_edges("rewrite_query", route_after_rewrite_query)
    builder.add_edge("compliance_review", "validate")
    builder.add_edge("validate", END)
    return builder.compile()


review_item_graph = build_review_item_graph()


def dispatch_review_items(state: ComplianceState):
    shared = {
        "image_path": state["image_path"],
        "ocr_results": state["ocr_results"],
        "structured_text": state["structured_text"],
        "jurisdiction": state.get("jurisdiction", "CN"),
        "review_date": state.get("review_date") or date.today().isoformat(),
        "crop_box": state.get("crop_box"),
        "product_profile": state.get("product_profile", {}),
        "provided_regulation_evidence": state.get("provided_regulation_evidence", []),
        "regulation_retriever_mode": get_retriever_mode(state.get("regulation_retriever_mode")),
    }
    items = state.get("review_items", [])
    if not items:
        return [Send("aggregate_review", {**shared, "compliance_findings": [], "regulation_results": [], "compliance_warnings": []})]
    return [
        Send(
            "review_item",
            {
                **shared,
                "review_item": item,
                "query_history": [],
                "retry_count": 0,
                "max_retries": 2,
                "retrieved_evidence": [],
                "applicable_evidence": [],
                "evidence_status": "",
            },
        )
        for item in items
    ]


def review_item_node(state: ReviewItemState) -> dict:
    try:
        result = review_item_graph.invoke(state)
        return {
            "compliance_findings": [result["review_result"]],
            "regulation_results": [result["regulation_result"]],
            "compliance_warnings": [],
        }
    except Exception as error:
        item = state["review_item"]
        return {
            "compliance_findings": [
                {
                    "item_id": item["item_id"],
                    "item_name": item["item_name"],
                    "status": ComplianceStatus.ERROR.value,
                    "reason": "法规审核节点执行失败。",
                    "evidence_ids": [],
                    "source_indices": [],
                    "original_text": "",
                    "regulation_evidence": [],
                    "coordinates": [],
                    "suggestion": None,
                }
            ],
            "regulation_results": [],
            "compliance_warnings": [{"item_id": item["item_id"], "message": str(error)}],
        }


def aggregate_review_node(state: ComplianceState) -> dict:
    findings = state.get("compliance_findings", [])
    risks = sum(item["status"] == ComplianceStatus.RISK.value for item in findings)
    reviews = sum(item["status"] in {ComplianceStatus.REVIEW.value, ComplianceStatus.ERROR.value} for item in findings)
    return {
        "review_report": {
            "status": "RISK" if risks else "REVIEW" if reviews else "COMPLETED",
            "finding_count": len(findings),
            "risk_count": risks,
            "review_count": reviews,
        }
    }


def build_compliance_graph():
    builder = StateGraph(ComplianceState)
    builder.add_node("review_item", review_item_node)
    builder.add_node("aggregate_review", aggregate_review_node)
    builder.add_conditional_edges(START, dispatch_review_items)
    builder.add_edge("review_item", "aggregate_review")
    builder.add_edge("aggregate_review", END)
    return builder.compile().with_config({"max_concurrency": 3})


compliance_graph = build_compliance_graph()
