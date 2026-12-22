"""Merge typo and compliance branch outputs into a review report."""

from app.graphs.main.state import OCRState


def merge_review_node(state: OCRState) -> dict:
    findings = state.get("compliance_findings", [])
    risks = sum(item.get("status") == "RISK" for item in findings)
    reviews = sum(item.get("status") in {"REVIEW", "ERROR"} for item in findings)
    return {
        "review_report": {
            "status": "RISK" if risks else "REVIEW" if reviews else "COMPLETED",
            "finding_count": len(findings),
            "risk_count": risks,
            "review_count": reviews,
            "typo_count": len(state.get("typo_findings", [])),
        }
    }
