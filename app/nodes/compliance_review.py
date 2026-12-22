"""Combine deterministic checks and evidence-grounded semantic review."""

import json

from app.graphs.main.state import OCRState
from app.models.deepseek import get_chat_model
from app.prompts.compliance_review import compliance_review_prompt
from app.schemas.compliance import (
    ComplianceFinding,
    ComplianceReviewPlan,
    ComplianceStatus,
)


def _run_deterministic_checks(item: dict, crop_box: list[int] | None) -> list[str]:
    if item.get("source_indices"):
        return []
    if crop_box is not None:
        return ["输入为局部裁剪图，未识别到该字段，需人工复核。"]
    return ["OCR 未识别到该审核项对应字段，不能仅据此判定违规。"]


def compliance_review_node(state: OCRState) -> dict:
    items = {item["item_id"]: item for item in state.get("review_items", [])}
    results = {result["item_id"]: result for result in state.get("regulation_results", [])}
    ocr_results = state.get("ocr_results", [])
    findings = []

    for item_id, item in items.items():
        result = results.get(item_id, {})
        evidence_by_id = {
            entry["evidence_id"]: entry
            for entry in result.get("evidence", [])
            if entry.get("item_id") == item_id
        }
        if result.get("evidence_status") == "retrieval_error":
            findings.append(
                ComplianceFinding(
                    item_id=item_id,
                    item_name=item["item_name"],
                    status=ComplianceStatus.ERROR,
                    reason=result.get("retrieval_error") or "法规检索服务不可用。",
                ).model_dump(mode="json")
            )
            continue
        if result.get("evidence_status") == "INSUFFICIENT":
            findings.append(
                ComplianceFinding(
                    item_id=item_id,
                    item_name=item["item_name"],
                    status=ComplianceStatus.INSUFFICIENT_EVIDENCE,
                    reason="没有足够的适用法规证据支持审核结论。",
                ).model_dump()
            )
            continue
        if result.get("evidence_status") == "NOT_APPLICABLE":
            findings.append(
                ComplianceFinding(
                    item_id=item_id,
                    item_name=item["item_name"],
                    status=ComplianceStatus.NOT_APPLICABLE,
                    reason="现有证据表明该审核项不适用。",
                ).model_dump()
            )
            continue

        applicable_ids = result.get("applicable_evidence_ids", [])
        applicable_evidence = [evidence_by_id[key] for key in applicable_ids if key in evidence_by_id]
        rule_findings = _run_deterministic_checks(item, state.get("crop_box"))
        if result.get("evidence_status") != "SUFFICIENT" or not applicable_evidence:
            findings.append(
                ComplianceFinding(
                    item_id=item_id,
                    item_name=item["item_name"],
                    status=ComplianceStatus.INSUFFICIENT_EVIDENCE,
                    reason="缺少已核验适用的法规证据。",
                    source_indices=item.get("source_indices", []),
                    original_text=item.get("original_text", ""),
                ).model_dump()
            )
            continue

        messages = compliance_review_prompt.format_messages(
            review_item=json.dumps(item, ensure_ascii=False),
            product_profile=json.dumps(state.get("product_profile", {}), ensure_ascii=False),
            evidence=json.dumps(applicable_evidence, ensure_ascii=False),
            ocr_results=json.dumps(ocr_results, ensure_ascii=False),
            rule_findings=json.dumps(rule_findings, ensure_ascii=False),
        )
        plan = get_chat_model().with_structured_output(ComplianceReviewPlan).invoke(messages)
        if not plan.findings:
            findings.append(
                ComplianceFinding(
                    item_id=item_id,
                    item_name=item["item_name"],
                    status=ComplianceStatus.ERROR,
                    reason="模型未返回该审核项的判断。",
                ).model_dump(mode="json")
            )
            continue
        for finding in plan.findings[:1]:
            status = finding.status
            reason = finding.reason
            if rule_findings and status == ComplianceStatus.PASS:
                status = ComplianceStatus.REVIEW
                reason = "; ".join(rule_findings)
            findings.append(
                ComplianceFinding(
                    item_id=item_id,
                    item_name=item["item_name"],
                    status=status,
                    reason=reason,
                    evidence_ids=finding.evidence_ids,
                    source_indices=finding.source_indices,
                    suggestion=finding.suggestion,
                ).model_dump(mode="json")
            )

    return {"compliance_findings": findings}
