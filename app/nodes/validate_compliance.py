"""Validate compliance finding references and restore source evidence."""

from datetime import date

from app.graphs.main.state import OCRState
from app.nodes.evaluate_evidence import _program_exclusion_reason
from app.schemas.compliance import ComplianceStatus


def validate_compliance_node(state: OCRState) -> dict:
    review_items = {item["item_id"]: item for item in state.get("review_items", [])}
    results = {result["item_id"]: result for result in state.get("regulation_results", [])}
    ocr_results = state.get("ocr_results", [])
    validated = []
    seen = set()

    for raw in state.get("compliance_findings", []):
        item_id = raw.get("item_id")
        if item_id not in review_items or item_id in seen:
            continue
        seen.add(item_id)
        result = results.get(item_id, {})
        evidence_by_id = {
            entry["evidence_id"]: entry
            for entry in result.get("evidence", [])
            if entry.get("item_id") == item_id
        }
        valid_indices = [
            index for index in raw.get("source_indices", [])
            if isinstance(index, int) and 0 <= index < len(ocr_results)
        ]
        valid_evidence_ids = []
        review_date_text = result.get("query", {}).get("review_date")
        review_date = date.fromisoformat(review_date_text) if review_date_text else date.today()
        for evidence_id in raw.get("evidence_ids", []):
            evidence = evidence_by_id.get(evidence_id)
            if not evidence or evidence_id not in result.get("applicable_evidence_ids", []):
                continue
            if evidence_id in valid_evidence_ids or _program_exclusion_reason(evidence, review_date):
                continue
            valid_evidence_ids.append(evidence_id)

        status = ComplianceStatus(raw["status"])
        reason = raw.get("reason", "")
        if status == ComplianceStatus.RISK and not valid_evidence_ids:
            status = ComplianceStatus.INSUFFICIENT_EVIDENCE
            reason = "缺少有效适用法规引用，风险结论已降级为证据不足。"
        if status == ComplianceStatus.PASS and (not valid_evidence_ids or not valid_indices):
            status = ComplianceStatus.INSUFFICIENT_EVIDENCE
            reason = "缺少有效法规证据或标签原文引用，通过结论已降级为证据不足。"
        if len(valid_indices) != len(raw.get("source_indices", [])):
            status = ComplianceStatus.REVIEW
            reason = "LLM 返回了无效 OCR 行索引，已转人工复核。"

        if (
            state.get("crop_box") is not None
            and not review_items[item_id].get("source_indices")
            and status in {ComplianceStatus.PASS, ComplianceStatus.RISK, ComplianceStatus.REVIEW}
        ):
            status = ComplianceStatus.REVIEW
            reason = "裁剪范围内未识别到该字段，请人工核对完整标签。"

        source_lines = [ocr_results[index] for index in valid_indices]
        original_text = "\n".join(line["text"] for line in source_lines)
        suggestion = (raw.get("suggestion") or "").strip()
        if status == ComplianceStatus.INSUFFICIENT_EVIDENCE or suggestion in {
            original_text.strip(), review_items[item_id].get("original_text", "").strip()
        }:
            suggestion = None
        validated.append(
            {
                **raw,
                "status": status.value,
                "reason": reason,
                "source_indices": valid_indices,
                "evidence_ids": valid_evidence_ids,
                "original_text": original_text,
                "suggestion": suggestion or None,
                "coordinates": [line["coordinates"] for line in source_lines],
                "regulation_evidence": [evidence_by_id[key] for key in valid_evidence_ids],
            }
        )
    return {"compliance_findings": validated}
