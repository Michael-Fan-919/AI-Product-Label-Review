"""Validate and assess regulation evidence for each review task."""

import json
from datetime import date
from urllib.parse import urlparse

from app.config import get_retriever_mode
from app.graphs.main.state import OCRState
from app.models.deepseek import get_chat_model
from app.prompts.evidence_evaluation import evidence_evaluation_prompt
from app.schemas.evidence_evaluation import EvidenceEvaluationPlan


def _program_exclusion_reason(evidence: dict, review_date: date) -> str | None:
    if not evidence.get("evidence_id") or not evidence.get("document_name") or not evidence.get("content"):
        return "法规证据缺少必需字段。"
    if evidence.get("source_type") != "official":
        return "来源未声明为 official。"
    source_url = evidence.get("source_url")
    parsed_url = urlparse(source_url or "")
    if parsed_url.scheme != "https" or not parsed_url.netloc:
        return "来源链接不是有效的 HTTPS 链接。"
    try:
        effective_date = date.fromisoformat(evidence["effective_date"]) if evidence.get("effective_date") else None
        expiry_date = date.fromisoformat(evidence["expiry_date"]) if evidence.get("expiry_date") else None
    except ValueError:
        return "法规生效日期或失效日期格式无效。"
    if effective_date and effective_date > review_date:
        return "法规在审核日期尚未生效。"
    if expiry_date and expiry_date < review_date:
        return "法规在审核日期已失效。"
    return None


def evaluate_evidence_node(state: OCRState) -> dict:
    profile = state.get("product_profile", {})
    item_by_id = {item["item_id"]: item for item in state.get("review_items", [])}
    evaluated = []
    for result in state.get("regulation_results", []):
        item = item_by_id.get(result["item_id"], {})
        if result.get("evidence_status") == "retrieval_error":
            evaluated.append(
                {
                    **result,
                    "need_retry": False,
                    "applicable_evidence_ids": [],
                    "excluded_evidence_ids": [],
                    "missing_information": [result.get("retrieval_error", "法规检索失败。")],
                }
            )
            continue
        review_date = date.fromisoformat(result["query"]["review_date"])
        evidence = [entry for entry in result.get("evidence", []) if entry.get("item_id") == result["item_id"]]
        valid_evidence = []
        excluded_ids = []
        missing_information = list(result.get("missing_information", []))
        for entry in evidence:
            reason = _program_exclusion_reason(entry, review_date)
            if reason:
                excluded_ids.append(entry["evidence_id"])
                missing_information.append(f"{entry['evidence_id']}: {reason}")
            else:
                valid_evidence.append(entry)

        applicable_ids = []
        not_applicable_ids = []
        incomplete = False
        if valid_evidence:
            model = get_chat_model().with_structured_output(EvidenceEvaluationPlan)
            messages = evidence_evaluation_prompt.format_messages(
                review_item=json.dumps(item, ensure_ascii=False),
                product_category=profile.get("category", "unknown"),
                product_subcategory=profile.get("subcategory") or "未知",
                product_profile=json.dumps(profile, ensure_ascii=False),
                evidence=json.dumps(valid_evidence, ensure_ascii=False),
            )
            plan = model.invoke(messages)
            valid_ids = {entry["evidence_id"] for entry in valid_evidence}
            seen_ids = set()
            for assessment in plan.assessments:
                if assessment.evidence_id not in valid_ids or assessment.evidence_id in seen_ids:
                    continue
                seen_ids.add(assessment.evidence_id)
                if assessment.applicable and assessment.relevant and not assessment.exemption_applies:
                    applicable_ids.append(assessment.evidence_id)
                else:
                    excluded_ids.append(assessment.evidence_id)
                    if not assessment.applicable or assessment.exemption_applies:
                        not_applicable_ids.append(assessment.evidence_id)
            missing_information.extend(plan.missing_information)
            incomplete = bool(plan.missing_information or valid_ids - seen_ids)
            for evidence_id in valid_ids - seen_ids:
                excluded_ids.append(evidence_id)
                missing_information.append(f"{evidence_id}: LLM 未返回判断。")

        if applicable_ids and not incomplete:
            status = "SUFFICIENT"
        elif (
            valid_evidence
            and len(not_applicable_ids) == len(valid_evidence)
            and not missing_information
        ):
            status = "NOT_APPLICABLE"
        else:
            status = "INSUFFICIENT"
        retry_available = (
            get_retriever_mode(state.get("regulation_retriever_mode")) != "disabled"
            and not result.get("retry_exhausted")
            and result.get("retry_count", 0) < result.get("max_retries", 2)
        )
        evaluated.append(
            {
                **result,
                "evidence_status": status,
                "applicable_evidence_ids": applicable_ids,
                "excluded_evidence_ids": list(dict.fromkeys(excluded_ids)),
                "missing_information": list(dict.fromkeys(missing_information)),
                "need_retry": status != "SUFFICIENT" and retry_available,
            }
        )
    return {"regulation_results": evaluated}
