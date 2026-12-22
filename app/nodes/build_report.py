"""Build the final JSON report and an annotated OCR image."""

import json
from pathlib import Path

import cv2
import numpy as np

from app.graphs.main.state import OCRState


CATEGORY_NAMES = {
    "food": "食品",
    "beverage": "饮料",
    "food_contact": "食品接触材料",
    "daily_goods": "日用品",
    "toy": "玩具",
    "disinfectant": "消毒用品",
    "unknown": "待确认",
}
RED = (0, 0, 255)
YELLOW = (0, 255, 255)


def _draw_box(image: np.ndarray, coordinates: list[list[int]], color: tuple[int, int, int]) -> None:
    points = np.asarray(coordinates, dtype=np.int32)
    if points.ndim == 2 and points.shape[0] >= 3 and points.shape[1] == 2:
        cv2.polylines(image, [points], isClosed=True, color=color, thickness=3)


def _annotate_image(state: OCRState) -> Path:
    source_path = state.get("processed_image_path") or state["image_path"]
    encoded = np.fromfile(source_path, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法读取用于标注的 OCR 图片。")

    ocr_results = state.get("ocr_results", [])
    for finding in state.get("compliance_findings", []):
        for index in finding.get("source_indices", []):
            if 0 <= index < len(ocr_results):
                _draw_box(image, ocr_results[index]["coordinates"], YELLOW)
    for finding in state.get("typo_findings", []):
        index = finding.get("source_index", -1)
        if 0 <= index < len(ocr_results):
            _draw_box(image, ocr_results[index]["coordinates"], RED)

    input_path = Path(state["image_path"]).expanduser().resolve()
    output_path = input_path.with_name(f"{input_path.stem}_review.png")
    success, encoded_image = cv2.imencode(".png", image)
    if not success:
        raise ValueError("无法编码标注图片。")
    encoded_image.tofile(str(output_path))
    processed_path = state.get("processed_image_path")
    if processed_path:
        Path(processed_path).unlink(missing_ok=True)
    return output_path


def build_report_node(state: OCRState) -> dict:
    template_path = Path(__file__).resolve().parents[1] / "report_template.json"
    report = json.loads(template_path.read_text(encoding="utf-8"))
    profile = state.get("product_profile", {})
    if hasattr(profile, "model_dump"):
        profile = profile.model_dump()
    compliance = state.get("compliance_findings", [])
    status_counts = {
        "passed": sum(item.get("status") == "PASS" for item in compliance),
        "risks": sum(item.get("status") == "RISK" for item in compliance),
        "manual_review": sum(item.get("status") in {"REVIEW", "ERROR"} for item in compliance),
        "insufficient_evidence": sum(item.get("status") == "INSUFFICIENT_EVIDENCE" for item in compliance),
        "not_applicable": sum(item.get("status") == "NOT_APPLICABLE" for item in compliance),
    }
    annotated_path = _annotate_image(state)
    image_link = Path(state["image_path"]).expanduser().resolve().as_uri()
    report["image_link"] = image_link
    report["annotated_image"] = annotated_path.resolve().as_uri()
    report["product"] = {
        "name": profile.get("product_name") or "",
        "category": CATEGORY_NAMES.get(profile.get("category", "unknown"), profile.get("category", "")),
    }
    report["summary"] = {
        "typo_count": len(state.get("typo_findings", [])),
        "compliance_total": len(compliance),
        **status_counts,
    }
    report["typo_findings"] = [
        {
            "original_text": item["context"],
            "typo": item["typo"],
            "suggestion": item["suggestion"],
            "corrected_text": item["corrected_context"],
            "source_index": item["source_index"],
            "start": item["start"],
            "end": item["end"],
            "coordinates": item["coordinates"],
        }
        for item in state.get("typo_findings", [])
    ]
    report["compliance_findings"] = [
        {
            "item_id": item["item_id"],
            "item_name": item["item_name"],
            "status": item["status"],
            "original_text": item.get("original_text", ""),
            "source_indices": item.get("source_indices", []),
            "reason": item.get("reason", ""),
            "suggestion": item.get("suggestion"),
            "evidence": item.get("regulation_evidence", []),
            "coordinates": item.get("coordinates", []),
        }
        for item in compliance
    ]
    report["review_queries"] = [
        {
            "item_id": item["item_id"],
            "item_name": item["query"]["review_item"],
            "retriever_mode": item.get("retriever_mode"),
            "retrieved_count": len(item.get("evidence", [])),
            "applicable_evidence_ids": item.get("applicable_evidence_ids", []),
            "retry_count": item.get("retry_count", 0),
            "missing_information": item.get("missing_information", []),
            "queries": [*item.get("query_history", []), item["query"]["query"]],
            "evidence_status": item["evidence_status"],
        }
        for item in state.get("regulation_results", [])
    ]
    report["warnings"] = [
        *state.get("typo_review_warnings", []),
        *state.get("compliance_warnings", []),
    ]
    for message in dict.fromkeys(
        result["retrieval_warning"] for result in state.get("regulation_results", [])
        if result.get("retrieval_warning")
    ):
        report["warnings"].append({"message": message})
    return {"final_report": report}
