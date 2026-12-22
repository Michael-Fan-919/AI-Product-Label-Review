"""Detect and review typos while retaining exact OCR source text."""

import json
from pathlib import Path

from app.graphs.main.state import OCRState
from app.models.deepseek import get_chat_model
from app.prompts.typo_detection import typo_detection_prompt
from app.schemas.typo_detection import TypoFinding, TypoReview
from app.tools.typo_rules import find_typo_candidates


def typo_detection_node(state: OCRState) -> dict:
    ocr_results = state.get("ocr_results", [])
    candidates = find_typo_candidates(ocr_results)
    structured_model = get_chat_model().with_structured_output(TypoReview)
    messages = typo_detection_prompt.format_messages(
        ocr_results=json.dumps(ocr_results, ensure_ascii=False),
        rule_candidates=json.dumps(candidates, ensure_ascii=False),
        full_text=state.get("structured_text", {}).get("full_text", ""),
    )
    review = structured_model.invoke(messages)
    image_link = Path(state["image_path"]).expanduser().resolve().as_uri()
    rule_locations = {
        (candidate["source_index"], candidate["start"], candidate["end"])
        for candidate in candidates
    }

    findings: list[TypoFinding] = []
    warnings = []
    seen_locations = set()
    for item in review.findings:
        if not item.is_typo:
            continue
        location = (item.source_index, item.start, item.end)
        if location in seen_locations:
            continue
        if not 0 <= item.source_index < len(ocr_results):
            warnings.append(
                {
                    "source_index": item.source_index,
                    "message": "LLM 返回了不存在的 OCR 行索引，已跳过该候选。",
                }
            )
            continue
        source_line = ocr_results[item.source_index]
        source_text = source_line["text"]
        if not 0 <= item.start < item.end <= len(source_text):
            warnings.append(
                {
                    "source_index": item.source_index,
                    "message": "LLM 返回的字符位置超出 OCR 原文范围，已跳过该候选。",
                }
            )
            continue
        typo = source_text[item.start : item.end]
        suggestion = item.suggestion.strip()
        if not suggestion or suggestion == typo:
            continue

        findings.append(
            {
                "image_link": image_link,
                "source_index": item.source_index,
                "start": item.start,
                "end": item.end,
                "typo": typo,
                "suggestion": suggestion,
                "context": source_text,
                "corrected_context": (
                    source_text[: item.start] + suggestion + source_text[item.end :]
                ),
                "coordinates": source_line["coordinates"],
                "confidence": source_line["confidence"],
                "reason": item.reason,
                "rule_matched": any(
                    rule_index == item.source_index
                    and item.start < rule_end
                    and rule_start < item.end
                    for rule_index, rule_start, rule_end in rule_locations
                ),
            }
        )
        seen_locations.add(location)

    return {"typo_findings": findings, "typo_review_warnings": warnings}
