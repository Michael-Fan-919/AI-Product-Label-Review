"""Use an LLM to assemble OCR lines into semantically related text."""

import json

from app.graphs.main.state import OCRState
from app.models.deepseek import get_chat_model
from app.prompts.ocr_structure import ocr_structure_prompt
from app.schemas.structured_ocr import (
    OCRGroupingPlan,
    OCRTextGroup,
    StructuredOCRDocument,
)


def _validate_indices(
    indices: list[int], expected_indices: set[int], label: str
) -> None:
    if len(indices) != len(expected_indices) or set(indices) != expected_indices:
        raise ValueError(f"LLM 返回的{label}必须恰好包含每个 OCR 行索引一次。")


def structure_ocr_node(state: OCRState) -> dict:
    ocr_results = state.get("ocr_results", [])
    structured_model = get_chat_model().with_structured_output(OCRGroupingPlan)
    messages = ocr_structure_prompt.format_messages(
        preprocess_info=json.dumps(
            state.get("preprocess_info", {}), ensure_ascii=False
        ),
        ocr_results=json.dumps(ocr_results, ensure_ascii=False),
    )
    plan = structured_model.invoke(messages)
    expected_indices = set(range(len(ocr_results)))
    _validate_indices(plan.reading_order, expected_indices, "阅读顺序")

    grouped_indices = []
    groups = []
    for group in plan.groups:
        if not group.source_indices or any(
            index not in expected_indices for index in group.source_indices
        ):
            raise ValueError("LLM 返回的语义分组包含空组或无效 OCR 行索引。")
        grouped_indices.extend(group.source_indices)
        groups.append(
            OCRTextGroup(
                semantic_type=group.semantic_type,
                text=group.separator.join(
                    ocr_results[index]["text"] for index in group.source_indices
                ),
                source_indices=group.source_indices,
            )
        )
    _validate_indices(grouped_indices, expected_indices, "语义分组")

    document = StructuredOCRDocument(
        full_text="\n".join(
            ocr_results[index]["text"] for index in plan.reading_order
        ),
        groups=groups,
    )
    return {"structured_text": document.model_dump()}
