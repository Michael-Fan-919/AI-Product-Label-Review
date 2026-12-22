"""Classify a product and extract attributes needed for compliance review."""

import json

from app.graphs.main.state import OCRState
from app.models.deepseek import get_chat_model
from app.prompts.product_classification import product_classification_prompt
from app.schemas.product import ProductClassification


def classify_product_node(state: OCRState) -> dict:
    structured_model = get_chat_model().with_structured_output(ProductClassification)
    messages = product_classification_prompt.format_messages(
        structured_text=json.dumps(
            state.get("structured_text", {}), ensure_ascii=False
        ),
        ocr_results=json.dumps(state.get("ocr_results", []), ensure_ascii=False),
    )
    classification = structured_model.invoke(messages)
    valid_indices = set(range(len(state.get("ocr_results", []))))
    profile = classification.product_profile
    if any(index not in valid_indices for index in profile.source_indices):
        raise ValueError("商品分类结果包含无效 OCR 行索引。")
    return {"product_profile": profile.model_dump()}
