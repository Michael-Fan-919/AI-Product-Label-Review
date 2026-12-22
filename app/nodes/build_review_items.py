"""Build preset and dynamic compliance review tasks from OCR text."""

import json

from app.graphs.main.state import OCRState
from app.models.deepseek import get_chat_model
from app.prompts.review_items import review_items_prompt
from app.schemas.review_item import ReviewItem, ReviewItemGeneration


FOOD_REVIEW_CHECKLIST = [
    ("FOOD_001", "产品名称", "名称与商品属性", "该产品名称是否符合适用要求"),
    ("FOOD_002", "配料表", "配料名称、排列、标注", "配料名称、排列顺序及标注是否符合适用要求"),
    ("FOOD_003", "净含量", "数值和单位", "净含量数值和计量单位是否符合适用要求"),
    ("FOOD_004", "生产日期", "日期及标注方式", "生产日期及其标注方式是否符合适用要求"),
    ("FOOD_005", "保质期", "保质期及相关说明", "保质期及相关说明是否符合适用要求"),
    ("FOOD_006", "贮存条件", "保存方式", "贮存条件标注是否符合适用要求"),
    ("FOOD_007", "生产商信息", "名称、地址、联系方式", "生产商信息标注是否符合适用要求"),
    ("FOOD_008", "营养成分表", "营养项目和单位", "营养成分表的项目和单位是否符合适用要求"),
    ("FOOD_009", "产品标准", "标准编号及适用范围", "产品标准编号及其适用范围是否匹配"),
    ("FOOD_010", "宣传用语", "产品功效及营销声称", "宣传用语是否符合适用要求"),
]


def build_review_items_node(state: OCRState) -> dict:
    profile = state.get("product_profile", {})
    checklist = FOOD_REVIEW_CHECKLIST if profile.get("category") == "food" else []
    checklist_payload = [
        {
            "item_id": item_id,
            "item_name": item_name,
            "scope": scope,
            "review_question": question,
        }
        for item_id, item_name, scope, question in checklist
    ]
    structured_model = get_chat_model().with_structured_output(ReviewItemGeneration)
    messages = review_items_prompt.format_messages(
        product_profile=json.dumps(profile, ensure_ascii=False),
        checklist=json.dumps(checklist_payload, ensure_ascii=False),
        ocr_results=json.dumps(state.get("ocr_results", []), ensure_ascii=False),
    )
    generation = structured_model.invoke(messages)
    ocr_results = state.get("ocr_results", [])
    valid_indices = set(range(len(ocr_results)))
    tasks: list[ReviewItem] = []

    for item_id, item_name, _scope, question in checklist:
        indices = generation.checklist_sources.get(item_id, [])
        if any(index not in valid_indices for index in indices):
            raise ValueError(f"预设审核项 {item_id} 包含无效 OCR 行索引。")
        tasks.append(
            ReviewItem(
                item_id=item_id,
                item_name=f"{item_name}审核",
                original_text="\n".join(ocr_results[index]["text"] for index in indices),
                source_indices=indices,
                review_question=question,
                source="checklist",
            )
        )

    for offset, item in enumerate(generation.dynamic_items, start=1):
        if item.source_index not in valid_indices:
            raise ValueError("动态审核项包含无效 OCR 行索引。")
        source_text = ocr_results[item.source_index]["text"]
        if not 0 <= item.start < item.end <= len(source_text):
            raise ValueError("动态审核项字符范围超出 OCR 原文。")
        tasks.append(
            ReviewItem(
                item_id=f"DYNAMIC_{offset:03d}",
                item_name=item.item_name,
                original_text=source_text[item.start : item.end],
                source_indices=[item.source_index],
                review_question=item.review_question,
                source="llm",
            )
        )

    return {"review_items": [task.model_dump() for task in tasks]}
