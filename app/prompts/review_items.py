"""Prompt for mapping checklist items and identifying extra review tasks."""

from langchain_core.prompts import ChatPromptTemplate


review_items_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你负责为商品标签生成后续法规检索任务。根据商品分类和 OCR 原始行，"
            "为输入的每个预设审核项选择相关 OCR 行索引；没有对应内容时返回空列表，"
            "不要因此删除预设项。再识别预设清单未覆盖、但值得单独检索法规的标签内容，"
            "例如零添加、无糖、100%天然、增强免疫力、行业第一等声称，并生成动态审核问题。"
            "动态任务必须引用真实 OCR 行，并给出该行内准确的零起始字符范围；"
            "不得改写或纠正原文，不得自行作出合规结论，不得编造法规要求。"
            "若没有额外内容，dynamic_items 返回空列表。",
        ),
        (
            "human",
            "商品分类：{product_profile}\n预设审核清单：{checklist}"
            "\nOCR 原始行：{ocr_results}",
        ),
    ]
)
