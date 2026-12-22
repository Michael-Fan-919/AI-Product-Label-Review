"""Prompt for evaluating retrieved regulation evidence against a review item."""

from langchain_core.prompts import ChatPromptTemplate


evidence_evaluation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你负责判断已提供的法规证据是否适用于商品并支持审核问题。只能依据输入的证据原文和元数据，"
            "逐条判断适用范围、相关性及是否存在豁免。不得补充记忆中的法规、编号、条款或事实。"
            "证据明确显示商品不在适用范围内或适用豁免时，标记不适用；无法从证据确认时不要猜测，"
            "列出缺失信息。evidence_id 必须来自输入。",
        ),
        (
            "human",
            "审核任务：{review_item}\n商品分类：{product_category} / {product_subcategory}"
            "\n商品属性：{product_profile}\n证据：{evidence}",
        ),
    ]
)
