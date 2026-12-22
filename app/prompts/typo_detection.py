"""Prompt for reviewing OCR typo candidates without rewriting source text."""

from langchain_core.prompts import ChatPromptTemplate


typo_detection_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你负责检查 OCR 文本中的错别字。结合整行文字和语义判断规则候选是否确为错别字，"
            "也检查其他明显错别字。只返回错字所在 OCR 行的零起始索引、Python 字符起止位置、"
            "是否为错别字、更正建议和简短理由。位置必须指向输入原文中的连续片段，"
            "不得改写原文或返回整行文本。没有错别字时 findings 返回空列表。",
        ),
        (
            "human",
            "OCR 行：{ocr_results}\n规则候选：{rule_candidates}\n"
            "全文语境：{full_text}",
        ),
    ]
)
