"""Prompt for grouping OCR text using its position and meaning."""

from langchain_core.prompts import ChatPromptTemplate


ocr_structure_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你负责整理图片 OCR 结果。结合坐标判断阅读顺序，结合语义分组。"
            "只返回阅读顺序索引、语义类别、来源行索引和行间连接符，不得输出或改写 OCR 文字。"
            "所有输入行必须在阅读顺序和分组中各出现一次，索引使用零起始编号。"
            "连接符只能是空字符串、单个空格或换行；不相关的内容不要强行合并。",
        ),
        (
            "human",
            "预处理信息：{preprocess_info}\nOCR 原始行（含坐标和置信度）：{ocr_results}",
        ),
    ]
)
