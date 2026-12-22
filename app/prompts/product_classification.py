"""Prompt for classifying products from structured OCR text."""

from langchain_core.prompts import ChatPromptTemplate


product_classification_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你负责根据商品标签文本进行商品分类和属性提取。当前先沿用项目暂行分类口径，"
            "后续接入法规知识库时再按适用法规目录迭代。分类编码仅可为："
            "food（食品）、beverage（饮料）、food_contact（食品接触材料）、"
            "daily_goods（日用品）、toy（玩具）、disinfectant（消毒用品）、"
            "unknown（待确认）。结合商品名称、用途、配料/材料及销售形态判断，"
            "不得仅凭宣传词推断。分类标准信息不足或存在歧义时选择最谨慎的类别，"
            "列出候选类别并标记需要确认。不得编造 OCR 中没有的信息；"
            "source_indices 必须引用输入 OCR 行索引。分类依据应说明可见文本如何支持判断，"
            "不得声称已经核验具体法规条款。category 填一级分类编码，subcategory 填具体二级分类名称；"
            "信息不足时 subcategory 可为空并标记需要人工确认。",
        ),
        (
            "human",
            "结构化文本：{structured_text}\nOCR 原始行：{ocr_results}",
        ),
    ]
)
