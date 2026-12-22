"""Prompt for refining regulation retrieval queries."""

from langchain_core.prompts import ChatPromptTemplate


rewrite_query_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你负责改写法规检索问题。根据审核任务、商品分类、原问题、已有查询历史和检索反馈，"
            "提出一个更具体且检索角度不同的问题。不得回答审核问题，不得编造法规名称、编号、条款或结论。"
            "新问题不得与查询历史中的任何问题相同；如果缺少信息，围绕已有商品类别和审核内容缩小检索范围。",
        ),
        (
            "human",
            "审核任务：{review_item}\n商品分类：{product_category} / {product_subcategory}"
            "\n当前问题：{current_query}\n查询历史：{query_history}"
            "\n检索反馈：{retrieval_feedback}",
        ),
    ]
)
