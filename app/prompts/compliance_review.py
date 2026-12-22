"""Prompt for evidence-grounded semantic compliance review."""

from langchain_core.prompts import ChatPromptTemplate


compliance_review_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你负责依据已核验适用的法规证据审核一项商品标签。只能使用输入的标签原文和法规证据，"
            "不得补充记忆中的法规、标准编号、阈值或事实。标签描述是否有误导风险、名称与商品属性冲突、"
            "条款适用情况及字段语义矛盾可作语义判断。PASS 必须同时有标签证据和支持该项合规判断的法规证据；"
            "RISK 必须引用适用法规证据并说明原文如何违反要求。证据不足选 INSUFFICIENT_EVIDENCE，"
            "结论不确定选 REVIEW，已确认不适用选 NOT_APPLICABLE。只能引用输入中的 evidence_id 和 OCR source_index。",
        ),
        (
            "human",
            "审核任务：{review_item}\n商品分类：{product_profile}"
            "\n适用法规证据：{evidence}\n标签原文及 OCR 行：{ocr_results}"
            "\n程序规则检查结果：{rule_findings}",
        ),
    ]
)
