"""Schemas for generated compliance review tasks."""

from typing import Literal

from pydantic import BaseModel, Field


class DynamicReviewItemPlan(BaseModel):
    item_name: str = Field(description="动态审核项名称")
    source_index: int = Field(description="对应 OCR 原始行的零起始索引")
    start: int = Field(description="原文片段在 OCR 行中的起始字符位置")
    end: int = Field(description="原文片段结束位置，不包含该位置")
    review_question: str = Field(description="交给后续法规检索处理的审核问题")


class ReviewItemGeneration(BaseModel):
    checklist_sources: dict[str, list[int]] = Field(
        description="每个预设审核项编号对应的 OCR 行索引，可为空列表"
    )
    dynamic_items: list[DynamicReviewItemPlan] = Field(
        description="根据标签实际内容补充的动态审核项"
    )


class ReviewItem(BaseModel):
    item_id: str
    item_name: str
    original_text: str
    source_indices: list[int]
    review_question: str
    source: Literal["checklist", "llm"]


