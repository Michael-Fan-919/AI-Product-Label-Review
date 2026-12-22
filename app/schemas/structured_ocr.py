"""Pydantic models for semantically grouped OCR text."""

from typing import Literal

from pydantic import BaseModel, Field


class OCRGroupPlan(BaseModel):
    semantic_type: str = Field(description="该文本组的语义类别")
    source_indices: list[int] = Field(description="对应输入 OCR 行的零起始索引")
    separator: Literal["", " ", "\n"] = Field(
        description="拼接来源行时只允许使用空字符串、空格或换行"
    )


class OCRGroupingPlan(BaseModel):
    reading_order: list[int] = Field(description="所有 OCR 行按阅读顺序排列的索引")
    groups: list[OCRGroupPlan] = Field(description="按语义和空间关系整理的行索引分组")


class OCRTextGroup(BaseModel):
    semantic_type: str = Field(description="该文本组的语义类别")
    text: str = Field(description="按空间和语义拼接后的文本")
    source_indices: list[int] = Field(description="对应输入 OCR 行的零起始索引")


class StructuredOCRDocument(BaseModel):
    full_text: str = Field(description="按阅读顺序拼接的完整文本")
    groups: list[OCRTextGroup] = Field(description="按语义和空间关系整理的文本组")
