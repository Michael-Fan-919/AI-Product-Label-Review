"""Schemas for typo review and final findings."""

from typing import TypedDict

from pydantic import BaseModel, Field


class TypoCandidate(TypedDict):
    source_index: int
    start: int
    end: int
    suggestion: str


class TypoReviewItem(BaseModel):
    source_index: int = Field(description="OCR 行的零起始索引")
    start: int = Field(description="错别字在该 OCR 行中的零起始字符位置")
    end: int = Field(description="错别字结束位置，不包含该位置")
    is_typo: bool = Field(description="该片段是否是错别字")
    suggestion: str = Field(description="更正建议，只填写替换片段")
    reason: str = Field(description="结合上下文作出判断的简短理由")


class TypoReview(BaseModel):
    findings: list[TypoReviewItem] = Field(description="确认的错别字列表")


class TypoFinding(TypedDict):
    image_link: str
    source_index: int
    start: int
    end: int
    typo: str
    suggestion: str
    context: str
    corrected_context: str
    coordinates: list[list[int]]
    confidence: float
    reason: str
    rule_matched: bool


class TypoReviewWarning(TypedDict):
    source_index: int
    message: str
