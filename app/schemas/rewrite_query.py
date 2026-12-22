"""Structured output for regulation search query rewriting."""

from pydantic import BaseModel, Field


class RewrittenQuery(BaseModel):
    query: str = Field(description="更具体且未在查询历史中出现过的新检索问题")
