"""Structured output for regulation evidence applicability assessment."""

from pydantic import BaseModel, Field


class EvidenceAssessment(BaseModel):
    evidence_id: str
    applicable: bool = Field(description="证据是否适用于当前商品和审核问题")
    relevant: bool = Field(description="条款内容是否与当前审核问题相关")
    exemption_applies: bool = Field(description="证据是否表明存在适用豁免")
    reason: str = Field(description="仅依据输入证据说明判断理由")


class EvidenceEvaluationPlan(BaseModel):
    assessments: list[EvidenceAssessment]
    missing_information: list[str] = Field(default_factory=list)


