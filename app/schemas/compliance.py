"""Schemas for final compliance review findings."""

from enum import Enum

from pydantic import BaseModel, Field


class ComplianceStatus(str, Enum):
    PASS = "PASS"
    RISK = "RISK"
    REVIEW = "REVIEW"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    ERROR = "ERROR"


class ComplianceFindingPlan(BaseModel):
    status: ComplianceStatus
    reason: str
    evidence_ids: list[str] = Field(default_factory=list)
    source_indices: list[int] = Field(default_factory=list)
    suggestion: str | None = None


class ComplianceReviewPlan(BaseModel):
    findings: list[ComplianceFindingPlan]


class ComplianceFinding(BaseModel):
    item_id: str
    item_name: str
    status: ComplianceStatus
    reason: str
    evidence_ids: list[str] = Field(default_factory=list)
    source_indices: list[int] = Field(default_factory=list)
    original_text: str = ""
    regulation_evidence: list[dict[str, object]] = Field(default_factory=list)
    coordinates: list[list[list[int]]] = Field(default_factory=list)
    suggestion: str | None = None
