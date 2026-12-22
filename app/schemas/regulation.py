"""Schemas for regulation retrieval requests and evidence."""

from typing import Literal, TypeAlias

from pydantic import BaseModel, Field


RegulationRetrieverMode: TypeAlias = Literal[
    "disabled", "provided", "local", "web", "hybrid"
]
EvidenceStatus: TypeAlias = Literal[
    "available", "insufficient_evidence", "retrieval_error"
]


class RegulationQuery(BaseModel):
    item_id: str
    product_category: str
    product_subcategory: str | None = None
    review_item: str
    query: str
    jurisdiction: str = "CN"
    review_date: str


class RegulationDocumentSource(BaseModel):
    """User-supplied metadata for one local regulation document."""

    path: str
    document_name: str
    document_code: str | None = None
    jurisdiction: str = "CN"
    effective_date: str | None = None
    expiry_date: str | None = None
    source_url: str
    source_type: str


class RegulationChunk(BaseModel):
    """A searchable regulation passage with provenance metadata."""

    chunk_id: str
    source_path: str
    document_name: str
    document_code: str | None = None
    chapter: str | None = None
    article: str | None = None
    content: str
    jurisdiction: str = "CN"
    effective_date: str | None = None
    expiry_date: str | None = None
    source_url: str
    source_type: str


class RegulationEvidence(BaseModel):
    evidence_id: str
    document_name: str
    document_code: str | None = None
    article: str | None = None
    content: str
    effective_date: str | None = None
    expiry_date: str | None = None
    source_url: str | None = None
    source_type: str = "provided"
    retrieval_score: float | None = None
    item_id: str


class RegulationRetrievalResult(BaseModel):
    item_id: str
    query: RegulationQuery
    evidence: list[RegulationEvidence] = Field(default_factory=list)
    evidence_status: EvidenceStatus
    retrieval_error: str | None = None
    retry_count: int = 0
    max_retries: int = 2
    query_history: list[str] = Field(default_factory=list)
    retry_exhausted: bool = False
