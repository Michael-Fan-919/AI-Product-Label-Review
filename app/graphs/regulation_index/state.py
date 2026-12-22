"""State schema for the offline regulation indexing graph."""

from typing import NotRequired, TypedDict


class RegulationIndexState(TypedDict):
    manifest_path: NotRequired[str]
    index_path: NotRequired[str]
    source_documents: NotRequired[list[dict[str, object]]]
    extracted_documents: NotRequired[list[dict[str, object]]]
    regulation_chunks: NotRequired[list[dict[str, object]]]
    embeddings: NotRequired[list[list[float]]]
    indexed_chunk_count: NotRequired[int]
    index_warnings: NotRequired[list[str]]
