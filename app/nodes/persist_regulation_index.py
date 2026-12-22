"""Persist embedded regulation chunks into the local Chroma index."""

from app.config import get_regulation_index_settings
from app.graphs.regulation_index.state import RegulationIndexState
from app.schemas.regulation import RegulationChunk
from app.tools.chroma_regulation_store import ChromaRegulationStore


def persist_regulation_index_node(state: RegulationIndexState) -> dict:
    settings = get_regulation_index_settings()
    chunks = [
        RegulationChunk.model_validate(chunk)
        for chunk in state.get("regulation_chunks", [])
    ]
    store = ChromaRegulationStore(
        persist_path=state.get("index_path") or settings.index_path,
        embedding_model=settings.embedding_model,
    )
    count = store.upsert(chunks, state.get("embeddings", []))
    return {"indexed_chunk_count": count}
