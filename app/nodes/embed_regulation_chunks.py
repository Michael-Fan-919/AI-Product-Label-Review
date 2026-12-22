"""Generate Qwen3-Embedding vectors for regulation chunks."""

from app.graphs.regulation_index.state import RegulationIndexState
from app.models.qwen3_embeddings import get_qwen3_embedding_provider


def embed_regulation_chunks_node(state: RegulationIndexState) -> dict:
    chunks = state.get("regulation_chunks", [])
    if not chunks:
        raise ValueError("法规向量化节点没有收到文本块。")
    provider = get_qwen3_embedding_provider()
    embeddings = provider.embed_documents([str(chunk["content"]) for chunk in chunks])
    if len(embeddings) != len(chunks):
        raise ValueError("Qwen3 Embedding 返回的向量数量与法规文本块数量不一致。")
    return {"embeddings": embeddings}
