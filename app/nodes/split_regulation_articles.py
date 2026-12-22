"""Split extracted regulation text into article-aware chunks."""

from app.graphs.regulation_index.state import RegulationIndexState
from app.tools.regulation_ingestion import split_regulation_into_chunks


def split_regulation_articles_node(state: RegulationIndexState) -> dict:
    chunks = []
    for document in state.get("extracted_documents", []):
        chunks.extend(
            split_regulation_into_chunks(
                str(document["text"]),
                document["source"],
            )
        )
    if not chunks:
        raise ValueError("法规文档没有生成可索引的文本块。")
    return {"regulation_chunks": [chunk.model_dump() for chunk in chunks]}
