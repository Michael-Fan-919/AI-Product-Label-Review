"""Extract text from source files before article-aware chunking."""

from app.graphs.regulation_index.state import RegulationIndexState
from app.tools.regulation_ingestion import extract_regulation_text


def extract_regulation_text_node(state: RegulationIndexState) -> dict:
    extracted = []
    for source in state.get("source_documents", []):
        extracted.append(
            {
                "source": source,
                "text": extract_regulation_text(source),
            }
        )
    return {"extracted_documents": extracted}
