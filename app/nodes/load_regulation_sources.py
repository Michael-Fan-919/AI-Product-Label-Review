"""Load regulation file metadata for the offline indexing graph."""

from app.config import get_regulation_index_settings
from app.graphs.regulation_index.state import RegulationIndexState
from app.tools.regulation_ingestion import load_regulation_manifest


def load_regulation_sources_node(state: RegulationIndexState) -> dict:
    settings = get_regulation_index_settings()
    manifest_path = state.get("manifest_path") or settings.manifest_path
    return {
        "manifest_path": manifest_path,
        "index_path": state.get("index_path") or settings.index_path,
        "source_documents": load_regulation_manifest(manifest_path),
    }
