"""Reject incomplete or malformed regulation provenance metadata."""

from app.graphs.regulation_index.state import RegulationIndexState
from app.tools.regulation_ingestion import validate_regulation_source_metadata


def validate_regulation_metadata_node(state: RegulationIndexState) -> dict:
    issues = []
    for index, source in enumerate(state.get("source_documents", [])):
        for issue in validate_regulation_source_metadata(source):
            issues.append(f"documents[{index}]: {issue}")
    if issues:
        raise ValueError("法规元数据校验失败：" + "；".join(issues))
    return {"index_warnings": []}
