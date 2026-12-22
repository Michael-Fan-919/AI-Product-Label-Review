"""Build and compile the independent regulation indexing graph."""

from langgraph.graph import END, START, StateGraph

from app.graphs.regulation_index.state import RegulationIndexState
from app.nodes.embed_regulation_chunks import embed_regulation_chunks_node
from app.nodes.extract_regulation_text import extract_regulation_text_node
from app.nodes.load_regulation_sources import load_regulation_sources_node
from app.nodes.persist_regulation_index import persist_regulation_index_node
from app.nodes.split_regulation_articles import split_regulation_articles_node
from app.nodes.validate_regulation_metadata import validate_regulation_metadata_node


def build_regulation_index_graph():
    builder = StateGraph(RegulationIndexState)
    builder.add_node("load_sources", load_regulation_sources_node)
    builder.add_node("validate_metadata", validate_regulation_metadata_node)
    builder.add_node("extract_text", extract_regulation_text_node)
    builder.add_node("split_articles", split_regulation_articles_node)
    builder.add_node("embed_chunks", embed_regulation_chunks_node)
    builder.add_node("persist_index", persist_regulation_index_node)

    builder.add_edge(START, "load_sources")
    builder.add_edge("load_sources", "validate_metadata")
    builder.add_edge("validate_metadata", "extract_text")
    builder.add_edge("extract_text", "split_articles")
    builder.add_edge("split_articles", "embed_chunks")
    builder.add_edge("embed_chunks", "persist_index")
    builder.add_edge("persist_index", END)
    return builder.compile()


regulation_index_graph = build_regulation_index_graph()
