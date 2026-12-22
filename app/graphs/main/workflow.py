"""OCR and product compliance workflow construction and compilation."""

from langgraph.graph import END, START, StateGraph

from app.graphs.main.state import OCRState
from app.graphs.main.compliance import compliance_graph
from app.nodes.ocr import ocr_node
from app.nodes.classify_product import classify_product_node
from app.nodes.build_review_items import build_review_items_node
from app.nodes.preprocess import preprocess_node
from app.nodes.structure_ocr import structure_ocr_node
from app.nodes.typo_detection import typo_detection_node
from app.nodes.merge_review import merge_review_node
from app.nodes.build_report import build_report_node


def build_ocr_graph():
    builder = StateGraph(OCRState)
    builder.add_node("preprocess", preprocess_node)
    builder.add_node("ocr", ocr_node)
    builder.add_node("structure_ocr", structure_ocr_node)
    builder.add_node("classify_product", classify_product_node)
    builder.add_node("build_review_items", build_review_items_node)
    builder.add_node("compliance", compliance_graph)
    builder.add_node("typo_detection", typo_detection_node)
    builder.add_node("merge_review", merge_review_node)
    builder.add_node("build_report", build_report_node)
    builder.add_edge(START, "preprocess")
    builder.add_edge("preprocess", "ocr")
    builder.add_edge("ocr", "structure_ocr")
    builder.add_edge("structure_ocr", "typo_detection")
    builder.add_edge("structure_ocr", "classify_product")
    builder.add_edge("classify_product", "build_review_items")
    builder.add_edge("build_review_items", "compliance")
    builder.add_edge(["typo_detection", "compliance"], "merge_review")
    builder.add_edge("merge_review", "build_report")
    builder.add_edge("build_report", END)
    return builder.compile()


ocr_graph = build_ocr_graph()
