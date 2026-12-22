"""LangGraph node that runs OCR and stores structured recognition results."""

from pathlib import Path

from pydantic import TypeAdapter

from app.graphs.main.state import OCRState
from app.schemas.ocr import OCRTextResult
from app.tools.paddleocr_tool import paddleocr_tool

_ocr_results_adapter = TypeAdapter(list[OCRTextResult])


def ocr_node(state: OCRState) -> dict:
    processed_path = state.get("processed_image_path")
    image_path = processed_path or state["image_path"]
    try:
        raw_results = paddleocr_tool.invoke({"image_path": image_path})
        return {"ocr_results": _ocr_results_adapter.validate_json(raw_results)}
    except Exception:
        if processed_path:
            Path(processed_path).unlink(missing_ok=True)
        raise
