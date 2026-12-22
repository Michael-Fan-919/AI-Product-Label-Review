import json
from functools import lru_cache
from pathlib import Path

from langchain_core.tools import tool
from paddleocr import PaddleOCR


@lru_cache(maxsize=1)
def _get_ocr_engine() -> PaddleOCR:
    return PaddleOCR(
        lang="ch",
        engine="paddle",
        enable_mkldnn=False,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


@tool
def paddleocr_tool(image_path: str) -> str:
    """识别本地图片文字，返回每行文字、四点坐标和置信度的 JSON 列表。"""
    image = Path(image_path).expanduser()
    if not image.is_file():
        raise FileNotFoundError(f"图片文件不存在：{image}")

    results = _get_ocr_engine().predict(str(image.resolve()))
    recognized_lines = []
    for result in results:
        result_data = result.get("res", result)
        texts = result_data.get("rec_texts", [])
        polygons = result_data.get("rec_polys", [])
        scores = result_data.get("rec_scores", [])
        for text, polygon, score in zip(texts, polygons, scores):
            if not isinstance(text, str) or not text.strip():
                continue
            recognized_lines.append(
                {
                    "text": text.strip(),
                    "coordinates": [
                        [int(coordinate) for coordinate in point]
                        for point in polygon
                    ],
                    "confidence": float(score),
                }
            )

    return json.dumps(recognized_lines, ensure_ascii=False)
