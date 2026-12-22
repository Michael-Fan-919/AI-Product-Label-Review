"""Crop, enhance, and orientation-check an input image."""

from functools import lru_cache
from pathlib import Path
import tempfile

import cv2
import numpy as np
from paddleocr import DocPreprocessor

from app.graphs.main.state import OCRState


@lru_cache(maxsize=1)
def _get_doc_preprocessor() -> DocPreprocessor:
    return DocPreprocessor(
        engine="paddle",
        enable_mkldnn=False,
        use_doc_orientation_classify=True,
        use_doc_unwarping=False,
    )


def _enhance_image(image: np.ndarray) -> np.ndarray:
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab_image)
    enhanced_lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
        lightness
    )
    enhanced = cv2.cvtColor(
        cv2.merge((enhanced_lightness, channel_a, channel_b)), cv2.COLOR_LAB2BGR
    )
    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(enhanced, 1.25, blurred, -0.25, 0)


def preprocess_node(state: OCRState) -> dict:
    image_path = Path(state["image_path"]).expanduser()
    if not image_path.is_file():
        raise FileNotFoundError(f"图片文件不存在：{image_path}")

    encoded_image = np.fromfile(image_path, dtype=np.uint8)
    image = cv2.imdecode(encoded_image, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片：{image_path}")

    original_height, original_width = image.shape[:2]
    crop_box = state.get("crop_box")
    if crop_box is not None:
        if len(crop_box) != 4:
            raise ValueError("crop_box 必须按 [x1, y1, x2, y2] 提供四个整数。")
        x1, y1, x2, y2 = crop_box
        if not (0 <= x1 < x2 <= original_width and 0 <= y1 < y2 <= original_height):
            raise ValueError(
                f"crop_box 超出图片范围（宽 {original_width}，高 {original_height}）。"
            )
        image = image[y1:y2, x1:x2]

    enhanced_image = _enhance_image(image)
    orientation_result = _get_doc_preprocessor().predict(enhanced_image)[0]
    orientation_data = orientation_result.get("res", orientation_result)
    rotation_degrees = int(orientation_data.get("angle", -1))
    if rotation_degrees not in {0, 90, 180, 270}:
        raise ValueError(f"PaddleOCR 返回了无效方向角度：{rotation_degrees}")

    processed_image = orientation_data.get("output_img")
    if not isinstance(processed_image, np.ndarray) or processed_image.size == 0:
        raise ValueError("PaddleOCR 方向校验没有返回有效的校正图片。")

    temp_file = tempfile.NamedTemporaryFile(
        prefix="langgraph_ocr_", suffix=".png", delete=False
    )
    processed_image_path = Path(temp_file.name)
    temp_file.close()
    try:
        success, encoded_image = cv2.imencode(".png", processed_image)
        if not success:
            raise ValueError("无法编码预处理后的图片。")
        encoded_image.tofile(str(processed_image_path))
    except Exception:
        processed_image_path.unlink(missing_ok=True)
        raise

    height, width = processed_image.shape[:2]
    return {
        "processed_image_path": str(processed_image_path),
        "preprocess_info": {
            "crop_box": crop_box,
            "rotation_degrees": rotation_degrees,
            "width": width,
            "height": height,
        },
    }
