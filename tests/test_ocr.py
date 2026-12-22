import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.nodes import ocr
from app.tools import paddleocr_tool as paddleocr_module


class FakeOCR:
    def predict(self, image_path):
        return [
            {
                "rec_texts": ["示例文字"],
                "rec_polys": [[[1, 2], [11, 2], [11, 12], [1, 12]]],
                "rec_scores": [0.97],
            }
        ]


class FakeTool:
    def __init__(self, result):
        self.result = result

    def invoke(self, tool_input):
        return self.result


class OCRWorkflowTests(unittest.TestCase):
    def test_tool_returns_text_coordinates_and_confidence(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "sample.png"
            image_path.write_bytes(b"image")
            with patch.object(paddleocr_module, "_get_ocr_engine", return_value=FakeOCR()):
                result = json.loads(
                    paddleocr_module.paddleocr_tool.invoke({"image_path": str(image_path)})
                )

        self.assertEqual(
            result,
            [
                {
                    "text": "示例文字",
                    "coordinates": [[1, 2], [11, 2], [11, 12], [1, 12]],
                    "confidence": 0.97,
                }
            ],
        )

    def test_ocr_node_writes_results_to_state(self):
        results = [
            {
                "text": "示例文字",
                "coordinates": [[1, 2], [11, 2], [11, 12], [1, 12]],
                "confidence": 0.97,
            }
        ]
        fake_tool = FakeTool(json.dumps(results, ensure_ascii=False))
        with patch.object(ocr, "paddleocr_tool", fake_tool):
            state = ocr.ocr_node({"image_path": "sample.png"})

        self.assertEqual(state["ocr_results"], results)


if __name__ == "__main__":
    unittest.main()
