"""Structured OCR recognition output."""

from typing import TypedDict


class OCRTextResult(TypedDict):
    text: str
    coordinates: list[list[int]]
    confidence: float


class PreprocessInfo(TypedDict):
    crop_box: list[int] | None
    rotation_degrees: int
    width: int
    height: int
