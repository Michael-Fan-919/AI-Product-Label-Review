"""Deterministic typo candidates for OCR text."""

from app.schemas.typo_detection import TypoCandidate
from app.schemas.ocr import OCRTextResult


TYPO_REPLACEMENTS = {
    "捡验": "检验",
}


def find_typo_candidates(ocr_results: list[OCRTextResult]) -> list[TypoCandidate]:
    candidates = []
    for source_index, line in enumerate(ocr_results):
        text = line["text"]
        for typo, suggestion in TYPO_REPLACEMENTS.items():
            start = 0
            while True:
                start = text.find(typo, start)
                if start < 0:
                    break
                candidates.append(
                    {
                        "source_index": source_index,
                        "start": start,
                        "end": start + len(typo),
                        "suggestion": suggestion,
                    }
                )
                start += len(typo)
    return candidates
