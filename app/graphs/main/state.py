"""State schemas for OCR, compliance, and per-item review workflows."""

from operator import add
from typing import Annotated, NotRequired, TypedDict

from app.schemas.compliance import ComplianceFinding
from app.schemas.ocr import OCRTextResult, PreprocessInfo
from app.schemas.product import ProductProfile
from app.schemas.review_item import ReviewItem
from app.schemas.typo_detection import TypoFinding, TypoReviewWarning


class ReviewWarning(TypedDict):
    item_id: NotRequired[str]
    message: str


class ReviewReport(TypedDict):
    status: str
    finding_count: int
    risk_count: int
    review_count: int
    typo_count: NotRequired[int]


class OCRState(TypedDict):
    """Main state shared by OCR, typo review, and compliance review branches."""

    image_path: str
    crop_box: NotRequired[list[int] | None]
    jurisdiction: NotRequired[str]
    review_date: NotRequired[str]
    processed_image_path: NotRequired[str | None]
    preprocess_info: NotRequired[PreprocessInfo]
    ocr_results: NotRequired[list[OCRTextResult]]
    structured_text: NotRequired[dict[str, object]]
    typo_findings: NotRequired[list[TypoFinding]]
    typo_review_warnings: NotRequired[list[TypoReviewWarning]]
    product_profile: NotRequired[ProductProfile | dict[str, object]]
    review_items: NotRequired[list[ReviewItem | dict[str, object]]]
    provided_regulation_evidence: NotRequired[list[dict[str, object]]]
    regulation_results: Annotated[list[dict[str, object]], add]
    regulation_retriever_mode: NotRequired[str]
    compliance_findings: Annotated[list[ComplianceFinding | dict[str, object]], add]
    compliance_warnings: Annotated[list[ReviewWarning], add]
    review_report: NotRequired[ReviewReport]
    final_report: NotRequired[dict[str, object]]


class ComplianceState(TypedDict):
    """Input and aggregate output for the compliance subgraph."""

    image_path: str
    ocr_results: list[OCRTextResult]
    structured_text: dict[str, object]
    jurisdiction: NotRequired[str]
    review_date: NotRequired[str]
    crop_box: NotRequired[list[int] | None]
    product_profile: NotRequired[ProductProfile | dict[str, object]]
    review_items: NotRequired[list[ReviewItem | dict[str, object]]]
    review_item: NotRequired[ReviewItem | dict[str, object]]
    query: NotRequired[str]
    query_history: NotRequired[list[str]]
    retry_count: NotRequired[int]
    max_retries: NotRequired[int]
    retrieved_evidence: NotRequired[list[dict[str, object]]]
    applicable_evidence: NotRequired[list[dict[str, object]]]
    evidence_status: NotRequired[str]
    regulation_result: NotRequired[dict[str, object]]
    review_result: NotRequired[ComplianceFinding | dict[str, object]]
    provided_regulation_evidence: NotRequired[list[dict[str, object]]]
    regulation_retriever_mode: NotRequired[str]
    regulation_results: Annotated[list[dict[str, object]], add]
    compliance_findings: Annotated[list[ComplianceFinding | dict[str, object]], add]
    compliance_warnings: Annotated[list[ReviewWarning], add]
    review_report: NotRequired[ReviewReport]


class ReviewItemState(TypedDict):
    """Isolated state for one compliance review item and its retry loop."""

    image_path: str
    ocr_results: list[OCRTextResult]
    structured_text: dict[str, object]
    jurisdiction: str
    review_date: str
    crop_box: NotRequired[list[int] | None]
    product_profile: ProductProfile | dict[str, object]
    review_item: ReviewItem | dict[str, object]
    query: NotRequired[str]
    query_history: list[str]
    retry_count: int
    max_retries: int
    retrieved_evidence: list[dict[str, object]]
    applicable_evidence: list[dict[str, object]]
    evidence_status: str
    regulation_result: NotRequired[dict[str, object]]
    review_result: NotRequired[ComplianceFinding | dict[str, object]]
    compliance_warnings: NotRequired[list[ReviewWarning]]
    regulation_retriever_mode: NotRequired[str]
    provided_regulation_evidence: NotRequired[list[dict[str, object]]]


