import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from app.graphs.main.workflow import ocr_graph
from app.graphs.main.compliance import compliance_graph
from app.nodes import ocr, preprocess, structure_ocr
from app.nodes import build_review_items, classify_product
from app.nodes.retrieve_regulations import retrieve_regulations_node
from app.nodes import rewrite_query
from app.nodes import evaluate_evidence
from app.nodes import validate_compliance
from app.nodes import build_report, typo_detection, compliance_review
from app.schemas.typo_detection import TypoReview
from app.schemas.compliance import ComplianceReviewPlan, ComplianceFindingPlan
from app.graphs.regulation_index.workflow import regulation_index_graph
from app.config import get_retriever_mode
from app.schemas.evidence_evaluation import EvidenceAssessment, EvidenceEvaluationPlan
from app.schemas.rewrite_query import RewrittenQuery
from app.schemas.regulation import RegulationEvidence, RegulationQuery
from app.tools.regulation_retriever import (
    HybridRegulationRetriever,
    LocalRegulationRetriever,
    RetrieverUnavailableError,
)
from app.schemas.product import ProductClassification, ProductProfile
from app.schemas.review_item import DynamicReviewItemPlan, ReviewItemGeneration
from app.schemas.structured_ocr import OCRGroupPlan, OCRGroupingPlan


class FakeOrientationResult(dict):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self["output_img"] = np.full((40, 80, 3), 255, dtype=np.uint8)


class FakeDocPreprocessor:
    def predict(self, image):
        return [FakeOrientationResult(angle=90)]


class FakeStructuredModel:
    def __init__(self, plan):
        self.plan = plan

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        return self.plan


class FakeTool:
    def invoke(self, tool_input):
        return json.dumps(
            [
                {
                    "text": "名称",
                    "coordinates": [[1, 2], [11, 2], [11, 12], [1, 12]],
                    "confidence": 0.98,
                },
                {
                    "text": "示例商品",
                    "coordinates": [[20, 2], [50, 2], [50, 12], [20, 12]],
                    "confidence": 0.95,
                },
            ],
            ensure_ascii=False,
        )


class OCRPipelineTests(unittest.TestCase):
    def test_pipeline_writes_preprocess_ocr_and_structured_results(self):
        plan = OCRGroupingPlan(
            reading_order=[0, 1],
            groups=[
                OCRGroupPlan(
                    semantic_type="商品名称",
                    source_indices=[0, 1],
                    separator=" ",
                )
            ],
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "sample.png"
            image = np.full((100, 120, 3), 255, dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(image_path), image))

            with (
                patch.object(preprocess, "_get_doc_preprocessor", return_value=FakeDocPreprocessor()),
                patch.object(ocr, "paddleocr_tool", FakeTool()),
                patch.object(typo_detection, "get_chat_model",
                             return_value=FakeStructuredModel(TypoReview(findings=[]))),
                patch.dict("os.environ", {"REGULATION_RETRIEVER_MODE": "",
                                          "REGULATION_INDEX_PATH": str(Path(temp_dir) / "missing")}),
                patch.object(
                    structure_ocr,
                    "get_chat_model",
                    return_value=FakeStructuredModel(plan),
                ),
                patch.object(
                    classify_product,
                    "get_chat_model",
                    return_value=FakeStructuredModel(
                        ProductClassification(
                            product_profile=ProductProfile(
                                product_name="示例商品",
                                category="unknown",
                                classification_basis="名称信息不足以确定商品类别",
                                needs_confirmation=True,
                                confirmation_reason="缺少用途或配料信息",
                                source_indices=[0, 1],
                            )
                        )
                    ),
                ),
                patch.object(
                    build_review_items,
                    "get_chat_model",
                    return_value=FakeStructuredModel(
                        ReviewItemGeneration(
                            checklist_sources={
                                f"FOOD_{index:03d}": [] for index in range(1, 11)
                            },
                            dynamic_items=[
                                DynamicReviewItemPlan(
                                    item_name="宣传声称审核",
                                    source_index=1,
                                    start=0,
                                    end=4,
                                    review_question="该宣传声称是否符合适用要求",
                                )
                            ],
                        )
                    ),
                ),
            ):
                result = ocr_graph.invoke(
                    {"image_path": str(image_path), "crop_box": [10, 10, 90, 70]}
                )

        self.assertEqual(result["preprocess_info"]["crop_box"], [10, 10, 90, 70])
        self.assertEqual(result["preprocess_info"]["rotation_degrees"], 90)
        query = result["final_report"]["review_queries"][0]
        self.assertEqual((query["retriever_mode"], query["retrieved_count"]), ("local", 0))
        self.assertIn("build_regulation_index", result["final_report"]["warnings"][0]["message"])
        self.assertEqual(len(result["ocr_results"]), 2)
        self.assertEqual(result["structured_text"]["full_text"], "名称\n示例商品")
        self.assertEqual(
            result["structured_text"]["groups"][0]["text"], "名称 示例商品"
        )
        self.assertEqual(
            result["structured_text"]["groups"][0]["source_indices"], [0, 1]
        )
        self.assertFalse(Path(result["processed_image_path"]).exists())
        self.assertEqual(result["product_profile"]["category"], "unknown")
        self.assertEqual(result["review_items"][0]["item_id"], "DYNAMIC_001")
        self.assertEqual(result["review_items"][0]["original_text"], "示例商品")
        self.assertEqual(result["regulation_results"][0]["evidence_status"], "INSUFFICIENT")
        self.assertEqual(result["compliance_findings"][0]["status"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result["review_report"]["finding_count"], 1)
        self.assertEqual(result["final_report"]["summary"]["compliance_total"], 1)
        self.assertTrue(result["final_report"]["annotated_image"].endswith("sample_review.png"))

    def test_report_template_builds_marked_image_and_position_fields(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "label.png"
            image = np.full((40, 60, 3), 255, dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(image_path), image))
            result = build_report.build_report_node(
                {
                    "image_path": str(image_path),
                    "ocr_results": [
                        {
                            "text": "捡验合格",
                            "coordinates": [[2, 2], [25, 2], [25, 12], [2, 12]],
                            "confidence": 0.99,
                        },
                        {
                            "text": "产品名称",
                            "coordinates": [[30, 20], [55, 20], [55, 30], [30, 30]],
                            "confidence": 0.99,
                        },
                    ],
                    "product_profile": {"product_name": "示例", "category": "daily_goods"},
                    "typo_findings": [
                        {
                            "context": "捡验合格",
                            "typo": "捡",
                            "suggestion": "检",
                            "corrected_context": "检验合格",
                            "source_index": 0,
                            "start": 0,
                            "end": 1,
                            "coordinates": [[2, 2], [25, 2], [25, 12], [2, 12]],
                        }
                    ],
                    "compliance_findings": [
                        {
                            "item_id": "GOODS_001",
                            "item_name": "产品标识审核",
                            "status": "REVIEW",
                            "original_text": "产品名称",
                            "source_indices": [1],
                            "coordinates": [[[30, 20], [55, 20], [55, 30], [30, 30]]],
                            "reason": "待核查",
                            "suggestion": "人工核实",
                            "regulation_evidence": [],
                        }
                    ],
                }
            )["final_report"]

            annotated_path = Path(image_path).with_name("label_review.png")
            marked = cv2.imdecode(np.fromfile(annotated_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(result["product"]["category"], "日用品")
            self.assertEqual(result["typo_findings"][0]["source_index"], 0)
            self.assertEqual(result["summary"]["manual_review"], 1)
            self.assertTrue(np.array_equal(marked[2, 10], np.array([0, 0, 255])))
            self.assertTrue(np.array_equal(marked[20, 40], np.array([0, 255, 255])))

    def test_compliance_subgraph_isolates_review_item_results(self):
        state = {
            "image_path": "sample.png",
            "ocr_results": [],
            "structured_text": {"full_text": ""},
            "product_profile": {"category": "food", "subcategory": "乳制品"},
            "review_items": [
                {"item_id": "FOOD_001", "item_name": "产品名称审核", "original_text": "", "source_indices": [], "review_question": "名称要求", "source": "checklist"},
                {"item_id": "FOOD_002", "item_name": "配料表审核", "original_text": "", "source_indices": [], "review_question": "配料要求", "source": "checklist"},
            ],
        }
        result = compliance_graph.invoke({**state, "regulation_retriever_mode": "disabled"})
        self.assertEqual([finding["item_id"] for finding in result["compliance_findings"]], ["FOOD_001", "FOOD_002"])
        self.assertEqual(result["review_report"]["finding_count"], 2)

    def test_provided_regulation_evidence_is_associated_with_review_item(self):
        evidence = {
            "evidence_id": "E001",
            "document_name": "测试法规",
            "document_code": "TEST-001",
            "article": "第一条",
            "content": "提供的法规原文",
            "effective_date": "2020-01-01",
            "expiry_date": None,
            "source_url": "https://example.test/regulation",
            "source_type": "official",
            "retrieval_score": 0.9,
            "item_id": "FOOD_001",
        }
        state = {
            "product_profile": {"category": "food", "subcategory": "乳制品"},
            "review_items": [
                {
                    "item_id": "FOOD_001",
                    "item_name": "产品名称审核",
                    "review_question": "产品名称是否符合适用要求",
                },
                {
                    "item_id": "FOOD_002",
                    "item_name": "配料表审核",
                    "review_question": "配料表是否符合适用要求",
                },
            ],
            "provided_regulation_evidence": [evidence],
        }
        with patch.dict("os.environ", {"REGULATION_RETRIEVER_MODE": "provided"}):
            result = retrieve_regulations_node(state)

        self.assertEqual(result["regulation_results"][0]["evidence_status"], "available")
        self.assertEqual(result["regulation_results"][1]["evidence_status"], "insufficient_evidence")

    def test_web_mode_without_backend_returns_retrieval_error(self):
        result = retrieve_regulations_node(
            {
                "regulation_retriever_mode": "web",
                "review_items": [
                    {"item_id": "FOOD_001", "item_name": "产品名称审核", "review_question": "名称要求"}
                ],
            }
        )
        self.assertEqual(result["regulation_results"][0]["evidence_status"], "retrieval_error")
        self.assertIn("尚未配置", result["regulation_results"][0]["retrieval_error"])

    def test_hybrid_mode_deduplicates_and_caps_evidence(self):
        query = RegulationQuery(
            item_id="FOOD_001",
            product_category="food",
            review_item="产品名称审核",
            query="食品名称要求",
            jurisdiction="CN",
            review_date="2026-12-22",
        )
        evidence = RegulationEvidence(
            evidence_id="E001",
            document_name="标准",
            document_code="GB-1",
            article="第一条",
            content="条文原文",
            source_type="official",
            retrieval_score=0.9,
            item_id="FOOD_001",
        )

        class FakeSource:
            def __init__(self, results):
                self.results = results

            def retrieve(self, query):
                return self.results

        retriever = HybridRegulationRetriever(
            FakeSource([evidence]), FakeSource([evidence])
        )
        results = retriever.retrieve(query)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].evidence_id, "E001")

    def test_local_retriever_requires_a_backend(self):
        retriever = LocalRegulationRetriever()
        with self.assertRaises(RetrieverUnavailableError):
            retriever.retrieve(
                RegulationQuery(
                    item_id="FOOD_001",
                    product_category="food",
                    review_item="产品名称审核",
                    query="食品名称要求",
                    jurisdiction="CN",
                    review_date="2026-12-22",
                )
            )

    def test_query_rewrite_tracks_history_and_stops_at_retry_limit(self):
        state = {
            "regulation_retriever_mode": "provided",
            "product_profile": {"category": "food", "subcategory": "乳制品"},
            "regulation_results": [
                {
                    "item_id": "FOOD_001",
                    "query": {
                        "item_id": "FOOD_001",
                        "product_category": "food",
                        "product_subcategory": "乳制品",
                        "review_item": "产品名称审核",
                        "query": "食品名称要求",
                        "jurisdiction": "CN",
                        "review_date": "2026-12-22",
                    },
                    "evidence": [],
                    "evidence_status": "INSUFFICIENT",
                    "retry_count": 0,
                    "max_retries": 2,
                    "query_history": [],
                    "retry_exhausted": False,
                }
            ],
        }
        with patch.object(
            rewrite_query,
            "get_chat_model",
            return_value=FakeStructuredModel(
                RewrittenQuery(query="预包装乳制品真实属性名称标注要求")
            ),
        ):
            result = rewrite_query.rewrite_query_node(state)

        rewritten = result["regulation_results"][0]
        self.assertEqual(rewritten["retry_count"], 1)
        self.assertEqual(rewritten["query_history"], ["食品名称要求"])
        self.assertEqual(rewritten["query"]["query"], "预包装乳制品真实属性名称标注要求")

        state["regulation_results"] = [
            {**rewritten, "retry_count": 2, "max_retries": 2}
        ]
        with patch.object(rewrite_query, "get_chat_model") as model:
            result = rewrite_query.rewrite_query_node(state)
        model.assert_not_called()
        self.assertEqual(result["regulation_results"][0]["retry_count"], 2)

    def test_evidence_evaluation_excludes_expired_and_keeps_supported_evidence(self):
        def evidence(evidence_id, expiry_date):
            return {
                "evidence_id": evidence_id,
                "document_name": "法规文本",
                "document_code": "TEST-001",
                "article": "第一条",
                "content": "预包装食品名称应反映食品真实属性。",
                "effective_date": "2020-01-01",
                "expiry_date": expiry_date,
                "source_url": "https://example.test/regulation",
                "source_type": "official",
                "retrieval_score": 0.9,
                "item_id": "FOOD_001",
            }

        state = {
            "regulation_retriever_mode": "provided",
            "product_profile": {"category": "food", "subcategory": "乳制品"},
            "review_items": [
                {"item_id": "FOOD_001", "item_name": "产品名称审核", "review_question": "名称要求"}
            ],
            "regulation_results": [
                {
                    "item_id": "FOOD_001",
                    "query": {"review_date": "2026-12-22"},
                    "evidence": [evidence("E001", None), evidence("E002", "2020-01-01")],
                    "retry_count": 0,
                    "max_retries": 2,
                }
            ],
        }
        with patch.object(
            evaluate_evidence,
            "get_chat_model",
            return_value=FakeStructuredModel(
                EvidenceEvaluationPlan(
                    assessments=[
                        EvidenceAssessment(
                            evidence_id="E001",
                            applicable=True,
                            relevant=True,
                            exemption_applies=False,
                            reason="证据适用并直接涉及产品名称要求",
                        )
                    ]
                )
            ),
        ):
            result = evaluate_evidence.evaluate_evidence_node(state)

        evaluated = result["regulation_results"][0]
        self.assertEqual(evaluated["evidence_status"], "SUFFICIENT")
        self.assertEqual(evaluated["applicable_evidence_ids"], ["E001"])
        self.assertIn("E002", evaluated["excluded_evidence_ids"])
        self.assertFalse(evaluated["need_retry"])

    def test_compliance_validation_downgrades_risk_without_applicable_evidence(self):
        state = {
            "review_items": [
                {"item_id": "FOOD_001", "item_name": "产品名称审核"}
            ],
            "regulation_results": [
                {
                    "item_id": "FOOD_001",
                    "query": {"review_date": "2026-12-22"},
                    "evidence": [],
                    "applicable_evidence_ids": [],
                }
            ],
            "ocr_results": [
                {
                    "text": "示例商品",
                    "coordinates": [[1, 2], [11, 2], [11, 12], [1, 12]],
                    "confidence": 0.98,
                }
            ],
            "compliance_findings": [
                {
                    "item_id": "FOOD_001",
                    "item_name": "产品名称审核",
                    "status": "RISK",
                    "reason": "疑似不符合",
                    "evidence_ids": ["E404"],
                    "source_indices": [0],
                    "suggestion": None,
                }
            ],
        }
        result = validate_compliance.validate_compliance_node(state)
        finding = result["compliance_findings"][0]
        self.assertEqual(finding["status"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(finding["original_text"], "示例商品")
        self.assertEqual(finding["evidence_ids"], [])

    def test_crop_box_outside_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "sample.png"
            self.assertTrue(cv2.imwrite(str(image_path), np.zeros((20, 30, 3), dtype=np.uint8)))

            with self.assertRaises(ValueError):
                preprocess.preprocess_node(
                    {"image_path": str(image_path), "crop_box": [0, 0, 50, 50]}
                )

    def test_structuring_preserves_ocr_typo_verbatim(self):
        plan = OCRGroupingPlan(
            reading_order=[0],
            groups=[
                OCRGroupPlan(
                    semantic_type="质量检验标识",
                    source_indices=[0],
                    separator="",
                )
            ],
        )
        ocr_results = [
            {
                "text": "捡验合格",
                "coordinates": [[1, 2], [11, 2], [11, 12], [1, 12]],
                "confidence": 0.9963,
            }
        ]
        with patch.object(
            structure_ocr,
            "get_chat_model",
            return_value=FakeStructuredModel(plan),
        ):
            result = structure_ocr.structure_ocr_node({"ocr_results": ocr_results})

        self.assertEqual(result["structured_text"]["full_text"], "捡验合格")
        self.assertEqual(
            result["structured_text"]["groups"][0]["text"], "捡验合格"
        )


class LocalReviewTests(unittest.TestCase):
    def setUp(self):
        self.state = {
            "image_path": "sample.png",
            "structured_text": {},
            "ocr_results": [{"text": "样品", "coordinates": []}],
            "product_profile": {"category": "food"},
            "review_items": [{
                "item_id": "FOOD_001", "item_name": "名称", "review_question": "名称要求",
                "source_indices": [0], "original_text": "样品",
            }],
        }

    def test_mode_priority(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(get_retriever_mode(), "local")
        with patch.dict("os.environ", {"REGULATION_RETRIEVER_MODE": "disabled"}):
            self.assertEqual(get_retriever_mode(), "disabled")
            self.assertEqual(get_retriever_mode("provided"), "provided")

    def test_duplicate_rewrite_stops_before_next_lookup(self):
        with (
            patch("app.nodes.retrieve_regulations.get_regulation_retriever") as factory,
            patch.object(rewrite_query, "get_chat_model",
                         return_value=FakeStructuredModel(RewrittenQuery(query="第二次查询"))),
        ):
            factory.return_value.retrieve.return_value = []
            result = compliance_graph.invoke({**self.state, "regulation_retriever_mode": "local"})
        self.assertEqual(factory.return_value.retrieve.call_count, 2)
        self.assertEqual(result["regulation_results"][0]["retry_count"], 1)
        self.assertEqual(result["compliance_findings"][0]["status"], "INSUFFICIENT_EVIDENCE")

    def test_ocr_failure_preserves_original_error(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(ocr, "paddleocr_tool") as tool:
            image = Path(directory) / "temp.png"
            image.touch()
            tool.invoke.side_effect = RuntimeError("ocr failed")
            with self.assertRaisesRegex(RuntimeError, "ocr failed"):
                ocr.ocr_node({"processed_image_path": str(image)})
            self.assertFalse(image.exists())

    def test_local_index_to_citation(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            manifest = folder / "manifest.json"
            source = {"path": "demo.txt", "document_name": "模拟文本",
                      "source_url": "https://example.test/demo", "source_type": "official"}
            manifest.write_text(json.dumps({"documents": [source]}), encoding="utf8")
            (folder / "demo.txt").write_text("第一条 样品名称。", encoding="utf8")
            with (
                patch.dict("os.environ", {"REGULATION_INDEX_PATH": str(folder / "index"),
                                          "REGULATION_RETRIEVER_MODE": "local"}),
                patch("app.models.qwen3_embeddings.Qwen3EmbeddingProvider.embed_documents",
                      return_value=[[1.0, 0.0]]),
                patch("app.models.qwen3_embeddings.Qwen3EmbeddingProvider.embed_query",
                      return_value=[1.0, 0.0]),
            ):
                indexed = regulation_index_graph.invoke({"manifest_path": str(manifest)})
                self.assertEqual(indexed["indexed_chunk_count"], 1)
                key = indexed["regulation_chunks"][0]["chunk_id"]
                assessment = EvidenceEvaluationPlan(assessments=[EvidenceAssessment(
                    evidence_id=key, applicable=True, relevant=True, exemption_applies=False,
                    reason="模拟适用")])
                plan = ComplianceReviewPlan(findings=[ComplianceFindingPlan(
                    status="PASS", reason="模拟通过", evidence_ids=[key], source_indices=[0],
                    suggestion="样品")])
                with (
                    patch.object(evaluate_evidence, "get_chat_model",
                                 return_value=FakeStructuredModel(assessment)),
                    patch.object(compliance_review, "get_chat_model",
                                 return_value=FakeStructuredModel(plan)),
                ):
                    result = compliance_graph.invoke(self.state)
                finding = result["compliance_findings"][0]
                self.assertEqual(finding["status"], "PASS", result.get("compliance_warnings"))
                self.assertEqual(finding["regulation_evidence"][0]["article"], "第一条")
                self.assertIsNone(finding["suggestion"])


if __name__ == "__main__":
    unittest.main()
