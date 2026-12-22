# AI Product Label Review

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-workflows-1C3C3C)](https://www.langchain.com/langgraph)
[![RAG](https://img.shields.io/badge/RAG-regulatory%20review-5A3E85)](#tech-stack)
[![Embeddings](https://img.shields.io/badge/Embeddings-Qwen3--Embedding-0B7285)](#tech-stack)
[![PaddleOCR](https://img.shields.io/badge/OCR-PaddleOCR-0062B0)](https://github.com/PaddlePaddle/PaddleOCR)
[![DeepSeek](https://img.shields.io/badge/LLM-DeepSeek-4B6BFB)](https://www.deepseek.com/)
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[简体中文](README.md) · [English](README_EN.md)

**Find typos on Chinese product labels, retrieve regulatory evidence with local RAG, and trace findings back to the label in a JSON report and an annotated image.**

## Overview

A “无糖” (sugar-free) claim raises two questions. What exactly does the label say? Which provisions apply to this product? OCR line numbers identify the wording. Each review task has an `item_id` linking its search history to the finding and supporting passages.

> **Local regulatory RAG is enabled by default** (`local`). Supply Qwen3-Embedding and build an index from your own documents. Without an index, typo review and task generation still run. Regulatory items return `INSUFFICIENT_EVIDENCE` with indexing guidance in the report.

## Features

- **Image processing and OCR** — Crop, enhance contrast, sharpen and correct orientation. PaddleOCR extracts text, polygons and confidence scores. The model orders and groups lines, and the program reconstructs the text from the original OCR results.
- **Typo review** — DeepSeek checks rule matches in context and looks for additional errors. The pipeline validates character spans and filters duplicate locations and ineffective edits.
- **Product profile** — Extract the name, category, subcategory, packaging, use, sales channel, market, ingredients and claims. Graph state retains the rationale, alternatives and reasons for manual confirmation in `product_profile`.
- **Review tasks** — Only `food` uses FOOD_001–010 covering name, ingredients, net quantity, production date, shelf life, storage, manufacturer, nutrition, product standards and marketing claims. All categories support dynamic tasks triggered by wording such as “零添加” (zero additives).
- **Regulatory RAG (retrieval-augmented generation)** — Retrieve similar passages by jurisdiction. Check provenance, dates, relevance, scope and exemptions. Review the label against applicable evidence and resolve citations to source text, document codes, links and OCR coordinates.

## Demo

Consider a label with “捡验合格” and “无糖”. A red outline marks the typo line, where “捡” should become “检”. Yellow outlines identify lines cited in regulatory findings. Read `status` for the outcome. Red takes precedence on overlapping lines.

This illustrative report excerpt links one retrieval to its review result. The passage is fictional and the ID is shortened.

```json
{
  "annotated_image": "file:///D:/demo/sample_review.png",
  "typo_findings": [
    {"source_index": 0, "original_text": "捡验合格", "typo": "捡", "suggestion": "检", "corrected_text": "检验合格", "start": 0, "end": 1}
  ],
  "review_queries": [
    {
      "item_id": "DYNAMIC_001",
      "retriever_mode": "local",
      "queries": ["饮料 无糖声称审核 该商品是否满足无糖声称条件"],
      "retry_count": 0,
      "retrieved_count": 3,
      "evidence_status": "SUFFICIENT",
      "applicable_evidence_ids": ["demo-01"]
    }
  ],
  "compliance_findings": [
    {
      "item_id": "DYNAMIC_001",
      "item_name": "无糖声称审核",
      "original_text": "无糖",
      "source_indices": [1],
      "status": "REVIEW",
      "reason": "需要核对标签未展示的检测数据。",
      "evidence": [
        {"evidence_id": "demo-01", "document_name": "演示文档", "article": "第一条", "content": "演示时请核对声称与检测记录。"}
      ]
    }
  ]
}
```

Three passages were retrieved. One applied. It identifies what to check, but the image lacks the measurement needed to complete the review.

## Architecture

Two LangGraph workflows share a local Chroma index. Run indexing separately. Review queries the existing index.

```mermaid
flowchart TD
    A[preprocess] --> B[ocr] --> C[structure_ocr]
    C --> D[typo_detection]
    C --> E[classify_product] --> F[build_review_items]
    F --> G{Send}
    G -->|per item| H[retrieve] --> I[evaluate]
    I -->|retry| J[rewrite_query]
    J -->|new query| H
    J -->|empty or repeated| K[compliance_review]
    I -->|finish| K --> L[validate] --> M[aggregate_review]
    G -->|no tasks| M
    M --> N[merge_review]
    D --> N
    N --> O[build_report]
```

After text structuring, the two branches run in parallel and join before reporting. The compliance subgraph uses `Send` with concurrency set to three. Each task keeps its own queries, evidence and finding. Reducers combine results. Each search returns up to five passages. A task can rewrite its query twice. Empty or repeated rewrites and retrieval errors stop retries.

```mermaid
flowchart LR
    A[load_sources] --> B[validate_metadata] --> C[extract_text]
    C --> D[split_articles] --> E[embed_chunks] --> F[persist_index]
    F --> G[(Chroma)]
    G -. local .-> H[retrieve]
```

## Tech Stack

| Technology | Role |
| --- | --- |
| Python 3.12 · LangGraph | CLI, state, concurrency and conditional routing |
| PaddleOCR · PaddlePaddle · OpenCV · NumPy | Preprocessing, Chinese OCR and annotations |
| LangChain · DeepSeek · Pydantic | Structured output, semantic review and query rewriting |
| RAG · Qwen3-Embedding · Transformers · PyTorch | Local document and query embeddings on CUDA when available, otherwise CPU |
| Chroma · pypdf | Persistent vectors, cosine search and PDF text extraction |

## Project Structure

```text
app/
├── main.py                      # Label review CLI
├── build_regulation_index.py    # Indexing CLI
├── config.py                    # Environment settings
├── graphs/
│   ├── main/                    # Main graph, compliance subgraphs, state and routing
│   └── regulation_index/        # Indexing graph and state
├── nodes/                       # OCR, review, indexing and report nodes
├── models/                      # DeepSeek · Qwen3-Embedding
├── prompts/                     # Prompt templates
├── schemas/                     # Data models
├── tools/                       # OCR, typo rules, parsing and retrieval
└── report_template.json         # Report template
tests/                           # Automated tests
requirements.txt                 # Python dependencies
```

## Getting Started

Open Windows PowerShell in the project root and create a Python 3.12 environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Set `DEEPSEEK_API_KEY` in `.env` and put your image at `label/sample.png`. PaddleOCR needs its model files on first use. To preview OCR and task generation, run the review command directly.

### Prepare local regulatory RAG

Cache the Qwen3 model or point `QWEN3_EMBEDDING_MODEL` to a local model directory. Set `QWEN3_EMBEDDING_LOCAL_FILES_ONLY=false` to allow model downloads. Indexing alone requires no DeepSeek key.

Place the source documents and a UTF-8 manifest under `regulation/`. Replace the sample values in `manifest.json` with verified documents, names, version dates and HTTPS URLs. Use `official` only for official sources. Relative paths resolve from the manifest directory.

```json
{
  "documents": [
    {
      "path": "sources/example.pdf",
      "document_name": "示例文档",
      "document_code": "DEMO",
      "jurisdiction": "CN",
      "effective_date": "2025-01-01",
      "expiry_date": null,
      "source_url": "https://example.invalid/document",
      "source_type": "official"
    }
  ]
}
```

Use text PDFs, TXT, Markdown or legacy DOC with LibreOffice. The splitter recognizes Chinese article and chapter markers and splits long passages into chunks of up to 1,800 characters with 120 characters of overlap. Check the indexing output for `indexed_chunk_count` and `index_path`, then review the label.

```powershell
python -m app.build_regulation_index
python -m app.main --image .\label\sample.png
```

## Configuration

Graph input takes precedence over environment settings, followed by the default. If your existing `.env` specifies `disabled`, change it to `local` to use the index.

| [Variable](.env.example) | Default | Purpose |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | Required for review | DeepSeek API key |
| `DEEPSEEK_MODEL` | `deepseek-flash` | Chat model |
| `REGULATION_RETRIEVER_MODE` | `local` | Evidence source |
| `REGULATION_MANIFEST_PATH` | `regulation/manifest.json` | Manifest |
| `REGULATION_INDEX_PATH` | `data/regulations/index` | Chroma directory |
| `REGULATION_DOC_CONVERTER` | Empty | Path to `soffice` for legacy DOC |
| `QWEN3_EMBEDDING_MODEL` | `Qwen/Qwen3-Embedding-0.6B` | Shared indexing and query model |
| `QWEN3_EMBEDDING_LOCAL_FILES_ONLY` | `true` | Load local weights only |
| `QWEN3_EMBEDDING_MAX_LENGTH` | `8192` | Maximum input tokens |
| `QWEN3_EMBEDDING_BATCH_SIZE` | `8` | Embedding batch size |

| Mode | Behavior |
| --- | --- |
| `local` | Default vector search with Qwen3-Embedding and Chroma |
| `provided` | Python callers supply `provided_regulation_evidence` matched by `item_id` |
| `disabled` | Keep tasks and queries, skip retrieval and rewrites |
| `web` | Interface only. Returns `retrieval_error` without a backend |
| `hybrid` | Search local and web sources concurrently, deduplicate and rank. Local hits remain usable when web retrieval fails |

## Usage

### Command line

Override indexing paths with `--manifest` and `--index-path`. Keep `REGULATION_INDEX_PATH` aligned for review. The optional `--crop` takes the top-left and bottom-right pixel coordinates within the original image.

```powershell
python -m app.build_regulation_index --manifest .\regulation\manifest.json --index-path .\data\regulations\index
python -m app.main --image .\label\sample.png --crop 20 30 1200 900
```

### Python

Access the full graph state as shown below. The review date defaults to today. To supply evidence, set `regulation_retriever_mode="provided"` in the input and pass a list of dictionaries matching [RegulationEvidence](app/schemas/regulation.py) in `provided_regulation_evidence`.

```python
from app.graphs.main.workflow import ocr_graph

result = ocr_graph.invoke({
    "image_path": "label/sample.png",
    "jurisdiction": "CN",
    "review_date": "2026-12-22",
})
print(result["product_profile"])
print(result["final_report"]["review_queries"])
```

### Reading the report

The CLI prints a [JSON report](app/report_template.json) and writes `sample_review.png` beside the input, replacing any previous output of that name. Coordinates refer to the cropped and orientation-corrected image.

- `image_link`, `annotated_image`, `product` and `summary` contain file links, product name and category, and review counts.
- `typo_findings` and `compliance_findings` contain text, locations, suggestions and citations. Line numbers start at zero. Character spans use `[start, end)`.
- `review_queries` shows query history, retry counts, final retrieval counts, applicable IDs and missing information. Check `warnings` for issues and indexing guidance.

Findings can pass (`PASS`), flag a potential issue (`RISK`), require human review (`REVIEW`), lack evidence (`INSUFFICIENT_EVIDENCE`) or fall outside scope (`NOT_APPLICABLE`). Retrieval or embedding failures can produce `ERROR`, which counts toward `manual_review` alongside `REVIEW`.

## Limitations

- Categories are provisional. The top level supports `food`, `beverage`, `food_contact`, `daily_goods`, `toy`, `disinfectant` and `unknown`. Cropping and OCR omissions can affect findings.
- BM25 and live web search are unavailable. Indexing upserts chunks. Rebuild in a fresh directory after removing or replacing sources to avoid stale passages.
- Source checks rely on the declared `official` type, HTTPS URL and supplied dates. Official domains are not verified. Check source texts and versions manually.
- OCR and embeddings run locally. Review sends recognized text and relevant evidence to DeepSeek with a 60-second timeout and up to two retries per call. [.gitignore](.gitignore) excludes `.env`, `label/`, `regulation/` and `data/regulations/`.

## License

This project is licensed under the [MIT License](LICENSE).
