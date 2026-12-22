# AI Product Label Review

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-workflows-1C3C3C)](https://www.langchain.com/langgraph)
[![RAG](https://img.shields.io/badge/RAG-regulatory%20review-5A3E85)](#技术栈)
[![Embeddings](https://img.shields.io/badge/Embeddings-Qwen3--Embedding-0B7285)](#技术栈)
[![PaddleOCR](https://img.shields.io/badge/OCR-PaddleOCR-0062B0)](https://github.com/PaddlePaddle/PaddleOCR)
[![DeepSeek](https://img.shields.io/badge/LLM-DeepSeek-4B6BFB)](https://www.deepseek.com/)
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[简体中文](README.md) · [English](README_EN.md)

**用 OCR 定位中文商品标签上的错别字，用本地法规 RAG 查找审核依据，输出带原文引用的 JSON 报告和标注图。**

## 项目简介

一张标签上的“无糖”会引出两个问题。包装上究竟写了什么？哪些法规条款适用于这个产品？系统用 OCR 行号定位标签文字，再把每个审核问题、检索记录和引用条款通过 `item_id` 关联起来。

> **本地法规 RAG 默认开启**（`local`）。首次使用需准备 Qwen3-Embedding 和自己的法规索引。未建库时仍会生成审核任务和错别字结果，法规项显示 `INSUFFICIENT_EVIDENCE`，报告提示如何建库。

## 核心功能

- **图片与文字定位**　可裁剪原图，增强对比度、锐化并校正方向。PaddleOCR 提取文字、坐标及置信度。模型安排阅读顺序和语义分组，程序按行索引拼接原文。
- **错别字审核**　规则提供候选，DeepSeek 结合上下文复核并查找其他错字。校验字符范围，过滤重复位置和无效建议。
- **商品分类**　提取名称、一级和二级分类、包装、用途、销售渠道、市场、配料和声称。分类依据、备选类别及人工确认原因保存在图状态 `product_profile`。
- **审核任务**　仅 `food` 启用 FOOD_001–010，依次检查产品名称、配料表、净含量、生产日期、保质期、贮存条件、生产商信息、营养成分表、产品标准和宣传用语。所有类别均可从原文生成动态任务，如“零添加”。
- **法规 RAG（检索增强生成）**　按辖区检索相似条款，检查来源、日期、相关性、适用范围和豁免条件。用适用证据审核标签，再按引用 ID 回填法规原文、编号、链接和 OCR 坐标。

## 效果演示

假设标签有“捡验合格”和“无糖”两行。红框标出错别字所在行，建议将第一个字“捡”改成“检”。黄框标出法规审核引用的行，具体结论看 `status`。同一行重合时红框覆盖黄框。

以下模拟报告节选展示一次检索如何关联审核结果。示例条款是虚构的，ID 已缩短。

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

召回了 3 段文本，只有 1 段适用。条款足以说明要核对什么，但图片缺少检测数据，因此仍需人工复核。

## 系统架构

两张 LangGraph 图通过本地 Chroma 索引共享数据。建库独立运行，审核时只查询已有索引。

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

主图在文本结构化后并行运行两个分支，汇合后生成报告。法规子图通过 `Send` 分发任务，配置并发上限为 3。每项独立保存查询、证据和结论，Reducer 汇总结果。每次最多取 5 条证据，每项最多改写 2 次。重复、空白改写以及检索故障会终止重试。

```mermaid
flowchart LR
    A[load_sources] --> B[validate_metadata] --> C[extract_text]
    C --> D[split_articles] --> E[embed_chunks] --> F[persist_index]
    F --> G[(Chroma)]
    G -. local .-> H[retrieve]
```

## 技术栈

| 技术 | 用途 |
| --- | --- |
| Python 3.12 · LangGraph | CLI、状态管理、并发与条件路由 |
| PaddleOCR · PaddlePaddle · OpenCV · NumPy | 预处理、中文 OCR、标注图 |
| LangChain · DeepSeek · Pydantic | 结构化输出、语义审核与查询改写 |
| RAG · Qwen3-Embedding · Transformers · PyTorch | 本地编码法规和查询，可用时使用 CUDA，否则使用 CPU |
| Chroma · pypdf | 持久化向量、余弦相似度检索、PDF 文本提取 |

## 项目结构

```text
app/
├── main.py                      # 商品审核入口
├── build_regulation_index.py    # 法规建库入口
├── config.py                    # 环境变量
├── graphs/
│   ├── main/                    # 主图、法规子图、状态与路由
│   └── regulation_index/        # 建库图与独立状态
├── nodes/                       # OCR、审核、建库与报告节点
├── models/                      # DeepSeek · Qwen3-Embedding
├── prompts/                     # 提示词
├── schemas/                     # 数据模型
├── tools/                       # OCR、纠错规则、法规解析与检索
└── report_template.json         # 报告模板
tests/                           # 自动化测试
requirements.txt                 # Python 依赖
```

## 快速开始

在项目根目录打开 Windows PowerShell，使用 Python 3.12 创建环境。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

在 `.env` 中填写 `DEEPSEEK_API_KEY`，把自己的图片放到 `label/sample.png`。首次运行需准备 PaddleOCR 模型。只想先看 OCR 和审核任务时可以直接运行商品审核命令。

### 准备本地法规 RAG

准备已缓存的 Qwen3 模型，或将 `QWEN3_EMBEDDING_MODEL` 指向本地模型目录。允许联网下载权重时，可将 `QWEN3_EMBEDDING_LOCAL_FILES_ONLY` 设为 `false`。建库本身无需 DeepSeek 密钥。

将法规文件和 UTF-8 清单放在 `regulation/`。下面是 `manifest.json` 的格式示例。请用核实过的原文、名称、版本日期和 HTTPS 来源替换占位内容，只有官方来源才填 `official`。相对路径以清单所在目录为准。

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

支持可提取文字的 PDF、TXT、Markdown 和配置 LibreOffice 后的旧版 DOC。优先识别中文条、章编号，长文本按最多 1800 字符、重叠 120 字符切分。运行下面两条命令，先看建库返回的 `indexed_chunk_count` 和 `index_path`，再检查审核报告。

```powershell
python -m app.build_regulation_index
python -m app.main --image .\label\sample.png
```

## 环境配置

检索模式按图输入、环境变量、默认值的顺序选择。已有 `.env` 若写着 `disabled`，请改为 `local` 以启用本地检索。

| [变量](.env.example) | 默认值 | 用途 |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | 审核必填 | DeepSeek API 密钥 |
| `DEEPSEEK_MODEL` | `deepseek-flash` | 语义模型 |
| `REGULATION_RETRIEVER_MODE` | `local` | 法规证据来源 |
| `REGULATION_MANIFEST_PATH` | `regulation/manifest.json` | 来源清单 |
| `REGULATION_INDEX_PATH` | `data/regulations/index` | Chroma 目录 |
| `REGULATION_DOC_CONVERTER` | 空 | 旧版 DOC 所需的 `soffice` 路径 |
| `QWEN3_EMBEDDING_MODEL` | `Qwen/Qwen3-Embedding-0.6B` | 建库与查询共用的模型 |
| `QWEN3_EMBEDDING_LOCAL_FILES_ONLY` | `true` | 只读取本地权重 |
| `QWEN3_EMBEDDING_MAX_LENGTH` | `8192` | 最大输入 token 数 |
| `QWEN3_EMBEDDING_BATCH_SIZE` | `8` | 向量化批量大小 |

| 模式 | 行为 |
| --- | --- |
| `local` | 默认使用 Qwen3-Embedding 和 Chroma 做本地向量检索 |
| `provided` | Python 调用方通过 `provided_regulation_evidence` 传入证据，按 `item_id` 匹配 |
| `disabled` | 保留任务和查询，跳过检索与改写 |
| `web` | 仅有接口，未配置后端时返回 `retrieval_error` |
| `hybrid` | 并行查询本地与联网来源，去重排序。联网不可用时仍可使用本地命中 |

## 使用示例

### 命令行

可用 `--manifest` 和 `--index-path` 覆盖建库路径。审核读取 `REGULATION_INDEX_PATH`，请保持一致。`--crop` 指定原图左上角与右下角像素坐标，需在图像范围内。

```powershell
python -m app.build_regulation_index --manifest .\regulation\manifest.json --index-path .\data\regulations\index
python -m app.main --image .\label\sample.png --crop 20 30 1200 900
```

### Python

下例读取完整图状态。审核日期默认取当天。要使用调用方提供的证据，可在输入中设置 `regulation_retriever_mode="provided"`，并将符合 [RegulationEvidence](app/schemas/regulation.py) 的字典列表赋给 `provided_regulation_evidence`。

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

### 阅读报告

CLI 打印 [JSON 报告](app/report_template.json)，标注图写到输入图片旁的 `sample_review.png`，同名文件会覆盖。坐标以裁剪和方向校正后的图片为准。

- `image_link`、`annotated_image`、`product` 和 `summary` 给出图片链接、商品名称与类别、审核统计。
- `typo_findings` 和 `compliance_findings` 保存原文、位置、建议及引用。行号从 0 开始，字符范围为 `[start, end)`。
- `review_queries` 展示查询历史、改写次数、最后一轮召回量、适用证据 ID 和缺失信息。`warnings` 汇总异常与建库提示。

审核状态包括通过 `PASS`、疑似风险 `RISK`、人工复核 `REVIEW`、证据不足 `INSUFFICIENT_EVIDENCE` 和不适用 `NOT_APPLICABLE`。模型加载或检索故障可产生 `ERROR`，与人工复核一起计入 `manual_review`。

## 当前局限

- 分类体系暂定。一级类别为 `food`、`beverage`、`food_contact`、`daily_goods`、`toy`、`disinfectant`、`unknown`。裁剪或 OCR 遗漏会影响判断。
- 当前未接入 BM25 或联网法规服务。建库按块写入或更新，删除或替换原文后建议用新目录重建，避免旧条款残留。
- 来源校验依赖 `official` 声明、HTTPS 链接及提供的日期，未核验官方域名。应人工复核原文与适用版本。
- OCR 和向量计算在本地执行。审核会把识别文字及相关证据发送给 DeepSeek，单次超时 60 秒，最多重试 2 次。`.env`、`label/`、`regulation/`、`data/regulations/` 已列入 [.gitignore](.gitignore)。

## 项目许可

本项目采用 [MIT License](LICENSE)。
