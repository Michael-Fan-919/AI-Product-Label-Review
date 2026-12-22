"""Load local regulation sources and split them into article-aware chunks."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

from app.schemas.regulation import RegulationChunk, RegulationDocumentSource


_ARTICLE_PATTERN = re.compile(
    r"(?m)^[ \t]*(第[〇零一二三四五六七八九十百千万0-9]+条"
    r"(?:之[〇零一二三四五六七八九十百千万0-9]+)?)(?=[ \t　\n、，。:：（(]|$)"
)
_CHAPTER_PATTERN = re.compile(r"(?m)^[ \t]*(第[〇零一二三四五六七八九十百千万0-9]+章[^\n]*)")


class RegulationIngestionError(RuntimeError):
    """Raised when a regulation source cannot be read or indexed safely."""


def load_regulation_manifest(manifest_path: str | Path) -> list[dict[str, object]]:
    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise RegulationIngestionError(f"法规清单不存在：{path}")

    try:
        raw_manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RegulationIngestionError(f"无法读取法规清单：{error}") from error

    entries = raw_manifest.get("documents") if isinstance(raw_manifest, dict) else None
    if not isinstance(entries, list) or not entries:
        raise RegulationIngestionError("法规清单必须包含非空 documents 数组。")

    sources = []
    for entry in entries:
        source = RegulationDocumentSource.model_validate(entry)
        source_path = Path(source.path).expanduser()
        if not source_path.is_absolute():
            source_path = path.parent / source_path
        sources.append(
            {
                **source.model_dump(),
                "path": str(source_path.resolve()),
            }
        )
    return sources


def _read_text_file(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise RegulationIngestionError(f"无法识别文本文件编码：{path}")


def _extract_doc_with_converter(path: Path) -> str:
    converter = os.getenv("REGULATION_DOC_CONVERTER", "").strip()
    if not converter:
        raise RegulationIngestionError(
            "旧版 .doc 需要外部转换器。请在 REGULATION_DOC_CONVERTER 中配置 "
            "LibreOffice soffice 可执行文件路径。"
        )
    converter_path = shutil.which(converter) or converter
    if not Path(converter_path).is_file():
        raise RegulationIngestionError(
            f"找不到配置的法规文档转换器：{converter}"
        )

    with tempfile.TemporaryDirectory(prefix="regulation_text_") as temp_dir:
        try:
            subprocess.run(
                [
                    converter_path,
                    "--headless",
                    "--convert-to",
                    "txt:Text",
                    "--outdir",
                    temp_dir,
                    str(path),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise RegulationIngestionError(
                f"法规 .doc 转换失败：{error}"
            ) from error
        text_path = Path(temp_dir) / f"{path.stem}.txt"
        if not text_path.is_file():
            raise RegulationIngestionError(
                "法规转换器运行结束，但没有生成可读取的 TXT 文件。"
            )
        return _read_text_file(text_path)


def extract_regulation_text(source: dict[str, object]) -> str:
    path = Path(str(source["path"])).expanduser().resolve()
    if not path.is_file():
        raise RegulationIngestionError(f"法规文件不存在：{path}")

    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        text = _read_text_file(path)
    elif suffix == ".doc":
        text = _extract_doc_with_converter(path)
    elif suffix == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as error:
            raise RegulationIngestionError(f"无法提取法规 PDF 文本：{error}") from error
    else:
        raise RegulationIngestionError(
            f"不支持的法规文件类型：{suffix or '无扩展名'}。"
            "目前支持 PDF、TXT、Markdown 和配置转换器后的 DOC。"
        )

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n")
    normalized = "\n".join(line.rstrip() for line in normalized.splitlines())
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if not normalized:
        raise RegulationIngestionError(f"法规文件没有可索引的文本：{path}")
    return normalized


def _split_large_text(text: str, max_chars: int, overlap_chars: int) -> Iterable[str]:
    start = 0
    text = text.strip()
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            paragraph_boundary = text.rfind("\n", start + max_chars // 2, end)
            if paragraph_boundary > start:
                end = paragraph_boundary
        chunk = text[start:end].strip()
        if chunk:
            yield chunk
        if end >= len(text):
            break
        start = max(start + 1, end - overlap_chars)


def split_regulation_into_chunks(
    text: str,
    source: dict[str, object],
    max_chars: int = 1800,
    overlap_chars: int = 120,
) -> list[RegulationChunk]:
    if max_chars <= 0 or overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("法规切分参数无效。")

    article_matches = list(_ARTICLE_PATTERN.finditer(text))
    sections: list[tuple[str | None, str | None, str]] = []
    if article_matches:
        for index, match in enumerate(article_matches):
            section_start = match.start()
            section_end = (
                article_matches[index + 1].start()
                if index + 1 < len(article_matches)
                else len(text)
            )
            section_text = text[section_start:section_end].strip()
            chapter_matches = list(_CHAPTER_PATTERN.finditer(text, 0, section_start))
            chapter = chapter_matches[-1].group(1).strip() if chapter_matches else None
            sections.append((chapter, match.group(1).strip(), section_text))

        preamble = text[: article_matches[0].start()].strip()
        if preamble:
            sections.insert(0, (None, None, preamble))
    else:
        sections.append((None, None, text.strip()))

    chunks: list[RegulationChunk] = []
    for chapter, article, section_text in sections:
        for part_index, content in enumerate(
            _split_large_text(section_text, max_chars, overlap_chars)
        ):
            identity = "|".join(
                [
                    str(source.get("document_code") or source["document_name"]),
                    article or "preamble",
                    str(part_index),
                    content,
                ]
            )
            chunks.append(
                RegulationChunk(
                    chunk_id=hashlib.sha256(identity.encode("utf-8")).hexdigest(),
                    source_path=str(source["path"]),
                    document_name=str(source["document_name"]),
                    document_code=source.get("document_code"),
                    chapter=chapter,
                    article=article,
                    content=content,
                    jurisdiction=str(source.get("jurisdiction", "CN")),
                    effective_date=source.get("effective_date"),
                    expiry_date=source.get("expiry_date"),
                    source_url=str(source["source_url"]),
                    source_type=str(source["source_type"]),
                )
            )
    return chunks


def validate_regulation_source_metadata(source: dict[str, object]) -> list[str]:
    warnings = []
    for field in ("document_name", "jurisdiction", "source_url", "source_type"):
        if not str(source.get(field, "")).strip():
            warnings.append(f"法规元数据缺少 {field}。")

    parsed_url = urlparse(str(source.get("source_url", "")))
    if parsed_url.scheme != "https" or not parsed_url.netloc:
        warnings.append("法规来源链接必须是有效的 HTTPS 链接。")

    for field in ("effective_date", "expiry_date"):
        value = source.get(field)
        if value:
            try:
                from datetime import date

                date.fromisoformat(str(value))
            except ValueError:
                warnings.append(f"法规元数据 {field} 必须使用 YYYY-MM-DD 日期。")
    return warnings
