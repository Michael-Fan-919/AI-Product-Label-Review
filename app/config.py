"""Application settings loaded from environment variables and .env."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    deepseek_api_key: str
    deepseek_model: str


@dataclass(frozen=True)
class RegulationIndexSettings:
    manifest_path: str
    index_path: str
    embedding_model: str
    embedding_local_files_only: bool
    embedding_max_length: int
    embedding_batch_size: int


def get_retriever_mode(override: str | None = None) -> str:
    return (override or os.getenv("REGULATION_RETRIEVER_MODE", "")).strip().lower() or "local"


def get_settings() -> Settings:
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key or api_key == "填入你的DeepSeek_API_Key":
        raise RuntimeError("请先在项目根目录 .env 中填写 DEEPSEEK_API_KEY。")

    return Settings(
        deepseek_api_key=api_key,
        deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash").strip(),
    )


def get_regulation_index_settings() -> RegulationIndexSettings:
    local_files_value = os.getenv("QWEN3_EMBEDDING_LOCAL_FILES_ONLY", "true").strip().lower()
    local_files_only = local_files_value not in {"0", "false", "no", "off"}
    try:
        max_length = int(os.getenv("QWEN3_EMBEDDING_MAX_LENGTH", "8192"))
        batch_size = int(os.getenv("QWEN3_EMBEDDING_BATCH_SIZE", "8"))
    except ValueError as error:
        raise RuntimeError("Qwen3 Embedding 的长度和批量大小必须为整数。") from error
    if max_length <= 0 or batch_size <= 0:
        raise RuntimeError("Qwen3 Embedding 的长度和批量大小必须大于零。")

    return RegulationIndexSettings(
        manifest_path=os.getenv(
            "REGULATION_MANIFEST_PATH", "regulation/manifest.json"
        ).strip(),
        index_path=os.getenv(
            "REGULATION_INDEX_PATH", "data/regulations/index"
        ).strip(),
        embedding_model=os.getenv(
            "QWEN3_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B"
        ).strip(),
        embedding_local_files_only=local_files_only,
        embedding_max_length=max_length,
        embedding_batch_size=batch_size,
    )
