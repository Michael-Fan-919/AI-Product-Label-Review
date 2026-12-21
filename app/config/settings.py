"""Application settings loaded from environment variables and .env."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    deepseek_api_key: str
    deepseek_model: str


def get_settings() -> Settings:
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key or api_key == "填入你的DeepSeek_API_Key":
        raise RuntimeError("请先在项目根目录 .env 中填写 DEEPSEEK_API_KEY。")

    return Settings(
        deepseek_api_key=api_key,
        deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash").strip(),
    )
