"""DeepSeek chat model construction."""

from langchain_deepseek import ChatDeepSeek

from app.config import get_settings


def get_chat_model() -> ChatDeepSeek:
    settings = get_settings()
    return ChatDeepSeek(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        temperature=0,
        timeout=60,
        max_retries=2,
    )
