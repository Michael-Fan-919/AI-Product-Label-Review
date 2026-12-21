"""LangGraph node that sends chat messages to DeepSeek."""

from app.config.models import get_chat_model


def answer(state: dict) -> dict:
    response = get_chat_model().invoke(state["messages"])
    return {"messages": [response]}
