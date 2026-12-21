"""Minimal LangGraph chat flow."""

from langgraph.graph import END, START, MessagesState, StateGraph

from app.nodes.chat import answer

builder = StateGraph(MessagesState)
builder.add_node("answer", answer)
builder.add_edge(START, "answer")
builder.add_edge("answer", END)

chat_graph = builder.compile()
