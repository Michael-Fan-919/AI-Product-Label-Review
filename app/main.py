"""Run one prompt through the DeepSeek-backed LangGraph."""

import argparse

from langchain_core.messages import HumanMessage

from app.graph.chat import chat_graph


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph + DeepSeek starter")
    parser.add_argument("prompt", help="要发送给 DeepSeek 的问题")
    args = parser.parse_args()

    result = chat_graph.invoke({"messages": [HumanMessage(content=args.prompt)]})
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
