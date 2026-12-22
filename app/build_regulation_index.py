"""Run the local regulation indexing graph."""

import argparse
import json

from app.config import get_regulation_index_settings
from app.graphs.regulation_index.workflow import regulation_index_graph


def main() -> None:
    settings = get_regulation_index_settings()
    parser = argparse.ArgumentParser(description="构建本地法规向量索引")
    parser.add_argument(
        "--manifest",
        default=settings.manifest_path,
        help="本地法规文件清单路径",
    )
    parser.add_argument(
        "--index-path",
        default=settings.index_path,
        help="Chroma 索引保存目录",
    )
    args = parser.parse_args()

    result = regulation_index_graph.invoke(
        {"manifest_path": args.manifest, "index_path": args.index_path}
    )
    print(
        json.dumps(
            {
                "indexed_chunk_count": result.get("indexed_chunk_count", 0),
                "index_path": result.get("index_path", args.index_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
