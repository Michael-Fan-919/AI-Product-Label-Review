"""Persistent Chroma storage and retrieval for regulation chunks."""

from pathlib import Path
from typing import Any
from threading import Lock

from app.tools.regulation_retriever import IndexNotReadyError

from app.schemas.regulation import RegulationChunk, RegulationEvidence, RegulationQuery
from app.models.qwen3_embeddings import Qwen3EmbeddingProvider, get_qwen3_embedding_provider


_client_lock = Lock()
_BUILD_HINT = "本地法规索引未建立或为空，请先运行 python -m app.build_regulation_index。"
DEFAULT_COLLECTION_NAME = "regulation_chunks"


class ChromaRegulationStore:
    def __init__(
        self,
        persist_path: str | Path,
        embedding_model: str,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        batch_size: int = 128,
    ) -> None:
        self.persist_path = Path(persist_path).expanduser().resolve()
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self.batch_size = batch_size
        self._client = None
        self._collection = None

    def _get_collection(self, *, create=False):
        if self._collection is not None:
            return self._collection
        if not create and not (self.persist_path / "chroma.sqlite3").is_file():
            raise IndexNotReadyError(_BUILD_HINT)
        import chromadb
        from chromadb.errors import NotFoundError

        with _client_lock:
            client = chromadb.PersistentClient(path=str(self.persist_path))
        self._client = client
        if create:
            collection = client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine", "embedding_model": self.embedding_model},
            )
        else:
            try:
                collection = client.get_collection(name=self.collection_name)
            except NotFoundError as error:
                raise IndexNotReadyError(_BUILD_HINT) from error
            if not collection.count():
                raise IndexNotReadyError(_BUILD_HINT)

        stored_model = (collection.metadata or {}).get("embedding_model")
        if stored_model and stored_model != self.embedding_model:
            raise RuntimeError(
                "Chroma 索引使用的 Embedding 模型与当前配置不一致。"
                f"索引模型为 {stored_model}，当前模型为 {self.embedding_model}。"
            )
        if not stored_model and collection.count() > 0:
            raise RuntimeError(
                "现有 Chroma 索引缺少 Embedding 模型标记，无法确认向量兼容性。"
            )
        self._collection = collection
        return collection

    def close(self) -> None:
        if self._client is not None:
            self._collection = None
            with _client_lock:
                self._client.close()
            self._client = None

    @staticmethod
    def _metadata(chunk: RegulationChunk) -> dict[str, str | int | float | bool]:
        data = chunk.model_dump(exclude={"content"}, exclude_none=True)
        return {
            key: value
            for key, value in data.items()
            if isinstance(value, (str, int, float, bool))
        }

    def upsert(self, chunks: list[RegulationChunk], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("法规文本块数量与向量数量不一致。")
        if not chunks:
            return 0

        try:
            collection = self._get_collection(create=True)
            for start in range(0, len(chunks), self.batch_size):
                batch_chunks = chunks[start : start + self.batch_size]
                batch_embeddings = embeddings[start : start + self.batch_size]
                collection.upsert(
                    ids=[chunk.chunk_id for chunk in batch_chunks],
                    embeddings=batch_embeddings,
                    documents=[chunk.content for chunk in batch_chunks],
                    metadatas=[self._metadata(chunk) for chunk in batch_chunks],
                )
        finally:
            self.close()
        return len(chunks)

    def ensure_ready(self) -> None:
        self._get_collection()

    def search(
        self,
        query_embedding: list[float],
        jurisdiction: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        collection = self._get_collection()
        count = collection.count()
        if count == 0:
            raise RuntimeError("本地法规索引为空，请先运行法规建库图。")
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(limit, count),
            where={"jurisdiction": jurisdiction},
            include=["documents", "metadatas", "distances"],
        )
        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        entries = []
        for index, chunk_id in enumerate(ids):
            distance = float(distances[index]) if distances[index] is not None else None
            entries.append(
                {
                    "chunk_id": chunk_id,
                    "content": documents[index] or "",
                    "metadata": metadatas[index] or {},
                    "retrieval_score": 1.0 - distance if distance is not None else None,
                }
            )
        return entries


class ChromaRegulationSourceBackend:
    """Adapter from a regulation query to stored regulation evidence."""

    def __init__(
        self,
        store: ChromaRegulationStore,
        embedding_provider: Qwen3EmbeddingProvider,
        max_results: int = 5,
    ) -> None:
        self.store = store
        self.embedding_provider = embedding_provider
        self.max_results = max_results

    def retrieve(self, query: RegulationQuery) -> list[RegulationEvidence]:
        try:
            self.store.ensure_ready()
            query_embedding = self.embedding_provider.embed_query(query.query)
            matches = self.store.search(
                query_embedding=query_embedding,
                jurisdiction=query.jurisdiction,
                limit=self.max_results,
            )
        finally:
            self.store.close()
        evidence = []
        for match in matches:
            metadata = match["metadata"]
            evidence.append(
                RegulationEvidence(
                    evidence_id=str(match["chunk_id"]),
                    document_name=str(metadata.get("document_name", "")),
                    document_code=metadata.get("document_code"),
                    article=metadata.get("article"),
                    content=str(match["content"]),
                    effective_date=metadata.get("effective_date"),
                    expiry_date=metadata.get("expiry_date"),
                    source_url=metadata.get("source_url"),
                    source_type=str(metadata.get("source_type", "provided")),
                    retrieval_score=match.get("retrieval_score"),
                    item_id=query.item_id,
                )
            )
        return evidence


def create_chroma_regulation_backend() -> ChromaRegulationSourceBackend:
    from app.config import get_regulation_index_settings

    settings = get_regulation_index_settings()
    provider = get_qwen3_embedding_provider()
    store = ChromaRegulationStore(
        persist_path=settings.index_path,
        embedding_model=settings.embedding_model,
    )
    return ChromaRegulationSourceBackend(store, provider)
