"""Local Qwen3-Embedding adapter used by indexing and retrieval."""

from functools import lru_cache
from threading import Lock

from app.config import get_regulation_index_settings


RETRIEVAL_INSTRUCTION = (
    "Given a product-label compliance question, retrieve relevant Chinese regulation clauses"
)


class Qwen3EmbeddingProvider:
    """Lazy-loading Qwen3 embeddings from local model files."""

    def __init__(
        self,
        model_name: str,
        local_files_only: bool = True,
        max_length: int = 8192,
        batch_size: int = 8,
    ) -> None:
        self.model_name = model_name
        self.local_files_only = local_files_only
        self.max_length = max_length
        self.batch_size = batch_size
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._device = None
        self._load_lock = Lock()
        self._inference_lock = Lock()

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    padding_side="left",
                    local_files_only=self.local_files_only,
                )
                if tokenizer.pad_token_id is None:
                    tokenizer.pad_token = tokenizer.eos_token
                device = "cuda" if torch.cuda.is_available() else "cpu"
                model = AutoModel.from_pretrained(
                    self.model_name,
                    local_files_only=self.local_files_only,
                )
                model.to(device)
                model.eval()
            except Exception as error:
                network_note = (
                    "模型权重未下载时，请先在允许联网的环境中下载到本地模型目录。"
                    if self.local_files_only
                    else "请检查模型标识、网络和本地缓存。"
                )
                raise RuntimeError(
                    f"无法加载 Qwen3 Embedding 模型 {self.model_name}。{network_note}"
                ) from error

            self._torch = torch
            self._tokenizer = tokenizer
            self._device = device
            self._model = model

    def _encode(self, texts: list[str], is_query: bool) -> list[list[float]]:
        if not texts:
            return []
        self._load()
        assert self._tokenizer is not None
        assert self._model is not None
        assert self._torch is not None

        prepared = (
            [f"Instruct: {RETRIEVAL_INSTRUCTION}\nQuery: {text}" for text in texts]
            if is_query
            else texts
        )
        vectors: list[list[float]] = []
        with self._inference_lock:
            for start in range(0, len(prepared), self.batch_size):
                batch = prepared[start : start + self.batch_size]
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self._device) for key, value in encoded.items()}
                with self._torch.inference_mode():
                    outputs = self._model(**encoded)
                    pooled = outputs.last_hidden_state[:, -1]
                    normalized = self._torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.extend(normalized.cpu().tolist())
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, is_query=False)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text], is_query=True)[0]


@lru_cache(maxsize=1)
def get_qwen3_embedding_provider() -> Qwen3EmbeddingProvider:
    settings = get_regulation_index_settings()
    return Qwen3EmbeddingProvider(
        model_name=settings.embedding_model,
        local_files_only=settings.embedding_local_files_only,
        max_length=settings.embedding_max_length,
        batch_size=settings.embedding_batch_size,
    )
