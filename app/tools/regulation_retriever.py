"""Replaceable interfaces and modes for regulation evidence retrieval."""

from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from app.schemas.regulation import RegulationEvidence, RegulationQuery


MAX_REGULATION_EVIDENCE = 5


class RetrieverUnavailableError(RuntimeError):
    """Raised when a selected retrieval source has no configured backend."""


class IndexNotReadyError(RetrieverUnavailableError):
    """No local regulation collection has been populated."""


class RegulationRetriever(Protocol):
    def retrieve(self, query: RegulationQuery) -> list[RegulationEvidence]:
        """Return evidence associated with one review item."""


class RegulationSourceBackend(Protocol):
    def retrieve(self, query: RegulationQuery) -> list[RegulationEvidence]:
        """Search one regulation source."""


class DisabledRegulationRetriever:
    def retrieve(self, query: RegulationQuery) -> list[RegulationEvidence]:
        return []


class ProvidedRegulationRetriever:
    def __init__(self, evidence: list[dict[str, object]]):
        self._evidence = [RegulationEvidence.model_validate(item) for item in evidence]

    def retrieve(self, query: RegulationQuery) -> list[RegulationEvidence]:
        return [item for item in self._evidence if item.item_id == query.item_id]


class LocalRegulationRetriever:
    def __init__(self, backend: RegulationSourceBackend | None = None):
        self.backend = backend

    def retrieve(self, query: RegulationQuery) -> list[RegulationEvidence]:
        if self.backend is None:
            raise RetrieverUnavailableError("本地法规知识库后端尚未配置。")
        return self.backend.retrieve(query)


class WebRegulationRetriever:
    def __init__(self, backend: RegulationSourceBackend | None = None):
        self.backend = backend

    def retrieve(self, query: RegulationQuery) -> list[RegulationEvidence]:
        if self.backend is None:
            raise RetrieverUnavailableError("联网法规检索后端尚未配置。")
        return self.backend.retrieve(query)


def _configured_local_backend() -> RegulationSourceBackend:
    from app.tools.chroma_regulation_store import create_chroma_regulation_backend

    return create_chroma_regulation_backend()


class HybridRegulationRetriever:
    def __init__(
        self,
        local: RegulationRetriever,
        web: RegulationRetriever,
        max_evidence: int = MAX_REGULATION_EVIDENCE,
    ):
        self.local = local
        self.web = web
        self.max_evidence = max_evidence

    def retrieve(self, query: RegulationQuery) -> list[RegulationEvidence]:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(self.local.retrieve, query),
                executor.submit(self.web.retrieve, query),
            ]
        results: list[RegulationEvidence] = []
        failures = []
        for future in futures:
            try:
                results.extend(future.result())
            except Exception as error:
                failures.append(error)
        if failures and not results:
            for failure in failures:
                if isinstance(failure, IndexNotReadyError) and all(
                    isinstance(error, RetrieverUnavailableError) for error in failures
                ):
                    raise failure
            raise RetrieverUnavailableError(
                "本地与联网法规检索均失败：" + "; ".join(str(error) for error in failures)
            )

        unique: dict[tuple[str, str, str], RegulationEvidence] = {}
        for evidence in results:
            key = (
                evidence.document_code or evidence.document_name,
                evidence.article or "",
                evidence.content.strip(),
            )
            unique.setdefault(key, evidence)
        ranked = sorted(
            unique.values(),
            key=lambda item: (
                item.source_type == "official",
                item.retrieval_score if item.retrieval_score is not None else -1.0,
            ),
            reverse=True,
        )
        return ranked[: self.max_evidence]


def get_regulation_retriever(
    mode: str,
    provided_evidence: list[dict[str, object]] | None = None,
    local_backend: RegulationSourceBackend | None = None,
    web_backend: RegulationSourceBackend | None = None,
) -> RegulationRetriever:
    if mode == "disabled":
        return DisabledRegulationRetriever()
    if mode == "provided":
        return ProvidedRegulationRetriever(provided_evidence or [])
    if mode == "local":
        return LocalRegulationRetriever(local_backend or _configured_local_backend())
    if mode == "web":
        return WebRegulationRetriever(web_backend)
    if mode == "hybrid":
        selected_local_backend = local_backend or _configured_local_backend()
        return HybridRegulationRetriever(
            LocalRegulationRetriever(selected_local_backend),
            WebRegulationRetriever(web_backend),
        )
    raise ValueError(f"不支持的法规检索模式：{mode}")
