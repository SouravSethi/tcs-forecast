import hashlib
import os
from pathlib import Path
import sys
from typing import Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.tools import StructuredTool
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from app.tools.document_sources import DocumentSourceError, download_recent_transcripts


class QualitativeQuery(BaseModel):
    query: str = Field(min_length=3, max_length=1500)


class QualitativeAnalysisError(RuntimeError):
    pass


class QualitativeAnalysisTool:
    """Retrieve semantically relevant excerpts from local quarterly call transcripts."""

    def __init__(
        self,
        transcript_dir: Path,
        embedding_model: str,
        embedding_cache_dir: Path,
        screener_url: str,
        top_k: int = 6,
        vector_store_dir: Path | None = None,
    ) -> None:
        self.transcript_dir = transcript_dir
        self.embedding_model = embedding_model
        self.embedding_cache_dir = embedding_cache_dir
        self.screener_url = screener_url
        self.top_k = top_k
        self.vector_store_dir = vector_store_dir or transcript_dir.parent / "vector_store"
        self._vector_store: Chroma | None = None
        self._dll_directory_handles: list[Any] = []
        self.tool = StructuredTool.from_function(
            func=self.search,
            name="qualitative_analysis",
            description=(
                "Semantically searches recent TCS earnings-call transcripts for recurring themes, "
                "management sentiment, and forward-looking statements."
            ),
            args_schema=QualitativeQuery,
        )

    def _index(self) -> Chroma:
        if self._vector_store is not None:
            return self._vector_store
        try:
            recent = download_recent_transcripts(self.screener_url, self.transcript_dir, limit=2)
        except DocumentSourceError as exc:
            raise QualitativeAnalysisError(str(exc)) from exc
        pages = []
        urls_by_file = {item["filename"]: item["url"] for item in recent}
        for filename, source_url in urls_by_file.items():
            file_path = self.transcript_dir / filename
            for page in PyPDFLoader(str(file_path)).load():
                page.metadata["source_id"] = (
                    f"{file_path.stem}:p{int(page.metadata.get('page', 0)) + 1}"
                )
                page.metadata["title"] = next(
                    item["period"] for item in recent if item["filename"] == filename
                )
                page.metadata["source_url"] = source_url
                pages.append(page)
        if not pages or not any(page.page_content.strip() for page in pages):
            raise QualitativeAnalysisError("No readable text was extracted from the transcript PDFs.")

        chunks = RecursiveCharacterTextSplitter(
            chunk_size=1200,
            chunk_overlap=180,
            add_start_index=True,
        ).split_documents(pages)
        if not chunks:
            raise QualitativeAnalysisError("No transcript text chunks were available for indexing.")
        try:
            if os.name == "nt" and not self._dll_directory_handles:
                self._dll_directory_handles.append(
                    os.add_dll_directory(str(Path(sys.prefix) / "Scripts"))
                )
            self.embedding_cache_dir.mkdir(parents=True, exist_ok=True)
            self.vector_store_dir.mkdir(parents=True, exist_ok=True)
            embeddings = HuggingFaceEmbeddings(
                model_name=self.embedding_model,
                cache_folder=str(self.embedding_cache_dir),
                model_kwargs={
                    "device": "cpu",
                },
                encode_kwargs={"normalize_embeddings": True},
            )
            collection_suffix = hashlib.sha256(
                self.embedding_model.encode("utf-8")
            ).hexdigest()[:12]
            self._vector_store = Chroma(
                collection_name=f"tcs_transcripts_{collection_suffix}",
                embedding_function=embeddings,
                persist_directory=str(self.vector_store_dir),
            )
            chunk_ids = [
                hashlib.sha256(
                    (
                        f"{document.metadata.get('source_id', '')}:"
                        f"{document.metadata.get('start_index', 0)}:"
                        f"{document.page_content}"
                    ).encode("utf-8")
                ).hexdigest()
                for document in chunks
            ]
            stored_ids = set(self._vector_store.get(include=["metadatas"])["ids"])
            expected_ids = set(chunk_ids)
            stale_ids = stored_ids - expected_ids
            if stale_ids:
                self._vector_store.delete(ids=list(stale_ids))
            new_chunks = [
                (document, chunk_id)
                for document, chunk_id in zip(chunks, chunk_ids)
                if chunk_id not in stored_ids
            ]
            if new_chunks:
                self._vector_store.add_documents(
                    documents=[document for document, _ in new_chunks],
                    ids=[chunk_id for _, chunk_id in new_chunks],
                )
        except Exception as exc:
            raise QualitativeAnalysisError(
                f"Unable to build transcript embeddings with {self.embedding_model}: {exc}"
            ) from exc
        return self._vector_store

    def search(self, query: str) -> dict[str, Any]:
        try:
            matches = self._index().similarity_search_with_relevance_scores(
                query,
                k=self.top_k,
            )
        except QualitativeAnalysisError:
            raise
        except Exception as exc:
            raise QualitativeAnalysisError(f"Transcript retrieval failed: {exc}") from exc
        if not matches:
            raise QualitativeAnalysisError("No transcript passages matched the analysis query.")
        passages = []
        for document, score in matches:
            passages.append(
                {
                    "source_id": document.metadata["source_id"],
                    "title": document.metadata["title"],
                    "url": document.metadata["source_url"],
                    "relevance_score": round(float(score), 4),
                    "excerpt": document.page_content[:1800],
                }
            )
        return {"query": query, "passages": passages}
