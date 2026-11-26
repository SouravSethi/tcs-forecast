from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.tools.qualitative_analysis import QualitativeAnalysisTool


def test_search_returns_semantically_retrieved_passages(monkeypatch, tmp_path):
    documents = [
        Document(
            page_content="A transcript passage about client demand.",
            metadata={
                "chunk_id": "chunk-0",
                "source_id": "q2_fy27_transcript:p3",
                "title": "Oct 2026",
                "source_url": "https://www.bseindia.com/oct.pdf",
            },
        ),
        Document(
            page_content="A transcript passage about AI services.",
            metadata={
                "chunk_id": "chunk-1",
                "source_id": "q2_fy27_transcript:p4",
                "title": "Oct 2026",
                "source_url": "https://www.bseindia.com/oct.pdf",
            },
        ),
    ]

    class FakeVectorStore:
        @staticmethod
        def similarity_search_with_relevance_scores(query, k):
            return [(documents[1], 0.9), (documents[0], 0.5)][:k]

    tool = QualitativeAnalysisTool(
        transcript_dir=tmp_path,
        embedding_model="test-model",
        embedding_cache_dir=tmp_path / "models",
        screener_url="https://example.test",
        top_k=2,
        vector_store_dir=tmp_path / "vectors",
    )
    monkeypatch.setattr(tool, "_index", lambda: FakeVectorStore())

    result = tool.search("What did management say about AI?")

    assert [item["source_id"] for item in result["passages"]] == [
        "q2_fy27_transcript:p4",
        "q2_fy27_transcript:p3",
    ]


def test_persistent_index_reuses_embeddings_after_reopen(monkeypatch, tmp_path):
    class FakeEmbeddings(Embeddings):
        def __init__(self):
            self.document_count = 0

        def embed_documents(self, texts):
            self.document_count += len(texts)
            return [[1.0, float(index + 1), 0.5] for index, _ in enumerate(texts)]

        def embed_query(self, text):
            return [1.0, 1.0, 0.5]

    embeddings = FakeEmbeddings()

    class FakePdfLoader:
        def __init__(self, path):
            self.path = path

        def load(self):
            return [
                Document(
                    page_content="Management discussed demand and AI services.",
                    metadata={"page": 0},
                )
            ]

    monkeypatch.setattr(
        "app.tools.qualitative_analysis.download_recent_transcripts",
        lambda *args, **kwargs: [
            {
                "filename": "tcs_transcript_202610.pdf",
                "period": "Oct 2026",
                "url": "https://www.bseindia.com/oct.pdf",
            }
        ],
    )
    monkeypatch.setattr("app.tools.qualitative_analysis.PyPDFLoader", FakePdfLoader)
    monkeypatch.setattr(
        "app.tools.qualitative_analysis.HuggingFaceEmbeddings",
        lambda **kwargs: embeddings,
    )
    store_dir = tmp_path / "persistent-vectors"

    first_tool = QualitativeAnalysisTool(
        transcript_dir=tmp_path / "raw",
        embedding_model="test-model",
        embedding_cache_dir=tmp_path / "models",
        screener_url="https://example.test",
        vector_store_dir=store_dir,
    )
    first_tool._index()
    initial_count = embeddings.document_count
    assert initial_count > 0

    reopened_tool = QualitativeAnalysisTool(
        transcript_dir=tmp_path / "raw",
        embedding_model="test-model",
        embedding_cache_dir=tmp_path / "models",
        screener_url="https://example.test",
        vector_store_dir=store_dir,
    )
    result = reopened_tool.search("What did management say about AI?")

    assert embeddings.document_count == initial_count
    assert result["passages"][0]["source_id"] == "tcs_transcript_202610:p1"
