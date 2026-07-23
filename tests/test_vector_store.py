from app.rag.vector_store import VectorStore


class FakeEmbeddingModel:
    def encode(self, texts):
        assert texts == ["query"]
        return [[0.1, 0.2]]


class FakeCollection:
    def __init__(self):
        self.requested_n_results = None

    def count(self):
        return 2

    def query(self, query_embeddings, n_results, include):
        self.requested_n_results = n_results
        assert query_embeddings == [0.1, 0.2]
        assert include == ["documents", "metadatas", "distances"]
        return {
            "ids": [["chunk-1", "chunk-2"]],
            "documents": [["first", "second"]],
            "metadatas": [[{"page_number": 1}, {"page_number": 2}]],
            "distances": [[0.1, 0.4]],
        }


def test_dense_search_returns_ids_distances_and_caps_top_k():
    store = VectorStore.__new__(VectorStore)
    store.embedding_model = FakeEmbeddingModel()
    store.collection = FakeCollection()

    results = store.search("query", top_k=20)

    assert store.collection.requested_n_results == 2
    assert results[0] == {
        "chunk_id": "chunk-1",
        "page_number": 1,
        "text": "first",
        "retriever": "dense",
        "rank": 1,
        "raw_score": 0.1,
        "dense_distance": 0.1,
    }


def test_dense_search_returns_empty_for_invalid_input_or_empty_collection():
    store = VectorStore.__new__(VectorStore)
    store.embedding_model = FakeEmbeddingModel()
    store.collection = FakeCollection()

    assert store.search("", top_k=3) == []
    assert store.search("query", top_k=0) == []

    store.collection.count = lambda: 0
    assert store.search("query", top_k=3) == []
