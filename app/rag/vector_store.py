import os
from typing import Dict, List, Optional

# 设置 huggingface 镜像源
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


import chromadb
from sentence_transformers import SentenceTransformer


class VectorStore:
    """
    Embedding + Chroma 版本的轻量向量检索器。

    负责：
    1. 接收论文 chunks
    2. 生成 embedding
    3. 存入 Chroma
    4. 根据用户问题检索相关 chunks
    """

    def __init__(
        self,
        collection_name: str = "paper_chunks",
        embedding_model: Optional[SentenceTransformer] = None,
    ):
        print("正在加载 embedding 模型... (第一次需要下载，之后会缓存)")
        self.embedding_model = embedding_model or SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

        self.client = chromadb.Client()

        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_items(self, items):
        if not items:
            return 
        
        documents = [item["text"] for item in items]
        metadatas = [{"page_number": item["page_number"]} for item in items]
        ids = [
            item.get("chunk_id", f"chunk_{item['page_number']}_{i}")
            for i, item in enumerate(items)
        ]

        embeddings = self.embedding_model.encode(documents)

        self.collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        if not query or top_k <= 0:
            return []

        collection_size = self.collection.count()
        if collection_size == 0:
            return []

        query_embedding = self.embedding_model.encode([query])[0]

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, collection_size),
            include=["documents", "metadatas", "distances"],
        )

        sources = []
        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for rank, (chunk_id, doc, meta, distance) in enumerate(
            zip(ids, documents, metadatas, distances),
            start=1,
        ):
            sources.append({
                "chunk_id": chunk_id,
                "page_number": meta["page_number"],
                "text": doc,
                "retriever": "dense",
                "rank": rank,
                "raw_score": float(distance),
                "dense_distance": float(distance),
            })

        return sources
