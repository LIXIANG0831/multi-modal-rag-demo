"""
基于 ChromaDB PersistentClient 的向量存储封装。

设计思路：
- 自己预计算 embedding（而非依赖 Chroma 的 embedding_function），
  因为 BGE-VL-base 文本和图像的编码路径不同。
- 存入 ChromaDB 时使用预计算的 embedding，查询时也传入外部 embedding。
"""

import logging
import os
import warnings
from typing import Dict, List, Optional

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
import numpy as np
from chromadb.api.types import IncludeEnum

# 抑制 chromadb telemetry 与 posthog 版本不兼容导致的日志噪音
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)


class ChromaImageStore:
    """ChromaDB 图像向量存储.

    Usage::

        store = ChromaImageStore(persist_dir="./chroma_db")
        store.add_images(embeddings, image_paths, metadatas)
        results = store.query_by_embedding(query_emb, n_results=5)
    """

    COLLECTION_NAME = "images"

    def __init__(
        self,
        persist_dir: str = "./chroma_db",
    ):
        """
        Args:
            persist_dir: ChromaDB 持久化目录路径.
        """
        self.persist_dir = os.path.abspath(persist_dir)
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self._collection: Optional[chromadb.Collection] = None

    # ----------------------------------------------------------------
    # Collection 管理
    # ----------------------------------------------------------------

    def _get_collection(self, recreate: bool = False) -> chromadb.Collection:
        """获取或创建 collection.

        不设置 embedding_function——我们自行预计算 embedding.
        """
        if recreate and self._collection is not None:
            self.delete_collection()
            self._collection = None

        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"description": "Multi-modal RAG image store"},
            )
        return self._collection

    def delete_collection(self) -> None:
        """删除 collection（清空所有数据）."""
        try:
            self.client.delete_collection(self.COLLECTION_NAME)
        except Exception:
            pass
        self._collection = None

    def collection_count(self) -> int:
        """返回 collection 中的文档数量."""
        return self._get_collection().count()

    # ----------------------------------------------------------------
    # 数据操作
    # ----------------------------------------------------------------

    def add_images(
        self,
        embeddings: np.ndarray,
        paths: List[str],
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
    ) -> List[str]:
        """添加图像向量到存储.

        Args:
            embeddings: shape (n, 512) 的归一化向量.
            paths: 图像文件路径列表.
            metadatas: 额外元数据列表（可选）.
            ids: 文档 ID 列表（可选，默认使用 paths 的 hash）.

        Returns:
            实际使用的 ids 列表.
        """
        if ids is None:
            import hashlib
            ids = [hashlib.md5(p.encode()).hexdigest() for p in paths]

        if metadatas is None:
            metadatas = [{"path": p} for p in paths]
        else:
            # 确保 path 字段存在
            for i, p in enumerate(paths):
                metadatas[i].setdefault("path", p)

        collection = self._get_collection()
        collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
            documents=[os.path.basename(p) for p in paths],
        )
        return ids

    def upsert_images(
        self,
        embeddings: np.ndarray,
        paths: List[str],
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
    ) -> List[str]:
        """添加或更新图像向量 (幂等)."""
        if ids is None:
            import hashlib
            ids = [hashlib.md5(p.encode()).hexdigest() for p in paths]

        if metadatas is None:
            metadatas = [{"path": p} for p in paths]
        else:
            for i, p in enumerate(paths):
                metadatas[i].setdefault("path", p)

        collection = self._get_collection()
        collection.upsert(
            ids=ids,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
            documents=[os.path.basename(p) for p in paths],
        )
        return ids

    def query_by_embedding(
        self,
        query_embedding: np.ndarray,
        n_results: int = 5,
    ) -> Dict:
        """按向量查询最相似的结果.

        Args:
            query_embedding: shape (1, 512) 或 (512,) 的查询向量.
            n_results: 返回结果数量.

        Returns:
            包含 ids, distances, metadatas, documents 的字典.
        """
        emb = query_embedding
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)

        collection = self._get_collection()
        return collection.query(
            query_embeddings=emb.tolist(),
            n_results=n_results,
            include=[IncludeEnum.metadatas, IncludeEnum.documents, IncludeEnum.distances],
        )
