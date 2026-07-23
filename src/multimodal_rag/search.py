"""
多模态 RAG 搜索 API.

提供两个核心方法:
- index_images():     将图像目录索引入库
- search_by_text():   文搜图 — 用自然语言描述查找图像
- search_by_image():  图搜图 — 用一张图像查找相似图像
"""

import os
from typing import Dict, List, Optional

import numpy as np

from .chroma_store import ChromaImageStore
from .embedder import BGEEmbedder


class MultiModalSearcher:
    """多模态搜索器.

    Usage::

        searcher = MultiModalSearcher(
            model_path="/path/to/BGE-VL-base",
            persist_dir="./chroma_db",
        )

        # 1. 索引图像
        searcher.index_images("/path/to/images")

        # 2. 文搜图
        results = searcher.search_by_text("一只猫坐在沙发上")

        # 3. 图搜图
        results = searcher.search_by_image("/path/to/query.jpg")
    """

    def __init__(
        self,
        model_path: str,
        persist_dir: str = "./chroma_db",
        device: str = "cpu",
    ):
        """
        Args:
            model_path: BGE-VL-base 模型目录路径.
            persist_dir: ChromaDB 持久化目录.
            device: 推理设备.
        """
        self.model_path = model_path
        self.embedder = BGEEmbedder(model_path, device=device).load()
        self.store = ChromaImageStore(persist_dir=persist_dir)

    # ----------------------------------------------------------------
    # 索引
    # ----------------------------------------------------------------

    def index_images(
        self,
        image_dir: str,
        extensions: tuple = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"),
        batch_size: int = 8,
        show_progress: bool = True,
    ) -> int:
        """将目录中的图像全部索引到向量库.

        Args:
            image_dir: 图像目录路径.
            extensions: 要索引的文件扩展名.
            batch_size: 编码批大小.
            show_progress: 是否显示进度条.

        Returns:
            已索引的图像数量.
        """
        # 收集图像路径
        image_paths = []
        for fname in sorted(os.listdir(image_dir)):
            if fname.lower().endswith(extensions):
                image_paths.append(os.path.join(image_dir, fname))

        if not image_paths:
            print(f"[index_images] 没有在 {image_dir} 下找到图像文件")
            return 0

        # 分批编码并存入
        total = len(image_paths)
        for i in range(0, total, batch_size):
            batch_paths = image_paths[i: i + batch_size]
            embeddings = self.embedder.encode_image(
                batch_paths,
                batch_size=batch_size,
                show_progress=False,
            )
            self.store.upsert_images(embeddings, batch_paths)
            if show_progress:
                print(f"[index_images] {min(i + batch_size, total)}/{total}")

        print(f"[index_images] 完成: 共索引 {total} 张图像")
        return total

    # ----------------------------------------------------------------
    # 搜索
    # ----------------------------------------------------------------

    def search_by_text(
        self,
        query: str,
        n_results: int = 5,
    ) -> List[Dict]:
        """文搜图: 用自然语言描述查找最匹配的图像.

        Args:
            query: 查询文本，如 "一只猫坐在沙发上".
            n_results: 返回结果数量.

        Returns:
            结果列表，每个元素为::

                {
                    "path": str,        # 图像路径
                    "filename": str,     # 文件名
                    "distance": float,   # 距离（越小越相似）
                    "similarity": float, # 相似度（越大越相似）
                    ...metadata...
                }
        """
        q_emb = self.embedder.encode_text([query])
        raw = self.store.query_by_embedding(q_emb, n_results=n_results)
        return self._format_results(raw)

    def search_by_image(
        self,
        image_path: str,
        n_results: int = 5,
    ) -> List[Dict]:
        """图搜图: 用一张图像查找最相似的图像.

        Args:
            image_path: 查询图像路径.
            n_results: 返回结果数量.

        Returns:
            结果列表，格式同 search_by_text.
        """
        q_emb = self.embedder.encode_image([image_path])
        raw = self.store.query_by_embedding(q_emb, n_results=n_results)
        return self._format_results(raw)

    def search_by_text_and_image(
        self,
        query_text: str,
        query_image_path: str,
        n_results: int = 5,
    ) -> List[Dict]:
        """图+文联合搜索: 用文字描述 + 参考图像查找最匹配的图像.

        BGE-VL-base 的 (image, text) 模态将文本和图像投影到同一空间后相加，
        实现"找与这张图类似且符合文字描述的图像"。

        Args:
            query_text: 查询文本.
            query_image_path: 参考图像路径.
            n_results: 返回结果数量.

        Returns:
            结果列表，格式同 search_by_text.
        """
        q_emb = self.embedder.encode_text_and_image(
            [query_text], [query_image_path]
        )
        raw = self.store.query_by_embedding(q_emb, n_results=n_results)
        return self._format_results(raw)

    # ----------------------------------------------------------------
    # 辅助
    # ----------------------------------------------------------------

    def _format_results(self, raw: Dict) -> List[Dict]:
        """将 ChromaDB 查询结果格式化为更友好的结构."""
        results = []
        ids_list = raw.get("ids", [[]])[0]
        distances_list = raw.get("distances", [[]])[0]
        metadatas_list = raw.get("metadatas", [[]])[0]
        docs_list = raw.get("documents", [[]])[0]

        for i, doc_id in enumerate(ids_list):
            distance = distances_list[i] if i < len(distances_list) else None
            meta = metadatas_list[i] if i < len(metadatas_list) else {}
            filename = docs_list[i] if i < len(docs_list) else ""

            results.append({
                "id": doc_id,
                "path": meta.get("path", ""),
                "filename": filename,
                "distance": round(distance, 6) if distance is not None else None,
                # cosine distance ∈ [0, 2]，相似度 = 1 - distance/2
                "similarity": round(1 - distance / 2, 6) if distance is not None else None,
                **{k: v for k, v in meta.items() if k != "path"},
            })

        return results

    def print_results(self, results: List[Dict]) -> None:
        """美观地打印搜索结果."""
        print(f"\n{'='*70}")
        print(f"{'排名':<5} {'相似度':<10} {'文件名':<40} {'距离':<10}")
        print(f"{'-'*70}")
        for i, r in enumerate(results, 1):
            sim = f"{r['similarity']:.4f}" if r['similarity'] is not None else "N/A"
            dist = f"{r['distance']:.4f}" if r['distance'] is not None else "N/A"
            fname = r.get('filename', r['path'])[:40]
            print(f"{i:<5} {sim:<10} {fname:<40} {dist:<10}")
        print(f"{'='*70}\n")

    @property
    def indexed_count(self) -> int:
        """已索引的图像数量."""
        return self.store.collection_count()
