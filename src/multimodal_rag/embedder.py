"""
BGE-VL-base 嵌入模型封装。

BGE-VL-base 是 CLIP 架构的多模态模型，支持:
- text: 文本编码
- image: 图像编码
- (image, text): 多模态融合编码

所有编码输出到统一的 512 维向量空间，可直接做相似度计算。
"""

import os
import warnings
from typing import List, Union

import numpy as np
from PIL import Image

warnings.filterwarnings(
    "ignore",
    message="Loading custom module.*without.*trust_remote_code",
    category=FutureWarning,
)

from sentence_transformers import SentenceTransformer


class BGEEmbedder:
    """BGE-VL-base embedding model wrapper.

    Usage::

        embedder = BGEEmbedder("/path/to/BGE-VL-base").load()
        text_emb = embedder.encode_text(["a cat on a couch"])
        image_emb = embedder.encode_image(["photo.jpg"])
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
    ):
        """
        Args:
            model_path: 本地 BGE-VL-base 模型目录路径.
            device: "cpu", "cuda", 或 "mps".
        """
        self.model_path = model_path
        self.device = device
        self.model: Union[SentenceTransformer, None] = None

    def load(self) -> "BGEEmbedder":
        """加载模型，返回 self 以便链式调用."""
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        self.model = SentenceTransformer(
            self.model_path,
            device=self.device,
            trust_remote_code=False,
            model_kwargs={"torch_dtype": "auto"},
        )
        return self

    @property
    def dim(self) -> int:
        """Embedding 维度 (512)."""
        if self.model is None:
            self.load()
        try:
            return self.model.get_embedding_dimension()
        except AttributeError:
            return self.model.get_sentence_embedding_dimension()  # type: ignore[attr-defined]

    def encode_text(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> np.ndarray:
        """将文本编码为 embedding 向量.

        Args:
            texts: 文本列表.
            batch_size: 批大小.
            show_progress: 是否显示进度条.

        Returns:
            shape (len(texts), 512) 的归一化向量.
        """
        if self.model is None:
            self.load()
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
        )

    def encode_image(
        self,
        images: Union[List[str], List[Image.Image]],
        batch_size: int = 8,
        show_progress: bool = False,
    ) -> np.ndarray:
        """将图像编码为 embedding 向量.

        Args:
            images: 图像路径列表或 PIL.Image 列表.
            batch_size: 批大小.
            show_progress: 是否显示进度条.

        Returns:
            shape (len(images), 512) 的归一化向量.
        """
        if self.model is None:
            self.load()

        if images and isinstance(images[0], str):
            pil_images = [Image.open(p).convert("RGB") for p in images]
        else:
            pil_images = images

        return self.model.encode(
            pil_images,  # type: ignore[arg-type]
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
        )

    def encode_text_and_image(
        self,
        texts: List[str],
        images: Union[List[str], List[Image.Image]],
        batch_size: int = 8,
        show_progress: bool = False,
    ) -> np.ndarray:
        """文本+图像联合编码.

        BGE-VL-base 的 (image, text) 模态会分别提取文本和图像特征，
        将两者投影到同一空间后相加并归一化。
        适用于"找与这张图类似且符合文字描述的图像"。

        Args:
            texts: 文本列表, len 需与 images 一致.
            images: 图像路径列表或 PIL.Image 列表.
            batch_size: 批大小.
            show_progress: 是否显示进度条.

        Returns:
            shape (len(texts), 512) 的归一化联合向量.
        """
        if self.model is None:
            self.load()

        if images and isinstance(images[0], str):
            pil_images = [Image.open(p).convert("RGB") for p in images]
        else:
            pil_images = images

        # 分别编码后相加再归一化, 等价于模型的 (image, text) 模态
        text_emb = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
        )
        image_emb = self.model.encode(
            pil_images,  # type: ignore[arg-type]
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
        )
        combined = text_emb + image_emb
        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        return combined / norms
