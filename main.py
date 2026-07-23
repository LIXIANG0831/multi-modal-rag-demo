"""
多模态 RAG 主入口 — 文搜图 & 图搜图.

Usage:
    uv run python main.py /path/to/images
    uv run python main.py --image-dir /path/to/images
    IMAGE_DIR=/path/to/images uv run python main.py
"""

import argparse
import base64
import io
import os
import subprocess
from typing import Dict, List

from PIL import Image

from multimodal_rag import MultiModalSearcher

# ----------------------------------------------------------------
# 默认配置 (可通过命令行参数或环境变量覆盖)
# ----------------------------------------------------------------
DEFAULT_MODEL_PATH = "/Users/lixiang/Documents/Test/Model/BAAI/BGE-VL-base"
DEFAULT_IMAGE_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_images")
DEFAULT_PERSIST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")

MODEL_PATH = ""
PERSIST_DIR = ""
IMAGE_DIR = ""

# 全局搜索器实例（lazy init）
_searcher: MultiModalSearcher | None = None
_last_results: List[Dict] = []   # 最近一次搜索结果，供 open 命令使用


def _get_searcher() -> MultiModalSearcher:
    global _searcher
    if _searcher is None:
        _searcher = MultiModalSearcher(
            model_path=MODEL_PATH,
            persist_dir=PERSIST_DIR,
            device="cpu",
        )
    return _searcher


# ----------------------------------------------------------------
# 终端内联图片
# ----------------------------------------------------------------

def _supports_inline_images() -> bool:
    """检测当前终端是否支持内联图片协议."""
    term = os.environ.get("TERM_PROGRAM", "").lower()
    return term in ("iterm.app", "wezterm", "ghostty", "hyper", "vscode")


def _kitty_image(filepath: str, width_px: int = 200) -> str:
    """生成 Kitty graphics protocol 内联图片转义序列.

    Ghostty / Kitty / WezTerm 原生支持此协议.
    单次传输上限 4096 字节, 超出自动分块.
    """
    img = Image.open(filepath).convert("RGB")
    ratio = width_px / img.width
    height_px = int(img.height * ratio)
    # 用 NEAREST 并转调色板模式减小体积
    img = img.resize((width_px, height_px), Image.NEAREST).quantize(colors=128)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    data = base64.b64encode(buf.getvalue()).decode()

    # 第一个 chunk 携带协议参数, 后续 chunk 只需 m=1/m=0
    header = f"\x1b_Ga=T,f=100,s={width_px},v={height_px},m=1;"
    cont_header = "\x1b_Gm=1;"
    last_header = "\x1b_Gm=0;"
    trailer = "\x1b\\"

    max_data_per_chunk = 4000  # 留出 header+trailer 空间
    chunks = [data[i:i + max_data_per_chunk] for i in range(0, len(data), max_data_per_chunk)]

    if len(chunks) == 1:
        return f"\x1b_Ga=T,f=100,s={width_px},v={height_px};{data}{trailer}"

    parts = [
        f"{header}{chunks[0]}{trailer}",
    ]
    for chunk in chunks[1:-1]:
        parts.append(f"{cont_header}{chunk}{trailer}")
    parts.append(f"{last_header}{chunks[-1]}{trailer}")

    return "".join(parts)


def _open_image(filepath: str) -> None:
    """用系统默认应用打开图片."""
    subprocess.run(["open", filepath])


# ----------------------------------------------------------------
# Public API
# ----------------------------------------------------------------

def search_by_text(query: str, n_results: int = 5) -> List[Dict]:
    """文搜图: 用自然语言描述查找图像."""
    return _get_searcher().search_by_text(query, n_results=n_results)


def search_by_image(image_path: str, n_results: int = 5) -> List[Dict]:
    """图搜图: 用一张图像查找相似图像."""
    return _get_searcher().search_by_image(image_path, n_results=n_results)


def search_by_text_and_image(query_text: str, query_image_path: str, n_results: int = 5) -> List[Dict]:
    """图+文联合搜索: 文字描述 + 参考图像."""
    return _get_searcher().search_by_text_and_image(query_text, query_image_path, n_results=n_results)


# ----------------------------------------------------------------
# Main
# ----------------------------------------------------------------

def main():
    """初始化模型并对 test_images 目录下的图像做嵌入索引，进入交互式命令行."""
    global _last_results
    searcher = _get_searcher()

    print(f"模型已加载, embedding 维度: {searcher.embedder.dim}")
    print(f"向量库路径: {PERSIST_DIR}")
    print(f"图像目录: {IMAGE_DIR}")

    show_images = _supports_inline_images()

    # ---- 索引图像 ----
    if not os.path.isdir(IMAGE_DIR):
        os.makedirs(IMAGE_DIR, exist_ok=True)
        print(f"已创建 {IMAGE_DIR}，请放入图像后重新运行")
        return

    # 清空旧数据，避免不同目录的 embedding 混在一起
    if searcher.indexed_count > 0:
        print(f"清空旧索引 ({searcher.indexed_count} 条)...")
        searcher.store.delete_collection()

    n = searcher.index_images(IMAGE_DIR)
    if n == 0:
        print(f"{IMAGE_DIR} 下没有图像文件")
        return

    print(f"\n已索引 {n} 张图像. 输入 /help 查看命令, /quit 退出.\n")
    if not show_images:
        print("(当前终端不支持内联图片, 可使用 /open <N> 在系统查看器中打开)\n")

    # ---- 交互式循环 ----
    while True:
        try:
            cmd = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not cmd:
            continue

        if not cmd.startswith("/"):
            print(f"  命令需以 '/' 开头，输入 /help 查看帮助")
            continue

        parts = cmd[1:].split(maxsplit=1)
        action = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        if action in ("quit", "exit", "q"):
            print("Bye.")
            break

        elif action == "help":
            _print_help(show_images)

        elif action == "count":
            print(f"  已索引: {searcher.indexed_count} 张图像")

        elif action == "list":
            collection = searcher.store._get_collection()
            data = collection.get(include=["metadatas"])
            metadatas = data.get("metadatas", [])
            print(f"  已索引 {len(metadatas)} 张图像:")
            for i, m in enumerate(metadatas, 1):
                print(f"    {i}. {m.get('path', '?')}")

        elif action == "text":
            if not arg:
                print("  用法: /text <查询描述>")
            else:
                _last_results = search_by_text(arg)
                _print_results(_last_results, show_images)

        elif action == "image":
            if not arg:
                print("  用法: /image <图像路径>")
            elif not os.path.exists(arg):
                print(f"  文件不存在: {arg}")
            else:
                _last_results = search_by_image(arg)
                _print_results(_last_results, show_images)

        elif action == "mix":
            # /mix <文本> <图像路径>
            mix_parts = arg.split(maxsplit=1)
            if len(mix_parts) < 2:
                print("  用法: /mix <查询描述> <图像路径>")
            elif not os.path.exists(mix_parts[1]):
                print(f"  文件不存在: {mix_parts[1]}")
            else:
                _last_results = search_by_text_and_image(mix_parts[0], mix_parts[1])
                _print_results(_last_results, show_images)

        elif action == "open":
            _handle_open(arg)

        else:
            print(f"  未知命令: '/{action}' (输入 /help 查看帮助)")


# ----------------------------------------------------------------
# 辅助
# ----------------------------------------------------------------

def _handle_open(arg: str) -> None:
    """open 命令: open 3 打开第3个结果, open . 打开全部前5个."""
    global _last_results
    if not _last_results:
        print("  还没有搜索结果，先执行 /text 或 /image 搜索")
        return

    try:
        idx = int(arg)
    except ValueError:
        print("  用法: /open <序号>  例如 /open 1")
        return

    if idx < 1 or idx > len(_last_results):
        print(f"  序号超出范围 (1-{len(_last_results)})")
        return

    path = _last_results[idx - 1].get("path", "")
    if path and os.path.exists(path):
        _open_image(path)
        print(f"  已打开: {os.path.basename(path)}")
    else:
        print(f"  文件不存在: {path}")


def _print_help(show_images: bool) -> None:
    extra = ""
    if show_images:
        extra = "  /open <N>         在系统查看器中打开第N个结果\n"
    print(f"""
  /text <query>        文搜图 — 用自然语言搜索图像
  /image <path>        图搜图 — 用图像搜索相似图像
  /mix <query> <path>  图+文联合搜索 — 参考图 + 文字描述
  /list                列出已索引的图像
  /count               显示已索引数量
{extra}  /help                显示此帮助
  /quit | /exit        退出
""")


def _print_results(results: List[Dict], show_images: bool) -> None:
    """打印结果表格，可选内联缩略图."""
    print(f"\n{'='*70}")
    print(f"{'排名':<5} {'相似度':<10} {'文件名':<40} {'距离':<10}")
    print(f"{'-'*70}")
    for i, r in enumerate(results, 1):
        sim = f"{r['similarity']:.4f}" if r.get("similarity") is not None else "N/A"
        dist = f"{r['distance']:.4f}" if r.get("distance") is not None else "N/A"
        fname = r.get("filename", r["path"])[:40]
        print(f"{i:<5} {sim:<10} {fname:<40} {dist:<10}")
    print(f"{'='*70}")

    if show_images:
        print()
        for i, r in enumerate(results[:5], 1):
            path = r.get("path", "")
            if path and os.path.exists(path):
                print(f"  [{i}] {r.get('filename', path)}")
                print(_kitty_image(path, width_px=180))
                print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="多模态 RAG — 文搜图 & 图搜图")
    parser.add_argument(
        "image_dir", nargs="?", default=None,
        help="要索引的图像目录")
    parser.add_argument(
        "--image-dir", "-i", dest="image_dir_opt", default=None,
        help="要索引的图像目录 (可用环境变量 IMAGE_DIR)")
    parser.add_argument(
        "--model-path", "-m", dest="model_path", default=None,
        help=f"BGE-VL-base 模型路径 (默认: {DEFAULT_MODEL_PATH})")
    parser.add_argument(
        "--persist-dir", "-p", dest="persist_dir", default=None,
        help=f"ChromaDB 持久化目录 (默认: {DEFAULT_PERSIST_DIR})")
    args = parser.parse_args()

    MODEL_PATH = args.model_path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
    PERSIST_DIR = args.persist_dir or os.environ.get("PERSIST_DIR", DEFAULT_PERSIST_DIR)
    IMAGE_DIR  = args.image_dir or args.image_dir_opt or os.environ.get("IMAGE_DIR", DEFAULT_IMAGE_DIR)

    main()
