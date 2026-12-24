#!/usr/bin/env python3
"""下载知序本地版使用的中文 Embedding 模型。

模型来自 Hugging Face 的 Xenova/bge-small-zh-v1.5，只下载 INT8 ONNX
推理所需的 4 个文件。脚本仅使用 Python 标准库，可在安装项目依赖前运行。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ID = "Xenova/bge-small-zh-v1.5"
FILES: dict[str, tuple[str, int]] = {
    # 本地文件名: (仓库内路径, 最小合理字节数)
    "model_quantized.onnx": ("onnx/model_quantized.onnx", 20_000_000),
    "tokenizer.json": ("tokenizer.json", 300_000),
    "config.json": ("config.json", 300),
    "tokenizer_config.json": ("tokenizer_config.json", 100),
}


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{size} B"


def is_valid(path: Path, minimum: int) -> bool:
    return path.is_file() and path.stat().st_size >= minimum


def download(url: str, destination: Path, minimum: int) -> None:
    part = destination.with_suffix(destination.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "zhixu-rag-local/model-downloader"},
            )
            with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as output:
                total = int(response.headers.get("Content-Length") or 0)
                done = 0
                last_report = 0
                while True:
                    chunk = response.read(1024 * 256)
                    if not chunk:
                        break
                    output.write(chunk)
                    done += len(chunk)
                    if done - last_report >= 2 * 1024 * 1024:
                        suffix = f" / {human_size(total)}" if total else ""
                        print(f"  已下载 {human_size(done)}{suffix}", flush=True)
                        last_report = done
            if not is_valid(part, minimum):
                size = part.stat().st_size if part.exists() else 0
                raise RuntimeError(f"文件大小异常（{human_size(size)}），可能下载不完整")
            part.replace(destination)
            return
        except Exception as exc:  # 网络错误统一转成中文提示
            last_error = exc
            part.unlink(missing_ok=True)
            if attempt < 3:
                print(f"  第 {attempt} 次下载失败，{attempt * 2} 秒后重试：{exc}")
                time.sleep(attempt * 2)
    raise RuntimeError(str(last_error) if last_error else "未知网络错误")


def main() -> int:
    parser = argparse.ArgumentParser(description="下载 bge-small-zh-v1.5 INT8 ONNX 模型")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models" / "bge-small-zh-v1.5",
        help="模型保存目录（默认：项目根目录/models/bge-small-zh-v1.5）",
    )
    parser.add_argument("--force", action="store_true", help="即使文件已存在也重新下载")
    args = parser.parse_args()

    endpoint = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    output: Path = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    print(f"模型目录：{output}")
    try:
        for filename, (repo_path, minimum) in FILES.items():
            destination = output / filename
            if not args.force and is_valid(destination, minimum):
                print(f"✓ {filename} 已存在（{human_size(destination.stat().st_size)}），跳过")
                continue
            url = f"{endpoint}/{REPO_ID}/resolve/main/{repo_path}?download=true"
            print(f"正在下载 {filename} …")
            download(url, destination, minimum)
            print(f"✓ {filename} 下载完成（{human_size(destination.stat().st_size)}）")
    except Exception as exc:
        print("\n模型下载失败。", file=sys.stderr)
        print(f"原因：{exc}", file=sys.stderr)
        print("请检查网络后重新运行：python scripts/download_model.py", file=sys.stderr)
        print("如果 Hugging Face 访问较慢，可设置镜像后重试，例如：", file=sys.stderr)
        print("  HF_ENDPOINT=https://hf-mirror.com python scripts/download_model.py", file=sys.stderr)
        print(f"也可以手动把 4 个文件放入：{output}", file=sys.stderr)
        return 1

    missing = [name for name, (_, minimum) in FILES.items() if not is_valid(output / name, minimum)]
    if missing:
        print(f"模型文件不完整：{', '.join(missing)}", file=sys.stderr)
        return 1
    print("模型准备完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
