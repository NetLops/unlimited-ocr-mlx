"""Download Unlimited-OCR model using aria2c for fast parallel downloads."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


REPO_ID = "baidu/Unlimited-OCR"
MIRROR_URL = "https://hf-mirror.com"

FILES_TO_DOWNLOAD = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "processor_config.json",
    "model-00001-of-000001.safetensors",
    "model.safetensors.index.json",
    "modeling_unlimitedocr.py",
    "modeling_deepseekv2.py",
    "deepencoder.py",
    "configuration_deepseek_v2.py",
    "conversation.py",
]


def download_aria2c(url: str, output_dir: Path, filename: str, connections: int = 16) -> bool:
    """Download a file using aria2c with multiple connections."""
    output_path = output_dir / filename
    if output_path.exists() and output_path.stat().st_size > 100:
        # Check if it's a complete download (skip small/partial files for non-safetensors)
        if "safetensors" not in filename:
            print(f"  Skip (exists): {filename}")
            return True

    cmd = [
        "aria2c",
        "--max-connection-per-server", str(connections),
        "--split", str(connections),
        "--min-split-size", "1M",
        "--max-concurrent-downloads", "5",
        "--continue=true",
        "--auto-file-renaming=false",
        "--dir", str(output_dir),
        "--out", filename,
        "--console-log-level=warn",
        "--summary-interval=5",
        url,
    ]

    print(f"  Downloading: {filename} (x{connections} connections)")
    result = subprocess.run(cmd)
    return result.returncode == 0


def download_curl(url: str, output_dir: Path, filename: str) -> bool:
    """Fallback: download using curl."""
    output_path = output_dir / filename
    if output_path.exists() and output_path.stat().st_size > 100:
        if "safetensors" not in filename:
            print(f"  Skip (exists): {filename}")
            return True

    cmd = ["curl", "-L", "-C", "-", "--connect-timeout", "30",
           "-o", str(output_path), url]
    print(f"  Downloading: {filename} (curl fallback)")
    result = subprocess.run(cmd)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="Download Unlimited-OCR model")
    parser.add_argument("--output-dir", type=str, default="./model_hf")
    parser.add_argument("--base-url", type=str, default=MIRROR_URL)
    parser.add_argument("--connections", type=int, default=16,
                        help="Number of connections per file (default: 16)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_url = f"{args.base_url}/{REPO_ID}/resolve/main"

    # Check for aria2c
    has_aria2c = subprocess.run(["which", "aria2c"], capture_output=True).returncode == 0

    print(f"Downloading {REPO_ID}")
    print(f"Mirror: {args.base_url}")
    print(f"Output: {output_dir}")
    print(f"Method: {'aria2c (x' + str(args.connections) + ')' if has_aria2c else 'curl'}")
    print(f"Files: {len(FILES_TO_DOWNLOAD)}")
    print()

    failed = []
    for filename in FILES_TO_DOWNLOAD:
        url = f"{base_url}/{filename}"

        if has_aria2c:
            ok = download_aria2c(url, output_dir, filename, args.connections)
        else:
            ok = download_curl(url, output_dir, filename)

        if not ok:
            failed.append(filename)
            print(f"  FAILED: {filename}")

    print()
    if failed:
        print(f"Failed to download {len(failed)} file(s):")
        for f in failed:
            print(f"  - {f}")
        sys.exit(1)
    else:
        total_size = sum((output_dir / f).stat().st_size for f in FILES_TO_DOWNLOAD if (output_dir / f).exists())
        print(f"Done! {len(FILES_TO_DOWNLOAD)} files, {total_size / 1024**3:.2f} GB")
        print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()
