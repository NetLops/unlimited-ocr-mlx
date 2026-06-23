#!/usr/bin/env python3
"""Benchmark MLX Unlimited-OCR on real, complex scientific-paper pages.

Downloads a fixed set of open arXiv PDFs, renders selected pages, then loads the
MLX model once and runs high-precision crop/gundam OCR over every rendered page.
Outputs per-page OCR text, source/reference text, metrics, and a review.html.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
import shutil
import sys
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import fitz  # PyMuPDF
import mlx.core as mx
from PIL import Image

# Allow running from scripts/ while importing project generate.py.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import generate as mlx_ocr  # noqa: E402


@dataclass(frozen=True)
class Paper:
    key: str
    title: str
    url: str
    pages_1based: tuple[int, ...]


PAPERS: tuple[Paper, ...] = (
    Paper(
        key="attention",
        title="Attention Is All You Need",
        url="https://arxiv.org/pdf/1706.03762",
        pages_1based=(1, 3, 7),
    ),
    Paper(
        key="vit",
        title="An Image is Worth 16x16 Words for Image Recognition at Scale",
        url="https://arxiv.org/pdf/2010.11929",
        pages_1based=(1, 3),
    ),
    Paper(
        key="clip",
        title="Learning Transferable Visual Models From Natural Language Supervision",
        url="https://arxiv.org/pdf/2103.00020",
        pages_1based=(1, 4),
    ),
    Paper(
        key="layoutlmv3",
        title="LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking",
        url="https://arxiv.org/pdf/2204.08387",
        pages_1based=(1, 3),
    ),
    Paper(
        key="cot",
        title="Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
        url="https://arxiv.org/pdf/2201.11903",
        pages_1based=(1, 5),
    ),
    Paper(
        key="llama2",
        title="Llama 2: Open Foundation and Fine-Tuned Chat Models",
        url="https://arxiv.org/pdf/2307.09288",
        pages_1based=(1, 8),
    ),
)


def download(url: str, out: Path, force: bool = False) -> None:
    if out.exists() and out.stat().st_size > 100_000 and not force:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 benchmark_mlx_papers"})
    tmp = out.with_suffix(out.suffix + ".tmp")
    print(f"Downloading {url} -> {out}")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as f:
        shutil.copyfileobj(resp, f)
    tmp.replace(out)


def render_samples(work_dir: Path, dpi: int, force: bool = False, limit: int | None = None) -> list[dict]:
    pdf_dir = work_dir / "pdfs"
    sample_dir = work_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    samples: list[dict] = []
    for paper in PAPERS:
        pdf_path = pdf_dir / f"{paper.key}.pdf"
        download(paper.url, pdf_path, force=force)
        doc = fitz.open(pdf_path)
        try:
            for page_1based in paper.pages_1based:
                if limit is not None and len(samples) >= limit:
                    return samples
                page_index = page_1based - 1
                if page_index < 0 or page_index >= len(doc):
                    print(f"Skip {paper.key} p{page_1based}: PDF has {len(doc)} pages")
                    continue
                page = doc[page_index]
                sample_id = f"{len(samples)+1:02d}_{paper.key}_p{page_1based:03d}"
                image_path = sample_dir / f"{sample_id}.png"
                ref_path = sample_dir / f"{sample_id}.reference.txt"
                if force or not image_path.exists():
                    pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
                    pix.save(image_path)
                if force or not ref_path.exists():
                    ref_path.write_text(page.get_text("text"), encoding="utf-8")
                with Image.open(image_path) as im:
                    width, height = im.size
                samples.append(
                    {
                        "id": sample_id,
                        "paper_key": paper.key,
                        "title": paper.title,
                        "url": paper.url,
                        "page": page_1based,
                        "pdf_path": str(pdf_path),
                        "image_path": str(image_path),
                        "reference_path": str(ref_path),
                        "width": width,
                        "height": height,
                        "dpi": dpi,
                    }
                )
        finally:
            doc.close()
    return samples


def clean_ocr_text(text: str) -> str:
    text = re.sub(r"<\|det\|>.*?<\|/det\|>", " ", text, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    return text


def word_set(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z][A-Za-z0-9_\-]{3,}", text.lower()))


def rough_word_recall(reference: str, ocr: str) -> float | None:
    ref_words = word_set(reference)
    if not ref_words:
        return None
    ocr_words = word_set(clean_ocr_text(ocr))
    return len(ref_words & ocr_words) / len(ref_words)


def decode_tokens(tokenizer, output_ids: list[int]) -> str:
    output_text = tokenizer.decode(output_ids, skip_special_tokens=False)
    stop_str = "<｜end▁of▁sentence｜>"
    if output_text.endswith(stop_str):
        output_text = output_text[:-len(stop_str)]
    return output_text.strip()


def run_one(model, tokenizer, sample: dict, args, out_dir: Path) -> dict:
    image = Image.open(sample["image_path"]).convert("RGB")

    prep_t0 = time.perf_counter()
    global_tensor, local_tensor, crop_shape = mlx_ocr.prepare_image_tensors(
        image,
        crop_mode=args.crop_mode,
        base_size=args.base_size,
        image_size=args.image_size,
    )
    prep_time = time.perf_counter() - prep_t0

    encode_t0 = time.perf_counter()
    global_embeds = mlx_ocr.encode_images_batched(model, global_tensor, batch_size=1)
    if local_tensor is not None:
        local_embeds = mlx_ocr.encode_images_batched(model, local_tensor, batch_size=args.crop_batch_size)
        image_features = model.prepare_vision_embeds(
            local_embeds,
            crop_shape=crop_shape,
            global_features=global_embeds,
        )
    else:
        image_features = model.prepare_vision_embeds(global_embeds, crop_shape=(1, 1))
    mx.eval(image_features)
    encode_time = time.perf_counter() - encode_t0

    input_tokens, seq_mask = mlx_ocr.build_input_tokens(
        tokenizer,
        args.prompt,
        has_image=True,
        image_size=args.image_size,
        base_size=args.base_size,
        crop_mode=args.crop_mode,
        crop_shape=crop_shape,
    )
    image_token_count = int(sum(seq_mask))
    expected_features = mlx_ocr.expected_image_feature_count(
        image_size=args.image_size,
        base_size=args.base_size,
        crop_mode=args.crop_mode,
        crop_shape=crop_shape,
    )
    if image_features.shape[0] != image_token_count or image_features.shape[0] != expected_features:
        raise ValueError(
            f"{sample['id']} feature/token mismatch: features={image_features.shape[0]}, "
            f"mask={image_token_count}, expected={expected_features}, crop_shape={crop_shape}"
        )

    input_ids = mx.array([input_tokens])
    images_seq_mask = mx.array([seq_mask])

    gen_t0 = time.perf_counter()
    output_ids = mlx_ocr.generate(
        model,
        input_ids,
        image_features,
        images_seq_mask,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        eos_token_id=tokenizer.eos_token_id,
    )
    gen_time = time.perf_counter() - gen_t0
    output_text = decode_tokens(tokenizer, output_ids)

    sample_out = out_dir / sample["id"]
    sample_out.mkdir(parents=True, exist_ok=True)
    (sample_out / "result.md").write_text(output_text, encoding="utf-8")
    shutil.copy2(sample["image_path"], sample_out / "page.png")
    shutil.copy2(sample["reference_path"], sample_out / "reference.txt")

    ref_text = Path(sample["reference_path"]).read_text(encoding="utf-8", errors="replace")
    recall = rough_word_recall(ref_text, output_text)
    generated_tokens = len(output_ids)
    total_time = prep_time + encode_time + gen_time
    return {
        **sample,
        "output_dir": str(sample_out),
        "result_path": str(sample_out / "result.md"),
        "review_image_path": str(sample_out / "page.png"),
        "crop_mode": args.crop_mode,
        "base_size": args.base_size,
        "image_size": args.image_size,
        "crop_shape": list(map(int, crop_shape)),
        "local_crops": 0 if local_tensor is None else int(local_tensor.shape[0]),
        "image_tokens": image_token_count,
        "prompt_tokens_total": len(input_tokens),
        "generated_tokens": generated_tokens,
        "hit_max_tokens": generated_tokens >= args.max_tokens,
        "prep_sec": prep_time,
        "encode_sec": encode_time,
        "generate_sec": gen_time,
        "total_sec": total_time,
        "gen_tok_per_sec": generated_tokens / gen_time if gen_time > 0 else None,
        "rough_word_recall": recall,
        "ocr_chars": len(output_text),
        "reference_chars": len(ref_text),
    }


def write_summary(out_dir: Path, rows: list[dict], args, model_load_sec: float) -> None:
    json_path = out_dir / "summary.json"
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = out_dir / "summary.csv"
    fields = [
        "id", "paper_key", "title", "page", "width", "height", "crop_shape", "local_crops",
        "image_tokens", "prompt_tokens_total", "generated_tokens", "hit_max_tokens",
        "prep_sec", "encode_sec", "generate_sec", "total_sec", "gen_tok_per_sec",
        "rough_word_recall", "ocr_chars", "reference_chars", "url", "result_path",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    total_sec = sum(r["total_sec"] for r in rows)
    total_gen = sum(r["generated_tokens"] for r in rows)
    avg_tps = total_gen / sum(r["generate_sec"] for r in rows) if rows else 0
    avg_total = total_sec / len(rows) if rows else 0
    trunc = sum(1 for r in rows if r["hit_max_tokens"])
    avg_recall_values = [r["rough_word_recall"] for r in rows if r["rough_word_recall"] is not None]
    avg_recall = sum(avg_recall_values) / len(avg_recall_values) if avg_recall_values else None

    md = [
        "# MLX Unlimited-OCR 科研论文复杂页面 Benchmark",
        "",
        f"- Run time: {datetime.now().isoformat(timespec='seconds')}",
        f"- Samples: {len(rows)} real arXiv paper pages",
        f"- Mode: {'crop/gundam' if args.crop_mode else 'base/no-crop'}",
        f"- base_size/image_size: {args.base_size}/{args.image_size}",
        f"- max_tokens: {args.max_tokens}",
        f"- Model load: {model_load_sec:.2f}s",
        f"- OCR total excluding model load: {total_sec:.2f}s; avg/page: {avg_total:.2f}s",
        f"- Generated tokens: {total_gen}; aggregate generation speed: {avg_tps:.2f} tok/s",
        f"- Hit max_tokens/truncated: {trunc}/{len(rows)}",
    ]
    if avg_recall is not None:
        md.append(f"- Rough PDF text-layer word recall: {avg_recall:.1%} (仅作粗略参考，公式/图表/检测标签会影响该值)")
    md += ["", "## Per-page results", "", "| # | Paper/page | Size | Crop | Image tokens | Gen tok | Time | tok/s | Rough recall | Trunc | Result |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for i, r in enumerate(rows, 1):
        recall = "-" if r["rough_word_recall"] is None else f"{r['rough_word_recall']:.1%}"
        rel_result = os.path.relpath(r["result_path"], out_dir)
        md.append(
            f"| {i} | {r['paper_key']} p{r['page']} | {r['width']}x{r['height']} | "
            f"{r['crop_shape']} | {r['image_tokens']} | {r['generated_tokens']} | "
            f"{r['total_sec']:.1f}s | {r['gen_tok_per_sec']:.1f} | {recall} | "
            f"{'Y' if r['hit_max_tokens'] else 'N'} | [{rel_result}]({rel_result}) |"
        )
    md += ["", "## Sources", ""]
    seen = set()
    for r in rows:
        if r["paper_key"] in seen:
            continue
        seen.add(r["paper_key"])
        md.append(f"- {r['title']}: {r['url']}")
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    cards = []
    for i, r in enumerate(rows, 1):
        result = Path(r["result_path"]).read_text(encoding="utf-8", errors="replace")
        reference = Path(r["output_dir"]).joinpath("reference.txt").read_text(encoding="utf-8", errors="replace")
        img_rel = os.path.relpath(Path(r["output_dir"]) / "page.png", out_dir)
        cards.append(f"""
<section class="card">
  <h2>{i}. {html.escape(r['paper_key'])} p{r['page']} — {html.escape(r['title'])}</h2>
  <p class="meta">size={r['width']}x{r['height']} crop={r['crop_shape']} local_crops={r['local_crops']} image_tokens={r['image_tokens']} gen_tokens={r['generated_tokens']} total={r['total_sec']:.1f}s gen={r['gen_tok_per_sec']:.1f} tok/s rough_recall={'' if r['rough_word_recall'] is None else f'{r['rough_word_recall']:.1%}'} truncated={r['hit_max_tokens']}</p>
  <p><a href="{html.escape(r['url'])}">source PDF</a> · <a href="{html.escape(os.path.relpath(r['result_path'], out_dir))}">result.md</a></p>
  <div class="grid">
    <div><h3>Rendered page</h3><a href="{html.escape(img_rel)}"><img src="{html.escape(img_rel)}" loading="lazy"></a></div>
    <div><h3>MLX OCR output</h3><pre>{html.escape(result)}</pre></div>
    <div><h3>PDF text-layer reference</h3><pre>{html.escape(reference[:8000])}</pre></div>
  </div>
</section>
""")

    html_doc = f"""<!doctype html>
<meta charset="utf-8">
<title>MLX OCR Paper Benchmark Review</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 24px; background: #f7f7f8; color: #111; }}
.card {{ background: white; border-radius: 12px; padding: 20px; margin: 0 0 24px; box-shadow: 0 1px 8px #0001; }}
.meta {{ color: #555; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
.grid {{ display: grid; grid-template-columns: minmax(260px, 34%) minmax(340px, 33%) minmax(340px, 33%); gap: 16px; align-items: start; }}
img {{ max-width: 100%; border: 1px solid #ddd; background: #fff; }}
pre {{ white-space: pre-wrap; word-break: break-word; max-height: 780px; overflow: auto; background: #fafafa; border: 1px solid #eee; padding: 12px; border-radius: 8px; font-size: 12px; }}
@media (max-width: 1100px) {{ .grid {{ grid-template-columns: 1fr; }} }}
</style>
<h1>MLX Unlimited-OCR 科研论文复杂页面 Benchmark</h1>
<p>Samples: {len(rows)} · max_tokens={args.max_tokens} · model_load={model_load_sec:.2f}s · total_ocr={total_sec:.2f}s · aggregate_gen={avg_tps:.2f} tok/s</p>
<p><a href="summary.md">summary.md</a> · <a href="summary.csv">summary.csv</a> · <a href="summary.json">summary.json</a></p>
{''.join(cards)}
"""
    (out_dir / "review.html").write_text(html_doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MLX Unlimited-OCR on complex scientific paper pages")
    parser.add_argument("--model-dir", default="./model_mlx")
    parser.add_argument("--tokenizer-dir", default="./model_hf")
    parser.add_argument("--work-dir", default="./benchmark_papers")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--dpi", type=int, default=170)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--force-render", action="store_true")
    parser.add_argument("--prompt", default="<image>document parsing.")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--base-size", type=int, default=1024)
    parser.add_argument("--crop-mode", dest="crop_mode", action="store_true")
    parser.add_argument("--no-crop", dest="crop_mode", action="store_false")
    parser.set_defaults(crop_mode=True)
    parser.add_argument("--crop-batch-size", type=int, default=2)
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    out_dir = Path(args.output_dir) if args.output_dir else work_dir / f"mlx_crop_benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Preparing real paper samples...")
    samples = render_samples(work_dir, dpi=args.dpi, force=args.force_render or args.force_download, limit=args.limit)
    (out_dir / "samples.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Prepared {len(samples)} pages. Output: {out_dir}")

    print("Loading MLX model once...")
    load_t0 = time.perf_counter()
    model, _ = mlx_ocr.load_model(args.model_dir)
    tokenizer = mlx_ocr.load_tokenizer(args.tokenizer_dir)
    model_load_sec = time.perf_counter() - load_t0
    print(f"Model+tokenizer load: {model_load_sec:.2f}s")

    rows: list[dict] = []
    for i, sample in enumerate(samples, 1):
        print("\n" + "=" * 80)
        print(f"[{i}/{len(samples)}] {sample['id']} {sample['title']} page {sample['page']} ({sample['width']}x{sample['height']})")
        row = run_one(model, tokenizer, sample, args, out_dir)
        rows.append(row)
        write_summary(out_dir, rows, args, model_load_sec)
        print(
            f"Done {sample['id']}: total={row['total_sec']:.1f}s, "
            f"encode={row['encode_sec']:.1f}s, gen={row['generate_sec']:.1f}s, "
            f"tokens={row['generated_tokens']}, tps={row['gen_tok_per_sec']:.1f}, "
            f"trunc={row['hit_max_tokens']}, rough_recall={row['rough_word_recall']}"
        )

    write_summary(out_dir, rows, args, model_load_sec)
    print("\nBenchmark complete.")
    print(f"Review HTML: {out_dir / 'review.html'}")
    print(f"Summary:     {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
