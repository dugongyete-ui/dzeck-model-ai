"""
DZECK-1 — Pipeline dataset Bahasa Indonesia.

Sumber utama: dataset terbuka `wikimedia/wikipedia` (config 20231101.id) via
HuggingFace datasets-server — konten Wikipedia Bahasa Indonesia.
Lisensi konten Wikipedia: CC BY-SA (mengizinkan penggunaan dengan atribusi).
Fallback: API resmi MediaWiki id.wikipedia.org (generator=random).

Tahapan:
  1. Unduh artikel (plain text).
  2. Bersihkan teks (buang marker heading, whitespace, artikel terlalu pendek).
  3. Hilangkan duplikasi (judul & hash konten).
  4. Pisahkan train/val PER DOKUMEN (anti data leakage antar split).
  5. Simpan JSONL + metadata (sumber, lisensi, statistik).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from config import PROCESSED_DIR, RAW_DIR, DataConfig, ensure_dirs

UA = "DZECK-1-pretraining/1.0 (research; contact: dzeck-project)"
HF_ROWS = "https://datasets-server.huggingface.co/rows"


def http_get_json(base: str, params: dict, timeout: int = 30) -> dict:
    url = base + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


HEADING_RE = re.compile(r"^=+\s*(.+?)\s*=+\s*$", re.MULTILINE)
URL_RE = re.compile(r"https?://\S+")
MULTI_WS_RE = re.compile(r"[ \t]+")
MULTI_NL_RE = re.compile(r"\n{3,}")


def clean_text(title: str, text: str, cfg: DataConfig) -> str | None:
    """Bersihkan satu artikel. Kembalikan None jika tidak lolos kualitas."""
    text = HEADING_RE.sub(r"\1", text)  # buang marker heading "== X ==" -> "X"
    text = URL_RE.sub(" ", text)  # buang URL
    text = MULTI_WS_RE.sub(" ", text)
    text = MULTI_NL_RE.sub("\n\n", text).strip()
    if len(text) < cfg.min_doc_chars:
        return None
    sentences = text.count(". ") + text.count(".\n")
    if sentences < cfg.min_sentences:
        return None
    lines = [ln for ln in text.splitlines() if ln.strip()]
    bullet = sum(1 for ln in lines if ln.strip().startswith(("*", "#", "-", ";")))
    if lines and bullet / len(lines) > 0.5:
        return None
    return text


def fetch_hf_wikipedia(cfg: DataConfig) -> list[dict]:
    """Sumber utama: wikimedia/wikipedia (20231101.id) via datasets-server."""
    docs: dict[str, dict] = {}
    seen: set[str] = set()
    offset = 0
    n_req = 0
    scanned = 0
    partial = RAW_DIR / "wiki_id_partial.jsonl"
    last_partial = 0
    while len(docs) < cfg.target_docs and n_req < cfg.max_requests:
        try:
            resp = http_get_json(
                HF_ROWS,
                {
                    "dataset": "wikimedia/wikipedia",
                    "config": "20231101.id",
                    "split": "train",
                    "offset": offset,
                    "length": 100,
                },
                timeout=40,
            )
        except Exception as e:
            print(f"[hf] req#{n_req} gagal: {e}; tunggu 5s", flush=True)
            time.sleep(5)
            n_req += 1
            if n_req > 5 and not docs:
                raise  # sumber utama gagal total -> fallback
            continue
        n_req += 1
        rows = resp.get("rows", [])
        if not rows:
            break
        for r in rows:
            row = r.get("row", {})
            title = (row.get("title") or "").strip()
            text = row.get("text") or ""
            scanned += 1
            if not title or not text:
                continue
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if title in docs or h in seen:
                continue
            cleaned = clean_text(title, text, cfg)
            if cleaned is None:
                continue
            docs[title] = {"title": title, "text": cleaned, "chars": len(cleaned)}
            seen.add(h)
        offset += len(rows)
        if len(docs) - last_partial >= 500:
            with partial.open("w", encoding="utf-8") as f:
                for d in docs.values():
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
            last_partial = len(docs)
        if n_req % 10 == 0:
            print(
                f"[hf] req={n_req} scan={scanned} valid={len(docs)}",
                flush=True,
            )
        time.sleep(0.6)
    with partial.open("w", encoding="utf-8") as f:
        for d in docs.values():
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return list(docs.values())


def fetch_wiki_api(cfg: DataConfig) -> list[dict]:
    """Fallback: API resmi MediaWiki (generator=random, backoff 429)."""
    docs: dict[str, dict] = {}
    seen: set[str] = set()
    n_req = 0
    backoff = 0.0
    while len(docs) < cfg.target_docs and n_req < cfg.max_requests:
        params = {
            "action": "query",
            "format": "json",
            "generator": "random",
            "grnnamespace": 0,
            "grnlimit": 10,
            "prop": "extracts",
            "explaintext": 1,
            "exlimit": 10,
            "exintro": 0,
        }
        try:
            resp = http_get_json(cfg.source_url, params)
            backoff = 0.0
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = 15 + min(60, backoff)
                print(f"[wiki-api] 429; tunggu {wait:.0f}s", flush=True)
                time.sleep(wait)
                backoff += 15
                n_req += 1
                continue
            print(f"[wiki-api] req#{n_req} gagal: {e}", flush=True)
            time.sleep(5)
            n_req += 1
            continue
        except Exception as e:
            print(f"[wiki-api] req#{n_req} gagal: {e}", flush=True)
            time.sleep(5)
            n_req += 1
            continue
        n_req += 1
        for page in resp.get("query", {}).get("pages", {}).values():
            title = page.get("title", "")
            text = page.get("extract") or ""
            if not title or not text:
                continue
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if title in docs or h in seen:
                continue
            cleaned = clean_text(title, text, cfg)
            if cleaned is None:
                continue
            docs[title] = {"title": title, "text": cleaned, "chars": len(cleaned)}
            seen.add(h)
        if n_req % 25 == 0:
            print(f"[wiki-api] req={n_req} valid={len(docs)}", flush=True)
        time.sleep(1.3)
    return list(docs.values())


def split_and_save(docs: list[dict], cfg: DataConfig) -> None:
    """Pisahkan per DOKUMEN (bukan per baris) secara deterministik."""
    docs_sorted = sorted(docs, key=lambda d: d["title"].lower())
    n_val = max(100, int(len(docs_sorted) * cfg.val_ratio))
    val_docs = docs_sorted[-n_val:]
    train_docs = docs_sorted[:-n_val]

    for name, subset in (("train", train_docs), ("val", val_docs)):
        path = PROCESSED_DIR / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for d in subset:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    # korpus teks datar khusus untuk training tokenizer (train saja!)
    flat = PROCESSED_DIR / "train_text.txt"
    with flat.open("w", encoding="utf-8") as f:
        for d in train_docs:
            f.write(f"{d['title']}. {d['text']}\n\n")

    meta = {
        "source": cfg.source_name,
        "source_url": cfg.source_url,
        "license": cfg.source_license,
        "fetched_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_docs_total": len(docs),
        "n_docs_train": len(train_docs),
        "n_docs_val": len(val_docs),
        "n_chars_train": sum(d["chars"] for d in train_docs),
        "n_chars_val": sum(d["chars"] for d in val_docs),
        "note": "Split per dokumen, deterministik (sort by title). "
        "Tokenizer hanya dilatih dari train_text.txt (anti leakage).",
    }
    (PROCESSED_DIR / "dataset_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False)
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def main() -> int:
    ensure_dirs()
    cfg = DataConfig()
    out_raw = RAW_DIR / "wiki_id.jsonl"
    partial = RAW_DIR / "wiki_id_partial.jsonl"
    if out_raw.exists() and "--force" not in sys.argv:
        print(f"Korpus mentah sudah ada: {out_raw} (pakai --force untuk unduh ulang)")
        docs = [json.loads(l) for l in out_raw.open(encoding="utf-8")]
    else:
        print(f"Mengumpulkan {cfg.target_docs} dokumen Bahasa Indonesia ...")
        try:
            docs = fetch_hf_wikipedia(cfg)
            how = "HuggingFace wikimedia/wikipedia (20231101.id)"
        except Exception as e:
            print(f"Sumber utama gagal ({e}); fallback ke API MediaWiki ...")
            docs = []
        if len(docs) < cfg.target_docs // 2 and partial.exists():
            # gabungkan hasil partial sebelumnya bila ada
            try:
                prev = [json.loads(l) for l in partial.open(encoding="utf-8")]
                by_title = {d["title"]: d for d in prev}
                for d in docs:
                    by_title[d["title"]] = d
                docs = list(by_title.values())
            except Exception:
                pass
        if len(docs) < cfg.target_docs // 2:
            print("Melanjutkan dengan fallback API MediaWiki ...")
            extra = fetch_wiki_api(cfg)
            by_title = {d["title"]: d for d in docs}
            for d in extra:
                by_title.setdefault(d["title"], d)
            docs = list(by_title.values())
        if not docs:
            print("ERROR: tidak ada dokumen terkumpul")
            return 1
        with out_raw.open("w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        print(f"Disimpan {len(docs)} dokumen ke {out_raw}")
    print("Split train/val per dokumen ...")
    split_and_save(docs, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
