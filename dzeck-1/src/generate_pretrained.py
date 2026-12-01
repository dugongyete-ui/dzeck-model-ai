"""Generate teks memakai bobot pretrained open-source (GPT-2 Bahasa Indonesia).

Model: cahya/gpt2-small-indonesian-522M (124M parameter, lisensi MIT).
Bobot: pretrained/gpt2-small-indonesian/pytorch_model.bin (format torch.save).
Hasil ditulis ke logs/pretrained_gen.json untuk dashboard.
"""
import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "pretrained" / "gpt2-small-indonesian"
RESULT_PATH = ROOT / "logs" / "pretrained_gen.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Nama saya")
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir)
    model.eval()
    load_seconds = time.time() - t0

    t1 = time.time()
    encoded = tokenizer(args.prompt, return_tensors="pt")
    n_in = encoded["input_ids"].shape[1]
    with torch.no_grad():
        output = model.generate(
            **encoded,
            max_new_tokens=max(5, min(200, args.max_tokens)),
            do_sample=True,
            temperature=max(0.1, min(2.0, args.temperature)),
            top_k=max(0, min(200, args.top_k)),
            top_p=max(0.1, min(1.0, args.top_p)),
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_seconds = time.time() - t1
    n_out = output.shape[1] - n_in
    text = tokenizer.decode(output[0][n_in:], skip_special_tokens=True)

    result = {
        "ok": True,
        "engine": "pretrained-gpt2-small-indonesian",
        "source": "cahya/gpt2-small-indonesian-522M (MIT)",
        "params": sum(p.numel() for p in model.parameters()),
        "load_seconds": round(load_seconds, 2),
        "gen_seconds": round(gen_seconds, 2),
        "tokens_per_sec": round(n_out / max(gen_seconds, 1e-6), 1),
        "prompt": args.prompt,
        "output": text,
    }
    RESULT_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
