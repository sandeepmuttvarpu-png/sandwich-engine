#!/usr/bin/env python3
"""Universality Axis 5: Tokenizer Oracle (sandwich llama-tokenize vs upstream llama-tokenize).

Exits with code 77 (CTest SKIP_RETURN_CODE) when SANDWICH_MODEL_ROOT, sandwich llama-tokenize,
or upstream llama-tokenize is unavailable, keeping CTest portable and CI-safe.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

SKIP_EXIT_CODE = 77

MODELS = [
    ("qwen4", "moe/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"),
    ("qwen36", "moe/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"),
    ("qwen38_27b", "dense/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-IQ3_XXS.gguf"),
    ("gemma4", "dense/gemma-4-31B-it-QAT-GGUF/gemma-4-31B-it-QAT-Q4_0.gguf"),
    ("flint", "moe/flint-GGUF/flint-UD-IQ3_XXS.gguf"),
    ("glm47_flash", "moe/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-UD-IQ3_XXS.gguf"),
    ("deepseek_coder_v2", "moe/DeepSeek-Coder-V2-Lite-Instruct-GGUF/DeepSeek-Coder-V2-Lite-Instruct-IQ3_XXS.gguf"),
    ("nemotron3_nano", "moe/Nemotron-3-Nano-30B-A3B-GGUF/Nemotron-3-Nano-30B-A3B-UD-IQ3_XXS.gguf"),
    ("command_r", "dense/c4ai-command-r-08-2024-GGUF/c4ai-command-r-08-2024-IQ3_XS.gguf"),
    ("mistral_7b", "dense/dolphin-2.8-mistral-7b-v02-GGUF/dolphin-2.8-mistral-7b-v02-Q4_K_S.gguf"),
]

PROMPTS = [
    ("special_think", "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\n<think>reasoning</think> Hi!<|im_end|>"),
    ("unicode_multilingual", "Héllo wörld! 你好世界 こんにちは 한국어 नमस्ते مرحبا 🚀🥪✨"),
    ("whitespace_edges", "  leading\n\n\ttab\r\ncrlf   trailing  \n   "),
    ("numbers_code_urls", "v1.23.45 1234567890 don't won't https://example.com/a?b=1&c=2 {\"k\": [1, 2.5, true]} a->b::c"),
    ("combining_diacritics", "e\u0301 n\u0303 a\u0308 o\u0302 u\u0301 — … \u200bzero-width"),
]

# Explicit expected gaps (empty initially; populate only for documented, intentional divergences).
EXPECTED_GAPS: set[tuple[str, str, str]] = set()


def parse_ids_output(stdout: str) -> list[int]:
    m = re.search(r"\[[\d,\s-]*\]", stdout)
    if not m:
        raise ValueError(f"Could not parse token ID list from output: {stdout[:200]!r}")
    data = json.loads(m.group(0))
    return [int(x) for x in data]


def run_tokenize(binary: Path, model: Path, text: str, parse_special: bool) -> list[int]:
    cmd = [str(binary), "-m", str(model), "--stdin", "--ids", "--no-escape", "-lv", "0"]
    if not parse_special:
        cmd.append("--no-parse-special")
    pr = subprocess.run(cmd, input=text, capture_output=True, text=True, encoding="utf-8", timeout=60)
    if pr.returncode != 0:
        raise RuntimeError(f"{binary.name} failed (rc={pr.returncode}) on {model.name}: {pr.stderr[-300:]}")
    return parse_ids_output(pr.stdout)


def first_diff(a: list[int], b: list[int]) -> tuple[int, int | None, int | None]:
    for i, (xa, xb) in enumerate(zip(a, b)):
        if xa != xb:
            return i, xa, xb
    if len(a) != len(b):
        i = min(len(a), len(b))
        return i, (a[i] if i < len(a) else None), (b[i] if i < len(b) else None)
    return -1, None, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sandwich-bin", type=Path, default=None)
    ap.add_argument("--upstream-bin", type=Path, default=None)
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    sandwich_bin = args.sandwich_bin or (repo_root / "build" / "bin" / "llama-tokenize")
    upstream_env = os.environ.get("SANDWICH_UPSTREAM_LLAMA_TOKENIZE", "").strip()
    upstream_bin = args.upstream_bin or (
        Path(upstream_env) if upstream_env else (Path.home() / "dev" / "upstream-llama-cpp" / "build" / "bin" / "llama-tokenize")
    )
    model_root_env = os.environ.get("SANDWICH_MODEL_ROOT", "").strip()

    if not model_root_env:
        print("SKIP: SANDWICH_MODEL_ROOT is not set")
        return SKIP_EXIT_CODE
    model_root = Path(model_root_env)
    if not model_root.is_dir():
        print(f"SKIP: SANDWICH_MODEL_ROOT does not exist: {model_root}")
        return SKIP_EXIT_CODE
    if not sandwich_bin.is_file():
        print(f"SKIP: sandwich llama-tokenize not found: {sandwich_bin}")
        return SKIP_EXIT_CODE
    if not upstream_bin.is_file():
        print(f"SKIP: upstream llama-tokenize not found: {upstream_bin}")
        return SKIP_EXIT_CODE

    selected = [(n, r) for n, r in MODELS if not args.models or n in args.models]
    passes = 0
    expected_fails = 0
    unexpected_fails = 0
    stale_gaps = 0
    models_tested = 0
    load_errors = 0

    print(f"test-tokenizer-oracle: sandwich={sandwich_bin} upstream={upstream_bin}")
    for name, rel in selected:
        model = model_root / rel
        if not model.is_file():
            print(f"  SKIP-MODEL [{name}]: missing {rel}")
            continue
        models_tested += 1
        model_pass = 0
        model_fail = 0
        for cat, text in PROMPTS:
            for parse_special in (True, False):
                mode = "parse_special" if parse_special else "no_parse_special"
                key = (name, cat, mode)
                try:
                    ids_sw = run_tokenize(sandwich_bin, model, text, parse_special)
                    ids_up = run_tokenize(upstream_bin, model, text, parse_special)
                except Exception as e:
                    print(f"  ERROR [{name}/{cat}/{mode}]: {e}")
                    load_errors += 1
                    model_fail += 1
                    continue

                if ids_sw == ids_up:
                    if key in EXPECTED_GAPS:
                        print(f"  STALE-GAP [{name}/{cat}/{mode}]: now matches upstream ({len(ids_sw)} tokens)")
                        stale_gaps += 1
                    else:
                        passes += 1
                        model_pass += 1
                else:
                    idx, v_sw, v_up = first_diff(ids_sw, ids_up)
                    if key in EXPECTED_GAPS:
                        expected_fails += 1
                        print(f"  EXPECTED-FAIL [{name}/{cat}/{mode}]: idx={idx} sw={v_sw} up={v_up} len=({len(ids_sw)},{len(ids_up)})")
                    else:
                        unexpected_fails += 1
                        model_fail += 1
                        print(f"  FAIL [{name}/{cat}/{mode}]: idx={idx} sw={v_sw} up={v_up} len=({len(ids_sw)},{len(ids_up)})")
        print(f"  MODEL [{name:20s}]: pass={model_pass} fail={model_fail}")

    print(
        f"test-tokenizer-oracle: models={models_tested} pass={passes} "
        f"expected_fail={expected_fails} unexpected_fail={unexpected_fails} "
        f"stale_gaps={stale_gaps} errors={load_errors}"
    )
    if models_tested == 0:
        return SKIP_EXIT_CODE
    return 0 if (unexpected_fails == 0 and stale_gaps == 0 and load_errors == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
