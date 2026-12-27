#!/usr/bin/env python3
"""Persistent CTest fixture for Universality Axis 9: Speculation x Arch losslessness under -nofanq.

Exits with code 77 (CTest SKIP_RETURN_CODE) when SANDWICH_MODEL_ROOT, llama-cli, or
prompts/prompt_1k.txt is unavailable, keeping CTest portable and CI-safe.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
import time
from pathlib import Path

SKIP_EXIT_CODE = 77

# Exact per-pair flags matching the Axis 9 benchmark (CONFIDENCE_v4.9.md ### 8.50).
# Models are resolved relative to SANDWICH_MODEL_ROOT (no hardcoded user paths).
PAIRS = [
    {
        "id": "qwen36_dflash2",
        "arch_class": "fine-grained MoE",
        "model_rel": "moe/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf",
        "drafter_rel": "drafters/Qwen3.6-35B-A3B-DFlash2-GGUF/Qwen3.6-35B-A3B-DFlash2-Q4_K_M.gguf",
        "common": ["--sandwich-auto", "-ngl", "99", "-t", "6", "-c", "4096", "-ub", "512",
                   "--moe-warm-ram-mb", "14200", "-ctk", "turbo4", "-ctv", "turbo4", "-fa",
                   "--moe-2q", "--io-uring", "--no-turbo-mma"],
        "spec_extra": ["--spec-type", "draft-dflash", "-ngld", "0"],
        "proven": False,
    },
    {
        "id": "qwen4_dflash2",
        "arch_class": "fine-grained MoE + Engram",
        "model_rel": "moe/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "drafter_rel": "drafters/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf",
        "common": ["--sandwich-auto", "-ngl", "99", "-t", "6", "-c", "4096", "-ub", "512",
                   "--moe-warm-ram-mb", "10191", "-ctk", "turbo4", "-ctv", "turbo4", "-fa",
                   "--moe-2q", "--io-uring", "--no-turbo-mma"],
        "spec_extra": ["--spec-type", "draft-dflash", "-ngld", "0"],
        "proven": False,
    },
    {
        "id": "qwen4_native_mtp",
        "arch_class": "fine-grained MoE + Engram (native MTP)",
        "model_rel": "moe/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "drafter_rel": None,
        "common": ["--sandwich-auto", "-ngl", "99", "-t", "6", "-c", "4096", "-ub", "512",
                   "--moe-warm-ram-mb", "10191", "-ctk", "turbo4", "-ctv", "turbo4", "-fa",
                   "--moe-2q", "--io-uring", "--no-turbo-mma"],
        "spec_extra": ["--native-mtp"],
        "proven": False,
    },
    {
        "id": "flint_dflash2",
        "arch_class": "fine-grained MoE + SWA",
        "model_rel": "moe/flint-GGUF/flint-UD-IQ3_XXS.gguf",
        "drafter_rel": "drafters/Flint-DFlash2-GGUF/Flint-DFlash2-Q8_0.gguf",
        "common": ["--sandwich-auto", "-ngl", "99", "-t", "6", "-c", "4096", "-ub", "512",
                   "--moe-warm-ram-mb", "14200", "-ctk", "turbo4", "-ctv", "turbo4", "-fa",
                   "--moe-2q", "--io-uring", "--no-turbo-mma"],
        "spec_extra": ["--spec-type", "draft-dflash", "-ngld", "0"],
        "proven": False,
    },
    {
        "id": "qwen38_27b_dflash2",
        "arch_class": "dense GQA",
        "model_rel": "dense/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-IQ3_XXS.gguf",
        "drafter_rel": "z-lab/Qwen3.8-27B-DFlash2-GGUF/Qwen3.8-27B-DFlash2-Q8_0.gguf",
        "common": ["--sandwich-auto", "-ngl", "23", "-t", "6", "-c", "4096", "-ub", "512",
                   "-ctk", "turbo4", "-ctv", "turbo4", "-fa",
                   "--moe-2q", "--io-uring", "--no-turbo-mma"],
        "spec_extra": ["--spec-type", "draft-dflash", "-ngld", "0"],
        "proven": False,
    },
    {
        "id": "flash_next_mtp",
        "arch_class": "hybrid recurrent + QSA",
        "model_rel": "moe/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf",
        "drafter_rel": "moe/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf",
        "common": ["--sandwich-auto", "-ngl", "99", "-t", "6", "-c", "4096", "-ub", "512",
                   "--moe-warm-ram-mb", "10191", "-ctk", "turbo4", "-ctv", "turbo4", "-fa",
                   "--moe-2q", "--io-uring", "--no-turbo-mma"],
        "spec_extra": ["--spec-type", "draft-mtp", "-ngld", "0"],
        "proven": False,
    },
]

# Explicit expected gaps for pairs that diverged under -nofanq (batch-shape non-invariance).
# Logged rather than suppressed; stale entries fail the test so promotions stay explicit.
EXPECTED_GAPS: dict[str, dict[str, object]] = {
    "qwen36_dflash2": {
        "severity": "LIVE-BUG",
        "word_idx": 39,
        "char_idx": 358,
        "nospec_sha12": "56dfa29f8369",
        "spec_sha12": "1fdbbeddccad",
        "diff": "('(64B-4MB),' vs '(64B')",
    },
    "qwen4_dflash2": {
        "severity": "LIVE-BUG",
        "word_idx": 37,
        "char_idx": 258,
        "nospec_sha12": "3e0d408b600c",
        "spec_sha12": "2be97d0025a7",
        "diff": "('it' vs 'the')",
    },
    "qwen4_native_mtp": {
        "severity": "LIVE-BUG",
        "word_idx": 26,
        "char_idx": 187,
        "nospec_sha12": "60ae7d72a316",
        "spec_sha12": "14a49980aaa9",
        "diff": "('many' vs '16')",
    },
    "flint_dflash2": {
        "severity": "LIVE-BUG",
        "word_idx": 8,
        "char_idx": 53,
        "nospec_sha12": "1d1c820202d0",
        "spec_sha12": "e2da72a579bc",
        "diff": "('a' vs 'system')",
    },
    "flash_next_mtp": {
        "severity": "LIVE-BUG",
        "word_idx": 14,
        "char_idx": 109,
        "nospec_sha12": "8bc95cfed156",
        "spec_sha12": "c565ab723c25",
        "diff": "('points,' vs 'bullets,')",
    },
    "qwen38_27b_dflash2": {
        "severity": "LIVE-BUG",
        "word_idx": 33,
        "char_idx": 245,
        "nospec_sha12": "3551d0e627cc",
        "spec_sha12": "43fa722f5b24",
        "diff": "('cover' vs 'cover:')",
    },
}


def read_pkg_temp_c() -> float | None:
    for p in sorted(Path("/sys/class/thermal").glob("thermal_zone*/type")):
        if "x86_pkg_temp" in p.read_text().strip():
            return int(p.with_name("temp").read_text().strip()) / 1000.0
    return None


def check_gpu_idle_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def extract_generated_text(stdout: str, prompt_text: str) -> str:
    m = re.search(r"^(.*?)(?:\n\[ Prompt:|\nllama_perf_context_print|\nmain:)", stdout, flags=re.S)
    body = m.group(1) if m else stdout
    if "... (truncated)" in body:
        body = body.split("... (truncated)", 1)[1]
    elif prompt_text in body:
        body = body.split(prompt_text, 1)[1]
    return body.strip()


def first_diff(a: str, b: str) -> tuple[int, int, str, str]:
    ta, tb = a.split(), b.split()
    w_idx = -1
    wa = wb = ""
    for i, (xa, xb) in enumerate(zip(ta, tb)):
        if xa != xb:
            w_idx, wa, wb = i, xa, xb
            break
    if w_idx == -1 and len(ta) != len(tb):
        w_idx = min(len(ta), len(tb))
        wa = "<EOF>" if len(ta) < len(tb) else ta[w_idx]
        wb = "<EOF>" if len(tb) < len(ta) else tb[w_idx]
    c_idx = next(
        (i for i, (ca, cb) in enumerate(zip(a, b)) if ca != cb),
        -1 if len(a) == len(b) else min(len(a), len(b)),
    )
    return w_idx, c_idx, wa, wb


def run_arm(cli: Path, model: Path, drafter: Path | None, pair: dict, prompt: Path, is_spec: bool) -> tuple[int, str]:
    cmd = [
        str(cli), "-m", str(model),
        *pair["common"],
        "-nofanq",
        "-n", "128",
        "--ignore-eos",
        "--temp", "0", "--seed", "42",
        "--no-warmup", "--simple-io", "--single-turn",
        "-f", str(prompt),
    ]
    if is_spec:
        if drafter is not None:
            cmd.extend(["-md", str(drafter)])
        cmd.extend(pair["spec_extra"])
    else:
        cmd.extend(["--spec-type", "none"])

    env = os.environ.copy()
    env.pop("SANDWICH_BENCH_POLL_MEM", None)
    env["SANDWICH_LAZY_RESERVE_MB"] = "4096"
    env["GGML_CUDA_PDL"] = "0"

    pr = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    gen = extract_generated_text(pr.stdout, prompt.read_text().strip())
    return pr.returncode, gen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", type=Path, default=None)
    ap.add_argument("--prompt", type=Path, default=None)
    ap.add_argument("--pairs", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    cli = args.cli or (repo_root / "build" / "bin" / "llama-cli")
    prompt = args.prompt or (repo_root / "prompts" / "prompt_1k.txt")
    model_root_env = os.environ.get("SANDWICH_MODEL_ROOT", "").strip()

    if not model_root_env:
        print("SKIP: SANDWICH_MODEL_ROOT is not set (set to directory containing target/drafter GGUFs)")
        return SKIP_EXIT_CODE
    model_root = Path(model_root_env)
    if not model_root.is_dir():
        print(f"SKIP: SANDWICH_MODEL_ROOT does not exist: {model_root}")
        return SKIP_EXIT_CODE
    if not cli.is_file():
        print(f"SKIP: llama-cli not found: {cli}")
        return SKIP_EXIT_CODE
    if not prompt.is_file():
        print(f"SKIP: prompt file not found: {prompt}")
        return SKIP_EXIT_CODE

    selected = [p for p in PAIRS if not args.pairs or p["id"] in args.pairs]
    t_start = read_pkg_temp_c()
    vram_used = check_gpu_idle_mib()
    print(f"test-spec-lossless: temp_start={t_start} C, gpu_used_mib={vram_used}, pairs={len(selected)}")

    if args.dry_run:
        for p in selected:
            m = model_root / p["model_rel"]
            d = (model_root / p["drafter_rel"]) if p["drafter_rel"] else None
            print(f"  DRY-RUN {p['id']:20s} proven={p['proven']} model_ok={m.is_file()} drafter_ok={d.is_file() if d else 'native'}")
        return 0

    unexpected_fails = 0
    stale_gaps = 0
    ran = 0

    for pair in selected:
        pid = pair["id"]
        model = model_root / pair["model_rel"]
        drafter = (model_root / pair["drafter_rel"]) if pair["drafter_rel"] else None
        if not model.is_file() or (drafter is not None and not drafter.is_file()):
            print(f"  SKIP-PAIR [{pid}]: missing model or drafter under {model_root}")
            continue

        ran += 1
        t0 = time.time()
        rc_no, text_no = run_arm(cli, model, drafter, pair, prompt, is_spec=False)
        rc_sp, text_sp = run_arm(cli, model, drafter, pair, prompt, is_spec=True)
        elapsed = time.time() - t0
        sha_no = hashlib.sha256(text_no.encode("utf-8")).hexdigest()[:12]
        sha_sp = hashlib.sha256(text_sp.encode("utf-8")).hexdigest()[:12]

        if rc_no != 0 or rc_sp != 0:
            print(f"  FAIL [{pid}]: non-zero rc (nospec={rc_no}, spec={rc_sp}) elapsed={elapsed:.1f}s")
            unexpected_fails += 1
            continue

        if sha_no == sha_sp:
            if pid in EXPECTED_GAPS:
                print(f"  STALE-GAP [{pid}]: NOW BIT-IDENTICAL ({sha_no}); promote from EXPECTED_GAPS!")
                stale_gaps += 1
            else:
                print(f"  PASS [{pid}]: bit-identical under -nofanq (sha={sha_no}, {elapsed:.1f}s)")
        else:
            w_idx, c_idx, wa, wb = first_diff(text_no, text_sp)
            if pid in EXPECTED_GAPS:
                sev = EXPECTED_GAPS[pid]["severity"]
                print(
                    f"  EXPECTED-FAIL [{pid}] ({sev}): diverged under -nofanq "
                    f"nospec={sha_no} spec={sha_sp} word_idx={w_idx} char_idx={c_idx} "
                    f"diff=({wa!r} vs {wb!r}) ({elapsed:.1f}s)"
                )
            else:
                print(
                    f"  UNEXPECTED-FAIL [{pid}]: diverged under -nofanq "
                    f"nospec={sha_no} spec={sha_sp} word_idx={w_idx} char_idx={c_idx} "
                    f"diff=({wa!r} vs {wb!r}) ({elapsed:.1f}s)"
                )
                unexpected_fails += 1

    t_end = read_pkg_temp_c()
    print(f"test-spec-lossless: ran={ran}, unexpected_fails={unexpected_fails}, stale_gaps={stale_gaps}, temp_end={t_end} C")

    if ran == 0:
        return SKIP_EXIT_CODE
    return 0 if (unexpected_fails == 0 and stale_gaps == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
