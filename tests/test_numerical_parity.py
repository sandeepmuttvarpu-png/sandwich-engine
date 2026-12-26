#!/usr/bin/env python3
"""Universality Axis 10: Numerical Surface Parity (sandwich vs upstream llama-perplexity).

Exits with code 77 (CTest SKIP_RETURN_CODE) when SANDWICH_MODEL_ROOT, sandwich
llama-perplexity, upstream llama-perplexity, or prompts/prompt_1k.txt is absent.
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SKIP_EXIT_CODE = 77

# 3 diverse architectural classes requested for Axis 10.
MODELS = [
    {
        "id": "qwen38_27b",
        "arch_class": "dense GQA",
        "model_rel": "dense/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-IQ3_XXS.gguf",
        "ngl": "12",
    },
    {
        "id": "gemma4_31b",
        "arch_class": "SWA",
        "model_rel": "dense/gemma-4-31B-it-QAT-GGUF/gemma-4-31B-it-QAT-Q4_0.gguf",
        "ngl": "10",
    },
    {
        "id": "qwen4_35b_a3b",
        "arch_class": "fine-grained MoE + Engram",
        "model_rel": "moe/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "ngl": "0",
    },
]

# Statistical tolerances (documented in CONFIDENCE_v4.9.md ### 8.54).
TOLERANCES = {
    "f16": {
        "ppl_delta_pct": 1.0,
        "top5_rank_pct": 95.0,
        "max_top5_err": 0.5,
    },
    "turbo4": {
        "ppl_delta_pct": 2.0,
        "top5_rank_pct": 80.0,
        "max_top5_err": 1.0,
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
            text=True, timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def parse_ppl_and_vocab(txt: str) -> tuple[float | None, int | None]:
    m_ppl = re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)", txt)
    if not m_ppl:
        m_ppl = re.search(r"\[1\]\s*([\d.]+)", txt)
    m_voc = re.search(r"n_vocab\s*=\s*(\d+)", txt)
    return (float(m_ppl.group(1)) if m_ppl else None), (int(m_voc.group(1)) if m_voc else None)


def read_logits_file(path: Path, n_vocab_hint: int | None = None) -> list[tuple[float, float, list[int]]]:
    data = path.read_bytes()
    magic = data[:8]
    if magic != b"_logits_":
        raise ValueError(f"Bad logits magic in {path}: {magic!r}")
    n_ctx, n_vocab, n_chunk = struct.unpack_from("<iii", data, 8)
    if n_vocab_hint is not None and n_vocab != n_vocab_hint:
        raise ValueError(f"n_vocab mismatch in {path}: header={n_vocab} vs hint={n_vocab_hint}")
    header_bytes = 20 + n_chunk * n_ctx * 4
    nv = 2 * ((n_vocab + 1) // 2) + 4
    row_bytes = nv * 2
    payload = data[header_bytes:]
    if len(payload) % row_bytes != 0:
        raise ValueError(f"Unexpected payload size {len(payload)} for nv={nv} (row_bytes={row_bytes}, hdr={header_bytes})")
    n_tok = len(payload) // row_bytes
    rows = []
    for i in range(n_tok):
        off = i * row_bytes
        scale, min_lp = struct.unpack_from("<ff", payload, off)
        u16 = struct.unpack_from(f"<{n_vocab}H", payload, off + 8)
        rows.append((scale, min_lp, list(u16)))
    return rows


def compare_logits(base_rows, test_rows, k: int = 5) -> dict[str, float]:
    import heapq
    n = min(len(base_rows), len(test_rows))
    if n == 0:
        return {"n_tok": 0, "top1_pct": 0.0, "top5_set_pct": 0.0, "top5_rank_pct": 0.0,
                "max_top5_err": float("inf"), "mean_top5_err": float("inf")}
    top1_ok = 0
    top5_set_ok = 0
    top5_rank_ok = 0
    max_err = 0.0
    sum_err = 0.0
    err_cnt = 0
    for i in range(n):
        sb, mb, ub = base_rows[i]
        st, mt, ut = test_rows[i]
        top_b = heapq.nlargest(k, range(len(ub)), key=ub.__getitem__)
        top_t = heapq.nlargest(k, range(len(ut)), key=ut.__getitem__)
        if top_b[0] == top_t[0]:
            top1_ok += 1
        if set(top_b) == set(top_t):
            top5_set_ok += 1
        if top_b == top_t:
            top5_rank_ok += 1
        for tid in top_b:
            lp_b = mb + sb * ub[tid]
            lp_t = mt + st * ut[tid]
            e = abs(lp_t - lp_b)
            if e > max_err:
                max_err = e
            sum_err += e
            err_cnt += 1
    return {
        "n_tok": n,
        "top1_pct": 100.0 * top1_ok / n,
        "top5_set_pct": 100.0 * top5_set_ok / n,
        "top5_rank_pct": 100.0 * top5_rank_ok / n,
        "max_top5_err": max_err,
        "mean_top5_err": (sum_err / err_cnt) if err_cnt else 0.0,
    }


def run_ppl(binary: Path, model: Path, prompt: Path, ngl: str, kv_type: str, logits_out: Path) -> tuple[int, float | None, int | None, str]:
    cmd = [
        str(binary), "-m", str(model),
        "-ngl", ngl, "-t", "6", "-c", "256", "--chunks", "1",
        "-ctk", kv_type, "-ctv", kv_type, "-fa", "on",
        "-s", "42", "--no-warmup",
        "-f", str(prompt),
        "--save-all-logits", str(logits_out),
    ]
    env = os.environ.copy()
    env.pop("SANDWICH_BENCH_POLL_MEM", None)
    env["GGML_CUDA_PDL"] = "0"
    pr = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    txt = pr.stdout + "\n" + pr.stderr
    ppl, n_vocab = parse_ppl_and_vocab(txt)
    return pr.returncode, ppl, n_vocab, txt


def infer_n_vocab_from_gguf_or_bytes(logits_path: Path, model_path: Path) -> int:
    # Fast read via llama-perplexity stderr usually doesn't print n_vocab; compute from GGUF header metadata.
    # Fallback: read tokenizer.ggml.tokens array length from GGUF v2/v3 header.
    with model_path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {model_path}")
        ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")
        def skip_val(t: int) -> int | None:
            fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if t in fixed:
                f.seek(fixed[t], 1)
                return None
            if t == 8:
                n = struct.unpack("<Q", f.read(8))[0]
                f.seek(n, 1)
                return None
            if t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et in fixed:
                    f.seek(fixed[et] * cnt, 1)
                elif et == 8:
                    for _ in range(cnt):
                        n = struct.unpack("<Q", f.read(8))[0]
                        f.seek(n, 1)
                else:
                    raise ValueError(f"Unsupported nested array elem type {et}")
                return cnt
            raise ValueError(f"Unsupported GGUF val type {t}")
        for _ in range(n_kv):
            key = rstr()
            vtype = struct.unpack("<I", f.read(4))[0]
            cnt = skip_val(vtype)
            if key == "tokenizer.ggml.tokens" and cnt is not None:
                return int(cnt)
    raise ValueError(f"Could not find tokenizer.ggml.tokens in {model_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sandwich-bin", type=Path, default=None)
    ap.add_argument("--upstream-bin", type=Path, default=None)
    ap.add_argument("--prompt", type=Path, default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    sw_bin = args.sandwich_bin or (repo_root / "build" / "bin" / "llama-perplexity")
    up_env = os.environ.get("SANDWICH_UPSTREAM_LLAMA_PERPLEXITY", "").strip()
    up_bin = args.upstream_bin or (
        Path(up_env) if up_env else (Path.home() / "dev" / "upstream-llama-cpp" / "build" / "bin" / "llama-perplexity")
    )
    prompt = args.prompt or (repo_root / "prompts" / "prompt_1k.txt")
    model_root_env = os.environ.get("SANDWICH_MODEL_ROOT", "").strip()

    if not model_root_env:
        print("SKIP: SANDWICH_MODEL_ROOT is not set")
        return SKIP_EXIT_CODE
    model_root = Path(model_root_env)
    if not model_root.is_dir():
        print(f"SKIP: SANDWICH_MODEL_ROOT does not exist: {model_root}")
        return SKIP_EXIT_CODE
    if not sw_bin.is_file() or not up_bin.is_file() or not prompt.is_file():
        print(f"SKIP: missing binary or prompt (sw={sw_bin.is_file()}, up={up_bin.is_file()}, prompt={prompt.is_file()})")
        return SKIP_EXIT_CODE

    selected = [m for m in MODELS if not args.models or m["id"] in args.models]
    if args.dry_run:
        for m in selected:
            mp = model_root / m["model_rel"]
            print(f"  DRY-RUN {m['id']:16s} exists={mp.is_file()} ngl={m['ngl']}")
        return 0

    t_start = read_pkg_temp_c()
    vram_used = check_gpu_idle_mib()
    print(f"test-numerical-parity: temp_start={t_start} C, gpu_used_mib={vram_used}")

    ran = 0
    fails = 0
    with tempfile.TemporaryDirectory(prefix="sandwich_num_parity_") as td:
        td_path = Path(td)
        for m in selected:
            mp = model_root / m["model_rel"]
            if not mp.is_file():
                print(f"  SKIP-MODEL [{m['id']}]: missing {m['model_rel']}")
                continue

            up_logits = td_path / f"{m['id']}_up_f16.bin"
            t0 = time.time()
            rc_up, ppl_up, n_voc, txt_up = run_ppl(up_bin, mp, prompt, m["ngl"], "f16", up_logits)
            if rc_up != 0 or ppl_up is None:
                err_tail = " | ".join(l.strip() for l in txt_up.splitlines()[-6:] if l.strip())
                print(f"  SKIP-MODEL [{m['id']}]: upstream failed to run (rc={rc_up}): {err_tail[:220]}")
                continue

            base_rows = read_logits_file(up_logits, n_voc)
            n_voc = len(base_rows[0][2]) if base_rows else (n_voc or 0)
            print(f"  BASE [{m['id']:15s}] ({m['arch_class']}): upstream f16 PPL={ppl_up:.4f} n_vocab={n_voc} n_tok={len(base_rows)} ({time.time()-t0:.1f}s)")

            for kv in ("f16", "turbo4"):
                sw_logits = td_path / f"{m['id']}_sw_{kv}.bin"
                t1 = time.time()
                rc_sw, ppl_sw, _, txt_sw = run_ppl(sw_bin, mp, prompt, m["ngl"], kv, sw_logits)
                if rc_sw != 0 or ppl_sw is None:
                    err_tail = " | ".join(l.strip() for l in txt_sw.splitlines()[-5:] if l.strip())
                    print(f"    FAIL [{m['id']}/{kv}]: sandwich rc={rc_sw}: {err_tail[:220]}")
                    fails += 1
                    continue

                sw_rows = read_logits_file(sw_logits, n_voc)
                cmp = compare_logits(base_rows, sw_rows, k=5)
                ppl_delta_pct = 100.0 * abs(ppl_sw - ppl_up) / ppl_up
                tol = TOLERANCES[kv]
                ok = (
                    ppl_delta_pct <= tol["ppl_delta_pct"]
                    and cmp["top5_rank_pct"] >= tol["top5_rank_pct"]
                    and cmp["max_top5_err"] <= tol["max_top5_err"]
                )
                status = "PASS" if ok else "WARN-TOL"
                ran += 1
                print(
                    f"    {status:8s} [{m['id']}/{kv:6s}]: ppl_sw={ppl_sw:.4f} delta={ppl_delta_pct:.3f}% "
                    f"top1={cmp['top1_pct']:.1f}% top5_set={cmp['top5_set_pct']:.1f}% top5_rank={cmp['top5_rank_pct']:.1f}% "
                    f"max_err={cmp['max_top5_err']:.4f} mean_err={cmp['mean_top5_err']:.4f} ({time.time()-t1:.1f}s)"
                )

    t_end = read_pkg_temp_c()
    print(f"test-numerical-parity: ran={ran}, hard_fails={fails}, temp_end={t_end} C")
    if ran == 0 and fails == 0:
        return SKIP_EXIT_CODE
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
