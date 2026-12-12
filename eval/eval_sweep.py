#!/usr/bin/env python3
"""Run a curated prompt sweep against a checkpoint and save structured baseline.

Usage:
    uv run python -m eval.eval_sweep --checkpoint hf:qwen3-1.7b
    uv run python -m eval.eval_sweep --checkpoint checkpoints/exp004_best.pt
    uv run python -m eval.eval_sweep --checkpoint my-model --prompt-file custom_prompts.json
    uv run python -m eval.eval_sweep --checkpoint my-model --task format_list --task simple_math
    uv run python -m eval.eval_sweep --checkpoint my-model --max-new-tokens 256 --temperature 0.7

Output: eval/baselines/<model_id>_YYYYMMDD_HHMMSS.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.prompts import PROMPTS, group_by_task


def load_model_and_tokenizer(checkpoint_id):
    """Load model via the observatory's inference service (same path as web UI)."""
    from viz.inference_service import OPEN_WEIGHT_SOURCES

    # Resolve and load
    is_hf = checkpoint_id in OPEN_WEIGHT_SOURCES
    if is_hf:
        from viz.inference_service import resolve_open_weight, load_open_weight_model
        folder = resolve_open_weight(checkpoint_id)
        import torch
        _device = "mps" if torch.backends.mps.is_available() else "cpu"
        model, config, tokenizer = load_open_weight_model(folder, _device)
    else:
        from viz.inference_service import resolve_checkpoint
        path = resolve_checkpoint(checkpoint_id)
        from inference.generate import load_model
        model, config = load_model(str(path), device="cpu")
        tok_path = config.get("tokenizer")
        if tok_path:
            from train.train import load_tokenizer
            tokenizer = load_tokenizer(tok_path)
        else:
            tokenizer = None
    model.eval()
    return model, config, tokenizer, checkpoint_id


def encode_prompt(prompt, tokenizer, config):
    """Encode prompt using whatever tokenizer we have."""
    if tokenizer is None:
        return list(prompt.encode("utf-8"))
    if config.get("use_chat_template") and hasattr(tokenizer, "apply_chat_template"):
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False)
        token_ids = encoded.get("input_ids") if isinstance(encoded, dict) else getattr(encoded, "input_ids", encoded)
        if token_ids is not None:
            if len(token_ids) and isinstance(token_ids[0], (list, tuple)):
                token_ids = token_ids[0]
            return list(token_ids)
    return list(tokenizer.encode(prompt))


def generate(model, token_ids, ctx, max_new_tokens=32, temperature=0.7, top_k=40, seed=0, tokenizer=None):
    """Generate tokens; return generated text."""
    import torch
    _device = next(model.parameters()).device
    x = torch.tensor([token_ids], dtype=torch.long, device=_device)[:, -ctx:]
    generator = torch.Generator(device=_device).manual_seed(seed)
    generated = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            out = model(x[:, -ctx:])
            # Handle both native transformer (returns Tensor) and HF models (returns namedtuple with .logits)
            logits = out.logits if hasattr(out, "logits") else out
            logits = logits[0, -1].float()
            if temperature > 0:
                scores = logits / temperature
                k = top_k
                if k and k < scores.numel():
                    floor = torch.topk(scores, k).values[-1]
                    scores = scores.masked_fill(scores < floor, float("-inf"))
                probs = torch.softmax(scores, dim=-1)
                nxt = torch.multinomial(probs, 1)
            else:
                nxt = torch.argmax(logits).view(1)
            tid = int(nxt.item())
            generated.append(tid)
            x = torch.cat((x, nxt.reshape(1, 1)), dim=1)
    # Decode using tokenizer when available, otherwise raw bytes
    if tokenizer is not None:
        try:
            text = tokenizer.decode(generated)
            return text.strip()
        except Exception:
            pass  # fall through to raw bytes
    try:
        text = bytes(int(t) % 256 for t in generated).decode("utf-8", errors="replace")
    except Exception:
        text = "[decode failed]"
    return text


def grade(result, prompt_def):
    """Grade a single generation result. Returns pass/fail + explanation."""
    output = result.get("text", "").strip()
    grading = prompt_def["grade"]

    if grading == "FORMAT":
        pattern = prompt_def.get("expected_pattern")
        if pattern and re.search(pattern, output, re.DOTALL | re.MULTILINE):
            return {"passed": True, "method": "regex_match", "detail": "pattern matched"}
        # Fallback: check minimum length
        min_words = prompt_def.get("min_words", 0) or 0
        min_lines = prompt_def.get("min_lines", 0) or 0
        issues = []
        if min_words > 0 and len(output.split()) < min_words:
            issues.append(f"too short ({len(output.split())} words)")
        if min_lines > 0 and output.count("\n") + 1 < min_lines:
            issues.append(f"too few lines ({output.count(chr(10)) + 1})")
        if issues:
            return {"passed": False, "method": "format_check", "detail": "; ".join(issues)}
        return {"passed": None, "method": "format_check", "detail": "insufficient criteria for auto-grade"}

    elif grading == "FACTUAL":
        keywords = prompt_def.get("keywords", [])
        lower_output = output.lower()
        found = [kw for kw in keywords if kw.lower() in lower_output]
        if found:
            return {"passed": True, "method": "keyword_match", "detail": f"found: {', '.join(found)}"}
        return {"passed": False, "method": "keyword_match", "detail": "none of expected keywords found"}

    elif grading == "REASONING":
        keywords = prompt_def.get("keywords", [])
        lower_output = output.lower()
        found = [kw for kw in keywords if kw.lower() in lower_output]
        if found:
            return {"passed": True, "method": "reasoning_keyword", "detail": f"found answer reference: {', '.join(found)}"}
        # Check numeric presence for math-like questions
        nums = re.findall(r'\d+', output)
        return {"passed": False, "method": "reasoning_keyword", "detail": f"no expected keywords; numbers found: {nums}"}

    elif grading == "CODING":
        keywords = prompt_def.get("keywords", [])
        matches = sum(1 for kw in keywords if kw in output)
        total = len(keywords)
        if matches >= max(1, total // 2):
            return {"passed": True, "method": "coding_partial", "detail": f"{matches}/{total} markers present"}
        return {"passed": False, "method": "coding_partial", "detail": f"only {matches}/{total} markers present"}

    elif grading == "COHERENT":
        min_words = prompt_def.get("min_words", 0) or 0
        issues = []
        if min_words > 0 and len(output.split()) < min_words:
            issues.append(f"too short ({len(output.split())} words)")
        # Check for repetition loops (naive)
        sentences = [s.strip() for s in output.replace('\n', ' ').split('. ') if s.strip()]
        if len(set(sentences)) < len(sentences) * 0.5 and len(sentences) > 2:
            issues.append("possible repetition detected")
        if not output.strip():
            issues.append("empty output")
        if issues:
            return {"passed": False, "method": "coherence_check", "detail": "; ".join(issues)}
        return {"passed": True, "method": "coherence_check", "detail": f"{len(output.split())} words, no repetition"}

    return {"passed": None, "method": "unknown", "detail": f"unrecognized grade type: {grading}"}


def run_sweep(checkpoint_id, prompts=None, max_new_tokens=32, temperature=0.7,
              top_k=40, seed=0, task_filter=None):
    """Run full prompt sweep and return results dict."""
    print(f"Loading {checkpoint_id}...", flush=True)
    t0 = time.time()
    model, config, tokenizer, resolved_id = load_model_and_tokenizer(checkpoint_id)
    load_time = time.time() - t0
    print(f"  Loaded in {load_time:.1f}s. Config: layers={config.get('num_layers','?')}, "
          f"heads={config.get('num_heads','?')}, vocab={config.get('vocab_size','?')}", flush=True)

    ctx = config.get("context_length", 512)
    all_prompts = prompts or PROMPTS
    if task_filter:
        all_prompts = [p for p in all_prompts if p["task"] in task_filter]

    results = []
    passed = 0
    failed = 0
    ambiguous = 0

    for i, prompt_def in enumerate(all_prompts):
        desc = prompt_def.get("description", prompt_def["task"])
        print(f"[{i+1}/{len(all_prompts)}] {desc} ... ", end="", flush=True)
        t_start = time.time()

        try:
            token_ids = encode_prompt(prompt_def["prompt"], tokenizer, config)
            truncated = len(token_ids) > ctx
            if truncated:
                token_ids = token_ids[-ctx:]
            gen_text = generate(model, token_ids, ctx, max_new_tokens=max_new_tokens,
                               temperature=temperature, top_k=top_k, seed=seed, tokenizer=tokenizer)
        except Exception as exc:
            gen_text = f"[error: {exc}]"

        latency = round((time.time() - t_start) * 1000)

        grade_result = grade({"text": gen_text}, prompt_def)
        if grade_result["passed"]:
            passed += 1
        elif grade_result["passed"] is False:
            failed += 1
        else:
            ambiguous += 1

        entry = {
            "task": prompt_def["task"],
            "description": desc,
            "prompt": prompt_def["prompt"],
            "generated_text": gen_text,
            "grade_method": prompt_def["grade"],
            "graded": bool(grade_result["passed"]),
            "grade_passed": grade_result["passed"],
            "grade_detail": grade_result["detail"],
            "latency_ms": latency,
        }
        results.append(entry)
        status = "PASS" if grade_result["passed"] else ("FAIL" if grade_result["passed"] is False else "?")
        print(f"{status} ({latency}ms)")

    # Summary by grade category
    grouped = {}
    for r in results:
        gtype = r["grade_method"]
        if gtype not in grouped:
            grouped[gtype] = {"total": 0, "passed": 0, "failed": 0, "ambiguous": 0}
        grouped[gtype]["total"] += 1
        if r["graded"]:
            grouped[gtype]["passed"] += 1
        elif r.get("grade_passed") is False:
            grouped[gtype]["failed"] += 1
        else:
            grouped[gtype]["ambiguous"] += 1

    summary = {
        "total": len(results),
        "passed": passed,
        "failed": failed,
        "ambiguous": ambiguous,
        "overall_rate": round(passed / max(len(results), 1), 3),
        "by_grade": grouped,
    }

    return {
        "baseline_id": f"{resolved_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "checkpoint_id": resolved_id,
        "timestamp": datetime.now().astimezone().isoformat(),
        "load_time_s": round(load_time, 2),
        "config": {
            "vocab_size": config.get("vocab_size"),
            "context_length": ctx,
            "num_layers": config.get("num_layers"),
            "num_heads": config.get("num_heads"),
            "embedding_dim": config.get("embedding_dim"),
        },
        "generation_params": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "seed": seed,
        },
        "results": results,
        "summary": summary,
    }


def main():
    ap = argparse.ArgumentParser(description="Prompt-sweep evaluation baseline")
    ap.add_argument("--checkpoint", required=True, help="Checkpoint ID (hf:... or .pt filename)")
    ap.add_argument("--task", action="append", default=[], help="Filter to specific tasks only")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", default="eval/baselines")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Prompt Sweep Baseline")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Tasks: {'all' if not args.task else ', '.join(args.task)}")
    print(f"{'='*60}\n")

    result = run_sweep(
        checkpoint_id=args.checkpoint,
        task_filter=args.task if args.task else None,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )

    # Save
    fname = f"{result['baseline_id']}.json"
    outpath = Path(args.output_dir) / fname
    outpath.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved: {outpath}")

    # Print summary
    s = result["summary"]
    print(f"\n{'='*60}")
    print(f"Summary: {s['passed']}/{s['total']} passed ({s['overall_rate']*100:.0f}%)")
    print(f"         {s['failed']} failed, {s['ambiguous']} ambiguous")
    for gtype, counts in sorted(s["by_grade"].items()):
        rate = counts["passed"] / max(counts["total"], 1)
        print(f"  {gtype:>12}: {counts['passed']}/{counts['total']} ({rate*100:.0f}%)")
    print()


if __name__ == "__main__":
    import os
    main()
