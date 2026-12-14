# llm-lab Roadmap

## Status update (2026-12-12) — read first

### Pivot: open-weights exploration + racing finetune

(Previously updated 2026-11-29; this refreshes evaluation results and adds racing finetune plan.)

#### Eval sweep complete — Qwen3-1.7B baseline (Dec 12)

Prompt-sweep ran 17 prompts via MPS. **14/17 passed (82%), 0 failed, 3 ambiguous.**
FORMAT constraints are the only gap — factual/reasoning/coding/coherent all at 100%.
Full data: `eval/baselines/hf:qwen3-1.7b_20261212_190741.json`.

Next confirmed direction: domain-specific instruction-tuning on racing/sim-racing content
to improve both format control and domain capability simultaneously.

Training our own models toward Pythia parity burned ~8 months, consumed weeks
of GPU time, and taught real lessons — but the result (ours-70M ≈ pythia-70M
within measurement noise, ours-160M diverged before parity) confirmed that tiny
models are a learning lab, not a path to capability. We are closing that line.

**New direction:** evaluate open-weight models with visual instrumentation,
then iterate their capabilities through finetuning. The Observatory is the
primary tool. `experiments.json` stays — future arms will be open-weight runs
and finetune jobs, not self-training arms.

#### Open-weights landscape (local on this Mac)

| Model | Params (approx.) | Dtype | MPS verified? | Notes |
|-------|------------------|-------|---------------|-------|
| Qwen3-1.7B | ~1.7B | BF16 | Yes — load 3.8 s, gen 15 t/s, Think/Neuro trace validated (2×26-token traces), eval sweep 14/17 (82%) | Registered checkpoint, default observatory model, MPS eval verified (`eval_sweep.py` uses `device="mps"`) |
| Qwen3-4B | ~4B | BF16 | Load/gen 8 tokens under relaxed pressure; swap 0 MiB growth (was +6.5 GiB earlier) | Not yet traced or generated beyond 8 tokens; Think/Neuro unvalidated |

Both from HuggingFace `Qwen/`, Apache-2.0. Config loaded via `hf:` prefix in the
observatory's inference service. FFN internals unavailable from HF backends — Neuro
renders dashed "not exposed" outlines, honest absence over fake values.

#### Observational findings on Qwen3-1.7B (from existing trace/generation)

- Loaded BF16 on 24 GB M-series Apple Silicon without memory-pressure warnings
- 28 layers, 16 query heads / 8 KV heads (GQA), intermediate 6144, vocab 151,936
- Native context 40,960 tokens; runtime generation capped at 4,096 (unverified beyond)
- Generation: 32 tokens in 2.1 s (15 t/s); Think/Neuro traces pass structural validation
- Neuro workspace head-node band dense and hard to read at scale — visual design is the remaining open task

#### Repo state (updated 2026-12-06)

- `origin/main` = `4306e5f`. Observatory fixes landed: `_decode_ids` / `_run_generation` class-method binding restored, eval prompt sweep repaired (4 bugs), regression tests added.
- No training in flight. Observatory runs on `127.0.0.1:8787` when started via `uv run python -m viz.server`.
- README AUTO:STATE block stale from 2026-10-10; do not regenerate from incomplete local `runs/` mirror.

---

## Open-weights & Finetuning (new)

This was never tackled. It sits between evaluation and capability — the bridge
from "what can this model do?" to "can we make it do more?"

### Evaluation layer

Before fine-tuning, establish baselines. The observatory gives us qualitative
signals; we need structured quantification.

1. **Prompt-sweep quality**: systematic prompts across instruction-following,
   reasoning, coding, retrieval-style tasks. Logged output + human verdict.
   Use existing `/api/generations` + `/api/trace`. Start with Qwen3-1.7B.
2. **Context-window probe**: stress test beyond the 4k generation cap. Does
   the model degrade gracefully or collapse? Feed long documents, ask questions
   about specific passages. Current runtime cap (4,096 tokens) makes this an
   API-change first.
3. **Attention-pattern taxonomy**: what kinds of attention structures does this
   model use vs Pythia? Long-range vs local, cross-head coordination, decay
   profiles. Compare against our training-era probes (`viz/probe.py`) — same
   shape inputs, different model family. This connects old knowledge to new
   territory.
4. **FFN activation patterns**: currently invisible for HF backends (dashed
   outlines in Neuro). If we can get these numbers (model-specific adapters
   or post-hoc hooks), they become the second dimension for comparison after
   attention.

### Finetuning pipeline

No infrastructure exists yet. Plan before building.

1. **Load → adapt → eval loop**: take a verified open checkpoint, apply a small
   finetune (LoRA, adapter, or full if VRAM allows), save as named variant,
   verify it didn't destroy base capability. This is the basic rhythm.
2. **Instruction-tuning dataset**: curate or assemble a focused set. Sources:
   Alpaca-format clones, Dolly, or domain-specific prompts relevant to what
   we actually need. Small, high-quality > large, noisy. For a 1.7B base,
   10k good examples beats 1M mediocre ones.
3. **Preference optimization**: once we have SFT working, explore DPO/ORPO for
   alignment-to-preference-data. Same load/adapt/eval rhythm but different
   signal (pairwise comparisons vs single outputs).
4. **Observatory integration**: finetune checkpoints register as `hf:` entries.
   Trace, generate, compare side-by-side with base. Dashboard shows delta.
   This is where the viz layer earns its keep — without it, finetune decisions
   are blind shots.

### Concrete next step

**DONE 2026-12-12.** Full sweep of Qwen3-1.7B ran via MPS (`eval_sweep.py`).
Results in `eval/baselines/hf:qwen3-1.7b_20261212_190741.json`.

| Grade type | Result | Interpretation |
|------------|--------|----------------|
| FACTUAL | 4/4 (100%) | Strong knowledge recall |
| REASONING | 4/4 (100%) | Basic arithmetic, logic chains, date ordering work |
| CODING | 3/3 (100%) | Function defs, list comps, string reverse pass |
| COHERENT | 2/2 (100%) | Micro-fiction, analogy generate coherent text |
| FORMAT | 1/4 (25%) | **The weak spot** — can list things but won't obey strict constraints |

FORMAT failures are instruction-following problems, not capability gaps:
- `single_word`: Model answers correctly ("Blue.") then spams follow-up sentences 5+ times
- `repeat_n`: Outputs correct 3x "hello" then dumps Arabic text + meta-commentary  
- `poem`: Writes a decent haiku then continues "You're on a roll..."
- `format_list`: PASSED — it CAN structure output; constraint adherence is the issue

**Next step confirmed:** domain-specific instruction-tuning (racing/sim racing) to improve
both format control AND domain capability simultaneously. See Racing Finetune section below.

### Racing Finetune Plan

Source material exists but has no structured pipeline yet.

#### Available data

| Asset | Path | Size | Format | Status |
|-------|------|------|--------|--------|
| Racing mega-corpus | `data/incoming/racing_mega_corpus_bpe8k.pt` | 10 MB, ~2.6M BPE tokens | int32 token array | Tokenized, verified on disk |
| Source doc | `data/racing_finetune/racing_corpus_consolidated.txt` | 57K chars, 647 non-blank lines | UTF-8 plain text | Cleaned from Word .docx → txt conversion, encoding fixed |
| Q&A generation script | `scripts/generate_qa.py` | — | Python | Produces Alpaca-format JSONL (fixed: switched chapter→paragraph split) |
| Curated QA pairs | (in-script) | 14 pairs | Python list | Braking, setup, driving technique, weather, race craft, mental game, etc. |
| Question templates | (in-script) | 10 categories, ~50 templates | Python dict | Covers tire/brake/setup/driving/racecraft/telemetry/mental/weather/track |

Done 2026-12-12: Generated `data/racing_finetune/racing_qa.jsonl` with **162 Q&A pairs**
(148 template-extracted + 14 curated) in Alpaca format. Also written as
`racing_qa_alpaca.json` for downstream compatibility. Quality: paragraph-level extraction
from ~57K char sim racing guide; generic questions matched by keyword category. Sufficient
for initial LoRA verification run. Augmentation needed later for specificity.

#### Pipeline plan

No finetune infrastructure exists. Build in this order:

1. **Dataset creation** — Run `generate_qa.py` with a real corpus → produce `racing_qa.jsonl`
   (Alpaca format: `{instruction, input, output}`). Augment with additional high-signal sources.
2. **LoRA adapter training** — Use `peft` library (HuggingFace), target rank 8–16, alpha 16–32.
   Train on MPS only (no CUDA available). Small dataset means short runs; monitor for overfit.
3. **Merge & eval** — Apply adapter as merge or as lora-only evaluation, verify base capability
   wasn't destroyed (catastrophic forgetting check), measure racing-specific improvement.
4. **Registry integration** — Register finetuned checkpoint under `hf:` prefix in observatory.
   Compare traces, generations side-by-side with base via `/api/trace-diff` and EVAL tab.

#### Constraints

- **MPS only** — no CUDA, 24 GB unified memory
- **Small dataset expected** — 100-500 pairs from existing source; may need augmentation
- **Short fine-tune runs** — small dataset = quick iterations, but risk of overfitting fast
- **BF16 dtype** — match Qwen3-1.7B's native precision; avoid fp16 NaN issues from prior experience

#### What counts as done

- [x] `generate_qa.py` produces output file with ≥100 Q&A pairs (162 achieved)
- [x] LoRA adapter trains for ≥1 epoch without OOM or NaN (82 steps, loss 4.1→2.8 in 50s on MPS)
- [ ] Merged checkpoint loads and generates coherent racing content ← AUGMENTATION NEEDED (template pairs have specific questions but mixed answer quality; corpus keyword matching grabs tangential content. Next: use LLM-generated pairs on cleaned snippets or expand curated set)
- [ ] Base capability preserved (re-run eval sweep, FORMAT score unchanged or improved) ← NEXT STEP after improving generation quality

---

## Viz Layer iteration

Built (Oct 5-6): dashboard v2, Neuro workspace, Activity streams, Think
workbench, checkpoint comparison, guarded MPS open-weight inference.
Working but sitting since October. Needs evolution, not rebuilding.

### What shipped (Dec 4)

1. **Neuro head clustering** — heads classified by attention pattern
   (focused / local / long-range / flat). Each cluster renders as one node
   sized by head count + avg peak weight. Click clusters to expand into
   individual head view. "Collapse All" button toggles all layers at once.
   Drops node count from 448 (28×16) to ~112 (28×4 clusters) on Qwen3-1.7B.

2. **Trace diff endpoint** (`/api/trace-diff`) — loads two checkpoints CPU,
   runs full traces sequentially, returns per-layer diffs: attention change,
   hidden-norm drift, entropy shift, with head-level detail bars. Accessible
   from Think workspace via new "Compare Traces" panel.

### Known gaps (from VISUAL-OBSERVATORY.md + live use)

- ~~**Neuro readability**~~ — **RESOLVED**. Head clustering reduced 28×16 → ~112 nodes. Expand/collapse per cluster, collapse-all toggle. Still worth testing with larger models (Qwen3-4B) for edge cases.
- **Think/Neuro divergence**: Think renders measured attention bars; Neuro draws
  force-simulation topology. Both from the same trace payload. Useful separately,
  confusing when switching between them. Do they serve different mental models?
  If so, label the difference explicitly in UI.
- ~~**Open-weight comparison workflow**~~ — **RESOLVED**. `/api/trace-diff` endpoint handles loading two checkpoints, running traces, returning structured diffs with head-level bar visualization. Accessible from Think workspace.
- **Activity streams**: seven collectors (inference, tools, memory, cron,
  kanban, mesh, models) all wired and degraded-safe. Read-only. Functional.
  Not obviously connected to model-work though — could add a "model lifecycle"
  stream showing which checkpoints were used by which agents/sessions.
- **Long-context rendering**: current 4k token cap blocks anything beyond short
  prompts. A longer-context mode would let us see attention patterns across
  thousands of tokens. Probably requires batching or subsequence tracing.

### Planned iteration backlog

1. ~~**Neuro simplification**~~ — **DONE**. Heads classified into 4 pattern clusters (focused/local/long-range/flat), cluster nodes clickable to expand individual heads, "Collapse All" toggle.

2. ~~**Side-by-side diff view**~~ — **DONE**. `/api/trace-diff` endpoint returns per-layer diffs (attention change, hidden-norm drift, entropy shift). Think workspace has "Compare Traces" panel with layer table + head-level bar visualization.

3. ~~**Structured eval output**~~ — **DONE, working Dec 6**. `eval/eval_sweep.py` runs curated prompt sweep (prompts across instruction-following/factual/reasoning/coding/coherent), grades via regex+keyword matching, saves timestamped JSON at `eval/baselines/`. Observatory UI has EVAL tab with checkpoint selector, RUN SWEEP button, inline results table, per-grade progress bars, and baseline browser. Green banner + auto-scroll when results arrive so they're visible. API endpoints: `POST /api/run-eval-sweep`, `GET /api/eval-baselines`, `GET /api/eval-baselines/<name>`. CLI also: `uv run python -m eval.eval_sweep --checkpoint hf:qwen3-1.7b`. Generation text decoded via tokenizer.decode() (readable English) instead of raw bytes. Repaired Dec 6 after discovering 4 bugs (grade interface mismatch, re import shadow, model().logits vs Tensor, svc.load_open_weight_model missing). Local checkpoints and HF open-weight both work.

4. ~~**Model registry**~~ — **DONE**. `eval/registry.py` provides programmatic model tracking (provenance, lineage, evaluation scores). `eval/discover_models.py` auto-registers known HF models. Registry exposes `GET /api/model-registry` with summary + full model list shown in EVAL tab's "MODEL REGISTRY" panel. Supports `register()`, `add_finetune_from()`, `add_eval_score()`, `lineage()` queries.

---

## Lessons from training era (reference, not action items)

These were earned through hundreds of hours of GPU time and debugging. They
apply to whatever comes next.

**Architecture matters more than LR.** Parallel residuals + partial RoPE fixed
a crash that no amount of LR tuning could. The sequential-cascade architecture
failed silently after ~100M tokens — val climbed while train fell. Pattern
recognition > brute-force parameter search. Every time.

**Early stopping works when you trust it.** Frozen-ladder verification confirmed
that `best.pt` from the degrading check point is essentially the true peak
(1.7400 vs 1.7383 @ 2500). But the guard must fire correctly — four false-positive
stops wasted 30h because the watchdog couldn't distinguish dead from healthy runs.
Fixed: health check cron prints only on problems, silence = green.

**Seed-0 replay corrupts step-matched comparisons.** `torch.manual_seed(0)` at
process start resets RNG on every resume. Post-resume evals land 0.15–0.20 bpb
optimistic. Step-matched comparisons across resume boundaries are not like-for-like.
Verdict: seed checkpointing or accept that resumed runs are a different instrument.

**Instrument mismatch destroys verdicts.** Our trainer's in-loop eval and the
HF reference harness measure the same thing through different lenses.
`scripts/score_ours_vs_reference.py` reports "CANNOT SETTLE." Cheap lesson:
always score both sides through one harness before claiming parity.

**5e-4 won a sprint and lost the marathon.** The LR probe's own cosine decayed
to 5e-5 by step 2000, so it never tested sustained high-LR training. Three
segments diverge by ~9,000 steps. Lesson: your probe horizon must exceed the
divergence timescale, or it measures nothing useful.

**Token budget tells the truth loss can't hide.** Chinchilla-ish rule: ~20
tokens/param for adequate coverage. Our smallest models ate 0.26 epochs of
the corpus — single-digit tokens/param. Of course they collapsed at 440-901M
tokens regardless of vocab. Capacity answer was always obvious once you count
tokens properly.

**Watchdog hygiene costs less than investigation.** Half the wall-clock on the
parity run was a stopped run nobody reported (broken cron delivery, then silent
guard stops). Fixed: `check_run_health.py` prints only on problems, runs every
2 hours as cron, empty stdout = no message. Retire the job when COMPLETE.

---

## Archived experiments (pre-pivot; preserved for reference)

Full details in git history and individual commits. Only verdicts here.

### Training experiments (concluded — see Lessons above)

| Exp | Model | Tokens | Best bpb | Verdict |
|-----|-------|--------|----------|---------|
| 015 | pythia 70M / 50k | ~490M | **1.4699** | Champion baseline |
| 011c | m50m / 16k | ~90M | 1.5854 | 16k beats 4k by ~10% |
| 016 | pythia160 fixed / 50k | ~69M | 1.5890 | Arch fix confirmed, capacity NO |
| 014 | m50m / 50k | ~44M | 1.7256 | Confounded (eff_batch) |
| 010 | m50m / 4k | ~41M | 1.7596 | Vocab bottleneck |
| p160-parity | ours-160M / Pile | 1.638B (of 2.097B) | 1.3080 (inflated) | Did NOT establish parity — seed replay + instrument mismatch + 78% tokens |

LR calibration bracket (3e-4 vs 2e-4) paused at step 6,000/16,000 — inconclusive,
below 0.05 bpb floor. Kept checkpoint `exp002_best.pt` (keeper-protected).

Original pre-registry experiments (001-011) established BPE > byte-level (~30%
less surprise per byte), RoPE helps, early stopping works, 4k vocab creates
embedding bottleneck, 16k resolves it but doesn't solve capacity wall.

Full experiment registry in `experiments.json`. Checkpoint retention policy:
keep best + newest step + every 5000th + matched-anchor step + finals; deleted
89.2 GB, reclaimed 130 GB.

### Structural audit (completed)

Three Pythia mismatches fixed: parallel residuals (biggest win), partial RoPE
(`rotary_pct=0.25`), GELU already correct. Architecture mismatch caused collapse
at step 3900 — deep optimization surface, validation gradients diverge while
training gradients stay bounded. Sequential cascade revealed its weakness after
~100M tokens.

### Val fixture (completed)

Moved off the corrupted tail (which was inside the training set). New fixture:
last 1% of `pile_train_full_bpe_pythia_hf.bin` ([3204328669:], 32.4M non-overlapping
tokens). Verified by `verify_val_slice_identity.py`. Ours-70M gains 6.0% lead
(ctx 512) at matched tokens — directionally real but only against 70M, not the
pariy bar at 160M.

---

## Infrastructure (stable, operational)

- **`viz/arm.py`** — sanctioned launch gate. All future launches go through it.
- **`viz/dashboard.py`** — zero-deps HTML decision board. `--watch` rebuilds live.
- **`viz/probe.py`** — offline checkpoint X-ray (hidden norms, effective rank,
  attention entropy, locality, top-k gap).
- **`viz/registry.py`** — anti-circularity. Maps run dirs to arms, flags confounds.
- **`train/train.py`** — glass-box leading metrics (gnorm, logit_max, entropy)
  logged every 100 eval steps. Guard system (degrade, saturation) with proper fixes.
- **Watchdog + cron** — detached supervision, health checks, delivery relay fixed.
- **Chunked pause/resume** — RNG restore for CPU/CUDA/MPS, deterministic replay.
- **Test suite** — 290 passed, 5 skipped. Deterministic fixtures replace artifact
  dependencies. No skips added.
