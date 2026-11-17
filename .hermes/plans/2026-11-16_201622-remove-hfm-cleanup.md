# Remove HFM Cleanup Plan

> **For Hermes:** Execute task-by-task. Update this plan with completion markers before implementation so an interrupted run remains auditable.

**Goal:** Remove the retired HFM provider dependency while preserving the Observatory's useful local activity panels.

**Current state:** CommandCode is the active Hermes provider path. HFM provider entries were removed from both root and default-profile Hermes configs. The `llm-lab` Observatory still contains historical HFM inference-collector code, UI wording, docs, and tests.

**Acceptance criteria:**
- No active Hermes config contains `providers.hfm`.
- Observatory no longer probes HFM or claims live HFM routing.
- Remaining activity panels work without an HFM database.
- Tests pass; cleanup is committed with a verifiable commit hash.

## Tasks

### 1. Document and lock the intended behavior

- [x] Record this plan before code changes.
- [x] Remove `providers.hfm` through `hermes config unset` in both config homes.
- [x] Remove HFM health probing and HFM-specific UI/docs wording while retaining historical request-log compatibility.
- [x] Keep the historical inference panel explicitly non-live; it does not imply active HFM routing.

### 2. Add regression tests first

Files: `tests/test_activity.py`, `tests/test_viz_server.py`.

- Assert the activity payload contains only supported live/local streams.
- Assert no HFM health probe is attempted.
- Assert the server constructs and serves `/api/activity` with the remaining streams.
- Run targeted tests and confirm RED before implementation.

### 3. Remove HFM implementation

Files: `viz/activity.py`, `viz/server.py`.

- Remove HFM constants, `_hfm_proxy_status`, `collect_inference`, and HFM arguments.
- Remove the inference job from `collect_activity` and HFM fields from `ActivityStore`.
- Keep independent degradation and privacy redaction for remaining streams.

### 4. Remove HFM UI and documentation

Files: `viz/ui/index.html`, `viz/ui/app.js`, `VISUAL-OBSERVATORY.md`.

- Remove the inference panel and its map color/registry entry, or rename it only if a real non-HFM source exists.
- Remove HFM-specific environment variables and health/freshness caveats.
- Document the remaining activity sources accurately.

### 5. Verify and commit

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m py_compile viz/activity.py viz/server.py
 git diff --check
 git grep -n -i 'HFM' -- ':!*.pt' ':!*.bin'
 git status --short --branch
```

Expected: tests green; only intentional historical notes remain, or zero HFM references if the full removal is complete. Commit with a focused message such as:

```bash
git add .hermes/plans viz tests VISUAL-OBSERVATORY.md
git commit -m "chore(viz): remove retired HFM activity path"
```
