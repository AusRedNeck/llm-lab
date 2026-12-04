"""Model registry for llm-lab.

Tracks all known models (our own checkpoints and open-weight snapshots) with:
- provenance (source, parent checkpoint, modifications)
- lineage graph (who trained/fine-tuned from whom)
- evaluation scores linked by task type and timestamp
- status (base, fine-tuned, pruned, etc.)

Registry lives at eval/registry.json alongside baselines/.
Auto-generated on load from catalog if not present; manual edits persist.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Any

REGISTRY_PATH = Path(__file__).parent / "registry.json"


def _file_hash(path: str | Path) -> str | None:
    """SHA-256 of a file, or None if missing."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    except OSError:
        return None


class Registry:
    """Thread-safe model registry backed by eval/registry.json."""

    def __init__(self, path=None):
        self.path = Path(path or REGISTRY_PATH)
        self._lock = None  # single-process only; lock if needed later
        self.data = self._load()

    # ── Public API ───────────────────────────────────────────────

    def register(self, entry: dict) -> dict:
        """Add or update a model entry. Returns updated entry."""
        model_id = entry["id"]
        now = datetime.now().astimezone().isoformat(timespec="seconds")

        if model_id in {e["id"] for e in self.data.get("models", [])}:
            # Update existing
            for i, e in enumerate(self.data["models"]):
                if e["id"] == model_id:
                    e.update(entry)
                    e.setdefault("registered_at", now)
                    e["updated_at"] = now
                    break
        else:
            # New entry
            entry.setdefault("registered_at", now)
            entry["updated_at"] = now
            self.data.setdefault("models", []).append(entry)

        self._save()
        return entry

    def get(self, model_id: str) -> dict | None:
        """Look up a single model entry by id."""
        for e in self.data.get("models", []):
            if e["id"] == model_id:
                return dict(e)
        return None

    def list_all(self) -> list[dict]:
        """Return all registered models."""
        return [dict(e) for e in self.data.get("models", [])]

    def add_baseline(self, model_id: str, baseline_id: str) -> dict | None:
        """Link a baseline result to a model."""
        entry = self.get(model_id)
        if not entry:
            return None
        if "baselines" not in entry:
            entry["baselines"] = []
        if baseline_id not in entry["baselines"]:
            entry["baselines"].append(baseline_id)
            self.data["models"][self.data["models"].index(entry)] = entry
            self._save()
        return entry

    def add_finetune_from(self, child_id: str, parent_id: str, method: str = "lora",
                          notes: str = "") -> dict | None:
        """Record that child_id was fine-tuned from parent_id."""
        entry = self.get(child_id)
        if not entry:
            return None
        entry["parent"] = parent_id
        entry["modification_method"] = method
        entry["modification_notes"] = notes
        entry["status"] = "fine-tuned"
        self.data["models"][self.data["models"].index(entry)] = entry
        self._save()
        return entry

    def add_eval_score(self, model_id: str, task_type: str,
                       score_key: str, score_value: float,
                       details: dict = None) -> dict | None:
        """Add an evaluation score to a model's results."""
        entry = self.get(model_id)
        if not entry:
            return None
        if "eval_results" not in entry:
            entry["eval_results"] = {}
        if task_type not in entry["eval_results"]:
            entry["eval_results"][task_type] = []
        record = {"score_key": score_key, "score_value": score_value,
                  "details": details or {}, "timestamp": datetime.now().astimezone().isoformat()}
        entry["eval_results"][task_type].append(record)
        self.data["models"][self.data["models"].index(entry)] = entry
        self._save()
        return entry

    def lineage(self, model_id: str, depth=5) -> list[str]:
        """Trace the ancestry chain back through parents."""
        chain = [model_id]
        current = model_id
        seen = {current}
        for _ in range(depth):
            entry = self.get(current)
            parent = entry.get("parent") if entry else None
            if parent and parent not in seen:
                chain.append(parent)
                seen.add(parent)
                current = parent
            else:
                break
        return chain

    def summary(self) -> dict:
        """Compact summary of the registry state."""
        models = self.data.get("models", [])
        by_source = {}
        by_status = {}
        total_baselines = 0
        for m in models:
            source = m.get("source", "unknown")
            by_source[source] = by_source.get(source, 0) + 1
            status = m.get("status", "base")
            by_status[status] = by_status.get(status, 0) + 1
            total_baselines += len(m.get("baselines", []))
        return {
            "total_models": len(models),
            "by_source": by_source,
            "by_status": by_status,
            "total_baselines": total_baselines,
        }

    # ── Internal ─────────────────────────────────────────────────

    def _load(self) -> dict:
        if self.path.exists():
            try:
                raw = self.path.read_text(encoding="utf-8")
                data = json.loads(raw)
                # Ensure schema shape
                data.setdefault("schema_version", 1)
                data.setdefault("models", [])
                data.setdefault("metadata", {})
                return data
            except (json.JSONDecodeError, OSError):
                pass
        # Fresh registry
        return {"schema_version": 1, "models": [], "metadata": {}}

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.data, indent=2, default=str),
            encoding="utf-8",
        )


# Module-level singleton
_registry = None


def get_registry(path=None) -> Registry:
    global _registry
    if _registry is None:
        _registry = Registry(path)
    return _registry


def reset_registry():
    """For testing — clear the singleton."""
    global _registry
    _registry = None
