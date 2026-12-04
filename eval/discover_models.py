"""Open-weight model discovery → registry registration helper.

Scans data/incoming/ for known model folders and registers them
if not already in the registry. Run once after downloading new models:

    uv run python -m eval.discover_models
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.registry import get_registry


KNOWN_MODELS = {
    "hf:qwen3-1.7b": {
        "id": "hf:qwen3-1.7b",
        "label": "Qwen3-1.7B Instruction Tuned",
        "source": "huggingface",
        "hub_url": "https://huggingface.co/Qwen/Qwen3-1.7B",
        "license": "Apache-2.0",
        "status": "base",
        "config": {
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 151936,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "max_position_embeddings": 40960,
            "torch_dtype": "bfloat16",
        },
    },
    "hf:pythia70m-step1000": {
        "id": "hf:pythia70m-step1000",
        "label": "Pythia-70M Step 1000 (EleutherAI)",
        "source": "huggingface",
        "hub_url": "https://huggingface.co/EleutherAI/pythia-70m-deduped",
        "license": "MIT",
        "status": "reference",
    },
    "hf:pythia70m-reference": {
        "id": "hf:pythia70m-reference",
        "label": "Pythia-70M Reference Weights",
        "source": "huggingface",
        "hub_url": "https://huggingface.co/EleutherAI/pythia-70m",
        "license": "MIT",
        "status": "reference",
    },
}


def discover_and_register():
    """Scan for known models and register any that aren't already present."""
    reg = get_registry()
    registered_ids = {e["id"] for e in reg.list_all()}
    discovered = []

    for model_id, template in KNOWN_MODELS.items():
        if model_id in registered_ids:
            continue
        # Check if snapshot actually exists
        folder = Path(__file__).parent.parent / "data" / "incoming" / template.get("local_folder", "")
        if model_id == "hf:qwen3-1.7b":
            folder = Path(__file__).parent.parent / "data" / "incoming" / "qwen3-1.7b"
        elif model_id.startswith("hf:pythia"):
            local = template.get("local_folder", "")
            if local:
                folder = Path(__file__).parent.parent / "data" / "incoming" / local
            else:
                continue

        entry = dict(template)
        if folder.is_dir():
            entry["local_path"] = str(folder)
            entry["snapshot_hash"] = _dir_hash(folder)
        else:
            entry["local_path"] = None

        reg.register(entry)
        discovered.append(model_id)

    return discovered


def _dir_hash(path: Path) -> str | None:
    """Quick hash of a directory's contents."""
    import hashlib
    hasher = hashlib.sha256()
    try:
        for f in sorted(path.glob("**/*")):
            if f.is_file():
                hasher.update(str(f).encode())
        return hasher.hexdigest()[:12]
    except OSError:
        return None


if __name__ == "__main__":
    found = discover_and_register()
    if found:
        print(f"Registered {len(found)} new model(s): {', '.join(found)}")
    else:
        print("All known models already registered.")
    print(f"\nRegistry summary:\n{json.dumps(get_registry().summary(), indent=2)}")
