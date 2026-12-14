"""LoRA fine-tuning for Qwen3-1.7B on racing domain data.

Usage:
    uv run python scripts/finetune_lora.py --dataset data/racing_finetune/racing_qa_alpaca.json

Output:
    saves adapter weights to output_dir/lora_adapter/
    merges and saves full checkpoint to output_dir/merged/

Constraints:
    - MPS only (Apple Silicon), BF16 dtype
    - No CUDA, no bitsandbytes (QLoRA)
    - Small dataset: expect quick overfit, use for pipeline verification
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    Trainer,
)


class LossWrapper(torch.nn.Module):
    """Wrap any causal LM to compute cross-entropy loss from logits+labels."""
    def __init__(self, base_model):
        super().__init__()
        self.base = base_model

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        outputs = self.base(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )
        if hasattr(outputs, "logits"):
            logits = outputs.logits
        else:
            logits = outputs[0]

        # If no labels, just return logits (for inference/evaluation)
        if labels is None:
            return {"logits": logits}

        # Shift for causal LM loss: predict next token
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        pad_id = self.base.config.pad_token_id if self.base.config.pad_token_id else -100
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=pad_id,
        )
        return {"loss": loss, "logits": logits}


class RacingTrainer(Trainer):
    """Custom Trainer that handles Qwen3's missing loss output + tied embedding save issue."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        if "logits" in outputs:
            logits = outputs["logits"]
        elif isinstance(outputs, tuple):
            logits = outputs[0]
        else:
            raise ValueError("Expected 'logits' in model outputs")

        # If no labels, return zero loss (evaluation/inference path)
        if "labels" not in inputs or inputs["labels"] is None:
            loss = torch.tensor(0.0, device=logits.device, requires_grad=True)
            return (loss, {"logits": logits}) if return_outputs else loss

        labels = inputs["labels"]
        base = model.base if hasattr(model, "base") else model
        pad_id = base.config.pad_token_id if base.config.pad_token_id else -100
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=pad_id,
        )
        return (loss, {"logits": logits}) if return_outputs else loss

    def _save(self, output_dir=None, state_dict=None):
        """Override save to handle tied embeddings (lm_head ≈ embed_tokens).
        
        LoRA with tied embeddings causes safetensors to complain about shared memory.
        Solution: save adapter-only during training checkpoints; merge_and_unload for final output.
        """
        lora_model = self.model.base if hasattr(self.model, "base") else self.model
        adapter_dir = Path(output_dir) / "lora_adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        lora_model.save_pretrained(str(adapter_dir), safe_serialization=True)


def build_dataset(json_path):
    """Load Alpaca-format JSON → HuggingFace Dataset."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    examples = []
    for item in data:
        instr = item.get("instruction", "")
        inp = item.get("input", "")
        out = item.get("output", "")

        prompt = f"{instr}\n\n{inp}\n\n" if inp else f"{instr}\n\n"
        text = prompt + out
        examples.append({"text": text})

    ds = Dataset.from_dict({"text": [e["text"] for e in examples]})
    return ds


def load_tokenizer(model_id):
    """Load tokenizer, set pad token if missing."""
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def build_trainer(model_id, dataset, tokenizer, args):
    """Build PEFT + Trainer for LoRA fine-tuning."""
    print(f"Loading model: {model_id}")
    device_str = "mps" if torch.backends.mps.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, trust_remote_code=True,
    )
    model = model.to(device_str)

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )

    print(f"Applying LoRA: r={args.lora_rank}, alpha={args.lora_alpha}")
    lora_model = get_peft_model(model, lora_config)
    lora_model.print_trainable_parameters()

    wrapped_model = LossWrapper(lora_model)

    # Tokenize — explicitly clone input_ids into labels
    def tokenize(examples):
        tok_out = tokenizer(
            examples["text"], truncation=True, max_length=args.max_seq_len, padding=False,
        )
        tok_out["labels"] = [ids[:] for ids in tok_out["input_ids"]]
        return tok_out

    tokenized_ds = dataset.map(tokenize, batched=True, remove_columns=["text"])

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=1,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=3,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        bf16=True,
        fp16=False,
        report_to="none",
        dataloader_num_workers=0,
        optim="adamw_torch",
        remove_unused_columns=False,
        eval_strategy="no",
        eval_accumulation_steps=1,
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, padding=True, max_length=args.max_seq_len,
    )

    trainer = RacingTrainer(
        model=wrapped_model,
        args=training_args,
        train_dataset=tokenized_ds,
        data_collator=data_collator,
    )

    return trainer, wrapped_model, tokenizer


def merge_and_save(trainer, model, tokenizer, output_dir):
    """Merge LoRA weights into base model and save combined checkpoint."""
    print("\n--- Merging LoRA adapter into base model ---")
    lora_model = model.base if isinstance(model, LossWrapper) else model
    merged_model = lora_model.merge_and_unload()

    merged_dir = Path(output_dir) / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)

    print(f"Saving merged model to {merged_dir}...")
    merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))

    adapter_dir = Path(output_dir) / "lora_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    lora_model.save_pretrained(str(adapter_dir))

    return merged_dir


def test_generate(base_model, tokenizer, prompts, device="mps"):
    """Quick generation test on merged model."""
    print("\n--- Generation test ---")
    gen_kwargs = dict(max_new_tokens=64, temperature=0.7, top_k=40, do_sample=True)

    for prompt in prompts[:3]:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        outputs = base_model.generate(**inputs, **gen_kwargs)
        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"\nPrompt: {prompt[:80]}...")
        print(f"Output: {generated[len(prompt):][:200]}")
        print("---")


def main():
    parser = argparse.ArgumentParser(description="LoRA finetune Qwen3-1.7B on racing data")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B", help="HF repo ID or local path")
    parser.add_argument("--dataset", required=True, help="Path to alpaca-format JSON")
    parser.add_argument("--output-dir", default="runs/racing_lora", help="Output directory")
    parser.add_argument("--epochs", type=int, default=2, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--lora-rank", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--max-seq-len", type=int, default=512, help="Max sequence length")
    parser.add_argument("--test-prompts", nargs="*", default=[], help="Test prompts after merge")
    parser.add_argument("--no-merge", action="store_true", help="Skip merging")
    args = parser.parse_args()

    model_id = args.model
    if not Path(model_id).is_dir():
        print(f"Loading model from HuggingFace: {model_id}")

    if not torch.backends.mps.is_available():
        print("WARNING: MPS not available! Training will be slow on CPU.")

    print(f"Loading dataset from {args.dataset}...")
    dataset = build_dataset(args.dataset)
    print(f"Dataset: {len(dataset)} examples, {len(dataset[0]['text'])} chars avg")

    tokenizer = load_tokenizer(model_id)
    print(f"Tokenizer vocab: {tokenizer.vocab_size}")

    trainer, model, tok = build_trainer(model_id, dataset, tokenizer, args)

    print("\n=== Starting training ===")
    train_result = trainer.train()
    print(f"\nTraining complete. Loss: {train_result.training_loss:.4f}")
    print(f"Steps: {train_result.global_step}")

    if torch.backends.mps.is_available():
        mem_info = torch.mps.current_allocated_memory()
        mem_driver = torch.mps.driver_allocated_memory()
        print(f"MPS memory: allocated={mem_info/1024**2:.0f}MB, driver={mem_driver/1024**2:.0f}MB")

    if not args.no_merge:
        merged_dir = merge_and_save(trainer, model, tokenizer, args.output_dir)
        print(f"\nMerged checkpoint saved to: {merged_dir}")

        # Get merged base model for testing
        gen_model = model.base.merge_and_unload() if isinstance(model, LossWrapper) else model.merge_and_unload()

        if args.test_prompts:
            device = next(gen_model.parameters()).device
            test_generate(gen_model, tokenizer, args.test_prompts, device=device)
        elif torch.backends.mps.is_available():
            test_prompts = [
                "What should I know about tire pressures?",
                "How do I fix understeer?",
                "What brake bias should I use?",
                "How do I race in the rain?",
            ]
            device = next(gen_model.parameters()).device
            test_generate(gen_model, tokenizer, test_prompts, device=device)

    print("\nDone!")


if __name__ == "__main__":
    main()
