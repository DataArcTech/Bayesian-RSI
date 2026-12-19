"""LoRA SFT training and LoRA merging (pure PyTorch/Transformers)."""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

from .inference import apply_chat_template, load_tokenizer
from .utils import ensure_dir, save_json


def _torch():
    import torch

    return torch


def encode_record(tokenizer, record: dict, max_seq_len: int) -> dict | None:
    """Tokenize a chat record, masking user/prompt tokens in labels.

    If the full sequence exceeds max_seq_len, the prompt is truncated from the
    left (keeping the assistant response intact); if the response itself is too
    long it is truncated and the example is kept only if >= 8 response tokens
    remain (short answers such as single-letter FinanceIQ options use a >=1
    token threshold).
    """
    messages = record.get("messages")
    if not messages:
        prompt = record.get("prompt", "")
        response = record.get("response", "")
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
    if len(messages) < 2:
        return None
    user_content = messages[0]["content"]
    assistant_content = messages[-1]["content"]
    if not user_content or not assistant_content:
        return None
    # For long-context tasks (e.g. PANORAMA), only the suffix that survives the
    # left-side max_seq_len truncation can be supervised. Pre-trim the prompt
    # text to avoid tokenizing tens of thousands of discarded tokens per example.
    max_prompt_chars = max(8000, int(max_seq_len) * 8)
    if len(user_content) > max_prompt_chars:
        user_content = user_content[-max_prompt_chars:]
    prompt_text = apply_chat_template(tokenizer, [{"role": "user", "content": user_content}], add_generation_prompt=True)
    full_text = apply_chat_template(
        tokenizer,
        [{"role": "user", "content": user_content}, {"role": "assistant", "content": assistant_content}],
        add_generation_prompt=False,
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    # Strip an accidental duplicated BOS if tokenizer adds one
    if tokenizer.bos_token_id is not None and full_ids and full_ids[0] == tokenizer.bos_token_id and (not prompt_ids or prompt_ids[0] != tokenizer.bos_token_id):
        full_ids = full_ids[1:]
    # Locate response start: find longest common prefix of prompt_ids and full_ids
    n_prefix = 0
    for a, b in zip(prompt_ids, full_ids):
        if a != b:
            break
        n_prefix += 1
    if n_prefix < max(1, len(prompt_ids) - 2):
        # Template mismatch fallback: find prompt suffix overlap; otherwise treat all but last 64 tokens as prompt
        n_prefix = min(len(prompt_ids), len(full_ids))
    response_ids = full_ids[n_prefix:]
    if len(response_ids) < 1:
        return None
    # Ensure assistant end-of-turn token is included if template added it
    budget = max_seq_len - len(response_ids)
    if budget < 16:
        response_ids = response_ids[: max(8, max_seq_len - 16)]
        prompt_ids = prompt_ids[-16:]
    else:
        prompt_ids = prompt_ids[-budget:] if len(prompt_ids) > budget else prompt_ids
    input_ids = prompt_ids + response_ids
    labels = [-100] * len(prompt_ids) + list(response_ids)
    if len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]
        labels = labels[:max_seq_len]
    return {"input_ids": input_ids, "labels": labels}


def load_records(path_or_records) -> list[dict]:
    if isinstance(path_or_records, (str, os.PathLike)):
        out = []
        with open(path_or_records, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out
    return list(path_or_records)


def _collate(batch: list[dict], pad_id: int):
    torch = _torch()
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, ex in enumerate(batch):
        L = len(ex["input_ids"])
        input_ids[i, :L] = torch.tensor(ex["input_ids"], dtype=torch.long)
        attention_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(ex["labels"], dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def train_lora(
    model_path: str,
    records_or_path,
    train_plan: dict,
    output_dir: str | os.PathLike,
    *,
    device: str = "cuda:0",
    seed: int = 42,
    log_every: int = 4,
    prompt_max_chars: int | None = None,
) -> tuple[Any, Any, dict]:
    """Train a LoRA adapter with plain PyTorch and return (model, tokenizer, stats)."""
    torch = _torch()
    from peft import LoraConfig, get_peft_model

    out_dir = ensure_dir(output_dir)
    tokenizer = load_tokenizer(model_path, padding_side="right")
    records = load_records(records_or_path)
    if prompt_max_chars:
        records = [
            r
            for r in records
            if len(r.get("messages", [{}])[0].get("content", r.get("prompt", ""))) <= prompt_max_chars
        ]
    max_seq_len = int(train_plan["max_seq_len"])
    encoded = []
    for r in records:
        e = encode_record(tokenizer, r, max_seq_len)
        if e:
            encoded.append(e)
    if not encoded:
        raise RuntimeError(f"No usable training examples for {output_dir}")
    rng = torch.Generator()
    rng.manual_seed(seed)
    order_perm = torch.randperm(len(encoded), generator=rng).tolist()

    t0 = time.time()
    from .inference import load_model

    model = load_model(model_path, device=device, for_training=True)
    # Prepare for k-bit training style (no cache + checkpointing)
    for p in model.parameters():
        p.requires_grad = False
    lora_cfg = LoraConfig(
        r=int(train_plan["lora_rank"]),
        lora_alpha=int(train_plan.get("lora_alpha", train_plan["lora_rank"] * 2)),
        lora_dropout=float(train_plan.get("lora_dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.config.use_cache = False
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception:
        try:
            model.gradient_checkpointing_enable()
        except Exception:
            pass
    try:
        model.enable_input_require_grads()
    except Exception:
        pass
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=float(train_plan["learning_rate"]), weight_decay=float(train_plan.get("weight_decay", 0.0)))
    num_steps = int(train_plan["num_steps"])
    batch_size = int(train_plan["batch_size"])
    grad_accum = int(train_plan["grad_accum"])
    warmup_steps = max(1, int(num_steps * float(train_plan.get("warmup_ratio", 0.05)))) if num_steps > 1 else 0

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, num_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    device_t = torch.device(device)
    model.train()
    loss_history: list[dict] = []
    cursor = 0
    micro_step = 0
    t_train = time.time()
    for step in range(num_steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            batch_examples = []
            for _ in range(batch_size):
                idx = order_perm[cursor % len(order_perm)]
                cursor += 1
                batch_examples.append(encoded[idx])
            batch = _collate(batch_examples, pad_id)
            batch = {k: v.to(device_t) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / grad_accum
            loss.backward()
            step_loss += float(loss.detach().cpu().item())
            micro_step += 1
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, float(train_plan.get("grad_clip", 1.0))))
        optimizer.step()
        scheduler.step()
        if step % log_every == 0 or step == num_steps - 1:
            mem_gb = 0.0
            try:
                mem_gb = torch.cuda.max_memory_allocated(device_t) / 1e9
            except Exception:
                pass
            rec = {
                "step": step,
                "loss": round(step_loss, 4),
                "lr": float(scheduler.get_last_lr()[0]),
                "grad_norm": round(grad_norm, 4),
                "elapsed": round(time.time() - t_train, 1),
                "max_mem_gb": round(mem_gb, 2),
            }
            loss_history.append(rec)
            print(f"[train] {rec}", flush=True)
    # Save adapter
    model.save_pretrained(str(out_dir / "adapter"))
    tokenizer.save_pretrained(str(out_dir / "adapter"))
    # restore generation-friendly settings
    model.config.use_cache = True
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    model.eval()
    stats = {
        "num_examples_available": len(records),
        "num_examples_usable": len(encoded),
        "num_trainable_params": n_trainable,
        "num_total_params": n_total,
        "trainable_pct": round(100.0 * n_trainable / max(1, n_total), 3),
        "num_steps": num_steps,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "max_seq_len": max_seq_len,
        "loss_history": loss_history,
        "train_wall_s": round(time.time() - t_train, 1),
        "total_wall_s": round(time.time() - t0, 1),
        "final_loss": loss_history[-1]["loss"] if loss_history else None,
        "adapter_path": str((out_dir / "adapter").resolve()),
    }
    return model, tokenizer, stats


def merge_lora_to_model(base_model_path: str, adapter_path: str, output_dir: str | os.PathLike, *, device: str = "cuda:0") -> dict:
    """Merge a LoRA adapter into the base model and save a standalone HF model."""
    torch = _torch()
    from peft import PeftModel

    t0 = time.time()
    out_dir = ensure_dir(output_dir)
    tokenizer = load_tokenizer(base_model_path, padding_side="left")
    from .inference import load_model

    model = load_model(base_model_path, device=device, for_training=False)
    model = PeftModel.from_pretrained(model, adapter_path)
    merged = model.merge_and_unload()
    merged.eval()
    merged.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(str(out_dir))
    mem_gb = 0.0
    try:
        mem_gb = torch.cuda.max_memory_allocated(torch.device(device)) / 1e9
    except Exception:
        pass
    return {"merged_model_dir": str(out_dir), "merge_wall_s": round(time.time() - t0, 1), "max_mem_gb": round(mem_gb, 2)}
