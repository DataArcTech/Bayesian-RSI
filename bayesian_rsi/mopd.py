"""MOPD-style multi-teacher on-policy distillation for cross-generation merge.

Two stages (both run as single-card subprocesses via ``python -m bayesian_rsi.mopd``):

1. ``stage='rollout'``:
   - student M_t generates responses on prompts of one task;
   - teacher = M_t + the task's best validation LoRA adapter scores every
     response token and caches its top-K distribution.
2. ``stage='train'``:
   - student M_t is trained with a LoRA adapter using reverse-KL distillation
     on the cached teacher top-K distributions, plus optional trajectory /
     anchor / gold SFT regularizers;
   - adapter is merged into a standalone HF model M_{t+1}.

The old static SFT crossgen stays available through ``crossgen_mode='sft'``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

from .data import load_anchor_examples, to_chat_records
from .inference import apply_chat_template, load_model, load_tokenizer, generate_batch
from .training import encode_record, merge_lora_to_model
from .utils import ensure_dir, load_json, read_jsonl, save_json, seeded_rng, write_jsonl

DEFAULT_MOPD_CONFIG: dict[str, Any] = {
    "prompts_per_task": 384,
    "shards_per_task": 1,
    "rollout_temperature": 0.7,
    "rollout_top_p": 0.9,
    "rollout_max_new_tokens": None,
    "rollout_batch_size": 4,
    "teacher_top_k": 32,
    "teacher_batch_size": 2,
    "distill_temperature": 1.0,
    "distill_objective": "reverse_kl",  # reverse_kl | forward_kl | ce_teacher_top1
    "loss_weights": {
        "distill": 1.0,
        "trajectory": 0.1,
        "anchor": 0.1,
        "gold": 0.0,
    },
    "batch_mix": {
        "distill": 0.8,
        "trajectory": 0.1,
        "anchor": 0.1,
        "gold": 0.0,
    },
    "refresh_rounds": 1,
}


def _torch():
    import torch

    return torch


def _f(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def _prepare_prompt_records(data_path: str | Path) -> list[dict]:
    records = read_jsonl(data_path)
    out: list[dict] = []
    for i, r in enumerate(records):
        msgs = r.get("messages")
        if isinstance(msgs, list) and msgs:
            user = ""
            gold = ""
            for m in msgs:
                if m.get("role") == "user":
                    user = str(m.get("content", ""))
                elif m.get("role") == "assistant":
                    gold = str(m.get("content", ""))
            if not user:
                continue
            out.append({"id": r.get("id", i), "prompt": user, "gold": gold, "source": r.get("source", "")})
        else:
            prompt = str(r.get("prompt", ""))
            if not prompt:
                continue
            out.append({"id": r.get("id", i), "prompt": prompt, "gold": str(r.get("response", "")), "source": r.get("source", "")})
    return out


def _select_shard_prompts(
    data_path: str | Path, task: str, max_prompts: int, shard_index: int, num_shards: int, seed: int
) -> list[dict]:
    records = _prepare_prompt_records(data_path)
    rng = seeded_rng("mopd_prompts", task, int(seed))
    idx = list(range(len(records)))
    rng.shuffle(idx)
    n_sel = min(int(max_prompts), len(records)) if int(max_prompts) > 0 else len(records)
    selected = [records[i] for i in idx[:n_sel]]
    if num_shards <= 1:
        return selected
    return [selected[i] for i in range(int(shard_index), len(selected), int(num_shards))]


def _free_model(model) -> None:
    torch = _torch()
    try:
        del model
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _teacher_score_samples(
    teacher_model,
    tokenizer,
    encoded: list[dict],
    device: str,
    *,
    top_k: int,
    distill_temperature: float,
    batch_size: int = 2,
) -> list[dict]:
    """Score encoded prompt+student-response sequences with the teacher model.

    For each response token at position t (labels[t] != -100), the teacher's
    distribution at position t-1 predicts it. We store top-K probabilities and
    token ids; prompt tokens are ignored.
    """
    torch = _torch()
    teacher_model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    out: list[dict] = []
    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        max_len = max(len(ex["input_ids"]) for ex in chunk)
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for i, ex in enumerate(chunk):
            L = len(ex["input_ids"])
            input_ids[i, :L] = torch.tensor(ex["input_ids"], dtype=torch.long, device=device)
            attention_mask[i, :L] = 1
        with torch.inference_mode():
            logits = teacher_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        for i, ex in enumerate(chunk):
            labels = ex["labels"]
            positions = [p for p, l in enumerate(labels) if l != -100]
            if not positions:
                continue
            prev = torch.tensor([p - 1 for p in positions], dtype=torch.long, device=device)
            row_logits = logits[i, prev, :].float()
            if abs(distill_temperature - 1.0) > 1e-6:
                row_logits = row_logits / float(distill_temperature)
            k = min(int(top_k), row_logits.shape[-1])
            vals, idx = torch.topk(row_logits, k=k, dim=-1)
            probs = torch.softmax(vals, dim=-1)
            rec = dict(ex)
            rec["teacher_topk_indices"] = idx.to(torch.int32).cpu()
            rec["teacher_topk_probs"] = probs.to(torch.float16).cpu()
            out.append(rec)
        del input_ids, attention_mask, logits
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    return out


def run_rollout_spec(spec: dict) -> dict:
    """Stage 1: student rollout + teacher token-level top-K scoring for one task shard."""
    t0 = time.time()
    torch = _torch()
    out_dir = ensure_dir(spec["output_dir"])
    task = spec["task"]
    student_path = spec["student_model"]
    teacher_base = spec.get("teacher_base_model") or student_path
    teacher_adapter = spec.get("teacher_adapter")
    if not teacher_adapter:
        raise ValueError(f"MOPD rollout requires teacher_adapter for task {task}")
    data_path = spec["data_path"]
    max_prompts = int(spec.get("max_prompts", 384))
    shard_index = int(spec.get("shard_index", 0))
    num_shards = int(spec.get("num_shards", 1))
    seed = int(spec.get("seed", 42))
    max_seq_len = int(spec.get("max_seq_len", 768))
    max_new_tokens = int(spec["max_new_tokens"])
    temperature = float(spec.get("rollout_temperature", 0.7))
    top_p = float(spec.get("rollout_top_p", 0.9))
    rollout_batch_size = int(spec.get("rollout_batch_size", 4))
    teacher_top_k = int(spec.get("teacher_top_k", 32))
    teacher_batch_size = int(spec.get("teacher_batch_size", 2))
    distill_temperature = float(spec.get("distill_temperature", 1.0))
    device = spec.get("device", "cuda:0")

    prompts_records = _select_shard_prompts(data_path, task, max_prompts, shard_index, num_shards, seed)
    prompts = [r["prompt"] for r in prompts_records]
    print(
        f"[mopd][rollout][{task}][shard {shard_index}/{num_shards}] prompts={len(prompts)} "
        f"max_new_tokens={max_new_tokens} max_seq_len={max_seq_len}",
        flush=True,
    )

    tokenizer = load_tokenizer(student_path, padding_side="left")
    if not prompts:
        trace_path = out_dir / "trace.pt"
        torch.save([], trace_path)
        result = {
            "stage": "rollout",
            "task": task,
            "shard_index": shard_index,
            "num_shards": num_shards,
            "n_prompts": 0,
            "n_traces": 0,
            "trace_path": str(trace_path.resolve()),
            "wall_s": round(time.time() - t0, 1),
        }
        save_json(result, out_dir / "result.json")
        return result

    student = load_model(student_path, device=device, for_training=False)
    responses = generate_batch(
        student,
        tokenizer,
        prompts,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        batch_size=rollout_batch_size,
        device=device,
        verbose=True,
    )
    _free_model(student)

    encoded: list[dict] = []
    skipped = 0
    for r, resp in zip(prompts_records, responses):
        if not (resp or "").strip():
            skipped += 1
            continue
        rec = {
            "messages": [
                {"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": resp},
            ]
        }
        e = encode_record(tokenizer, rec, max_seq_len)
        if not e:
            skipped += 1
            continue
        encoded.append(
            {
                "task": task,
                "id": r.get("id", ""),
                "input_ids": e["input_ids"],
                "labels": e["labels"],
                "response_chars": len(resp),
            }
        )
    print(f"[mopd][rollout][{task}] generated={len(responses)} encoded={len(encoded)} skipped={skipped}", flush=True)

    if encoded:
        teacher = load_model(teacher_base, device=device, adapter_path=teacher_adapter, for_training=False)
        scored = _teacher_score_samples(
            teacher,
            tokenizer,
            encoded,
            device,
            top_k=teacher_top_k,
            distill_temperature=distill_temperature,
            batch_size=teacher_batch_size,
        )
        _free_model(teacher)
    else:
        scored = []

    # Save compact tensors (CPU)
    trace_items: list[dict] = []
    resp_token_total = 0
    for ex in scored:
        labels = ex["labels"]
        inp = torch.tensor(ex["input_ids"], dtype=torch.long)
        lab = torch.tensor(labels, dtype=torch.long)
        n_resp = int(sum(1 for l in labels if l != -100))
        resp_token_total += n_resp
        trace_items.append(
            {
                "task": ex["task"],
                "id": ex.get("id", ""),
                "input_ids": inp,
                "labels": lab,
                "teacher_topk_indices": ex["teacher_topk_indices"].to(torch.long),
                "teacher_topk_probs": ex["teacher_topk_probs"],
                "n_response_tokens": n_resp,
            }
        )
    trace_path = out_dir / "trace.pt"
    torch.save(trace_items, trace_path)
    result = {
        "stage": "rollout",
        "task": task,
        "shard_index": shard_index,
        "num_shards": num_shards,
        "teacher_adapter": teacher_adapter,
        "data_path": data_path,
        "n_prompts": len(prompts),
        "n_encoded": len(encoded),
        "n_traces": len(trace_items),
        "n_skipped": skipped,
        "avg_response_tokens": round(resp_token_total / max(1, len(trace_items)), 2),
        "avg_response_chars": round(
            sum(x.get("response_chars", 0) for x in encoded) / max(1, len(encoded)), 1
        ),
        "max_seq_len": max_seq_len,
        "teacher_top_k": teacher_top_k,
        "trace_path": str(trace_path.resolve()),
        "wall_s": round(time.time() - t0, 1),
    }
    save_json(result, out_dir / "result.json")
    print(
        f"[mopd][rollout][{task}] traces={len(trace_items)} avg_resp_tokens={result['avg_response_tokens']} "
        f"wall_s={result['wall_s']}",
        flush=True,
    )
    return result


# ---------------------------------------------------------------------------
# Stage 2: student distillation training
# ---------------------------------------------------------------------------

def _encode_aux_records(tokenizer, records: list[dict], max_seq_len: int, kind: str) -> list[dict]:
    out = []
    for r in records:
        rec = r
        if "messages" not in rec:
            prompt = str(r.get("prompt", ""))
            response = str(r.get("response", ""))
            if not prompt or not response:
                continue
            rec = {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]}
        e = encode_record(tokenizer, rec, max_seq_len)
        if not e:
            continue
        out.append(
            {
                "kind": kind,
                "task": str(r.get("task", "")),
                "id": r.get("id", ""),
                "input_ids": e["input_ids"],
                "labels": e["labels"],
            }
        )
    return out


def _pad_collate(batch: list[dict], pad_id: int):
    torch = _torch()
    max_len = max(len(ex["input_ids"]) for ex in batch)
    bs = len(batch)
    input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
    labels = torch.full((bs, max_len), -100, dtype=torch.long)
    for i, ex in enumerate(batch):
        ids = ex["input_ids"]
        lab = ex["labels"]
        if isinstance(ids, torch.Tensor):
            ids = ids.to(dtype=torch.long, device="cpu")
        else:
            ids = torch.tensor(ids, dtype=torch.long)
        if isinstance(lab, torch.Tensor):
            lab = lab.to(dtype=torch.long, device="cpu")
        else:
            lab = torch.tensor(lab, dtype=torch.long)
        L = len(ids)
        input_ids[i, :L] = ids
        attention_mask[i, :L] = 1
        labels[i, :L] = lab
    return input_ids, attention_mask, labels


def _distill_token_loss(row_logits, topk_idx, topk_probs, objective: str, temperature: float, device: str):
    """Return per-response-token distillation loss tensor (length n_resp)."""
    torch = _torch()
    import torch.nn.functional as F

    if abs(temperature - 1.0) > 1e-6:
        row_logits = row_logits / float(temperature)
    idx = topk_idx.to(device=device, dtype=torch.long)
    p = topk_probs.to(device=device, dtype=torch.float32)
    p = p.clamp_min(1e-12)
    p = p / p.sum(dim=-1, keepdim=True)
    if objective == "ce_teacher_top1":
        top1 = idx[:, 0]
        logp = F.log_softmax(row_logits, dim=-1)
        return -logp.gather(1, top1.unsqueeze(1)).squeeze(1)
    logp_full = F.log_softmax(row_logits, dim=-1)
    q_topk = logp_full.gather(1, idx)
    if objective == "forward_kl":
        # q restricted to teacher support, renormalised
        q_prob = F.softmax(row_logits.gather(1, idx), dim=-1).clamp_min(1e-12)
        return (q_prob * (torch.log(q_prob) - torch.log(p))).sum(dim=-1)
    # default: reverse KL KL(p_T || q_student) on teacher top-K support
    return (p * (torch.log(p) - q_topk)).sum(dim=-1)


def _sample_batch(
    pools: dict[str, list[dict]],
    mix: dict[str, float],
    batch_size: int,
    rng: random.Random,
) -> list[dict]:
    available = [k for k, v in pools.items() if v]
    if not available:
        return []
    weights = {k: max(0.0, _f(mix.get(k, 0.0))) for k in available}
    s = sum(weights.values())
    if s <= 0:
        weights = {available[0]: 1.0}
        s = 1.0
    kinds = list(weights.keys())
    probs = [weights[k] / s for k in kinds]
    # Prefer explicit quotas when possible; otherwise categorical sampling.
    batch = []
    for _ in range(batch_size):
        r = rng.random()
        acc = 0.0
        chosen = kinds[-1]
        for k, pr in zip(kinds, probs):
            acc += pr
            if r <= acc:
                chosen = k
                break
        pool = pools[chosen]
        batch.append(pool[rng.randrange(len(pool))])
    return batch


def run_train_spec(spec: dict) -> dict:
    """Stage 2: train student via cached-teacher distillation + optional SFT regularizers."""
    t0 = time.time()
    torch = _torch()
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model

    out_dir = ensure_dir(spec["output_dir"])
    base_model_path = spec["base_model"]
    model_out = Path(spec["model_output_dir"])
    gen = int(spec.get("gen", 1))
    train_plan = spec["train_plan"]
    max_seq_len = int(train_plan["max_seq_len"])
    device = spec.get("device", "cuda:0")
    seed = int(spec.get("seed", 42))
    loss_weights = spec.get("loss_weights") or DEFAULT_MOPD_CONFIG["loss_weights"]
    batch_mix = spec.get("batch_mix") or DEFAULT_MOPD_CONFIG["batch_mix"]
    objective = str(spec.get("distill_objective", "reverse_kl"))
    distill_temperature = float(spec.get("distill_temperature", 1.0))
    refresh_rounds = int(spec.get("refresh_rounds", 1) or 1)

    tokenizer = load_tokenizer(base_model_path, padding_side="right")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Load Stage-1 traces
    pools: dict[str, list[dict]] = {"distill": [], "trajectory": [], "anchor": [], "gold": []}
    for p in spec.get("trace_paths", []):
        try:
            items = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as e:
            print(f"[mopd][train] failed to load trace {p}: {e}", flush=True)
            continue
        for it in items:
            it = dict(it)
            it["kind"] = "distill"
            pools["distill"].append(it)
    n_traces = len(pools["distill"])

    traj_records = spec.get("trajectories", []) or []
    pools["trajectory"] = _encode_aux_records(tokenizer, traj_records, max_seq_len, "trajectory")
    n_traj = len(pools["trajectory"])

    anchor_count = int(spec.get("anchor_count", 64))
    anchor_ratio = float(spec.get("anchor_ratio", 0.1))
    n_anchor_req = max(anchor_count, 0)
    if anchor_ratio and n_anchor_req:
        base_total = max(1, n_traces + n_traj)
        n_anchor_req = max(n_anchor_req, int(base_total * anchor_ratio / max(1e-6, 1.0 - anchor_ratio)))
    n_anchor_req = min(n_anchor_req, 512)
    if n_anchor_req > 0 and spec.get("data_root"):
        anchors = load_anchor_examples(spec["data_root"], n=n_anchor_req, seed=seed)
        anchor_chat = to_chat_records(anchors, source="anchor", group="anchor")
        pools["anchor"] = _encode_aux_records(tokenizer, anchor_chat, max_seq_len, "anchor")
    n_anchor = len(pools["anchor"])

    if float(loss_weights.get("gold", 0.0)) > 0.0 and spec.get("gold_paths"):
        gold_records: list[dict] = []
        for gp in spec["gold_paths"]:
            gold_records.extend(read_jsonl(gp))
        pools["gold"] = _encode_aux_records(tokenizer, gold_records, max_seq_len, "gold")
    n_gold = len(pools["gold"])

    total_examples = sum(len(x) for x in pools.values())
    if total_examples == 0:
        raise RuntimeError(f"No MOPD training examples for {out_dir}")
    counts = {
        "task_data": n_traces,
        "trajectories": n_traj,
        "anchor": n_anchor,
        "gold": n_gold,
    }
    print(
        f"[mopd][train] examples: distill={n_traces} traj={n_traj} anchor={n_anchor} gold={n_gold} "
        f"objective={objective} T={distill_temperature}",
        flush=True,
    )

    # Build student model + LoRA (mirrors training.train_lora)
    model = load_model(base_model_path, device=device, for_training=True)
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
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(train_plan["learning_rate"]),
        weight_decay=float(train_plan.get("weight_decay", 0.0)),
    )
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
    model.train()
    rng = random.Random(seed + 1000 * gen + 17)
    loss_history: list[dict] = []
    t_train = time.time()
    for step in range(num_steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_kinds: dict[str, dict[str, float]] = {}
        for _ in range(grad_accum):
            batch_examples = _sample_batch(pools, batch_mix, batch_size, rng)
            if not batch_examples:
                continue
            input_ids, attention_mask, labels = _pad_collate(batch_examples, pad_id)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits = out.logits  # keep dtype; slice per sample below
            weighted_sum = torch.zeros((), device=device, dtype=torch.float32)
            token_total = 0
            for i, ex in enumerate(batch_examples):
                pos = (labels[i] != -100).nonzero(as_tuple=False).squeeze(1)
                if pos.numel() == 0:
                    continue
                prev = pos - 1
                row_logits = logits[i, prev, :].float()
                kind = ex.get("kind", "distill")
                if kind == "distill":
                    loss_tok = _distill_token_loss(
                        row_logits,
                        ex["teacher_topk_indices"],
                        ex["teacher_topk_probs"],
                        objective,
                        distill_temperature,
                        device,
                    )
                else:
                    gold_ids = labels[i, pos]
                    loss_tok = F.cross_entropy(row_logits, gold_ids, reduction="none")
                w = _f(loss_weights.get(kind, 1.0))
                weighted_sum = weighted_sum + w * loss_tok.sum()
                token_total += int(loss_tok.numel())
                sk = step_kinds.setdefault(kind, {"loss": 0.0, "calls": 0})
                sk["loss"] += float(loss_tok.detach().mean().cpu().item())
                sk["calls"] += 1
            if token_total == 0:
                continue
            loss = weighted_sum / float(token_total)
            (loss / float(grad_accum)).backward()
            step_loss += float(loss.detach().cpu().item()) / float(grad_accum)
            del out, logits
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, float(train_plan.get("grad_clip", 1.0))))
        optimizer.step()
        scheduler.step()
        if step % 4 == 0 or step == num_steps - 1:
            rec = {
                "step": step,
                "loss": round(step_loss, 4),
                "lr": float(scheduler.get_last_lr()[0]),
                "grad_norm": round(grad_norm, 4),
                "elapsed": round(time.time() - t_train, 1),
                "max_mem_gb": round(torch.cuda.max_memory_allocated(torch.device(device)) / 1e9, 2)
                if torch.cuda.is_available()
                else 0.0,
                "kind_losses": {k: round(v["loss"] / max(1, v["calls"]), 4) for k, v in step_kinds.items()},
            }
            loss_history.append(rec)
            print(f"[mopd][train] {rec}", flush=True)

    adapter_dir = Path(out_dir) / "adapters" / f"M{gen}"
    ensure_dir(adapter_dir)
    model.save_pretrained(str(adapter_dir / "adapter"))
    tokenizer.save_pretrained(str(adapter_dir / "adapter"))
    model.config.use_cache = True
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    del optimizer, model
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    merge_stats = {}
    if not spec.get("skip_merge", False):
        merge_stats = merge_lora_to_model(
            base_model_path, str(adapter_dir / "adapter"), str(model_out), device=device
        )
        next_model = str(Path(model_out).resolve())
    else:
        next_model = base_model_path

    train_stats = {
        "num_examples_available": total_examples,
        "num_examples_usable": total_examples,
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
        "adapter_path": str((adapter_dir / "adapter").resolve()),
    }
    stats_meta_path = Path(out_dir) / "mopd_dataset_stats.json"
    save_json(
        {
            "counts": counts,
            "total": total_examples,
            "anchor_ratio": round(counts["anchor"] / max(1, sum(counts.values())), 3),
            "loss_weights": loss_weights,
            "batch_mix": batch_mix,
            "distill_objective": objective,
            "distill_temperature": distill_temperature,
            "refresh_rounds": refresh_rounds,
        },
        stats_meta_path,
    )
    result = {
        "mode": "mopd",
        "method": spec.get("method"),
        "gen": gen,
        "base_model": base_model_path,
        "next_model": next_model,
        "adapter_path": str((adapter_dir / "adapter").resolve()),
        "dataset_path": str(stats_meta_path.resolve()),
        "dataset_stats": {
            "counts": counts,
            "total": total_examples,
            "anchor_ratio": round(counts["anchor"] / max(1, total_examples), 3),
        },
        "mopd_stats": {
            "distill_objective": objective,
            "distill_temperature": distill_temperature,
            "teacher_top_k": spec.get("teacher_top_k"),
            "loss_weights": loss_weights,
            "batch_mix": batch_mix,
            "refresh_rounds": refresh_rounds,
            "final_loss": train_stats["final_loss"],
        },
        "train_plan": train_plan,
        "train_stats": train_stats,
        "merge_stats": merge_stats,
        "total_wall_s": round(time.time() - t0, 1),
    }
    save_json(result, out_dir / "crossgen_result.json")
    print(
        json.dumps(
            {
                "mopd_crossgen_gen": gen,
                "next_model": next_model,
                "total": total_examples,
                "counts": counts,
                "wall_s": result["total_wall_s"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return result


def run_spec(spec: dict) -> dict:
    stage = str(spec.get("stage", "")).lower()
    if stage == "rollout":
        return run_rollout_spec(spec)
    if stage == "train":
        return run_train_spec(spec)
    raise ValueError(f"Unknown MOPD stage: {stage!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    args = ap.parse_args()
    spec = load_json(args.spec)
    if spec is None:
        raise SystemExit(f"spec not found: {args.spec}")
    run_spec(spec)


if __name__ == "__main__":
    main()
