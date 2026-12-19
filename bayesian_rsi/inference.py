"""Transformer inference helpers (pure PyTorch/Transformers)."""
from __future__ import annotations

import os
import time
from typing import Any

from .utils import ensure_dir


def _torch():
    import torch

    return torch


def load_tokenizer(model_path: str, padding_side: str = "left"):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = padding_side
    return tok


def apply_chat_template(tokenizer, messages: list[dict], add_generation_prompt: bool = True) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    except Exception:
        # Very defensive fallback for tokenizers without a chat template
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)


def load_model(
    model_path: str,
    device: str = "cuda:0",
    adapter_path: str | None = None,
    for_training: bool = False,
):
    import torch
    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = dict(
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=True,
        device_map={"": device},
    )
    if not for_training:
        kwargs["use_cache"] = True
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    return model


def _generation_kwargs(temperature: float, top_p: float, top_k: int | None = None) -> dict:
    if temperature is None or temperature <= 1e-5:
        return {"do_sample": False}
    kw = {"do_sample": True, "temperature": float(temperature), "top_p": float(top_p)}
    if top_k is not None:
        kw["top_k"] = int(top_k)
    return kw


def generate_batch(
    model,
    tokenizer,
    prompts: list[str],
    *,
    system_prompt: str | None = None,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int | None = None,
    batch_size: int = 4,
    device: str | None = None,
    verbose: bool = False,
) -> list[str]:
    torch = _torch()
    if device is None:
        device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    outputs: list[str] = []
    model.eval()
    gen_kw = _generation_kwargs(temperature, top_p, top_k)
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        chats = []
        for p in chunk:
            msgs = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.append({"role": "user", "content": p})
            chats.append(apply_chat_template(tokenizer, msgs, add_generation_prompt=True))
        # Tokenize each chat and middle-truncate if it exceeds the model context.
        max_pos = None
        try:
            max_pos = getattr(getattr(model, "config", None), "max_position_embeddings", None)
        except Exception:
            max_pos = None
        if not max_pos or int(max_pos) > 131072:
            max_pos = getattr(tokenizer, "model_max_length", 32768) or 32768
        budget = max(64, int(max_pos) - int(max_new_tokens) - 8)
        encoded_ids: list[list[int]] = []
        for chat in chats:
            ids = tokenizer(chat, add_special_tokens=False)["input_ids"]
            if len(ids) > budget:
                head_n = int(budget * 0.4)
                tail_n = budget - head_n
                ids = ids[:head_n] + ids[-tail_n:]
            encoded_ids.append(ids)
        max_batch_len = max(len(x) for x in encoded_ids) if encoded_ids else 1
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        input_ids = torch.full((len(encoded_ids), max_batch_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((len(encoded_ids), max_batch_len), dtype=torch.long, device=device)
        for i, ids in enumerate(encoded_ids):
            if not ids:
                continue
            pad_start = max_batch_len - len(ids)
            input_ids[i, pad_start:] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[i, pad_start:] = 1
        enc = {"input_ids": input_ids, "attention_mask": attention_mask}
        prompt_len = enc["input_ids"].shape[1]
        t0 = time.time()
        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                **gen_kw,
            )
        new_tokens = out[:, prompt_len:].detach().cpu()
        texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        outputs.extend(texts)
        if verbose:
            print(
                f"[generate] batch {start}-{start + len(chunk)} prompt_tokens={prompt_len} "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )
        del enc, out
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    return outputs
