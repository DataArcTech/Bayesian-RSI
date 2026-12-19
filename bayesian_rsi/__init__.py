"""Bayesian-RSI: posterior-guided, sample-efficient recursive self-improvement for LLM fine-tuning.

The package implements the FT-Dojo task suite (data adapters + evaluators),
LoRA SFT training/evaluation primitives, a pooled mixed-training baseline, and
global mixed-dataset Heuristic-RSI / Bayesian-RSI search loops. It has no
RD-Agent runtime dependency (no OpenAI/Docker/vLLM/LLaMA-Factory requirement):
training and evaluation run with plain PyTorch, Transformers, and PEFT.
"""

__version__ = "0.1.0"
