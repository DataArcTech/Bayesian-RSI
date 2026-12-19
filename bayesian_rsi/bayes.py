"""Lightweight MDA-style hypothesis belief + BED probe selection + BO inner loop."""
from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

import numpy as np

from .utils import clip, seeded_rng


def _entropy(probs: list[float]) -> float:
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log2(p)
    return h


def _normalize(weights: list[float]) -> list[float]:
    s = sum(max(0.0, w) for w in weights)
    if s <= 0:
        return [1.0 / len(weights)] * len(weights)
    return [max(0.0, w) / s for w in weights]


class HypothesisBelief:
    """Categorical posterior over a small set of mutually exclusive suspects."""

    def __init__(self, suspects: list[dict], ledger=None, task: str = "", q_true: float = 0.78, q_false: float = 0.22):
        if not suspects:
            raise ValueError("suspects must be non-empty")
        self.suspects = deepcopy(suspects)
        self.q_true = float(q_true)
        self.q_false = float(q_false)
        self.log_weights: list[float] = []
        for i, s in enumerate(self.suspects):
            # LLM prior confidence (strip if missing) blended with ledger posterior for the factor
            prior = float(s.get("prior_confidence", 1.0 / len(self.suspects)))
            prior = max(1e-3, prior)
            lw = math.log(prior)
            if ledger is not None and s.get("factor") in ledger.state["global"] or (ledger is not None and task in ledger.state["tasks"] and s.get("factor") in ledger.state["tasks"][task]):
                p_mean, p_var = ledger.posterior_success(s["factor"], task)
                # Temper ledger contribution so LLM's task-specific suspects still matter
                lw += 0.7 * math.log(max(0.05, min(0.95, p_mean)) / max(0.05, 1.0 - p_mean))
            self.log_weights.append(lw)
        self._sync()

    def _sync(self) -> None:
        m = max(self.log_weights)
        w = [math.exp(lw - m) for lw in self.log_weights]
        self.probs = _normalize(w)

    @property
    def entropy(self) -> float:
        return _entropy(self.probs)

    @property
    def map_index(self) -> int:
        return int(max(range(len(self.probs)), key=lambda i: self.probs[i]))

    def update_from_outcome(self, probed_idx: int, improved: bool) -> None:
        """Bayesian update after running the single-factor probe for suspect probed_idx."""
        for j in range(len(self.log_weights)):
            if j == probed_idx:
                lik = self.q_true if improved else (1.0 - self.q_true)
            else:
                lik = self.q_false if improved else (1.0 - self.q_false)
            self.log_weights[j] += math.log(max(1e-6, lik))
        self._sync()

    def expected_information_gain(self, probed_idx: int) -> float:
        p = self.probs
        h0 = _entropy(p)
        # P(improve | probe i) = q_true * p_i + q_false * (1 - p_i)
        p_imp = self.q_true * p[probed_idx] + self.q_false * (1.0 - p[probed_idx])
        # posterior weights on improve
        w_imp = [p[j] * (self.q_true if j == probed_idx else (1.0 - self.q_true if False else self.q_false)) for j in range(len(p))]
        # correct likelihood for non-probed hypothesis on improve = q_false
        w_imp = [p[j] * (self.q_true if j == probed_idx else self.q_false) for j in range(len(p))]
        w_fail = [p[j] * ((1.0 - self.q_true) if j == probed_idx else (1.0 - self.q_false)) for j in range(len(p))]
        p_imp_norm = _normalize(w_imp)
        p_fail_norm = _normalize(w_fail)
        p_fail = max(0.0, 1.0 - p_imp)
        return h0 - (p_imp * _entropy(p_imp_norm) + p_fail * _entropy(p_fail_norm))


def select_probe(
    belief: HypothesisBelief,
    ledger,
    task: str,
    *,
    lambda_eig: float = 1.5,
    gamma_cost: float = 0.35,
    probe_cost: float = 0.2,
    probed_indices: set[int] | None = None,
) -> tuple[int, dict]:
    """Pick the single suspect whose cheap probe maximizes E[delta] + lambda*EIG - gamma*C."""
    probed_indices = probed_indices or set()
    scored = []
    for i, s in enumerate(belief.suspects):
        if i in probed_indices:
            continue
        eig = belief.expected_information_gain(i)
        if ledger is not None:
            e_mean, _ = ledger.posterior_effect(s.get("factor", ""), task)
        else:
            e_mean = 0.0
        utility = e_mean + lambda_eig * eig - gamma_cost * probe_cost
        scored.append((utility, i, eig, e_mean))
    if not scored:
        return belief.map_index, {"eig": 0.0, "utility": 0.0, "note": "all probed"}
    scored.sort(key=lambda x: -x[0])
    utility, idx, eig, e_mean = scored[0]
    return idx, {"utility": round(utility, 4), "eig": round(eig, 4), "expected_effect": round(e_mean, 4), "all_scores": [
        {"index": i, "utility": round(u, 4), "eig": round(e, 4)} for u, i, e, _ in scored
    ]}


# ---------------------------------------------------------------------------
# Gaussian-process BO over low-dimensional continuous training knobs
# ---------------------------------------------------------------------------

BO_BOUNDS = {
    "learning_rate": (1e-5, 5e-4),
    "lora_rank": (4, 32),
    "max_samples": (64, 2000),
    "num_steps": (12, 500),
    "max_seq_len": (256, 2048),
}
BO_SAMPLES_GRID = [64, 128, 256, 384, 500, 512, 768, 1000, 1024, 1500, 2000]
BO_STEPS_GRID = [12, 20, 36, 60, 90, 125, 180, 250, 360, 500]
BO_SEQLEN_GRID = [256, 384, 512, 640, 768, 1024, 1536, 2048]
BO_RANK_GRID = [4, 8, 16, 32]


def encode_point(data_plan: dict, train_plan: dict) -> np.ndarray:
    lr = clip(float(train_plan["learning_rate"]), *BO_BOUNDS["learning_rate"])
    lr_n = (math.log10(lr) - math.log10(1e-5)) / (math.log10(5e-4) - math.log10(1e-5))
    rank = float(np.clip(math.log2(max(2, train_plan["lora_rank"])), 2, 5))
    rank_n = (rank - 2.0) / 3.0
    ms_lo, ms_hi = math.log10(BO_BOUNDS["max_samples"][0]), math.log10(BO_BOUNDS["max_samples"][1])
    ms_n = (math.log10(clip(float(data_plan["max_samples"]), BO_BOUNDS["max_samples"][0], BO_BOUNDS["max_samples"][1])) - ms_lo) / (ms_hi - ms_lo)
    ns_lo, ns_hi = math.log10(BO_BOUNDS["num_steps"][0]), math.log10(BO_BOUNDS["num_steps"][1])
    ns_n = (math.log10(clip(float(train_plan["num_steps"]), BO_BOUNDS["num_steps"][0], BO_BOUNDS["num_steps"][1])) - ns_lo) / (ns_hi - ns_lo)
    msl_lo, msl_hi = BO_BOUNDS["max_seq_len"][0], BO_BOUNDS["max_seq_len"][1]
    msl_n = (math.log2(clip(float(train_plan["max_seq_len"]), msl_lo, msl_hi)) - math.log2(msl_lo)) / (math.log2(msl_hi) - math.log2(msl_lo))
    return np.array([lr_n, rank_n, ms_n, ns_n, msl_n], dtype=float)


def decode_point(x: np.ndarray, base_data: dict, base_train: dict) -> tuple[dict, dict]:
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    dp, tp = deepcopy(base_data), deepcopy(base_train)
    lr = 10 ** (math.log10(1e-5) + x[0] * (math.log10(5e-4) - math.log10(1e-5)))
    rank = int(round(2 ** (2.0 + x[1] * 3.0)))
    rank = min(BO_RANK_GRID, key=lambda r: abs(r - rank))
    ms_lo, ms_hi = math.log10(BO_BOUNDS["max_samples"][0]), math.log10(BO_BOUNDS["max_samples"][1])
    ms_val = 10 ** (ms_lo + x[2] * (ms_hi - ms_lo))
    ms = min(BO_SAMPLES_GRID, key=lambda v: abs(v - ms_val))
    base_ms = int(base_data.get("max_samples", ms) or ms)
    ms = min(ms, 2000, max(64, base_ms))
    ns_lo, ns_hi = math.log10(BO_BOUNDS["num_steps"][0]), math.log10(BO_BOUNDS["num_steps"][1])
    ns_val = 10 ** (ns_lo + x[3] * (ns_hi - ns_lo))
    ns = min(BO_STEPS_GRID, key=lambda v: abs(v - ns_val))
    msl_lo, msl_hi = BO_BOUNDS["max_seq_len"][0], BO_BOUNDS["max_seq_len"][1]
    msl_val = 2 ** (math.log2(msl_lo) + x[4] * (math.log2(msl_hi) - math.log2(msl_lo)))
    msl = min(BO_SEQLEN_GRID, key=lambda v: abs(v - msl_val))
    tp["learning_rate"] = float(f"{lr:.2e}")
    tp["lora_rank"] = int(rank)
    tp["lora_alpha"] = int(min(128, rank * 2))
    tp["num_steps"] = int(ns)
    tp["max_seq_len"] = int(msl)
    dp["max_samples"] = int(ms)
    return dp, tp


def propose_bo_point(
    observations: list[dict],
    *,
    base_data: dict,
    base_train: dict,
    n_candidates: int = 384,
    seed: int = 42,
    gamma_cost: float = 0.01,
    xi: float = 0.01,
) -> tuple[dict, dict, dict]:
    """Fit GP surrogate on past full runs and return the EI-maximizing config.

    observations: list of {"x": vec, "score": float, "cost": float}
    """
    rng = seeded_rng("bo", seed, len(observations))
    base_x = encode_point(base_data, base_train)
    cands = [base_x.copy()]
    best_x = max(observations, key=lambda o: o["score"])["x"] if observations else base_x
    # Keep BO candidates local to the current full-run scale (FT-Dojo aligned
    # ranges); otherwise tiny pilot-scale points dominate the cost penalty.
    for _ in range(n_candidates):
        center = np.asarray(base_x if rng.random() < 0.7 else best_x, dtype=float)
        noise = np.array([rng.uniform(-0.15, 0.15) for _ in range(5)])
        cands.append(np.clip(center + noise, 0.0, 1.0))
    # Include structured single-knob perturbations around the base point.
    for d in range(5):
        for delta in (-0.15, -0.075, 0.075, 0.15):
            p = np.asarray(base_x, dtype=float).copy()
            p[d] = float(np.clip(p[d] + delta, 0.0, 1.0))
            cands.append(p)
    Xc = np.stack(cands)
    if len(observations) >= 2:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

        X = np.stack([np.asarray(o["x"], dtype=float) for o in observations])
        y = np.array([float(o["score"]) for o in observations], dtype=float)
        # standardize y
        y_mean, y_std = y.mean(), y.std() if y.std() > 1e-6 else 1.0
        y_n = (y - y_mean) / y_std
        kernel = ConstantKernel(1.0, (0.1, 10.0)) * Matern(length_scale=np.ones(5) * 0.5, length_scale_bounds=(0.05, 5.0), nu=2.5) + WhiteKernel(1e-3, (1e-6, 1.0))
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False, alpha=1e-4, n_restarts_optimizer=1, random_state=seed)
        try:
            gp.fit(X, y_n)
            mu, sigma = gp.predict(Xc, return_std=True)
        except Exception:
            # fallback: perturb best
            mu = np.zeros(len(Xc))
            sigma = np.ones(len(Xc))
        best = float(y_n.max())
        from scipy.stats import norm

        z = (mu - best - xi) / np.maximum(sigma, 1e-6)
        ei = (mu - best - xi) * norm.cdf(z) + sigma * norm.pdf(z)
        # Cost preference: prefer fewer steps / smaller rank lightly (all candidates cost-proportional to num_steps*max_samples)
        costs = np.array([c[3] * (0.5 + c[2]) for c in Xc])
        utility = ei - gamma_cost * costs
        best_idx = int(np.argmax(utility))
        info = {
            "pred_mean": round(float(mu[best_idx] * y_std + y_mean), 3),
            "pred_std": round(float(sigma[best_idx] * y_std), 3),
            "expected_improvement": round(float(max(0.0, ei[best_idx] * y_std)), 3),
            "n_obs": len(observations),
        }
    elif len(observations) == 1:
        # One-point surrogate: constant mean + distance-based uncertainty (space-filling EI)
        x0 = np.asarray(observations[0]["x"], dtype=float)
        y0 = float(observations[0]["score"])
        dist = np.linalg.norm(Xc - x0[None, :], axis=1)
        mu = np.full(len(Xc), y0)
        sigma = 0.5 + dist
        from scipy.stats import norm

        z = (mu - y0 - xi) / np.maximum(sigma, 1e-6)
        ei = (mu - y0 - xi) * norm.cdf(z) + sigma * norm.pdf(z)
        costs = np.array([c[3] * (0.5 + c[2]) for c in Xc])
        utility = ei - gamma_cost * costs
        best_idx = int(np.argmax(utility))
        info = {"pred_mean": round(float(mu[best_idx]), 3), "pred_std": round(float(sigma[best_idx]), 3), "expected_improvement": round(float(max(0.0, ei[best_idx])), 3), "n_obs": 1}
    else:
        best_idx = 0
        info = {"pred_mean": None, "pred_std": None, "expected_improvement": None, "n_obs": len(observations)}
    x_best = Xc[best_idx]
    dp, tp = decode_point(x_best, base_data, base_train)
    info["x"] = [round(float(v), 4) for v in x_best]
    info["proposed"] = {"max_samples": dp["max_samples"], "learning_rate": tp["learning_rate"], "lora_rank": tp["lora_rank"], "num_steps": tp["num_steps"], "max_seq_len": tp["max_seq_len"]}
    return dp, tp, info
