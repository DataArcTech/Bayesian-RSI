"""Hierarchical Bayesian probability ledger over data/training intervention categories.

We keep the Bayesian layer on *high-level intervention categories* (the factors in
FACTOR_SPACE), never on raw config vectors or free text, matching the blueprint's
MDA-inspired constraint.  A Beta-Binomial posterior models the probability that a
factor change improves the task score; a Normal model tracks normalized effect
sizes.  Task-level posteriors borrow strength from the global category posterior
via partial pooling (pseudo-count eta), so tasks and generations share evidence
without losing task-specific structure.
"""
from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

from .utils import load_json, save_json


class BayesianLedger:
    def __init__(self, prior_strength: float = 2.0, state: dict | None = None):
        self.prior_strength = float(prior_strength)
        # state[scope][factor] = {"s": successes, "n": total, "effect_sum":..., "effect_sq_sum":..., "records": int}
        self.state: dict[str, dict[str, dict[str, float]]] = state or {"global": {}, "tasks": {}}
        # Normalize state shape
        self.state.setdefault("global", {})
        self.state.setdefault("tasks", {})

    # ------------------------------------------------------------------ basics
    def _bucket(self, scope: str, factor: str, create: bool = True) -> dict | None:
        if scope == "global":
            container = self.state["global"]
        else:
            container = self.state["tasks"].setdefault(scope, {})
        if factor not in container:
            if not create:
                return None
            container[factor] = {"s": 0.0, "n": 0.0, "effect_sum": 0.0, "effect_sq_sum": 0.0}
        return container[factor]

    def update(self, factor: str, task: str, improved: bool, delta: float, *, source: str = "full", meta: dict | None = None) -> None:
        """Record an observation (probe or full run)."""
        # Normalize effect into percentage-point units clipped to [-50, 50]
        eff = max(-50.0, min(50.0, float(delta)))
        for scope in ("global", task):
            b = self._bucket(scope, factor)
            b["n"] += 1.0
            b["s"] += 1.0 if improved else 0.0
            b["effect_sum"] += eff
            b["effect_sq_sum"] += eff * eff
            if meta:
                rec = b.setdefault("last", {})
                rec.update({"source": source, "improved": improved, "delta": round(eff, 3), **{k: v for k, v in meta.items() if isinstance(v, (int, float, str, bool))}})

    # ---------------------------------------------------------------- inference
    def global_success_rate(self, factor: str) -> tuple[float, float]:
        """Posterior Beta mean/variance with a weakly informative Beta(2,2) prior."""
        b = self._bucket("global", factor, create=False)
        s = b["s"] if b else 0.0
        n = b["n"] if b else 0.0
        a, bb = 2.0 + s, 2.0 + (n - s)
        mean = a / (a + bb)
        var = a * bb / ((a + bb) ** 2 * (a + bb + 1.0))
        return mean, var

    def posterior_success(self, factor: str, task: str) -> tuple[float, float]:
        """Partial-pooling Beta posterior for (factor, task)."""
        g_mean, g_var = self.global_success_rate(factor)
        b = self._bucket(task, factor, create=False)
        s = b["s"] if b else 0.0
        n = b["n"] if b else 0.0
        eta = self.prior_strength
        a = eta * g_mean + s
        bb = eta * (1.0 - g_mean) + (n - s)
        mean = a / (a + bb)
        var = a * bb / ((a + bb) ** 2 * (a + bb + 1.0))
        # Propagate global uncertainty slightly into the variance
        return mean, var + 0.25 * g_var / (1.0 + n)

    def posterior_effect(self, factor: str, task: str) -> tuple[float, float]:
        """Normal-Normal posterior for normalized effect size (delta score)."""
        gb = self._bucket("global", factor, create=False)
        g_n = gb["n"] if gb else 0.0
        g_mean = (gb["effect_sum"] / g_n) if g_n > 0 else 0.0
        # Global variance estimate floor
        g_var = 25.0
        if g_n > 1:
            g_var = max(1.0, (gb["effect_sq_sum"] / g_n) - g_mean ** 2)
        # shrink global mean with prior 0
        prior_mean = g_mean * (g_n / (g_n + 2.0))
        prior_var = g_var * (1.0 + 1.0 / (g_n + 1.0))
        b = self._bucket(task, factor, create=False)
        n = b["n"] if b else 0.0
        mean = b["effect_sum"] / n if n > 0 else 0.0
        if n == 0:
            return prior_mean, prior_var
        # Normal-Normal conjugate update with known prior_var and observation noise = g_var
        obs_var = g_var
        prec = 1.0 / prior_var + n / obs_var
        post_var = 1.0 / prec
        post_mean = post_var * (prior_mean / prior_var + (n * mean) / obs_var)
        return post_mean, post_var

    def summary(self, task: str | None = None, max_factors: int = 12) -> dict:
        out = {}
        factors = set(self.state["global"].keys())
        if task and task in self.state["tasks"]:
            factors |= set(self.state["tasks"][task].keys())
        rows = []
        for f in factors:
            p_mean, p_var = self.posterior_success(f, task or "_none")
            e_mean, e_var = self.posterior_effect(f, task or "_none")
            g_s = self.state["global"].get(f, {}).get("s", 0.0)
            g_n = self.state["global"].get(f, {}).get("n", 0.0)
            rows.append(
                {
                    "factor": f,
                    "global_n": g_n,
                    "global_wins": g_s,
                    "p_success": round(p_mean, 3),
                    "p_var": round(p_var, 4),
                    "effect_mean": round(e_mean, 2),
                    "effect_sd": round(math.sqrt(max(0.0, e_var)), 2),
                }
            )
        rows.sort(key=lambda r: (-r["global_n"], r["factor"]))
        out["top_factors"] = rows[:max_factors]
        return out

    def to_dict(self) -> dict:
        return {"prior_strength": self.prior_strength, "state": deepcopy(self.state)}

    def save(self, path: str) -> None:
        save_json(self.to_dict(), path)

    @classmethod
    def load(cls, path: str) -> "BayesianLedger":
        d = load_json(path)
        if not d:
            return cls()
        return cls(prior_strength=d.get("prior_strength", 2.0), state=d.get("state"))
