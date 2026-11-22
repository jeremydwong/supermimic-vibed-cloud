"""Divergence check on the training log rows, so a blown-up run stops instead of training (and saving) garbage.

A row is unhealthy when the critic loss or the world model's 8-step error jumps far above its median over the last
healthy rows. At it ~88,750 of bones_v2 the critic loss went 0.02 -> 9.4 within 150 iterations, then to 1e12 and the
world-model error to 1e17; a transient bump at it ~74,400 (critic loss 0.14, e8 0.097) recovered and must not trip it.
"""

from __future__ import annotations

import math
from collections import deque
from statistics import median


class DivergenceGuard:
    def __init__(self, history: int = 20, v_factor: float = 50.0, v_floor: float = 1.0, e8_factor: float = 5.0,
                 e8_floor: float = 0.5, v_cap: float = 100.0, e8_cap: float = 20.0, patience: int = 2):  # fmt: skip
        self.v_hist, self.e8_hist = deque(maxlen=history), deque(maxlen=history)
        self.v_factor, self.v_floor, self.e8_factor, self.e8_floor = v_factor, v_floor, e8_factor, e8_floor
        self.v_cap, self.e8_cap = v_cap, e8_cap  # always unhealthy above these, even with no history (e.g. resumed from a bad state)
        self.patience = patience
        self.bad = 0  # consecutive unhealthy rows
        self.reason = ""

    def update(self, v_loss: float, wm_err8: float) -> bool:
        """Record one log row; True once `patience` consecutive rows were unhealthy (the run has diverged)."""
        reasons = []
        if not (math.isfinite(v_loss) and math.isfinite(wm_err8)):
            reasons.append(f"non-finite loss (v {v_loss}, e8 {wm_err8})")
        elif v_loss > self.v_cap or wm_err8 > self.e8_cap:
            reasons.append(f"critic loss {v_loss:.4g} or world-model e8 {wm_err8:.4g} above the fixed ceiling ({self.v_cap:g}, {self.e8_cap:g})")
        elif len(self.v_hist) == self.v_hist.maxlen:  # judge only against a full history (not right after a resume)
            v_lim = max(self.v_factor * median(self.v_hist), self.v_floor)
            e8_lim = max(self.e8_factor * median(self.e8_hist), self.e8_floor)
            if v_loss > v_lim:
                reasons.append(f"critic loss {v_loss:.4g} > {v_lim:.4g}")
            if wm_err8 > e8_lim:
                reasons.append(f"world-model e8 {wm_err8:.4g} > {e8_lim:.4g}")
        if reasons:
            self.bad += 1
            self.reason = "; ".join(reasons)
        else:
            self.bad = 0
            self.v_hist.append(v_loss), self.e8_hist.append(wm_err8)
        return self.bad >= self.patience

    @property
    def healthy(self) -> bool:
        """The latest row was healthy (safe to save a checkpoint)."""
        return self.bad == 0
