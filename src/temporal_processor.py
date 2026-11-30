"""Milestone 2: separated LTM / WM / joint prediction-error progress.

The processor keeps bounded EMAs for online prediction errors and for
held-out probe errors.  Epistemic progress for an unseen continuation is read
from the probe channel, so a WM echo of a memorized random sequence cannot
masquerade as learning progress.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

SOURCES = ("ltm", "wm", "joint")


@dataclass
class SourceProgress:
    ema_error: float = 0.5
    delta: float = 0.0
    observations: int = 0


@dataclass
class ProgressSnapshot:
    ltm: SourceProgress
    wm: SourceProgress
    joint: SourceProgress
    heldout: Dict[str, SourceProgress]

    def as_dict(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for name in SOURCES:
            p = getattr(self, name)
            out[f"ema_error_{name}"] = p.ema_error
            out[f"delta_{name}"] = p.delta
            out[f"n_{name}"] = float(p.observations)
        for name, p in self.heldout.items():
            out[f"heldout_ema_error_{name}"] = p.ema_error
            out[f"heldout_delta_{name}"] = p.delta
            out[f"heldout_n_{name}"] = float(p.observations)
        return out


class TemporalProcessor:
    """Bounded online + held-out EMAs over LTM/WM/joint prediction errors."""

    def __init__(self, beta_error: float = 0.20, beta_delta: float = 0.20) -> None:
        if not (0.0 < beta_error <= 1.0) or not (0.0 < beta_delta <= 1.0):
            raise ValueError("betas must lie in (0, 1]")
        self.beta_error = float(beta_error)
        self.beta_delta = float(beta_delta)
        self.online = {name: SourceProgress() for name in SOURCES}
        self.heldout = {name: SourceProgress() for name in SOURCES}

    @staticmethod
    def _error(x: Optional[float]) -> Optional[float]:
        if x is None:
            return None
        return float(min(1.0, max(0.0, x)))

    def _update(self, progress: SourceProgress, error: float) -> None:
        prev = progress.ema_error
        new = (1.0 - self.beta_error) * prev + self.beta_error * error
        raw_delta = prev - new
        progress.delta = float(
            max(-1.0, min(1.0, (1.0 - self.beta_delta) * progress.delta + self.beta_delta * raw_delta))
        )
        progress.ema_error = float(max(0.0, min(1.0, new)))
        progress.observations += 1

    def observe(
        self,
        *,
        ltm_error: Optional[float],
        wm_error: Optional[float],
        joint_error: Optional[float] = None,
    ) -> None:
        ltm = self._error(ltm_error)
        wm = self._error(wm_error)
        if joint_error is None:
            known = [e for e in (ltm, wm) if e is not None]
            joint = sum(known) / len(known) if known else None
        else:
            joint = self._error(joint_error)
        for name, err in (("ltm", ltm), ("wm", wm), ("joint", joint)):
            if err is not None:
                self._update(self.online[name], err)

    def observe_probe(
        self,
        *,
        ltm_error: Optional[float],
        wm_error: Optional[float],
        joint_error: Optional[float] = None,
    ) -> None:
        ltm = self._error(ltm_error)
        wm = self._error(wm_error)
        if joint_error is None:
            known = [e for e in (ltm, wm) if e is not None]
            joint = sum(known) / len(known) if known else None
        else:
            joint = self._error(joint_error)
        for name, err in (("ltm", ltm), ("wm", wm), ("joint", joint)):
            if err is not None:
                self._update(self.heldout[name], err)

    def snapshot(self) -> ProgressSnapshot:
        return ProgressSnapshot(
            ltm=SourceProgress(**vars(self.online["ltm"])),
            wm=SourceProgress(**vars(self.online["wm"])),
            joint=SourceProgress(**vars(self.online["joint"])),
            heldout={name: SourceProgress(**vars(self.heldout[name])) for name in SOURCES},
        )

    def epistemic_progress(self, source: str = "joint", held_out: bool = True) -> float:
        if source not in SOURCES:
            raise ValueError(f"unknown source {source}")
        p = (self.heldout if held_out else self.online)[source]
        return float(max(0.0, p.delta))

    def reset(self) -> None:
        self.online = {name: SourceProgress() for name in SOURCES}
        self.heldout = {name: SourceProgress() for name in SOURCES}
