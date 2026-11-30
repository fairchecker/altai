"""Milestone 2: trial-scoped Delta-P contingency and pragmatic/epistemic writes.

Each independent event group contributes at most one trial per signature
(rel_id, subject_id, value_id).  The unresolved sentinel -1 never matches for
relevance.  World reward drives signed valence and |R| salience; query feedback
only flags retrieved records for factual examination.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

UNRESOLVED_ID = -1
Signature = Tuple[int, int, int]


@dataclass(frozen=True)
class Contingency:
    a: int  # present & success
    b: int  # present & failure
    c: int  # absent & success
    d: int  # absent & failure
    delta_p: float
    p_present: float
    p_absent: float

    @property
    def trials_present(self) -> int:
        return self.a + self.b

    @property
    def trials_absent(self) -> int:
        return self.c + self.d


@dataclass(frozen=True)
class WriteWeights:
    store: bool
    pragmatic: float
    epistemic: float
    salience: float
    valence: float

    @property
    def total(self) -> float:
        return max(0.0, self.pragmatic) + max(0.0, self.epistemic)


class EligibilityTracker:
    """Trial-scoped contingency tracker for typed association signatures."""

    def __init__(self, *, min_trials: int = 2, smoothing: float = 0.5) -> None:
        self.min_trials = int(min_trials)
        self.smoothing = float(smoothing)
        self._groups: Dict[int, Tuple[FrozenSet[Signature], bool]] = {}
        self._flagged: Set[int] = set()
        self._query_penalties: Dict[int, int] = {}

    @staticmethod
    def _clean_signatures(signatures: Iterable[Signature]) -> FrozenSet[Signature]:
        clean = {
            (int(r), int(s), int(v))
            for (r, s, v) in signatures
            if int(s) != UNRESOLVED_ID and int(v) != UNRESOLVED_ID
        }
        return frozenset(clean)

    def observe_group(
        self,
        group_id: int,
        signatures: Iterable[Signature],
        salient: Optional[bool] = None,
        *,
        success: Optional[bool] = None,
    ) -> None:
        """Record one independent trial for the group (replays are idempotent).

        ``salient`` is the v6 name: any non-zero world reward (+1 goal, -1
        hazard) is a salient outcome; neutral steps populate the non-salient
        cells. ``success`` remains as a deprecated positional/keyword alias.
        """
        if int(group_id) == UNRESOLVED_ID:
            return
        if salient is None:
            if success is None:
                raise ValueError("observe_group requires 'salient' (or legacy 'success')")
            salient = success
        elif success is not None and bool(success) != bool(salient):
            raise ValueError("conflicting 'salient' and legacy 'success' arguments")
        sigs = self._clean_signatures(signatures)
        existing = self._groups.get(int(group_id))
        if existing is None:
            self._groups[int(group_id)] = (sigs, bool(salient))
        else:
            old_sigs, old_salient = existing
            self._groups[int(group_id)] = (old_sigs | sigs, old_salient)

    def contingency(self, signature: Signature) -> Contingency:
        sig = (int(signature[0]), int(signature[1]), int(signature[2]))
        if sig[1] == UNRESOLVED_ID or sig[2] == UNRESOLVED_ID:
            return Contingency(0, 0, 0, 0, 0.0, 0.0, 0.0)
        a = b = c = d = 0
        for sigs, salient in self._groups.values():
            present = sig in sigs
            if present and salient:
                a += 1
            elif present:
                b += 1
            elif salient:
                c += 1
            else:
                d += 1
        s = self.smoothing
        p_present = (a + s) / (a + b + 2 * s)
        p_absent = (c + s) / (c + d + 2 * s)
        return Contingency(
            a=a,
            b=b,
            c=c,
            d=d,
            delta_p=float(p_present - p_absent),
            p_present=float(p_present),
            p_absent=float(p_absent),
        )

    def delta_p(self, signature: Signature) -> float:
        return self.contingency(signature).delta_p

    def relevant(self, signature: Signature, theta: float = 0.2) -> bool:
        c = self.contingency(signature)
        return (
            c.trials_present >= self.min_trials
            and c.trials_absent >= self.min_trials
            and c.delta_p >= theta
        )

    # -- write allocation --------------------------------------------------
    def write_weights(
        self,
        signature: Signature,
        world_reward: float,
        *,
        omega_w: float = 0.0,
        epistemic_theta: float = 0.0,
    ) -> WriteWeights:
        """Separate pragmatic (world outcome) from epistemic (contingency) weight.

        Query rewards must not be passed here; they never feed |R|.
        """
        c = self.contingency(signature)
        salience = abs(float(world_reward))
        pragmatic = salience
        epistemic = max(0.0, c.delta_p - epistemic_theta)
        strength = 1.0 + omega_w * max(0.0, c.delta_p)
        return WriteWeights(
            store=bool(salience > 0.0 or epistemic > 0.0 or c.trials_present == 0),
            pragmatic=float(pragmatic * strength),
            epistemic=float(epistemic),
            salience=float(salience),
            valence=float(world_reward),
        )

    # -- query feedback ----------------------------------------------------
    def apply_query_feedback(self, record_ids: Sequence[int], reward: float) -> None:
        """A -1 query flags records for contradiction checks; it never adds |R|."""
        if reward < 0.0:
            for rid in record_ids:
                self._flagged.add(int(rid))
                self._query_penalties[int(rid)] = self._query_penalties.get(int(rid), 0) + 1

    @property
    def flagged_records(self) -> FrozenSet[int]:
        return frozenset(self._flagged)

    def query_penalty(self, record_id: int) -> int:
        return int(self._query_penalties.get(int(record_id), 0))

    def group_count(self) -> int:
        return len(self._groups)
