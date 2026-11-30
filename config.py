"""Global configuration and calibrated defaults for HDC-KV Adaptive Associative Intelligence (v6)."""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

# RelationType integer keys (see src.relation_proposer.RelationType):
# NEXT=0, LOCATED_IN=1, OWNS=2, CAUSES=3, CO_OCCURS=4, ATTR=5.
# Values are (omega_cont, omega_ctx, lambda_fast).
DEFAULT_RELATION_WEIGHTS: Dict[int, Tuple[float, float, float]] = {
    0: (0.45, 0.55, 0.80),
    1: (0.60, 0.40, 0.15),
    2: (0.75, 0.25, 0.10),
    3: (0.55, 0.45, 0.50),
    4: (0.60, 0.40, 0.35),
    5: (0.80, 0.20, 0.10),
}


@dataclass(frozen=True)
class SimConfig:
    """Configuration for Milestone 0 WorldSimEnv and benchmarks."""

    seed: int = 42
    embed_dim: int = 128
    hdc_dim: int = 4096
    num_actors: int = 12
    num_locations: int = 10
    num_items: int = 12
    num_hazards: int = 4
    num_lookalike_pairs: int = 6
    lookalike_cos_min: float = 0.88
    lookalike_cos_max: float = 0.95
    # Per-dimension Gaussian noise. With embed_dim=128 the induced cosine is
    # 1/(1 + d*sigma^2): sigma=0.02 -> cos ~= 0.9516, sigma=0.12 -> cos ~= 0.3518.
    # The defaults below keep repeated observations of the same entity well above
    # the look-alike ceiling while leaving look-alike twins ambiguous.
    obs_noise_std: float = 0.02
    context_noise_std: float = 0.02
    episode_steps: int = 60
    query_reward_correct: float = 1.0
    query_reward_wrong: float = -1.0
    query_reward_abstain: float = 0.0


@dataclass(frozen=True)
class AbstentionConfig:
    """Thresholds for calibrated query abstention."""

    min_similarity: float = 0.35
    min_margin: float = 0.05
    min_reliability: float = 0.50


@dataclass(frozen=True)
class MemoryConfig:
    """Core hyperparameters for Milestones 1-4."""

    hdc_dim: int = 4096
    max_slots_per_rel: int = 20_000
    alpha_fast: float = 0.60
    alpha_slow: float = 0.92
    lambda_fast: float = 0.35
    tau_sem: float = 0.30
    omega_cont: float = 0.65
    omega_ctx: float = 0.35
    omega_w: float = 0.0
    softmax_beta: float = 12.0
    # M5 relation-adaptive context weighting (D-1)
    use_relation_weights: bool = True
    relation_weights: Optional[Dict[int, Tuple[float, float, float]]] = None
    # M5 BUG-1 flagged/effective reliability
    rho_flag: float = 0.25
    delta_flag: float = 0.15
    flag_decay_multiplier: float = 0.5
    # M5 D-2 delayed WM-to-LTM capture
    enable_delayed_capture: bool = True
    tau_dp: float = 0.20
    capture_horizon: int = 6
    capture_decay: float = 0.85
    capture_eta: float = 1.0
    # Consolidation
    lambda_base: float = 0.70
    lambda_max: float = 0.99
    tau_prot: float = 1.30
    tau_prune: float = 0.05
    grad_min_episodes: int = 3
    grad_max_ctx_sim: float = 0.35
    grad_min_support_share: float = 0.75