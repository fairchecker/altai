"""Global configuration and calibrated defaults for HDC-KV Adaptive Associative Intelligence (v5.1)."""

from dataclasses import dataclass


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
    # 1/sqrt(1 + d*sigma^2): sigma=0.02 -> cos ~= 0.951, sigma=0.12 -> cos ~= 0.35.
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
    # Consolidation
    lambda_base: float = 0.70
    lambda_max: float = 0.99
    tau_prot: float = 1.30
    tau_prune: float = 0.05
    grad_min_episodes: int = 3
    grad_max_ctx_sim: float = 0.35
    grad_min_support_share: float = 0.75