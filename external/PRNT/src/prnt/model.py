"""AlphaDefect-inspired Entity Transformer for Balatro (`FastBalatroVecEnv`).

Design principles:
- Shared Pre-Norm Entity Transformer trunk running in `bf16` on CUDA.
- Entity tokens combine kind embedding + center ID embedding + static content table projection
  + zone slot embedding (ordered for Hand & Jokers; slot-invariant for Shop/Consumables/Packs)
  + dynamic per-instance feature projection.
- Learned static structural attention bias (zeroed for unordered shop/pack zones, active for
  ordered Hand & Joker adjacency for Blueprint/Brainstorm/Ceremonial Dagger).
- All policy logits, subset/pointer heads, `log_softmax`, and HL-Gauss value heads run in `fp32`
  to prevent `bf16` PPO importance-ratio spikes.
- 100% pure RL: learned SwapJoker/SwapHand pair heads, zero hand-coded gameplay strategy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from prnt.env import (
    ACTION_DIM,
    CONTENT_ROWS,
    D_CONTENT,
    D_GLOBAL,
    D_PREVIEW,
    D_PRIV,
    D_TOKEN,
    HAND_WINDOW,
    MAX_TOKENS,
    NUM_SUBSETS,
    load_content_table,
    load_subset_table,
)

NUM_KINDS = 8  # 0=pad .. 7=pack_card
NUM_SLOTS = 17  # 0=unordered (-1 shifted by +1), 1..16 = ordered slot 0..15

# Token slice boundaries matching crates/balatro-fast/src/constants.rs
HAND_SLICE = slice(0, 16)
JOKER_SLICE = slice(16, 28)
CONSUMABLE_SLICE = slice(28, 34)
SHOP_CARD_SLICE = slice(34, 40)
VOUCHER_SLICE = slice(40, 44)
BOOSTER_SLICE = slice(44, 48)
PACK_SLICE = slice(48, 54)
TOKEN_KIND_JOKER = 2

# Public scalar fields whose consecutive differences are the 12 targets of the
# one-step world model.  Replanning keeps the same public coordinate system and
# never reads privileged card-order state.
_Q_GUIDED_REPLANNING_PUBLIC_INDICES = (
    8,
    15,
    16,
    17,
    18,
    19,
    22,
    23,
    25,
    27,
    28,
    301,
)

# Public inputs used by the fixed-play Neural Oblivious Decision-Tree residual.
# The order is part of the checkpointed mathematical contract:
# preview(18) + subset membership bits(10) + six public risk/global scalars.
_NODE_ACTION_GLOBAL_INDICES = (16, 17, 18, 19, 28, 8)
_NODE_ACTION_TREE_FEATURE_DIM = (
    D_PREVIEW + HAND_WINDOW + len(_NODE_ACTION_GLOBAL_INDICES)
)
_NODE_ACTION_FIXED_TREES = 8
_NODE_ACTION_FIXED_DEPTH = 4


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1024
    d_subset: int = 64
    num_value_bins: int = 64
    value_min: float = -0.5
    value_max: float = 8.2  # milestone 奖励下最大回报 ≈ 7.6，留一点余量（train.py 也按 reward_mode 显式给）
    use_bf16_trunk: bool = True
    # [v3.3 · 结构] 子集池化：默认 False = 只用 mean（与 v1–v3.2 逐位一致）；
    # True = mean + max（每个候选子集 = 选中牌嵌入的均值 + 逐维取最大）。
    # 加 max 的理由：牌型判定/「这一手里最强的那张」对最大值敏感，均值会被弱牌稀释。
    # 零新增参数 ⇒ 打开/关闭都共用同一份 state_dict，老 checkpoint 仍能载入。
    pool_max: bool = False
    # Zero-initialized, scale-normalized set-extremum residual.  Unlike
    # ``pool_max`` (which adds raw max immediately and degraded the parent),
    # this branch adds LayerNorm(max - mean) through two learned scalar gates.
    # The gates start at zero, so the legacy state_dict/function stays exact.
    gated_set_statistics: bool = False
    # [v3.3 · 结构] 子集内「小注意力」：query = 子集均值嵌入，key/value = 它的成员牌嵌入，
    # 走一次单头掩码注意力得到一个上下文向量，加到子集表示上（门控 `*_attn_gate` 零初始化）。
    # 相比 mean/max 池化：能按子集动态地「注意」某张牌（例如只对成对的那两张加权）。
    # ⚠️ 会多 2 个标量参数（gate）⇒ 打开后旧 ckpt 需要 `load_state_dict_compat` 补零（已支持）。
    sub_attn: bool = False
    sub_attn_learned_qkv: bool = False
    sub_attn_slot_gates: bool = False
    sub_attn_post_fusion: bool = False
    sub_attn_dual_injection: bool = False
    sub_attn_learnable_temp: bool = False
    # Local-only structural research: inject low-rank adapters into each
    # entity-Transformer attention block while keeping the pretrained weights
    # frozen.  rank=0 preserves the historical state_dict layout.
    lora_rank: int = 0
    lora_alpha: float = 0.0
    # Local-only placement ablation.  ``qkv+proj`` is the original experiment
    # layout.  ``qv`` applies separate low-rank updates to the query and value
    # slices only, matching the placement emphasized in the original LoRA
    # paper.  ``qkv``, ``proj`` and ``mlp`` are the other isolated target sets.
    lora_targets: str = "qkv+proj"
    # Local-only non-LoRA control: sequential bottleneck adapters from Houlsby
    # et al.  The up projection is zero-initialized, so adding an adapter leaves
    # the pretrained block function exactly unchanged at initialization.
    adapter_dim: int = 0
    adapter_targets: str = "attn+mlp"
    # Local-only (IA)^3 control: learned rescaling vectors on attention K/V and
    # the feed-forward intermediate activation.  Ones preserve the base model.
    ia3_enabled: bool = False
    # Local-only DoRA control: decompose each output-row weight vector into a
    # trainable magnitude and a low-rank directional update.
    dora_rank: int = 0
    dora_alpha: float = 0.0
    dora_targets: str = "qkv+proj"
    # Function-preserving whole-model structural gates.  gated_residual uses
    # input-dependent sigmoid gates initialised to an update scale of exactly
    # one.  extra_zero_block adds one residual Transformer block whose output
    # projections start at zero.
    gated_residual: bool = False
    gated_residual_targets: str = "attn+mlp"
    extra_zero_block: bool = False
    # Per-phase residual scaling: six game phases select their own vectors of
    # update scales for attention and MLP.  logits=0 -> scale=2*sigmoid(0)=1.
    phase_residual_gating: bool = False
    # Nonlinear adapter over the final 12 long-horizon history statistics in
    # global_feats.  The up projection is zero, so the base [CLS] function is
    # unchanged at initialization.
    history_adapter_dim: int = 0
    shared_ac_adapter_dim: int = 0
    hand_summary_dim: int = 0
    hand_summary_film: bool = False
    # Identity-initialized late cross-layer highway.  The output of block 0 is
    # read again before the final block through a zero-output bottleneck.
    cross_layer_highway_dim: int = 0
    # Cross-layer memory retention valve.  A four-slot memory bank is updated
    # after each non-final Transformer block and read back into the live token
    # stream with a zero-initialized output projection.  dim=0 keeps the legacy
    # state_dict layout and exact parent function.
    cross_layer_memory_dim: int = 0
    # Temporal gated memory carried between environment steps.  The compact
    # GRU state is produced from the current public observation and the
    # pre-step state; a zero-initialized projection injects it into CLS, so
    # enabling the branch preserves all parent outputs exactly at startup.
    # dim=0 keeps the historical state_dict layout.
    temporal_memory_dim: int = 0
    # Selective diagonal state-space history carried between environment steps.
    # Each channel has an input-dependent decay, so short hand/blind dynamics
    # and long shop/growth dynamics can coexist in one compact public state.
    # Mutually exclusive with temporal_memory_dim; zero preserves legacy keys.
    selective_ssm_memory_dim: int = 0
    # Local trajectory context transformer.  A short causal transformer reads
    # the last few public (CLS, action, phase, reward, done) events and adds a
    # zero-initialized memory vector back into public CLS.  dim=0 preserves
    # the legacy state_dict layout and exact parent function.
    local_trajectory_dim: int = 0
    local_trajectory_window: int = 8
    local_trajectory_heads: int = 4
    local_trajectory_layers: int = 2
    # Masked Entity Reconstruction Adapter (MERA).  A lightweight masked
    # transformer reads public pre-trunk entity embeddings, reconstructs a
    # random projection of the masked clean tokens, and feeds a zero-initialized
    # policy context back into CLS.  dim=0 preserves the legacy state_dict.
    masked_entity_reconstruction_dim: int = 0
    masked_entity_reconstruction_heads: int = 4
    masked_entity_reconstruction_ratio: float = 0.15
    # Associative delta-rule fast-weight memory carried between environment
    # steps.  Each environment owns a fixed value-by-key matrix; a normalized
    # key locates an old value, the delta rule corrects it, and a query reads
    # the updated matrix through a zero-initialized CLS projection.  Zero keeps
    # the legacy state_dict layout.  Mutually exclusive with both scalar
    # carried-memory branches above.
    associative_delta_memory_dim: int = 0
    # Persistent semi-Markov controller: four learned options are carried across
    # decisions.  A public-state router selects a new option after termination
    # or episode reset, and a zero-initialized projection conditions the public
    # CLS state on the active option.  Zero preserves legacy state_dict keys.
    option_critic_options: int = 0
    # Single-layer Soft-MoE trunk adapter.  Four experts compete for live
    # entity tokens through soft dispatch slots after the final Transformer
    # block.  Every expert's output projection is zero-initialized, so dim=0
    # keeps the legacy state_dict and enabling the branch preserves all parent
    # outputs exactly at startup.
    trunk_soft_moe_dim: int = 0
    # Single shared SwiGLU residual FFN after the final trunk adapter and
    # before out_norm.  The output projection is zero-initialized, so dim=0
    # preserves the legacy state_dict and enabling the branch preserves all
    # parent outputs bit-for-bit at startup.
    swiglu_residual_dim: int = 0
    # Hyper-Connection multi-stream residual topology.  The hidden state is
    # carried as several streams; the main stream remains the original block
    # output while bounded auxiliary streams retain and exchange residual
    # deltas across depth.  streams=0 preserves the legacy state_dict layout.
    hyper_connection_streams: int = 0
    # Learned query count for cross-candidate context in play/discard scoring.
    candidate_attn_queries: int = 0
    # If set, run direct self-attention among the current top-K candidates
    # before scattering a zero-initialized score correction back to them.
    top_candidate_attn_k: int = 0
    # Local-only Top-K pairwise-difference reranker over legal play
    # candidates.  Selected candidates are compared through
    # [x_i, x_j, x_i - x_j], and a zero-initialized scalar head scatters
    # residuals only to those selected candidates.  dim=0 preserves the legacy
    # state_dict layout.
    pairwise_difference_dim: int = 0
    pairwise_difference_top_k: int = 16
    # Shared low-dimensional candidate representation used by play/discard
    # policy heads and their future-readout heads, with separate zero-init
    # scalar output heads.
    shared_candidate_projection_dim: int = 0
    counterfactual_compare_dim: int = 0
    counterfactual_future: bool = False
    # Shared inducing-point Set Transformer over play/discard candidates.
    candidate_isab_dim: int = 0
    candidate_isab_inducing: int = 8
    # Iterative object-centric Slot Attention over the 637 play candidates.
    # slots=0 preserves the historical state_dict layout.  Each iteration lets
    # a small bank of learnable slots compete for legal candidates, updates the
    # slots, then reads the contextual slots back into a zero-initialized play
    # logit residual.
    slot_attention_slots: int = 0
    slot_attention_iterations: int = 2
    # Weight-tied recurrent refinement of each legal play candidate.  A shared
    # transition is applied three times to every candidate hidden state, using
    # a masked global candidate mean plus the public CLS context at every step.
    # The final score projection is zero-initialized, so dim=0 preserves the
    # legacy state_dict layout and enabling this branch preserves the parent
    # policy exactly at startup.  When enabled, dim must equal d_subset.
    play_recurrent_refine_dim: int = 0
    phase_mlp_expert_dim: int = 0
    # Identity-initialized phase FiLM on the normalized inputs to attention and
    # MLP.  Five active routes are supported: BlindSelect, SelectingHand, Shop,
    # PackOpening and TargetSelect; RoundEval/GameOver are routed as -1.
    phase_film_routes: int = 0
    # State-conditioned phase FiLM on each complete Transformer block output.
    # A compact phase embedding and the masked mean of the live block input
    # generate channel-wise residual scale/bias.  The final projection is zero
    # initialized, so every block is exactly the base function at startup and
    # automatic/terminal phases receive no modulation.
    phase_film_trunk_dim: int = 0
    # Adaptive trunk depth (Mixture-of-Depths).  A zero-initialized scalar
    # router per block can route live tokens around the complete block update.
    # At initialization no delta is positive, so every token executes every
    # block and the parent function is preserved exactly.  Capacity is a
    # fraction of the fixed 55-token sequence; max_skips bounds repeated skips.
    mixture_of_depths: bool = False
    mod_capacity: float = 0.25
    mod_max_skips: int = 1
    # Compact phase-conditioned vector residuals restricted to each
    # phase's legal action families.  Final heads start at zero.
    phase_logit_residual_dim: int = 0
    # Phase-local LoRA adapters on the final policy-head projections.  The
    # five active routes correspond to BlindSelect, SelectingHand, Shop,
    # PackOpening and TargetSelect; automatic/terminal phases are untouched.
    phase_head_lora_rank: int = 0
    phase_head_lora_alpha: float = 0.0
    # Phase-conditioned residual adapters on the two HL-Gauss critic heads.
    # Automatic/terminal phases receive no residual.
    phase_critic_residual_dim: int = 0
    card_subset_value_dim: int = 0
    extra_parallel_attn_heads: int = 0
    # Per-head multiplicative gate on each original attention head output.
    # Initialized to one, so enabling this option preserves the base block.
    attention_head_gate: bool = False
    hierarchical_family_gate: bool = False
    availability_family_router: bool = False
    # Action-family router over masked summary statistics of the current
    # public policy-logit vector.  The final projection is zero-initialized
    # so enabling this option initially preserves the parent policy exactly.
    family_evidence_router: bool = False
    family_entity_attn: bool = False
    card_role_head_dim: int = 0
    # Shared per-card role latent with policy and future readouts.  The role
    # encoder is shared by play/discard policy residuals and by the two
    # future-readout residuals, so future_coef gradients reach one common
    # low-dimensional card representation.  All readout heads are zero-init.
    card_role_future_dim: int = 0
    # Candidate-conditioned card-to-Joker relational readout.  Each play subset
    # queries the twelve public Joker tokens in one masked attention hop.  The
    # final scalar projection is zero-initialized, so enabling this branch
    # preserves the parent model exactly at initialization.  dim=0 preserves
    # the legacy state_dict layout; when enabled dim must equal d_subset.
    play_card_joker_graph_dim: int = 0
    # Two-stage pointer factorized subset scorer.  Stage one learns per-card
    # role embeddings and include-pointer scores.  Stage two pools member and
    # kept-complement role/pointer statistics and reads them through independent
    # zero-initialized play/discard heads.
    pointer_subset_dim: int = 0
    # Low-rank second-order subset pooling.  Two K-dimensional projections are
    # summed over each legal subset and multiplied elementwise; independent
    # zero-initialized play/discard gates make this an identity at startup.
    subset_pair_interaction_dim: int = 0
    # Fixed 1/2/3-card action hypergraph over the ten hand slots.  A play action
    # receives the sum of the state-conditioned factors for all of its contained
    # one-, two-, and three-card hyperedges.  The three final scalar projections
    # are zero-initialized, so enabling the branch preserves the base policy.
    subset_hypergraph_dim: int = 0
    # Preview-conditioned FiLM for play subset card embeddings.  The final
    # modulation projection is zero-initialized, preserving the base policy.
    play_preview_film_dim: int = 0
    # Play-only nonlinear calibration of exact engine previews.  Candidate
    # features are expressed relative to the legal candidate set and combine
    # explicit clear/shortfall/overkill/growth threshold interactions.  The
    # final scalar projection is zero-initialized, preserving the base policy.
    preview_threshold_utility_dim: int = 0
    # Public-only dueling residual over play actions.  A risk state code built
    # from masked exact previews and public global features produces a shared
    # state value plus a centered candidate advantage.  The asymmetric critic
    # and priv_feats are never accepted by this branch.  dim=0 preserves the
    # historical state_dict layout.
    public_risk_dueling_dim: int = 0
    # Preview-routed mixture of four play-candidate experts.  A small router MLP
    # reads the public 18-dimensional exact preview and softly selects four
    # candidate-hidden experts.  Every expert's final projection is zero, so
    # the branch is an exact identity at initialization.  dim=0 preserves the
    # legacy state_dict layout.
    preview_moe_dim: int = 0
    # Successor-feature factorized future readout for the 637 play candidates.
    # A compact head predicts K public long-horizon successor features; a
    # zero-initialized utility vector/bias composes them into a future residual.
    # dim=0 preserves the legacy state_dict layout and exact parent function.
    successor_future_dim: int = 0
    # One-step public transition world model for the 637 play candidates.
    # A compact head predicts next-state deltas from play_h; a zero-initialized
    # utility/bias composes them into a play logit and future residual.  K=0
    # preserves the historical state_dict layout and exact parent policy.
    public_world_model_dim: int = 0
    # Conditional receding-horizon planner over the frozen public world model.
    # It exists only as a follow-up to an already trained and frozen
    # ``public_world_model_dim=12`` parent.  It re-ranks the frozen parent's
    # top-16 legal play actions; dim=0 preserves the exact parent policy.
    q_guided_replanning_dim: int = 0
    q_guided_replanning_horizon: int = 3
    q_guided_replanning_top_k: int = 16
    q_guided_replanning_temperature: float = 1.0
    q_guided_replanning_gamma: float = 0.8
    # Inverse-dynamics action representation adapter.  Public CLS transitions
    # (z_t, z_{t+1}) classify the selected play action; the action embedding is
    # read by a zero-initialized policy gate.  dim=0 preserves legacy layouts.
    inverse_dynamics_dim: int = 0
    # Logged-action Q(lambda) SARSA residual for the 637 play actions.  A
    # public-only Q/V pair is trained against clipped multi-step targets built
    # from the behavior rollout; a zero-initialized gate injects centered
    # advantages.  dim=0 preserves the legacy state_dict layout.
    logged_q_lambda_dim: int = 0
    # RUDDER-style delayed-reward credit adapter.  This branch does not change
    # policy logits directly.  It learns expected completed-rollout-segment
    # returns from a public prefix and reweights rewards through a zero-init
    # scalar alpha, preserving every completed segment's total reward.
    rudder_credit_dim: int = 0
    # Completed-episode success memory.  A fixed-size public-CLS key bank is
    # read with hard top-K cosine retrieval at behavior/eval time.  PPO replays
    # the saved retrieval indices so the behavior ratio is reproducible.  The
    # scalar retrieval gate starts at zero; disabled creates no state keys.
    episodic_success_memory: bool = False
    # Temporal contrastive predictive adapter.  A small context/predictor MLP
    # predicts future public [CLS] latents with InfoNCE; a zero-initialized
    # projection injects the current prediction back into [CLS].  dim=0 keeps
    # the legacy state_dict layout and exact parent function.
    temporal_cpc_dim: int = 0
    # Action-conditioned quantile distribution over play returns.  Eight sorted
    # quantiles are learned on selected legal play actions; the mean of the two
    # lowest quantiles (the lower-quartile CVaR surrogate) is compared with a
    # public-CLS state baseline and injected through a zero-initialized gate.
    # dim=0 preserves the legacy state_dict layout and exact parent function.
    quantile_risk_dim: int = 0
    # Hindsight goal-conditioned public state/action advantage over Ante 8/9/10.
    # Only the current g=8 centered advantage is injected through zero gates.
    hindsight_goal_dim: int = 0
    # Task-conditioned hypernetwork candidate expert.  Public task context
    # generates a compact play-candidate hidden layer; only the final value
    # projection is zero-initialized, so enabling the branch preserves the
    # parent policy exactly at startup.  dim=0 keeps legacy checkpoints.
    task_hypernetwork_dim: int = 0
    # Causal autoregressive subset-energy factorization for play candidates.
    # A shared GRUCell carries each subset's selected-card prefix state through
    # the ten fixed hand slots; a zero-initialized shared energy MLP scores the
    # marginal contribution of each selected card.  dim=0 preserves the legacy
    # state_dict layout and exact parent function.
    causal_subset_energy_dim: int = 0
    # Exact autoregressive policy factorization over the 637 play subsets.
    # The model first chooses a cardinality 1..5, then scores each selected card
    # in canonical ascending order with a shared GRU prefix and card pointer.
    # The resulting legal-subset log distribution enters logits through a
    # single zero-initialized gate.  dim=0 preserves the legacy state layout.
    autoregressive_subset_dim: int = 0
    # Tensor-Train (matrix-product-state) factorization over the ten fixed
    # hand slots for each of the 637 play subsets.  bond=0 preserves the legacy
    # state_dict layout.  The learned right boundary starts at zero, so every
    # subset scalar is exactly zero at initialization while the boundary first
    # receives a non-zero gradient (avoiding a zero*zero learning saddle).
    tt_subset_bond: int = 0
    # Leave-one-out counterfactual card attribution over exact parent/child
    # play previews.  For each member card, the child subset is obtained by
    # removing that card from the parent subset.  The pooled preview delta is
    # passed through a compact zero-initialized play-logit residual.  dim=0
    # preserves the legacy state_dict layout and exact parent function.
    loo_counterfactual_dim: int = 0
    # Play-only hyperbolic action geometry.  Candidate and public-state CLS
    # projections are constrained to unit spectral norm, mapped into the
    # Poincare ball, compared by geodesic distance, and combined by a compact
    # zero-initialized scalar head.  dim=0 preserves the legacy state layout.
    hyperbolic_geometry_dim: int = 0
    # Learn a global calibration bias for each non-empty subset cardinality
    # (1..5 cards).  The 637 subsets are generated statically by the Rust
    # engine; initializing all biases to zero preserves the base policy.
    subset_cardinality_calibration: bool = False
    # Learned token-kind pair attention bias. CLS is an additional kind.
    entity_pair_bias: bool = False
    # Local-only: public-CLS auxiliary win estimate modulates 15 action-family
    # logits through zero-initialized scalar slopes.
    public_win_family_slope: bool = False
    # Identity-initialized single-query PMA over the original 54 entity tokens,
    # captured before any Transformer block.  The zero-initialized up projection
    # adds a final-CLS skip without changing the trunk or entity outputs.
    raw_entity_pma_skip_dim: int = 0
    # Masked discrete diffusion refiner over the current top-K play masks.
    # A small shared denoiser reconstructs masked card-membership bits from
    # public previews, public CLS and bit position.  Its centered masked-bit
    # log-likelihood is injected only into the selected top-K candidates
    # through a zero-initialized scalar gate, so enabled equals the parent at
    # initialization and non-top-K logits are unchanged.
    diffusion_refiner_dim: int = 0
    diffusion_refiner_top_k: int = 32
    diffusion_refiner_steps: int = 2
    # Neural Oblivious Decision-Tree action residual.  Fixed T=8 trees of
    # depth D=4 consume public previews, the ten hand-slot membership bits and
    # six public global scalars.  All leaf values and the final bias start at
    # zero, so trees=0 and a freshly enabled branch both preserve the parent.
    node_action_trees: int = 0
    node_action_depth: int = 4


class EntityTransformerBlock(nn.Module):
    """Pre-Norm Transformer block using Flash/SDPA attention with additive structural bias."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        lora_rank: int = 0,
        lora_alpha: float = 0.0,
        lora_targets: str = "qkv+proj",
        adapter_dim: int = 0,
        adapter_targets: str = "attn+mlp",
        ia3_enabled: bool = False,
        dora_rank: int = 0,
        dora_alpha: float = 0.0,
        dora_targets: str = "qkv+proj",
        gated_residual: bool = False,
        gated_residual_targets: str = "attn+mlp",
        phase_residual_gating: bool = False,
        phase_mlp_expert_dim: int = 0,
        phase_film_routes: int = 0,
        phase_film_trunk_dim: int = 0,
        extra_parallel_attn_heads: int = 0,
        attention_head_gate: bool = False,
        entity_pair_bias: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

        self.lora_rank = int(lora_rank)
        self.lora_scale = (
            float(lora_alpha) / self.lora_rank if self.lora_rank > 0 else 0.0
        )
        self.lora_targets = frozenset(
            target.strip().lower()
            for target in str(lora_targets).split("+")
            if target.strip()
        )
        unknown_targets = self.lora_targets - {"qkv", "qv", "proj", "mlp"}
        if unknown_targets:
            raise ValueError(f"unknown LoRA targets: {sorted(unknown_targets)}")
        if self.lora_rank > 0 and not self.lora_targets:
            raise ValueError("lora_targets must be non-empty when lora_rank > 0")
        if self.lora_rank > 0 and int(adapter_dim) > 0:
            raise ValueError("choose either LoRA or bottleneck adapters, not both")
        if bool(ia3_enabled) and (self.lora_rank > 0 or int(adapter_dim) > 0):
            raise ValueError("(IA)^3 must be isolated from LoRA and bottleneck adapters")
        self.dora_rank = int(dora_rank)
        self.dora_scale = (
            float(dora_alpha) / self.dora_rank if self.dora_rank > 0 else 0.0
        )
        self.dora_targets = frozenset(
            target.strip().lower()
            for target in str(dora_targets).split("+")
            if target.strip()
        )
        if self.dora_targets - {"qkv", "qv", "proj"}:
            raise ValueError(f"unknown DoRA targets: {sorted(self.dora_targets)}")
        if self.dora_rank > 0 and (
            self.lora_rank > 0 or int(adapter_dim) > 0 or bool(ia3_enabled)
        ):
            raise ValueError("DoRA must be isolated from the other adapter families")
        if self.lora_rank > 0:
            # Match the original LoRA convention: random A, zero B, so BA is
            # exactly zero at initialization and the pretrained policy is
            # unchanged before the first gradient step.
            def add_adapter(
                name: str, output_dim: int, input_dim: int = d_model
            ) -> None:
                adapter_a = nn.Parameter(torch.empty(self.lora_rank, input_dim))
                adapter_b = nn.Parameter(torch.zeros(output_dim, self.lora_rank))
                nn.init.normal_(adapter_a, mean=0.0, std=input_dim**-0.5)
                setattr(self, f"lora_{name}_A", adapter_a)
                setattr(self, f"lora_{name}_B", adapter_b)

            if "qkv" in self.lora_targets:
                add_adapter("qkv", 3 * d_model)
            if "qv" in self.lora_targets:
                add_adapter("qv", 2 * d_model)
            if "proj" in self.lora_targets:
                add_adapter("proj", d_model)
            if "mlp" in self.lora_targets:
                add_adapter("fc1", d_ff)
                add_adapter("fc2", d_model, d_ff)

        self.adapter_dim = int(adapter_dim)
        self.adapter_targets = frozenset(
            target.strip().lower()
            for target in str(adapter_targets).split("+")
            if target.strip()
        )
        unknown_adapter_targets = self.adapter_targets - {"attn", "mlp"}
        if unknown_adapter_targets:
            raise ValueError(
                f"unknown adapter targets: {sorted(unknown_adapter_targets)}"
            )
        if self.adapter_dim > 0:
            if not self.adapter_targets:
                raise ValueError("adapter_targets must be non-empty when adapter_dim > 0")

            def add_bottleneck(name: str) -> None:
                down = nn.Linear(d_model, self.adapter_dim)
                up = nn.Linear(self.adapter_dim, d_model)
                nn.init.zeros_(up.weight)
                nn.init.zeros_(up.bias)
                setattr(self, f"adapter_{name}_down", down)
                setattr(self, f"adapter_{name}_up", up)

            if "attn" in self.adapter_targets:
                add_bottleneck("attn")
            if "mlp" in self.adapter_targets:
                add_bottleneck("mlp")

        self.ia3_enabled = bool(ia3_enabled)
        if self.ia3_enabled:
            self.ia3_k = nn.Parameter(torch.ones(d_model))
            self.ia3_v = nn.Parameter(torch.ones(d_model))
            self.ia3_ff = nn.Parameter(torch.ones(d_ff))

        if self.dora_rank > 0:
            def add_dora(name: str, base_linear: nn.Linear, output_dim: int) -> None:
                adapter_a = nn.Parameter(torch.empty(self.dora_rank, d_model))
                adapter_b = nn.Parameter(torch.zeros(output_dim, self.dora_rank))
                nn.init.normal_(adapter_a, mean=0.0, std=d_model**-0.5)
                magnitude = nn.Parameter(
                    base_linear.weight.detach().norm(dim=1).clone()
                )
                setattr(self, f"dora_{name}_A", adapter_a)
                setattr(self, f"dora_{name}_B", adapter_b)
                setattr(self, f"dora_{name}_m", magnitude)

            if "qkv" in self.dora_targets:
                add_dora("qkv", self.qkv, 3 * d_model)
            if "qv" in self.dora_targets:
                # Q and V remain separate directional/magnitude vectors even
                # though the pretrained linear projection is fused.
                dora_qv_a = nn.Parameter(torch.empty(self.dora_rank, d_model))
                dora_qv_b = nn.Parameter(torch.zeros(2 * d_model, self.dora_rank))
                nn.init.normal_(dora_qv_a, mean=0.0, std=d_model**-0.5)
                self.dora_qv_A = dora_qv_a
                self.dora_qv_B = dora_qv_b
                self.dora_qv_q_m = nn.Parameter(
                    self.qkv.weight[:d_model].detach().norm(dim=1).clone()
                )
                self.dora_qv_v_m = nn.Parameter(
                    self.qkv.weight[2 * d_model :].detach().norm(dim=1).clone()
                )
            if "proj" in self.dora_targets:
                add_dora("proj", self.proj, d_model)

        self.gated_residual = bool(gated_residual)
        self.gated_residual_targets = frozenset(
            target.strip().lower()
            for target in str(gated_residual_targets).split("+")
            if target.strip()
        )
        if self.gated_residual_targets - {"attn", "mlp"}:
            raise ValueError(
                f"unknown gated residual targets: {sorted(self.gated_residual_targets)}"
            )
        if self.gated_residual:
            # 2*sigmoid(0)=1, so both gates start at the exact standard
            # residual update.  Input-dependent per-channel gates can later
            # attenuate or amplify each sublayer independently per token.
            if not self.gated_residual_targets:
                raise ValueError("gated_residual_targets must be non-empty")
            if "attn" in self.gated_residual_targets:
                self.attn_residual_gate = nn.Linear(d_model, d_model)
                nn.init.zeros_(self.attn_residual_gate.weight)
                nn.init.zeros_(self.attn_residual_gate.bias)
            if "mlp" in self.gated_residual_targets:
                self.mlp_residual_gate = nn.Linear(d_model, d_model)
                nn.init.zeros_(self.mlp_residual_gate.weight)
                nn.init.zeros_(self.mlp_residual_gate.bias)

        self.phase_residual_gating = bool(phase_residual_gating)
        if self.phase_residual_gating:
            self.phase_attn_logit = nn.Parameter(torch.zeros(6, d_model))
            self.phase_mlp_logit = nn.Parameter(torch.zeros(6, d_model))

        self.phase_mlp_expert_dim = int(phase_mlp_expert_dim)
        if self.phase_mlp_expert_dim > 0:
            self.phase_mlp_experts = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(d_model, self.phase_mlp_expert_dim),
                        nn.GELU(),
                        nn.Linear(self.phase_mlp_expert_dim, d_model),
                    )
                    for _ in range(6)
                ]
            )
            for expert in self.phase_mlp_experts:
                nn.init.zeros_(expert[-1].weight)
                nn.init.zeros_(expert[-1].bias)

        self.phase_film_routes = int(phase_film_routes)
        if self.phase_film_routes not in (0, 4, 5):
            raise ValueError("phase_film_routes must be 0, 4 or 5")
        if self.phase_film_routes > 0:
            self.phase_film_attn_gamma = nn.Parameter(
                torch.ones(self.phase_film_routes, d_model)
            )
            self.phase_film_attn_beta = nn.Parameter(
                torch.zeros(self.phase_film_routes, d_model)
            )
            self.phase_film_mlp_gamma = nn.Parameter(
                torch.ones(self.phase_film_routes, d_model)
            )
            self.phase_film_mlp_beta = nn.Parameter(
                torch.zeros(self.phase_film_routes, d_model)
            )

        self.phase_film_trunk_dim = int(phase_film_trunk_dim)
        if self.phase_film_trunk_dim < 0:
            raise ValueError("phase_film_trunk_dim must be non-negative")
        if self.phase_film_trunk_dim > 0:
            self.phase_film_trunk_phase = nn.Parameter(
                torch.empty(5, self.phase_film_trunk_dim)
            )
            nn.init.normal_(self.phase_film_trunk_phase, mean=0.0, std=0.02)
            self.phase_film_trunk_context = nn.Linear(
                d_model, self.phase_film_trunk_dim
            )
            self.phase_film_trunk_out = nn.Linear(
                2 * self.phase_film_trunk_dim, 2 * d_model
            )
            # Zero output is the exact identity: scale=0 and bias=0.  As with
            # a LoRA B matrix, the context/phase encoders receive their first
            # useful gradients after this output projection's first update.
            nn.init.zeros_(self.phase_film_trunk_out.weight)
            nn.init.zeros_(self.phase_film_trunk_out.bias)

        self.extra_parallel_attn_heads = int(extra_parallel_attn_heads)
        if self.extra_parallel_attn_heads < 0 or self.extra_parallel_attn_heads > n_heads:
            raise ValueError("extra_parallel_attn_heads must be in [0, n_heads]")
        if self.extra_parallel_attn_heads > 0:
            extra_width = self.extra_parallel_attn_heads * self.head_dim
            self.extra_attn_norm = nn.LayerNorm(d_model)
            self.extra_attn_qkv = nn.Linear(d_model, 3 * extra_width, bias=False)
            self.extra_attn_proj = nn.Linear(extra_width, d_model)
            nn.init.zeros_(self.extra_attn_proj.weight)
            nn.init.zeros_(self.extra_attn_proj.bias)

        self.attention_head_gate = bool(attention_head_gate)
        if self.attention_head_gate:
            # One scalar per original SDPA head.  Extra parallel attention
            # heads, when enabled, remain an independent branch.
            self.attn_head_gate = nn.Parameter(torch.ones(n_heads))

        self.entity_pair_bias = bool(entity_pair_bias)
        if self.entity_pair_bias:
            # One relation table per head; CLS uses kind index NUM_KINDS.
            self.kind_pair_bias = nn.Parameter(
                torch.zeros(n_heads, NUM_KINDS + 1, NUM_KINDS + 1)
            )

    @staticmethod
    def _dora_output(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        adapter_a: torch.Tensor,
        adapter_b: torch.Tensor,
        magnitude: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        directional = weight + scale * (adapter_b @ adapter_a)
        row_norm = directional.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
        effective = magnitude.float().unsqueeze(1) * directional.float() / row_norm
        return F.linear(hidden, effective)

    @torch.no_grad()
    def reset_dora_magnitudes(self) -> None:
        """Initialize DoRA magnitudes from the currently loaded base weights."""
        if self.dora_rank <= 0:
            return
        d_model = self.d_model
        if "qkv" in self.dora_targets:
            self.dora_qkv_m.copy_(self.qkv.weight.norm(dim=1))
        if "qv" in self.dora_targets:
            self.dora_qv_q_m.copy_(self.qkv.weight[:d_model].norm(dim=1))
            self.dora_qv_v_m.copy_(self.qkv.weight[2 * d_model :].norm(dim=1))
        if "proj" in self.dora_targets:
            self.dora_proj_m.copy_(self.proj.weight.norm(dim=1))

    def _phase_film_trunk_modulation(
        self,
        x: torch.Tensor,
        sequence_valid: torch.Tensor | None,
        phase_trunk_route: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate the state-conditioned post-block FiLM modulation.

        The compact context comes from a strictly masked mean of the live
        pre-block tokens.  Combining it with the route code lets the hypernet
        distinguish both game phase and the current state inside that phase.
        """
        if phase_trunk_route is None:
            raise ValueError(
                "phase_trunk_route is required when phase_film_trunk_dim > 0"
            )
        if sequence_valid is None:
            raise ValueError(
                "sequence_valid is required when phase_film_trunk_dim > 0"
            )
        valid = sequence_valid.to(device=x.device, dtype=torch.bool)
        denom = valid.sum(dim=1, dtype=torch.float32).clamp_min(1.0)
        # masked_fill makes invalid positions strictly invisible even if an
        # upstream tensor carries a non-finite padding sentinel.
        live_x = x.float().masked_fill(~valid.unsqueeze(-1), 0.0)
        pooled = live_x.sum(dim=1) / denom.unsqueeze(-1)
        context = F.gelu(self.phase_film_trunk_context(pooled.float()).float())
        safe_route = phase_trunk_route.long().clamp(0, 4)
        phase_code = self.phase_film_trunk_phase[safe_route].float()
        modulation = self.phase_film_trunk_out(
            torch.cat([context, phase_code], dim=-1)
        )
        scale_logit, bias = modulation.chunk(2, dim=-1)
        scale = torch.tanh(scale_logit).unsqueeze(1)
        bias = bias.unsqueeze(1)
        active = (phase_trunk_route >= 0) & valid.any(dim=1)
        active_f = active.to(torch.float32).view(x.shape[0], 1, 1)
        return scale, bias, active_f

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: torch.Tensor,
        phase: torch.Tensor | None = None,
        phase_film_route: torch.Tensor | None = None,
        token_kinds: torch.Tensor | None = None,
        sequence_valid: torch.Tensor | None = None,
        phase_trunk_route: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, s, d = x.shape
        trunk_film_scale = None
        trunk_film_bias = None
        trunk_film_active = None
        if self.phase_film_trunk_dim > 0:
            (
                trunk_film_scale,
                trunk_film_bias,
                trunk_film_active,
            ) = self._phase_film_trunk_modulation(
                x, sequence_valid, phase_trunk_route
            )
        h = self.norm1(x)
        if self.phase_film_routes > 0:
            if phase_film_route is None:
                raise ValueError(
                    "phase_film_route is required when phase_film_routes > 0"
                )
            route_index = phase_film_route.clamp(min=0)
            gamma = self.phase_film_attn_gamma[route_index].to(h.dtype).unsqueeze(1)
            beta = self.phase_film_attn_beta[route_index].to(h.dtype).unsqueeze(1)
            active = (phase_film_route >= 0).view(b, 1, 1)
            h = torch.where(active, h * gamma + beta, h)
        qkv_flat = self.qkv(h)
        if self.dora_rank > 0 and "qkv" in self.dora_targets:
            qkv_flat = self._dora_output(
                h,
                self.qkv.weight,
                self.dora_qkv_A,
                self.dora_qkv_B,
                self.dora_qkv_m,
                self.dora_scale,
            )
        elif self.dora_rank > 0 and "qv" in self.dora_targets:
            qv_directional = (
                torch.cat([self.qkv.weight[:d], self.qkv.weight[2 * d :]], dim=0)
                + self.dora_scale * (self.dora_qv_B @ self.dora_qv_A)
            )
            qv_magnitude = torch.cat(
                [self.dora_qv_q_m, self.dora_qv_v_m], dim=0
            )
            qv_norm = qv_directional.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
            qv_effective = qv_magnitude.float().unsqueeze(1) * qv_directional.float() / qv_norm
            qv_out = F.linear(h, qv_effective)
            qkv_flat = torch.cat(
                [qv_out[..., :d], qkv_flat[..., d : 2 * d], qv_out[..., d:]], dim=-1
            )
        if self.lora_rank > 0 and "qkv" in self.lora_targets:
            qkv_flat = qkv_flat + self.lora_scale * (
                (h @ self.lora_qkv_A.t()) @ self.lora_qkv_B.t()
            )
        elif self.lora_rank > 0 and "qv" in self.lora_targets:
            qv_update = self.lora_scale * (
                (h @ self.lora_qv_A.t()) @ self.lora_qv_B.t()
            )
            qkv_flat = torch.cat(
                [
                    qkv_flat[..., :d] + qv_update[..., :d],
                    qkv_flat[..., d : 2 * d],
                    qkv_flat[..., 2 * d :] + qv_update[..., d:],
                ],
                dim=-1,
            )
        qkv = qkv_flat.view(b, s, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, S, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.ia3_enabled:
            k = k * self.ia3_k.view(1, self.n_heads, 1, self.head_dim)
            v = v * self.ia3_v.view(1, self.n_heads, 1, self.head_dim)

        effective_attn_bias = attn_bias
        if self.entity_pair_bias:
            if token_kinds is None:
                raise ValueError(
                    'token_kinds is required when entity_pair_bias is enabled'
                )
            kinds = token_kinds.long().clamp(0, NUM_KINDS)
            pair_bias = self.kind_pair_bias[
                :, kinds[:, :, None], kinds[:, None, :]
            ].permute(1, 0, 2, 3).to(attn_bias.dtype)
            # -inf invalid-key entries remain -inf after adding a finite bias.
            effective_attn_bias = attn_bias + pair_bias

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=effective_attn_bias
        )
        if self.attention_head_gate:
            out = out * self.attn_head_gate.to(out.dtype).view(
                1, self.n_heads, 1, 1
            )
        out = out.transpose(1, 2).contiguous().view(b, s, d)
        proj_out = self.proj(out)
        if self.dora_rank > 0 and "proj" in self.dora_targets:
            proj_out = self._dora_output(
                out,
                self.proj.weight,
                self.dora_proj_A,
                self.dora_proj_B,
                self.dora_proj_m,
                self.dora_scale,
            )
        if self.lora_rank > 0 and "proj" in self.lora_targets:
            proj_out = proj_out + self.lora_scale * (
                (out @ self.lora_proj_A.t()) @ self.lora_proj_B.t()
            )
        if self.adapter_dim > 0 and "attn" in self.adapter_targets:
            proj_out = proj_out + self.adapter_attn_up(
                F.gelu(self.adapter_attn_down(proj_out))
            )
        if self.gated_residual and "attn" in self.gated_residual_targets:
            attn_scale = 2.0 * torch.sigmoid(self.attn_residual_gate(h))
            proj_out = attn_scale * proj_out
        if self.phase_residual_gating:
            if phase is None:
                raise ValueError("phase is required when phase_residual_gating is enabled")
            phase_scale = 2.0 * torch.sigmoid(self.phase_attn_logit[phase])
            proj_out = phase_scale.unsqueeze(1) * proj_out
        if self.extra_parallel_attn_heads > 0:
            extra_h = self.extra_attn_norm(x)
            extra_width = self.extra_parallel_attn_heads * self.head_dim
            extra_qkv = self.extra_attn_qkv(extra_h).view(
                b, s, 3, self.extra_parallel_attn_heads, self.head_dim
            )
            extra_q, extra_k, extra_v = extra_qkv.unbind(dim=2)
            extra_q = extra_q.transpose(1, 2)
            extra_k = extra_k.transpose(1, 2)
            extra_v = extra_v.transpose(1, 2)
            extra_out = F.scaled_dot_product_attention(
                extra_q,
                extra_k,
                extra_v,
                attn_mask=effective_attn_bias[
                    :, : self.extra_parallel_attn_heads
                ],
            )
            extra_out = extra_out.transpose(1, 2).contiguous().view(b, s, extra_width)
            proj_out = proj_out + self.extra_attn_proj(extra_out)
        x = x + proj_out

        h2 = self.norm2(x)
        if self.phase_film_routes > 0:
            route_index = phase_film_route.clamp(min=0)
            gamma = self.phase_film_mlp_gamma[route_index].to(h2.dtype).unsqueeze(1)
            beta = self.phase_film_mlp_beta[route_index].to(h2.dtype).unsqueeze(1)
            active = (phase_film_route >= 0).view(b, 1, 1)
            h2 = torch.where(active, h2 * gamma + beta, h2)
        fc1_out = self.fc1(h2)
        if self.lora_rank > 0 and "mlp" in self.lora_targets:
            fc1_out = fc1_out + self.lora_scale * (
                (h2 @ self.lora_fc1_A.t()) @ self.lora_fc1_B.t()
            )
        ffn_hidden = F.gelu(fc1_out)
        if self.ia3_enabled:
            ffn_hidden = ffn_hidden * self.ia3_ff
        fc2_out = self.fc2(ffn_hidden)
        if self.lora_rank > 0 and "mlp" in self.lora_targets:
            fc2_out = fc2_out + self.lora_scale * (
                (F.gelu(fc1_out) @ self.lora_fc2_A.t()) @ self.lora_fc2_B.t()
            )
        if self.adapter_dim > 0 and "mlp" in self.adapter_targets:
            fc2_out = fc2_out + self.adapter_mlp_up(
                F.gelu(self.adapter_mlp_down(fc2_out))
            )
        if self.gated_residual and "mlp" in self.gated_residual_targets:
            mlp_scale = 2.0 * torch.sigmoid(self.mlp_residual_gate(h2))
            fc2_out = mlp_scale * fc2_out
        if self.phase_residual_gating:
            phase_scale = 2.0 * torch.sigmoid(self.phase_mlp_logit[phase])
            fc2_out = phase_scale.unsqueeze(1) * fc2_out
        if self.phase_mlp_expert_dim > 0:
            if phase is None:
                raise ValueError("phase is required when phase_mlp_expert_dim > 0")
            expert_delta = torch.zeros_like(fc2_out)
            for phase_id, expert in enumerate(self.phase_mlp_experts):
                selected = phase == phase_id
                if bool(selected.any()):
                    expert_delta[selected] = expert(h2[selected])
            fc2_out = fc2_out + expert_delta
        x = x + fc2_out
        if self.phase_film_trunk_dim > 0:
            # State-conditioned, route-masked post-block FiLM residual.  The
            # modulation is channel-wise and shared across the token axis; it
            # is generated from the masked mean of the pre-block live tokens.
            # At initialization both scale and bias are exactly zero.
            delta = (trunk_film_scale * x.float() + trunk_film_bias) * trunk_film_active
            x = x + delta.to(dtype=x.dtype)
        return x


class _LocalTrajectoryTransformerLayer(nn.Module):
    """Pre-norm causal Transformer block used by local trajectory memory."""

    def __init__(self, dim: int, heads: int, ffn_dim: int = 128) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            dim, heads, dropout=0.0, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        causal_mask: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        h = self.norm1(x)
        attended, _ = self.attention(
            h,
            h,
            h,
            attn_mask=causal_mask,
            key_padding_mask=~valid,
            need_weights=False,
        )
        x = x + attended
        x = x + self.ffn(self.norm2(x))
        return x * valid.unsqueeze(-1).to(x.dtype)


class _MaskedEntityReconstructionLayer(nn.Module):
    """One-layer pre-norm Transformer over masked public entity tokens."""

    def __init__(
        self, dim: int, heads: int, ffn_dim: int = 128
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            dim, heads, dropout=0.0, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim),
        )

    def forward(
        self, x: torch.Tensor, key_valid: torch.Tensor
    ) -> torch.Tensor:
        suffix = key_valid.to(dtype=torch.bool)
        if suffix.ndim != 2 or suffix.shape[0] != x.shape[0] or suffix.shape[1] != x.shape[1]:
            raise ValueError(
                "MERA key mask must match the transformer token dimensions"
            )
        # The learned query is a valid key in normal use.  Guard malformed
        # all-masked rows as well so softmax can never see an all-masked row.
        empty = ~suffix.any(dim=1)
        if bool(empty.any()):
            suffix = suffix.clone()
            suffix[empty, 0] = True
        h = self.norm1(x)
        attended, _ = self.attention(
            h,
            h,
            h,
            key_padding_mask=~suffix,
            need_weights=False,
        )
        x = x + attended
        x = x + self.ffn(self.norm2(x))
        return torch.nan_to_num(
            x, nan=0.0, posinf=0.0, neginf=0.0
        )


class BalatroEntityNet(nn.Module):
    """Shared Entity Transformer with specialized semantic action heads & dual HL-Gauss critics."""

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        d = self.cfg.d_model
        ds = self.cfg.d_subset

        # Static buffers from Rust engine.
        content_np = load_content_table()
        sub_mem_np, sub_lens_np = load_subset_table()
        # Mean-pooling weights for the 637 subsets over the 10-card window.
        sub_mean = sub_mem_np / sub_lens_np[:, None].astype("float32")
        # Complement weights for the kept cards after discarding a subset (normalized dynamically).
        self.register_buffer("content_table", torch.from_numpy(content_np))  # (C, 32)
        self.register_buffer("subset_mean_w", torch.from_numpy(sub_mean))  # (637, 10)
        self.register_buffer("subset_mem", torch.from_numpy(sub_mem_np))  # (637, 10)
        self.subset_cardinality_calibration = bool(
            self.cfg.subset_cardinality_calibration
        )
        if self.subset_cardinality_calibration:
            # The 637 subsets enumerate exactly the non-empty choices of size
            # 1..5 from a ten-card window: 10+45+120+210+252=637.
            if (
                len(sub_lens_np) != 637
                or int(sub_lens_np.min()) != 1
                or int(sub_lens_np.max()) != 5
            ):
                raise ValueError(
                    f"unexpected subset cardinality table: {sorted(set(map(int, sub_lens_np)))}"
                )
            self.register_buffer(
                "subset_cardinality_index",
                torch.from_numpy(sub_lens_np.astype("int64") - 1),
            )
            self.play_cardinality_bias = nn.Parameter(torch.zeros(5))
            self.disc_cardinality_bias = nn.Parameter(torch.zeros(5))

        # HL-Gauss value bin centers.
        edges = torch.linspace(self.cfg.value_min, self.cfg.value_max, self.cfg.num_value_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("value_bin_edges", edges)
        self.register_buffer("value_bin_centers", centers)
        bin_w = (self.cfg.value_max - self.cfg.value_min) / self.cfg.num_value_bins
        self.value_sigma = float(0.75 * bin_w)

        # Entity token encoders.
        self.kind_emb = nn.Embedding(NUM_KINDS, d)
        self.center_emb = nn.Embedding(CONTENT_ROWS, d, padding_idx=0)
        self.content_proj = nn.Linear(D_CONTENT, d, bias=False)
        self.slot_emb = nn.Embedding(NUM_SLOTS, d, padding_idx=0)
        self.feat_proj = nn.Sequential(
            nn.Linear(D_TOKEN, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(D_GLOBAL, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.history_adapter_dim = int(self.cfg.history_adapter_dim)
        if self.history_adapter_dim > 0:
            self.history_adapter = nn.Sequential(
                nn.Linear(12, self.history_adapter_dim),
                nn.GELU(),
                nn.Linear(self.history_adapter_dim, d),
            )
            nn.init.zeros_(self.history_adapter[-1].weight)
            nn.init.zeros_(self.history_adapter[-1].bias)
        self.shared_ac_adapter_dim = int(self.cfg.shared_ac_adapter_dim)
        if self.shared_ac_adapter_dim > 0:
            self.shared_ac_adapter = nn.Sequential(
                nn.Linear(d, self.shared_ac_adapter_dim),
                nn.GELU(),
                nn.Linear(self.shared_ac_adapter_dim, d),
            )
            nn.init.zeros_(self.shared_ac_adapter[-1].weight)
            nn.init.zeros_(self.shared_ac_adapter[-1].bias)
        self.hand_summary_dim = int(self.cfg.hand_summary_dim)
        if self.hand_summary_dim > 0:
            self.hand_summary_encoder = nn.Sequential(
                nn.Linear(2 * d, self.hand_summary_dim),
                nn.GELU(),
            )
            self.play_hand_summary_out = nn.Linear(self.hand_summary_dim, ds)
            self.disc_hand_summary_out = nn.Linear(self.hand_summary_dim, ds)
            for projection in (self.play_hand_summary_out, self.disc_hand_summary_out):
                nn.init.zeros_(projection.weight)
                nn.init.zeros_(projection.bias)
            if self.cfg.hand_summary_film:
                self.play_hand_summary_film = nn.Sequential(
                    nn.Linear(self.hand_summary_dim + ds, self.hand_summary_dim),
                    nn.GELU(),
                    nn.Linear(self.hand_summary_dim, ds),
                )
                self.disc_hand_summary_film = nn.Sequential(
                    nn.Linear(self.hand_summary_dim + ds, self.hand_summary_dim),
                    nn.GELU(),
                    nn.Linear(self.hand_summary_dim, ds),
                )
                nn.init.zeros_(self.play_hand_summary_film[-1].weight)
                nn.init.zeros_(self.play_hand_summary_film[-1].bias)
                nn.init.zeros_(self.disc_hand_summary_film[-1].weight)
                nn.init.zeros_(self.disc_hand_summary_film[-1].bias)
        self.candidate_attn_queries = int(self.cfg.candidate_attn_queries)
        if self.candidate_attn_queries > 0:
            self.play_candidate_queries = nn.Parameter(
                torch.randn(self.candidate_attn_queries, ds)
            )
            self.disc_candidate_queries = nn.Parameter(
                torch.randn(self.candidate_attn_queries, ds)
            )
            self.play_candidate_out = nn.Sequential(
                nn.Linear(ds, ds // 2), nn.GELU(), nn.Linear(ds // 2, 1)
            )
            self.disc_candidate_out = nn.Sequential(
                nn.Linear(ds, ds // 2), nn.GELU(), nn.Linear(ds // 2, 1)
            )
            nn.init.zeros_(self.play_candidate_out[-1].weight)
            nn.init.zeros_(self.play_candidate_out[-1].bias)
            nn.init.zeros_(self.disc_candidate_out[-1].weight)
            nn.init.zeros_(self.disc_candidate_out[-1].bias)
        self.top_candidate_attn_k = int(self.cfg.top_candidate_attn_k)
        if self.top_candidate_attn_k > 0:
            self.play_top_candidate_out = nn.Sequential(
                nn.Linear(ds, ds // 2), nn.GELU(), nn.Linear(ds // 2, 1)
            )
            self.disc_top_candidate_out = nn.Sequential(
                nn.Linear(ds, ds // 2), nn.GELU(), nn.Linear(ds // 2, 1)
            )
            nn.init.zeros_(self.play_top_candidate_out[-1].weight)
            nn.init.zeros_(self.play_top_candidate_out[-1].bias)
            nn.init.zeros_(self.disc_top_candidate_out[-1].weight)
            nn.init.zeros_(self.disc_top_candidate_out[-1].bias)
        self.pairwise_difference_dim = int(self.cfg.pairwise_difference_dim)
        self.pairwise_difference_top_k = int(
            self.cfg.pairwise_difference_top_k
        )
        if self.pairwise_difference_dim < 0:
            raise ValueError("pairwise_difference_dim must be >= 0")
        if self.pairwise_difference_dim > 0:
            if self.pairwise_difference_top_k < 2:
                raise ValueError(
                    "pairwise_difference_top_k must be >= 2 when enabled"
                )
            self.pairwise_difference_pair = nn.Sequential(
                nn.Linear(3 * ds, self.pairwise_difference_dim),
                nn.GELU(),
            )
            self.pairwise_difference_play_out = nn.Linear(
                self.pairwise_difference_dim, 1
            )
            nn.init.zeros_(self.pairwise_difference_play_out.weight)
            nn.init.zeros_(self.pairwise_difference_play_out.bias)
        self.shared_candidate_projection_dim = int(
            self.cfg.shared_candidate_projection_dim
        )
        if self.shared_candidate_projection_dim > 0:
            self.shared_candidate_encoder = nn.Sequential(
                nn.Linear(ds, self.shared_candidate_projection_dim),
                nn.GELU(),
            )
            self.shared_candidate_play_head = nn.Linear(
                self.shared_candidate_projection_dim, 1
            )
            self.shared_candidate_disc_head = nn.Linear(
                self.shared_candidate_projection_dim, 1
            )
            self.shared_candidate_future_play_head = nn.Linear(
                self.shared_candidate_projection_dim, 1
            )
            self.shared_candidate_future_disc_head = nn.Linear(
                self.shared_candidate_projection_dim, 1
            )
            for head in (
                self.shared_candidate_play_head,
                self.shared_candidate_disc_head,
                self.shared_candidate_future_play_head,
                self.shared_candidate_future_disc_head,
            ):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        self.counterfactual_compare_dim = int(
            self.cfg.counterfactual_compare_dim
        )
        self.counterfactual_future = bool(self.cfg.counterfactual_future)
        if self.counterfactual_future and self.counterfactual_compare_dim <= 0:
            raise ValueError(
                "counterfactual_future requires counterfactual_compare_dim > 0"
            )
        if self.counterfactual_compare_dim > 0:
            compare_pair_dim = max(1, self.counterfactual_compare_dim // 2)
            self.counterfactual_play_proj = nn.Linear(
                ds, self.counterfactual_compare_dim
            )
            self.counterfactual_disc_proj = nn.Linear(
                ds, self.counterfactual_compare_dim
            )
            self.counterfactual_kept_proj = nn.Linear(
                ds, self.counterfactual_compare_dim
            )
            self.counterfactual_pair_proj = nn.Linear(
                self.counterfactual_compare_dim, compare_pair_dim
            )
            self.counterfactual_play_out = nn.Linear(compare_pair_dim, 1)
            self.counterfactual_disc_out = nn.Linear(compare_pair_dim, 1)
            for head in (
                self.counterfactual_play_out,
                self.counterfactual_disc_out,
            ):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
            if self.counterfactual_future:
                self.counterfactual_future_play_out = nn.Linear(compare_pair_dim, 1)
                self.counterfactual_future_disc_out = nn.Linear(compare_pair_dim, 1)
                for head in (
                    self.counterfactual_future_play_out,
                    self.counterfactual_future_disc_out,
                ):
                    nn.init.zeros_(head.weight)
                    nn.init.zeros_(head.bias)
        self.candidate_isab_dim = int(self.cfg.candidate_isab_dim)
        self.candidate_isab_inducing = int(self.cfg.candidate_isab_inducing)
        if self.candidate_isab_dim > 0:
            if self.candidate_isab_dim != ds:
                raise ValueError("candidate_isab_dim must equal d_subset")
            if self.candidate_isab_inducing < 1:
                raise ValueError("candidate_isab_inducing must be positive")
            self.candidate_isab_heads = 4 if ds % 4 == 0 else (2 if ds % 2 == 0 else 1)
            self.candidate_isab_head_dim = ds // self.candidate_isab_heads
            self.candidate_isab_inducing_points = nn.Parameter(
                torch.randn(self.candidate_isab_inducing, ds)
            )
            nn.init.normal_(self.candidate_isab_inducing_points, std=ds**-0.5)
            self.candidate_isab_norm = nn.LayerNorm(ds)
            self.candidate_isab_q = nn.Linear(ds, ds)
            self.candidate_isab_k = nn.Linear(ds, ds)
            self.candidate_isab_v = nn.Linear(ds, ds)
            self.candidate_isab_o = nn.Linear(ds, ds)
            self.candidate_isab_ff_norm = nn.LayerNorm(ds)
            self.candidate_isab_fc1 = nn.Linear(ds, 2 * ds)
            self.candidate_isab_fc2 = nn.Linear(2 * ds, ds)
            pair_dim = max(1, ds // 2)
            self.candidate_isab_play_out = nn.Sequential(
                nn.Linear(ds, pair_dim), nn.GELU(), nn.Linear(pair_dim, 1)
            )
            self.candidate_isab_disc_out = nn.Sequential(
                nn.Linear(ds, pair_dim), nn.GELU(), nn.Linear(pair_dim, 1)
            )
            for head in (self.candidate_isab_play_out, self.candidate_isab_disc_out):
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
        self.slot_attention_slots = int(self.cfg.slot_attention_slots)
        self.slot_attention_iterations = int(
            self.cfg.slot_attention_iterations
        )
        if self.slot_attention_slots < 0:
            raise ValueError("slot_attention_slots must be non-negative")
        if self.slot_attention_slots > 0:
            if self.slot_attention_iterations < 1:
                raise ValueError(
                    "slot_attention_iterations must be positive when slots > 0"
                )
            self.play_slot_attention_init = nn.Parameter(
                torch.empty(self.slot_attention_slots, ds)
            )
            nn.init.normal_(
                self.play_slot_attention_init,
                mean=0.0,
                std=ds**-0.5,
            )
            self.play_slot_attention_candidate_norm = nn.LayerNorm(ds)
            self.play_slot_attention_slot_norm = nn.LayerNorm(ds)
            self.play_slot_attention_q = nn.Linear(ds, ds)
            self.play_slot_attention_k = nn.Linear(ds, ds)
            self.play_slot_attention_v = nn.Linear(ds, ds)
            self.play_slot_attention_update_norm = nn.LayerNorm(ds)
            self.play_slot_attention_gru = nn.GRUCell(ds, ds)
            self.play_slot_attention_read_q = nn.Linear(ds, ds)
            self.play_slot_attention_read_k = nn.Linear(ds, ds)
            self.play_slot_attention_read_v = nn.Linear(ds, ds)
            self.play_slot_attention_out_norm = nn.LayerNorm(ds)
            hidden = max(1, ds // 2)
            self.play_slot_attention_out = nn.Sequential(
                nn.Linear(ds, hidden),
                nn.GELU(),
                nn.Linear(hidden, 1),
            )
            nn.init.zeros_(self.play_slot_attention_out[-1].weight)
            nn.init.zeros_(self.play_slot_attention_out[-1].bias)
        self.play_recurrent_refine_dim = int(
            self.cfg.play_recurrent_refine_dim
        )
        if self.play_recurrent_refine_dim < 0:
            raise ValueError("play_recurrent_refine_dim must be non-negative")
        if self.play_recurrent_refine_dim > 0:
            # One parameter block is reused at every refinement step.  The two
            # parameter-free LayerNorms stabilize candidate and context scales;
            # the final scalar projection is the only zero-initialized layer.
            refine_dim = self.play_recurrent_refine_dim
            self.play_recurrent_refine_input_proj = nn.Linear(ds, refine_dim)
            self.play_recurrent_refine_cls_proj = nn.Linear(ds, refine_dim)
            self.play_recurrent_refine_state_norm = nn.LayerNorm(
                refine_dim, elementwise_affine=False
            )
            self.play_recurrent_refine_context_norm = nn.LayerNorm(
                2 * refine_dim, elementwise_affine=False
            )
            self.play_recurrent_refine_fuse = nn.Linear(
                3 * refine_dim, refine_dim
            )
            self.play_recurrent_refine_gru = nn.GRUCell(
                refine_dim, refine_dim
            )
            self.play_recurrent_refine_out = nn.Sequential(
                nn.Linear(3 * refine_dim, refine_dim),
                nn.GELU(),
                nn.Linear(refine_dim, 1),
            )
            nn.init.zeros_(self.play_recurrent_refine_out[-1].weight)
            nn.init.zeros_(self.play_recurrent_refine_out[-1].bias)
        self.hindsight_goal_dim = int(self.cfg.hindsight_goal_dim)
        if self.hindsight_goal_dim < 0:
            raise ValueError("hindsight_goal_dim must be non-negative")
        if self.hindsight_goal_dim > 0:
            self.hindsight_goal_embedding = nn.Embedding(3, 16)
            self.hindsight_goal_value_head = nn.Sequential(
                nn.Linear(ds + 16, self.hindsight_goal_dim),
                nn.GELU(),
                nn.Linear(self.hindsight_goal_dim, 1),
            )
            self.hindsight_goal_action_head = nn.Sequential(
                nn.Linear(2 * ds + 16, self.hindsight_goal_dim),
                nn.GELU(),
                nn.Linear(self.hindsight_goal_dim, 1),
            )
            self.hindsight_goal_gate = nn.Parameter(torch.zeros(3))
        self.card_subset_value_dim = int(self.cfg.card_subset_value_dim)
        if self.card_subset_value_dim > 0:
            self.play_card_value_head = nn.Sequential(
                nn.Linear(d, self.card_subset_value_dim),
                nn.GELU(),
                nn.Linear(self.card_subset_value_dim, 1),
            )
            self.disc_card_value_head = nn.Sequential(
                nn.Linear(d, self.card_subset_value_dim),
                nn.GELU(),
                nn.Linear(self.card_subset_value_dim, 1),
            )
            nn.init.zeros_(self.play_card_value_head[-1].weight)
            nn.init.zeros_(self.play_card_value_head[-1].bias)
            nn.init.zeros_(self.disc_card_value_head[-1].weight)
            nn.init.zeros_(self.disc_card_value_head[-1].bias)
        self.hierarchical_family_gate = bool(self.cfg.hierarchical_family_gate)
        if self.hierarchical_family_gate:
            self.family_gate = nn.Sequential(
                nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 15)
            )
            nn.init.zeros_(self.family_gate[-1].weight)
            nn.init.zeros_(self.family_gate[-1].bias)
        self.public_win_family_slope = bool(self.cfg.public_win_family_slope)
        if self.public_win_family_slope:
            self.public_win_slope = nn.Parameter(torch.zeros(15))
        self.availability_family_router = bool(
            self.cfg.availability_family_router
        )
        if self.availability_family_router:
            self.availability_family_gate = nn.Sequential(
                nn.Linear(30, 32), nn.GELU(), nn.Linear(32, 15)
            )
            nn.init.zeros_(self.availability_family_gate[-1].weight)
            nn.init.zeros_(self.availability_family_gate[-1].bias)
        self.family_evidence_router = bool(self.cfg.family_evidence_router)
        if self.family_evidence_router:
            self.family_evidence_router_gate = nn.Sequential(
                nn.Linear(90, 32), nn.GELU(), nn.Linear(32, 15)
            )
            nn.init.zeros_(self.family_evidence_router_gate[-1].weight)
            nn.init.zeros_(self.family_evidence_router_gate[-1].bias)
        self.family_entity_attn = bool(self.cfg.family_entity_attn)
        if self.family_entity_attn:
            self.family_entity_attn_queries = nn.Parameter(
                torch.randn(15, d) * (d**-0.5)
            )
            self.family_entity_attn_out = nn.Linear(d, 1)
            nn.init.zeros_(self.family_entity_attn_out.weight)
            nn.init.zeros_(self.family_entity_attn_out.bias)

        self.phase_logit_residual_dim = int(self.cfg.phase_logit_residual_dim)
        if self.phase_logit_residual_dim < 0:
            raise ValueError("phase_logit_residual_dim must be non-negative")
        if self.phase_logit_residual_dim > 0:
            self.phase_logit_residual_proj = nn.Sequential(
                nn.Linear(d, self.phase_logit_residual_dim),
                nn.GELU(),
            )
            head_specs = (
                ("r0_meta", 9),
                ("r1_play", 637),
                ("r1_disc", 637),
                ("r1_meta", 9),
                ("r1_swap_joker", 11),
                ("r1_swap_hand", 15),
                ("r2_meta", 9),
                ("r2_buy", 6),
                ("r2_buy_use", 6),
                ("r2_voucher", 4),
                ("r2_booster", 4),
                ("r2_sell_joker", 12),
                ("r2_sell_cons", 6),
                ("r2_use_cons", 6),
                ("r3_pack", 6),
                ("r3_target_ctrl", 2),
                ("r3_meta", 9),
                ("r4_target_card", 16),
                ("r4_target_ctrl", 2),
                ("r4_meta", 9),
            )
            self.phase_logit_residual_heads = nn.ModuleDict(
                {
                    name: nn.Linear(self.phase_logit_residual_dim, width)
                    for name, width in head_specs
                }
            )
            for head in self.phase_logit_residual_heads.values():
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        self.card_role_head_dim = int(self.cfg.card_role_head_dim)
        if self.card_role_head_dim > 0:
            self.play_card_role_encoder = nn.Sequential(
                nn.Linear(d, self.card_role_head_dim), nn.GELU()
            )
            self.disc_card_role_encoder = nn.Sequential(
                nn.Linear(d, self.card_role_head_dim), nn.GELU()
            )
            self.play_card_role_scorer = nn.Sequential(
                nn.Linear(self.card_role_head_dim, self.card_role_head_dim // 2),
                nn.GELU(),
                nn.Linear(self.card_role_head_dim // 2, 1),
            )
            self.disc_card_role_scorer = nn.Sequential(
                nn.Linear(self.card_role_head_dim, self.card_role_head_dim // 2),
                nn.GELU(),
                nn.Linear(self.card_role_head_dim // 2, 1),
            )
            nn.init.zeros_(self.play_card_role_scorer[-1].weight)
            nn.init.zeros_(self.play_card_role_scorer[-1].bias)
            nn.init.zeros_(self.disc_card_role_scorer[-1].weight)
            nn.init.zeros_(self.disc_card_role_scorer[-1].bias)
        self.card_role_future_dim = int(self.cfg.card_role_future_dim)
        if self.card_role_future_dim > 0:
            role_hidden = max(1, self.card_role_future_dim * 2)
            self.shared_card_role_future_encoder = nn.Sequential(
                nn.Linear(d, role_hidden),
                nn.GELU(),
                nn.Linear(role_hidden, self.card_role_future_dim),
            )
            self.shared_card_role_future_play_head = nn.Linear(
                self.card_role_future_dim, 1
            )
            self.shared_card_role_future_disc_head = nn.Linear(
                2 * self.card_role_future_dim, 1
            )
            self.shared_card_role_future_future_play_head = nn.Linear(
                self.card_role_future_dim, 1
            )
            self.shared_card_role_future_future_disc_head = nn.Linear(
                2 * self.card_role_future_dim, 1
            )
            for role_head in (
                self.shared_card_role_future_play_head,
                self.shared_card_role_future_disc_head,
                self.shared_card_role_future_future_play_head,
                self.shared_card_role_future_future_disc_head,
            ):
                nn.init.zeros_(role_head.weight)
                nn.init.zeros_(role_head.bias)
        self.play_card_joker_graph_dim = int(
            self.cfg.play_card_joker_graph_dim
        )
        if self.play_card_joker_graph_dim < 0:
            raise ValueError(
                "play_card_joker_graph_dim must be non-negative"
            )
        if self.play_card_joker_graph_dim > 0:
            # This first single-variable version keeps the query/read width
            # aligned with the existing subset representation.  The residual
            # network includes z, message and their interaction; only the final
            # scalar projection is zero, preserving the parent function.
            if self.play_card_joker_graph_dim != ds:
                raise ValueError(
                    "play_card_joker_graph_dim must equal d_subset when enabled"
                )
            graph_dim = self.play_card_joker_graph_dim
            self.play_card_joker_graph_node_norm = nn.LayerNorm(d)
            self.play_card_joker_graph_query = nn.Linear(ds, graph_dim)
            self.play_card_joker_graph_key = nn.Linear(d, graph_dim)
            self.play_card_joker_graph_value = nn.Linear(d, graph_dim)
            self.play_card_joker_graph_merge = nn.Linear(
                3 * graph_dim, graph_dim
            )
            graph_hidden = max(1, graph_dim // 2)
            self.play_card_joker_graph_score = nn.Sequential(
                nn.Linear(graph_dim, graph_hidden),
                nn.GELU(),
                nn.Linear(graph_hidden, 1),
            )
            nn.init.zeros_(self.play_card_joker_graph_score[-1].weight)
            nn.init.zeros_(self.play_card_joker_graph_score[-1].bias)
        self.pointer_subset_dim = int(self.cfg.pointer_subset_dim)
        if self.pointer_subset_dim < 0:
            raise ValueError("pointer_subset_dim must be non-negative")
        if self.pointer_subset_dim > 0 and self.card_role_future_dim > 0:
            raise ValueError(
                "pointer_subset_dim and card_role_future_dim are separate single-variable gates"
            )
        if self.pointer_subset_dim > 0:
            pointer_hidden = max(1, 2 * self.pointer_subset_dim)
            self.pointer_subset_role_encoder = nn.Sequential(
                nn.Linear(d, pointer_hidden),
                nn.GELU(),
                nn.Linear(pointer_hidden, self.pointer_subset_dim),
            )
            self.pointer_subset_pointer_head = nn.Linear(
                self.pointer_subset_dim, 1
            )
            feature_dim = 2 * self.pointer_subset_dim + 2
            readout_hidden = max(1, self.pointer_subset_dim)
            self.pointer_subset_play_scorer = nn.Sequential(
                nn.Linear(feature_dim, readout_hidden),
                nn.GELU(),
                nn.Linear(readout_hidden, 1),
            )
            self.pointer_subset_disc_scorer = nn.Sequential(
                nn.Linear(feature_dim, readout_hidden),
                nn.GELU(),
                nn.Linear(readout_hidden, 1),
            )
            for scorer in (
                self.pointer_subset_play_scorer,
                self.pointer_subset_disc_scorer,
            ):
                nn.init.zeros_(scorer[-1].weight)
                nn.init.zeros_(scorer[-1].bias)
        self.subset_pair_interaction_dim = int(self.cfg.subset_pair_interaction_dim)
        if self.subset_pair_interaction_dim < 0:
            raise ValueError("subset_pair_interaction_dim must be non-negative")
        if self.subset_pair_interaction_dim > 0:
            self.subset_pair_interaction_a_proj = nn.Linear(
                d, self.subset_pair_interaction_dim
            )
            self.subset_pair_interaction_b_proj = nn.Linear(
                d, self.subset_pair_interaction_dim
            )
            self.subset_pair_interaction_play_gate = nn.Parameter(torch.zeros(()))
            self.subset_pair_interaction_disc_gate = nn.Parameter(torch.zeros(()))
        self.gated_set_statistics = bool(self.cfg.gated_set_statistics)
        if self.gated_set_statistics:
            self.play_set_stat_gate = nn.Parameter(torch.zeros(1))
            self.disc_set_stat_gate = nn.Parameter(torch.zeros(1))
        self.subset_hypergraph_dim = int(self.cfg.subset_hypergraph_dim)
        if self.subset_hypergraph_dim < 0:
            raise ValueError("subset_hypergraph_dim must be non-negative")
        if self.subset_hypergraph_dim > 0:
            h_dim = self.subset_hypergraph_dim
            self.subset_hypergraph_vertex_proj = nn.Linear(d, h_dim)
            self.subset_hypergraph_pair_proj = nn.Linear(2 * h_dim, h_dim)
            self.subset_hypergraph_triple_proj = nn.Linear(3 * h_dim, h_dim)
            self.subset_hypergraph_unary_out = nn.Linear(h_dim, 1)
            self.subset_hypergraph_pair_out = nn.Linear(h_dim, 1)
            self.subset_hypergraph_triple_out = nn.Linear(h_dim, 1)
            for output_head in (
                self.subset_hypergraph_unary_out,
                self.subset_hypergraph_pair_out,
                self.subset_hypergraph_triple_out,
            ):
                nn.init.zeros_(output_head.weight)
                nn.init.zeros_(output_head.bias)

            # Fixed slot tuples and their action-incidence masks.  These are
            # deterministic topology buffers, not learned checkpoint state.
            pair_slots = torch.tensor(
                list(combinations(range(HAND_WINDOW), 2)), dtype=torch.long
            )
            triple_slots = torch.tensor(
                list(combinations(range(HAND_WINDOW), 3)), dtype=torch.long
            )
            action_membership = torch.from_numpy(sub_mem_np).to(torch.bool)
            pair_incidence = action_membership[:, pair_slots].all(dim=-1)
            triple_incidence = action_membership[:, triple_slots].all(dim=-1)
            self.register_buffer(
                "subset_hypergraph_pair_slots", pair_slots, persistent=False
            )
            self.register_buffer(
                "subset_hypergraph_triple_slots", triple_slots, persistent=False
            )
            self.register_buffer(
                "subset_hypergraph_pair_inc", pair_incidence, persistent=False
            )
            self.register_buffer(
                "subset_hypergraph_triple_inc", triple_incidence, persistent=False
            )
        self.in_norm = nn.LayerNorm(d)

        # Learned relative-slot bias for Joker-Joker (offsets -11..+11) and Hand-Hand (-15..+15).
        # Unordered zones (Shop/Consumables/Vouchers/Boosters/Pack) get zero positional bias.
        self.joker_rel_bias = nn.Parameter(torch.zeros(self.cfg.n_heads, 23))
        self.hand_rel_bias = nn.Parameter(torch.zeros(self.cfg.n_heads, 31))

        # Transformer encoder stack.
        self.blocks = nn.ModuleList(
            [
                EntityTransformerBlock(
                    d,
                    self.cfg.n_heads,
                    self.cfg.d_ff,
                    lora_rank=self.cfg.lora_rank,
                    lora_alpha=self.cfg.lora_alpha,
                    lora_targets=self.cfg.lora_targets,
                    adapter_dim=self.cfg.adapter_dim,
                    adapter_targets=self.cfg.adapter_targets,
                    ia3_enabled=self.cfg.ia3_enabled,
                    dora_rank=self.cfg.dora_rank,
                    dora_alpha=self.cfg.dora_alpha,
                    dora_targets=self.cfg.dora_targets,
                    gated_residual=self.cfg.gated_residual,
                    gated_residual_targets=self.cfg.gated_residual_targets,
                    phase_residual_gating=self.cfg.phase_residual_gating,
                    phase_mlp_expert_dim=self.cfg.phase_mlp_expert_dim,
                    phase_film_routes=self.cfg.phase_film_routes,
                    phase_film_trunk_dim=self.cfg.phase_film_trunk_dim,
                    extra_parallel_attn_heads=self.cfg.extra_parallel_attn_heads,
                    entity_pair_bias=self.cfg.entity_pair_bias,
                    attention_head_gate=self.cfg.attention_head_gate,
                )
                for _ in range(self.cfg.n_layers + int(self.cfg.extra_zero_block))
            ]
        )
        self.mixture_of_depths = bool(self.cfg.mixture_of_depths)
        self.mod_capacity = float(self.cfg.mod_capacity)
        self.mod_max_skips = int(self.cfg.mod_max_skips)
        if self.mixture_of_depths:
            if not (0.0 < self.mod_capacity <= 1.0):
                raise ValueError("mod_capacity must be in (0, 1]")
            if self.mod_max_skips <= 0:
                raise ValueError("mod_max_skips must be positive")
            # Keep routers at the model top level so the existing optimizer
            # partition sends all 2-D router weights to AdamW, never Muon.
            self.mod_routers = nn.ModuleList(
                [nn.Linear(d, 1, bias=False) for _ in self.blocks]
            )
            for router in self.mod_routers:
                nn.init.zeros_(router.weight)
        self.cross_layer_highway_dim = int(self.cfg.cross_layer_highway_dim)
        if self.cross_layer_highway_dim < 0:
            raise ValueError("cross_layer_highway_dim must be non-negative")
        if self.cross_layer_highway_dim > 0:
            if len(self.blocks) < 2:
                raise ValueError(
                    "cross-layer highway requires at least two Transformer blocks"
                )
            self.cross_layer_highway_norm = nn.LayerNorm(d)
            self.cross_layer_highway_down = nn.Linear(d, self.cross_layer_highway_dim)
            self.cross_layer_highway_up = nn.Linear(self.cross_layer_highway_dim, d)
            nn.init.zeros_(self.cross_layer_highway_up.weight)
            nn.init.zeros_(self.cross_layer_highway_up.bias)
        self.cross_layer_memory_dim = int(self.cfg.cross_layer_memory_dim)
        if self.cross_layer_memory_dim < 0:
            raise ValueError("cross_layer_memory_dim must be non-negative")
        if self.cross_layer_memory_dim > 0:
            if len(self.blocks) < 2:
                raise ValueError(
                    "cross-layer memory requires at least two Transformer blocks"
                )
            memory_dim = self.cross_layer_memory_dim
            self.cross_layer_memory_slots = 4
            self.cross_layer_memory_init = nn.Parameter(
                torch.empty(self.cross_layer_memory_slots, memory_dim)
            )
            nn.init.normal_(self.cross_layer_memory_init, mean=0.0, std=0.02)
            self.cross_layer_memory_token_proj = nn.Linear(
                d, memory_dim, bias=False
            )
            self.cross_layer_memory_obs_query = nn.Linear(
                memory_dim, memory_dim, bias=False
            )
            self.cross_layer_memory_obs_key = nn.Linear(
                memory_dim, memory_dim, bias=False
            )
            self.cross_layer_memory_obs_value = nn.Linear(
                memory_dim, memory_dim, bias=False
            )
            self.cross_layer_memory_valve = nn.Linear(
                2 * memory_dim, memory_dim
            )
            nn.init.zeros_(self.cross_layer_memory_valve.weight)
            nn.init.zeros_(self.cross_layer_memory_valve.bias)
            self.cross_layer_memory_read_key = nn.Linear(
                memory_dim, memory_dim, bias=False
            )
            self.cross_layer_memory_read_value = nn.Linear(
                memory_dim, memory_dim, bias=False
            )
            self.cross_layer_memory_read_out = nn.Linear(memory_dim, d)
            nn.init.zeros_(self.cross_layer_memory_read_out.weight)
            nn.init.zeros_(self.cross_layer_memory_read_out.bias)
        self.raw_entity_pma_skip_dim = int(self.cfg.raw_entity_pma_skip_dim)
        if self.raw_entity_pma_skip_dim < 0:
            raise ValueError("raw_entity_pma_skip_dim must be non-negative")
        if self.raw_entity_pma_skip_dim > 0:
            self.raw_entity_pma_query = nn.Parameter(torch.randn(d))
            self.raw_entity_pma_down = nn.Linear(d, self.raw_entity_pma_skip_dim)
            self.raw_entity_pma_up = nn.Linear(self.raw_entity_pma_skip_dim, d)
            nn.init.zeros_(self.raw_entity_pma_up.weight)
            nn.init.zeros_(self.raw_entity_pma_up.bias)
        self.temporal_memory_dim = int(self.cfg.temporal_memory_dim)
        if self.temporal_memory_dim < 0:
            raise ValueError("temporal_memory_dim must be non-negative")
        if self.temporal_memory_dim > 0:
            h = self.temporal_memory_dim
            self.temporal_memory_encoder = nn.Linear(d, h)
            self.temporal_memory_gru = nn.GRUCell(h, h)
            self.temporal_memory_out = nn.Linear(h, d)
            nn.init.zeros_(self.temporal_memory_out.weight)
            nn.init.zeros_(self.temporal_memory_out.bias)
        self.selective_ssm_memory_dim = int(self.cfg.selective_ssm_memory_dim)
        if self.selective_ssm_memory_dim < 0:
            raise ValueError("selective_ssm_memory_dim must be non-negative")
        if self.selective_ssm_memory_dim > 0 and self.temporal_memory_dim > 0:
            raise ValueError(
                "selective_ssm_memory_dim and temporal_memory_dim are mutually exclusive"
            )
        if self.selective_ssm_memory_dim > 0:
            h = self.selective_ssm_memory_dim
            self.selective_ssm_input = nn.Linear(d, h)
            self.selective_ssm_delta = nn.Linear(d, h)
            self.selective_ssm_b = nn.Linear(d, h)
            self.selective_ssm_c = nn.Linear(d, h)
            # a = exp(-softplus(delta) * exp(A_log)).  A_log spans 1..16 so
            # channels begin with a broad mix of short and long timescales.
            self.selective_ssm_a_log = nn.Parameter(
                torch.linspace(0.0, 2.772588722239781, h)
            )
            self.selective_ssm_out = nn.Linear(h, d)
            nn.init.zeros_(self.selective_ssm_out.weight)
            nn.init.zeros_(self.selective_ssm_out.bias)
        self.local_trajectory_dim = int(self.cfg.local_trajectory_dim)
        self.local_trajectory_window = int(self.cfg.local_trajectory_window)
        self.local_trajectory_heads = int(self.cfg.local_trajectory_heads)
        self.local_trajectory_layers = int(self.cfg.local_trajectory_layers)
        if self.local_trajectory_dim < 0:
            raise ValueError("local_trajectory_dim must be non-negative")
        if self.local_trajectory_dim > 0:
            if not 2 <= self.local_trajectory_window <= 16:
                raise ValueError("local_trajectory_window must be in [2, 16]")
            if self.local_trajectory_heads <= 0 or (
                self.local_trajectory_dim % self.local_trajectory_heads != 0
            ):
                raise ValueError(
                    "local_trajectory_heads must be positive and divide local_trajectory_dim"
                )
            if not 1 <= self.local_trajectory_layers <= 4:
                raise ValueError("local_trajectory_layers must be in [1, 4]")
            h = self.local_trajectory_dim
            self.local_trajectory_cls_proj = nn.Linear(d, h)
            self.local_trajectory_action_embed = nn.Embedding(ACTION_DIM + 1, 16)
            self.local_trajectory_phase_embed = nn.Embedding(6, 8)
            self.local_trajectory_reward_proj = nn.Linear(1, 8)
            self.local_trajectory_done_embed = nn.Embedding(2, 8)
            self.local_trajectory_merge = nn.Linear(h + 16 + 8 + 8 + 8, h)
            self.local_trajectory_position = nn.Parameter(
                torch.randn(self.local_trajectory_window, h) * 0.02
            )
            self.local_trajectory_layers_module = nn.ModuleList(
                [
                    _LocalTrajectoryTransformerLayer(
                        h, self.local_trajectory_heads
                    )
                    for _ in range(self.local_trajectory_layers)
                ]
            )
            self.local_trajectory_out = nn.Linear(h, d)
            nn.init.zeros_(self.local_trajectory_out.weight)
            nn.init.zeros_(self.local_trajectory_out.bias)
        self.masked_entity_reconstruction_dim = int(
            self.cfg.masked_entity_reconstruction_dim
        )
        self.masked_entity_reconstruction_heads = int(
            self.cfg.masked_entity_reconstruction_heads
        )
        self.masked_entity_reconstruction_ratio = float(
            self.cfg.masked_entity_reconstruction_ratio
        )
        if self.masked_entity_reconstruction_dim < 0:
            raise ValueError(
                "masked_entity_reconstruction_dim must be non-negative"
            )
        if self.masked_entity_reconstruction_dim > 0:
            if self.masked_entity_reconstruction_heads <= 0 or (
                self.masked_entity_reconstruction_dim
                % self.masked_entity_reconstruction_heads
                != 0
            ):
                raise ValueError(
                    "masked_entity_reconstruction_heads must be positive "
                    "and divide masked_entity_reconstruction_dim"
                )
            if not 0.0 < self.masked_entity_reconstruction_ratio < 1.0:
                raise ValueError(
                    "masked_entity_reconstruction_ratio must be in (0, 1)"
                )
            h = self.masked_entity_reconstruction_dim
            self.masked_entity_reconstruction_token_proj = nn.Linear(d, h)
            self.masked_entity_reconstruction_position = nn.Parameter(
                torch.randn(MAX_TOKENS + 1, h) * 0.02
            )
            self.masked_entity_reconstruction_mask_token = nn.Parameter(
                torch.randn(h) * 0.02
            )
            self.masked_entity_reconstruction_query = nn.Parameter(
                torch.randn(h) * 0.02
            )
            self.masked_entity_reconstruction_layer = (
                _MaskedEntityReconstructionLayer(
                    h,
                    self.masked_entity_reconstruction_heads,
                    ffn_dim=128,
                )
            )
            self.masked_entity_reconstruction_decoder = nn.Sequential(
                nn.Linear(h, h),
                nn.GELU(),
                nn.Linear(h, h),
            )
            self.masked_entity_reconstruction_vicreg_proj = nn.Linear(h, h)
            self.masked_entity_reconstruction_policy_out = nn.Linear(h, d)
            nn.init.zeros_(
                self.masked_entity_reconstruction_policy_out.weight
            )
            nn.init.zeros_(self.masked_entity_reconstruction_policy_out.bias)
            # Fixed public target projection.  It is a non-persistent buffer,
            # so it neither changes old checkpoint layouts nor becomes an
            # optimizer parameter, and detached targets cannot drift/collapse.
            target_generator = torch.Generator().manual_seed(2026122701)
            target_proj = torch.randn(h, d, generator=target_generator) / math.sqrt(d)
            self.register_buffer(
                "masked_entity_reconstruction_target_proj",
                target_proj,
                persistent=False,
            )
        self.associative_delta_memory_dim = int(
            self.cfg.associative_delta_memory_dim
        )
        if self.associative_delta_memory_dim < 0:
            raise ValueError(
                "associative_delta_memory_dim must be non-negative"
            )
        if self.associative_delta_memory_dim > 0 and (
            self.temporal_memory_dim > 0 or self.selective_ssm_memory_dim > 0
        ):
            raise ValueError(
                "associative_delta_memory_dim is mutually exclusive with "
                "temporal_memory_dim and selective_ssm_memory_dim"
            )
        if self.associative_delta_memory_dim > 0:
            h = self.associative_delta_memory_dim
            key_dim = 2 * h
            # Matrix is (value=H, key=2H).  H=16 gives the planned 16x32
            # memory and 512 floats per environment/timestep.
            self.associative_delta_key = nn.Linear(d, key_dim, bias=False)
            self.associative_delta_value = nn.Linear(d, h, bias=False)
            self.associative_delta_query = nn.Linear(d, key_dim, bias=False)
            self.associative_delta_norm = nn.LayerNorm(h)
            self.associative_delta_out = nn.Linear(h, d, bias=False)
            # lambda starts at 0.98 in every value channel.
            self.associative_delta_lambda_logit = nn.Parameter(
                torch.full((h,), 3.8918202981106265)
            )
            nn.init.zeros_(self.associative_delta_out.weight)
        self.option_critic_options = int(self.cfg.option_critic_options)
        if self.option_critic_options not in (0, 4):
            raise ValueError("option_critic_options must be 0 or 4")
        if self.option_critic_options > 0:
            # A compact option code is enough to specialize the shared public
            # CLS state.  Output projection zero-initialization makes the
            # controller function-preserving while router/termination heads are
            # trainable from the first PPO update.
            option_dim = 32
            self.option_critic_embedding = nn.Parameter(
                torch.randn(self.option_critic_options, option_dim) * 0.02
            )
            self.option_critic_out = nn.Linear(option_dim, d)
            self.option_critic_router = nn.Linear(d, self.option_critic_options)
            self.option_critic_termination = nn.Linear(d, 1)
            nn.init.zeros_(self.option_critic_out.weight)
            nn.init.zeros_(self.option_critic_out.bias)
            nn.init.zeros_(self.option_critic_router.weight)
            nn.init.zeros_(self.option_critic_router.bias)
            nn.init.zeros_(self.option_critic_termination.weight)
            nn.init.zeros_(self.option_critic_termination.bias)
        self.temporal_cpc_dim = int(self.cfg.temporal_cpc_dim)
        if self.temporal_cpc_dim < 0:
            raise ValueError("temporal_cpc_dim must be non-negative")
        if self.temporal_cpc_dim > 0:
            h = self.temporal_cpc_dim
            self.temporal_cpc_context = nn.Linear(d, h, bias=False)
            self.temporal_cpc_predictor = nn.Sequential(
                nn.Linear(h, h),
                nn.GELU(),
                nn.Linear(h, h),
            )
            self.temporal_cpc_out = nn.Linear(h, d)
            nn.init.zeros_(self.temporal_cpc_out.weight)
            nn.init.zeros_(self.temporal_cpc_out.bias)
        self.trunk_soft_moe_dim = int(self.cfg.trunk_soft_moe_dim)
        if self.trunk_soft_moe_dim < 0:
            raise ValueError("trunk_soft_moe_dim must be non-negative")
        if self.trunk_soft_moe_dim > 0:
            # One competition slot per expert (SoftMoE p=1).  Keep the module
            # at the model top level so every new tensor belongs to AdamW.
            self.trunk_soft_moe_experts = 4
            self.trunk_soft_moe_phi = nn.Linear(
                d, self.trunk_soft_moe_experts, bias=False
            )
            self.trunk_soft_moe_down = nn.ModuleList(
                [
                    nn.Linear(d, self.trunk_soft_moe_dim)
                    for _ in range(self.trunk_soft_moe_experts)
                ]
            )
            self.trunk_soft_moe_up = nn.ModuleList(
                [
                    nn.Linear(self.trunk_soft_moe_dim, d)
                    for _ in range(self.trunk_soft_moe_experts)
                ]
            )
            for up in self.trunk_soft_moe_up:
                nn.init.zeros_(up.weight)
                nn.init.zeros_(up.bias)
        self.swiglu_residual_dim = int(self.cfg.swiglu_residual_dim)
        if self.swiglu_residual_dim < 0:
            raise ValueError("swiglu_residual_dim must be non-negative")
        if self.swiglu_residual_dim > 0:
            hidden = self.swiglu_residual_dim
            self.swiglu_residual_norm = nn.LayerNorm(d)
            self.swiglu_residual_gate = nn.Linear(d, hidden, bias=False)
            self.swiglu_residual_value = nn.Linear(d, hidden, bias=False)
            self.swiglu_residual_out = nn.Linear(hidden, d)
            nn.init.zeros_(self.swiglu_residual_out.weight)
            nn.init.zeros_(self.swiglu_residual_out.bias)
        self.hyper_connection_streams = int(self.cfg.hyper_connection_streams)
        if self.hyper_connection_streams < 0:
            raise ValueError("hyper_connection_streams must be non-negative")
        if self.hyper_connection_streams == 1:
            raise ValueError(
                "hyper_connection_streams must be 0 (disabled) or at least 2"
            )
        if self.hyper_connection_streams > 0:
            # Stream 0 is the original running block output.  The remaining
            # streams are bounded residual carriers.  All logits are zero at
            # startup: input/injection/output mixes are 0, and the side-stream
            # doubly-balanced mixer is exactly the identity.
            if len(self.blocks) < 2:
                raise ValueError(
                    "hyper_connection_streams requires at least two Transformer blocks"
                )
            self.hyper_connection_side_streams = self.hyper_connection_streams - 1
            hc_layers = len(self.blocks)
            self.hyper_connection_side_mix_raw = nn.Parameter(
                torch.zeros(hc_layers)
            )
            # Block 0 always sees an empty side bank, so only later block
            # inputs have a trainable side-stream mix.
            self.hyper_connection_input_mix_raw = nn.Parameter(
                torch.zeros(hc_layers - 1, self.hyper_connection_side_streams)
            )
            self.hyper_connection_inject_raw = nn.Parameter(
                torch.zeros(hc_layers, self.hyper_connection_side_streams)
            )
            self.hyper_connection_output_mix_raw = nn.Parameter(
                torch.zeros(self.hyper_connection_side_streams)
            )
        self.out_norm = nn.LayerNorm(d)

        # ---- Specialized Policy Heads (always evaluated in fp32) ----
        # 1) Play subset head (637): combines pooled subset cards + exact preview features + cls.
        self.play_sub_proj = nn.Linear(d, ds)
        self.play_prev_proj = nn.Linear(D_PREVIEW, ds)
        self.play_cls_proj = nn.Linear(d, ds, bias=False)
        self.play_out = nn.Linear(ds, 1)
        self.play_preview_film_dim = int(self.cfg.play_preview_film_dim)
        if self.play_preview_film_dim < 0:
            raise ValueError("play_preview_film_dim must be non-negative")
        if self.play_preview_film_dim > 0:
            self.play_preview_film_encoder = nn.Sequential(
                nn.Linear(D_PREVIEW, self.play_preview_film_dim),
                nn.GELU(),
            )
            self.play_preview_film_mod = nn.Linear(
                self.play_preview_film_dim, 2 * ds
            )
            nn.init.zeros_(self.play_preview_film_mod.weight)
            nn.init.zeros_(self.play_preview_film_mod.bias)
        self.preview_threshold_utility_dim = int(
            self.cfg.preview_threshold_utility_dim
        )
        if self.preview_threshold_utility_dim < 0:
            raise ValueError(
                "preview_threshold_utility_dim must be non-negative"
            )
        if self.preview_threshold_utility_dim > 0:
            # 64 masked candidate-set features -> width -> scalar.  The last
            # linear layer is zero, so this branch is an exact identity at
            # initialization even for arbitrary preview tensors.
            self.preview_threshold_utility_mlp = nn.Sequential(
                nn.Linear(64, self.preview_threshold_utility_dim),
                nn.GELU(),
                nn.Linear(self.preview_threshold_utility_dim, 1),
            )
            nn.init.zeros_(self.preview_threshold_utility_mlp[-1].weight)
            nn.init.zeros_(self.preview_threshold_utility_mlp[-1].bias)
        self.public_risk_dueling_dim = int(self.cfg.public_risk_dueling_dim)
        if self.public_risk_dueling_dim < 0:
            raise ValueError("public_risk_dueling_dim must be non-negative")
        if self.public_risk_dueling_dim > 0:
            # Dueling decomposition, public-only:
            #   risk_code(18)  -> risk_hidden(H) -> V_state(1)
            #                  -> FiLM(24) conditioned on 12 candidate risk facts
            #   [cand, FiLM(cand)] -> A_candidate(1)
            #   residual = V_state + A_candidate - mean_legal(A_candidate)
            # Both scalar heads and the FiLM generator are zero, so startup is
            # an exact parent-function identity while the first gradients open
            # the public state baseline and centered action advantage.
            self.public_risk_dueling_risk_encoder = nn.Sequential(
                nn.Linear(18, self.public_risk_dueling_dim),
                nn.GELU(),
            )
            self.public_risk_dueling_state_head = nn.Linear(
                self.public_risk_dueling_dim, 1
            )
            self.public_risk_dueling_risk_film = nn.Linear(
                self.public_risk_dueling_dim, 24
            )
            self.public_risk_dueling_candidate_encoder = nn.Sequential(
                nn.Linear(24, self.public_risk_dueling_dim),
                nn.GELU(),
            )
            self.public_risk_dueling_advantage_head = nn.Linear(
                self.public_risk_dueling_dim, 1
            )
            for head in (
                self.public_risk_dueling_state_head,
                self.public_risk_dueling_risk_film,
                self.public_risk_dueling_advantage_head,
            ):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        self.preview_moe_dim = int(self.cfg.preview_moe_dim)
        if self.preview_moe_dim < 0:
            raise ValueError("preview_moe_dim must be non-negative")
        if self.preview_moe_dim > 0:
            # Four fixed experts keep this first ablation to one width knob.
            # The router remains randomly initialized and non-degenerate, but
            # all expert output projections are zero so the parent function is
            # unchanged until the first optimizer step.
            self.preview_moe_router = nn.Sequential(
                nn.Linear(D_PREVIEW, 16),
                nn.GELU(),
                nn.Linear(16, 4),
            )
            self.preview_moe_experts = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(ds, self.preview_moe_dim),
                        nn.GELU(),
                        nn.Linear(self.preview_moe_dim, 1),
                    )
                    for _ in range(4)
                ]
            )
            for expert in self.preview_moe_experts:
                nn.init.zeros_(expert[-1].weight)
                nn.init.zeros_(expert[-1].bias)
        self.node_action_trees = int(self.cfg.node_action_trees)
        self.node_action_depth = int(self.cfg.node_action_depth)
        if self.node_action_trees < 0:
            raise ValueError("node_action_trees must be non-negative")
        if self.node_action_trees not in (0, _NODE_ACTION_FIXED_TREES):
            raise ValueError(
                f"node_action_trees must be 0 or the fixed "
                f"{_NODE_ACTION_FIXED_TREES}"
            )
        if self.node_action_trees > 0:
            if self.node_action_depth != _NODE_ACTION_FIXED_DEPTH:
                raise ValueError(
                    f"node_action_depth must be the fixed "
                    f"{_NODE_ACTION_FIXED_DEPTH}"
                )
            # Differentiable oblivious trees: each tree/depth has one learned
            # sparse feature selector and threshold.  Leaf values and the final
            # scalar bias are zero, making the enabled branch an exact identity
            # before its first optimizer step.
            self.node_action_selector = nn.Parameter(
                torch.randn(
                    self.node_action_trees,
                    self.node_action_depth,
                    _NODE_ACTION_TREE_FEATURE_DIM,
                )
                * 0.02
            )
            self.node_action_threshold = nn.Parameter(
                torch.zeros(
                    self.node_action_trees,
                    self.node_action_depth,
                )
            )
            self.node_action_leaf_value = nn.Parameter(
                torch.zeros(
                    self.node_action_trees,
                    1 << self.node_action_depth,
                )
            )
            self.node_action_bias = nn.Parameter(torch.zeros(1))
        self.diffusion_refiner_dim = int(self.cfg.diffusion_refiner_dim)
        self.diffusion_refiner_top_k = int(self.cfg.diffusion_refiner_top_k)
        self.diffusion_refiner_steps = int(self.cfg.diffusion_refiner_steps)
        if self.diffusion_refiner_dim < 0:
            raise ValueError("diffusion_refiner_dim must be non-negative")
        if self.diffusion_refiner_top_k < 2:
            raise ValueError("diffusion_refiner_top_k must be at least 2")
        if self.diffusion_refiner_top_k > 637:
            raise ValueError("diffusion_refiner_top_k must be at most 637")
        if not 1 <= self.diffusion_refiner_steps <= HAND_WINDOW:
            raise ValueError(
                "diffusion_refiner_steps must be in [1, HAND_WINDOW]"
            )
        if self.diffusion_refiner_dim > 0:
            # [masked 10 bits; 18 preview values; 64 public CLS;
            #  10 bit-position one-hot]
            denoiser_input = 2 * HAND_WINDOW + D_PREVIEW + ds
            self.diffusion_refiner_denoiser = nn.Sequential(
                nn.Linear(denoiser_input, self.diffusion_refiner_dim),
                nn.GELU(),
                nn.Linear(self.diffusion_refiner_dim, self.diffusion_refiner_dim),
                nn.GELU(),
                nn.Linear(self.diffusion_refiner_dim, 1),
            )
            self.diffusion_refiner_gate = nn.Parameter(torch.zeros(1))
        self.successor_future_dim = int(self.cfg.successor_future_dim)
        if self.successor_future_dim < 0:
            raise ValueError("successor_future_dim must be non-negative")
        if self.successor_future_dim not in (0, 8):
            raise ValueError("successor_future_dim must be 0 or the fixed K=8")
        if self.successor_future_dim > 0:
            # The feature head trains immediately on its dense K-dimensional
            # target.  The zero utility/bias keep the parent policy exact.
            self.successor_future_play_head = nn.Sequential(
                nn.Linear(ds, ds),
                nn.GELU(),
                nn.Linear(ds, self.successor_future_dim),
            )
            self.successor_future_play_utility = nn.Parameter(
                torch.zeros(self.successor_future_dim)
            )
            self.successor_future_play_bias = nn.Parameter(torch.zeros(1))
        self.public_world_model_dim = int(self.cfg.public_world_model_dim)
        if self.public_world_model_dim < 0:
            raise ValueError("public_world_model_dim must be non-negative")
        if self.public_world_model_dim not in (0, 12):
            raise ValueError(
                "public_world_model_dim must be 0 or the fixed K=12"
            )
        if self.public_world_model_dim > 0:
            # The transition predictor is supervised from the first update;
            # the zero utility/bias keeps the parent policy bitwise unchanged
            # at initialization.  A bounded tanh keeps later policy residuals
            # stable even when the transition head predicts a large delta.
            self.public_world_model_transition_head = nn.Sequential(
                nn.Linear(ds, 32),
                nn.GELU(),
                nn.Linear(32, self.public_world_model_dim),
            )
            self.public_world_model_utility = nn.Parameter(
                torch.zeros(self.public_world_model_dim)
            )
            self.public_world_model_bias = nn.Parameter(torch.zeros(1))
        self.q_guided_replanning_dim = int(self.cfg.q_guided_replanning_dim)
        self.q_guided_replanning_horizon = int(
            self.cfg.q_guided_replanning_horizon
        )
        self.q_guided_replanning_top_k = int(
            self.cfg.q_guided_replanning_top_k
        )
        self.q_guided_replanning_temperature = float(
            self.cfg.q_guided_replanning_temperature
        )
        self.q_guided_replanning_gamma = float(
            self.cfg.q_guided_replanning_gamma
        )
        if self.q_guided_replanning_dim < 0:
            raise ValueError("q_guided_replanning_dim must be non-negative")
        if self.q_guided_replanning_dim > 0:
            if self.public_world_model_dim != 12:
                raise ValueError(
                    "q_guided_replanning requires a frozen "
                    "public_world_model_dim=12 parent"
                )
            if not 1 <= self.q_guided_replanning_horizon <= 8:
                raise ValueError(
                    "q_guided_replanning_horizon must be in [1, 8]"
                )
            if self.q_guided_replanning_top_k != 16:
                raise ValueError(
                    "q_guided_replanning_top_k must be the fixed K=16"
                )
            if self.q_guided_replanning_temperature <= 0.0:
                raise ValueError(
                    "q_guided_replanning_temperature must be positive"
                )
            if not 0.0 <= self.q_guided_replanning_gamma <= 1.0:
                raise ValueError(
                    "q_guided_replanning_gamma must be in [0, 1]"
                )
            horizon_width = 16
            input_width = 12 + 12 + ds + 1 + horizon_width
            self.q_guided_replanning_horizon_embedding = nn.Parameter(
                torch.randn(self.q_guided_replanning_horizon, horizon_width)
                * 0.02
            )
            self.q_guided_replanning_score = nn.Sequential(
                nn.Linear(input_width, self.q_guided_replanning_dim),
                nn.GELU(),
                nn.Linear(self.q_guided_replanning_dim, 1),
            )
            self.q_guided_replanning_gate = nn.Parameter(torch.zeros(1))
        self.inverse_dynamics_dim = int(self.cfg.inverse_dynamics_dim)
        if self.inverse_dynamics_dim < 0:
            raise ValueError("inverse_dynamics_dim must be non-negative")
        if self.inverse_dynamics_dim > 0:
            # Public CLS transitions predict the executed play action.  The
            # action projection is shared by the inverse classifier and the
            # zero-gated policy residual.  The policy gate starts at zero, so
            # enabling the branch preserves the parent function bitwise.
            h = self.inverse_dynamics_dim
            self.inverse_dynamics_current_proj = nn.Linear(d, h, bias=False)
            self.inverse_dynamics_next_proj = nn.Linear(d, h, bias=False)
            self.inverse_dynamics_inv_proj = nn.Sequential(
                nn.Linear(3 * h, h),
                nn.GELU(),
            )
            self.inverse_dynamics_action_proj = nn.Linear(ds, h, bias=False)
            self.inverse_dynamics_gate = nn.Parameter(torch.zeros(1))
        self.logged_q_lambda_dim = int(self.cfg.logged_q_lambda_dim)
        if self.logged_q_lambda_dim < 0:
            raise ValueError("logged_q_lambda_dim must be non-negative")
        if self.logged_q_lambda_dim not in (0, 64):
            raise ValueError("logged_q_lambda_dim must be 0 or the fixed 64")
        if self.logged_q_lambda_dim > 0:
            # The Q head sees each public play candidate together with the
            # public state context.  The V head is a public-only state
            # baseline.  Final projections are zero so the first rollout has
            # a conservative zero bootstrapped target; both heads train from
            # the first PPO update and the scalar gate keeps the parent policy
            # bitwise unchanged at initialization.
            h = self.logged_q_lambda_dim
            self.logged_q_lambda_q_head = nn.Sequential(
                nn.Linear(2 * ds, h),
                nn.GELU(),
                nn.Linear(h, 1),
            )
            self.logged_q_lambda_v_head = nn.Linear(d, 1)
            nn.init.zeros_(self.logged_q_lambda_q_head[-1].weight)
            nn.init.zeros_(self.logged_q_lambda_q_head[-1].bias)
            nn.init.zeros_(self.logged_q_lambda_v_head.weight)
            nn.init.zeros_(self.logged_q_lambda_v_head.bias)
            self.logged_q_lambda_gate = nn.Parameter(torch.zeros(1))

            # Polyak target copies are persistent buffers rather than
            # parameters: they do not enter either optimizer, but resume and
            # checkpoint round-trips preserve their values.  They are synced
            # to the online heads at the end of every PPO update.
            for source, prefix in (
                (self.logged_q_lambda_q_head[0], "q0"),
                (self.logged_q_lambda_q_head[2], "q2"),
            ):
                self.register_buffer(
                    f"logged_q_lambda_target_{prefix}_weight",
                    source.weight.detach().clone(),
                )
                self.register_buffer(
                    f"logged_q_lambda_target_{prefix}_bias",
                    source.bias.detach().clone(),
                )
            self.register_buffer(
                "logged_q_lambda_target_v_weight",
                self.logged_q_lambda_v_head.weight.detach().clone(),
            )
            self.register_buffer(
                "logged_q_lambda_target_v_bias",
                self.logged_q_lambda_v_head.bias.detach().clone(),
            )
        self.rudder_credit_dim = int(self.cfg.rudder_credit_dim)
        if self.rudder_credit_dim < 0:
            raise ValueError("rudder_credit_dim must be non-negative")
        if self.rudder_credit_dim not in (0, 32):
            raise ValueError("rudder_credit_dim must be 0 or the fixed 32")
        if self.rudder_credit_dim > 0:
            h = self.rudder_credit_dim
            self.rudder_credit_feature_proj = nn.Linear(D_GLOBAL, h)
            self.rudder_credit_action_embed = nn.Embedding(ACTION_DIM, 16)
            self.rudder_credit_return_gru = nn.GRUCell(h + 16, h)
            self.rudder_credit_return_head = nn.Linear(h, 1)
            nn.init.normal_(
                self.rudder_credit_return_head.weight, mean=0.0, std=0.01
            )
            nn.init.zeros_(self.rudder_credit_return_head.bias)
            self.rudder_credit_alpha = nn.Parameter(torch.zeros(1))
        self.episodic_success_memory = bool(self.cfg.episodic_success_memory)
        if self.episodic_success_memory:
            # Retrieval itself is parameter-free and uses the public key already
            # produced by play_cls_proj.  The learned network only decides how
            # strongly the retrieved successful-action distribution enters the
            # policy.  Its final projection is zero: empty/non-empty banks both
            # preserve the parent model bitwise at startup.
            self.episodic_success_gate = nn.Sequential(
                nn.Linear(ds + 3, ds),
                nn.GELU(),
                nn.Linear(ds, 1),
            )
            nn.init.zeros_(self.episodic_success_gate[-1].weight)
            nn.init.zeros_(self.episodic_success_gate[-1].bias)
        self.quantile_risk_dim = int(self.cfg.quantile_risk_dim)
        if self.quantile_risk_dim < 0:
            raise ValueError("quantile_risk_dim must be non-negative")
        if self.quantile_risk_dim > 0:
            # The quantile head trains directly against sampled returns, so it
            # is random-initialized.  The scalar gate is the only zero output
            # factor and keeps the initial policy bitwise equal to the parent.
            self.quantile_risk_play_head = nn.Sequential(
                nn.Linear(ds, self.quantile_risk_dim),
                nn.GELU(),
                nn.Linear(self.quantile_risk_dim, 8),
            )
            self.quantile_risk_baseline = nn.Linear(d, 1)
            self.quantile_risk_gate = nn.Parameter(torch.zeros(1))
        self.task_hypernetwork_dim = int(self.cfg.task_hypernetwork_dim)
        if self.task_hypernetwork_dim < 0:
            raise ValueError("task_hypernetwork_dim must be non-negative")
        if self.task_hypernetwork_dim > 0:
            # Eight public task scalars plus the public boss embedding form a
            # compact 32-dimensional task code.  The hidden generator emits
            # ds*H weights plus H biases for a candidate-specific rank-H
            # expert.  The final value generator is zero: sigma @ v is exactly
            # zero at startup, while its first gradient opens the branch.
            task_dim = 32
            self.task_hypernetwork_task_encoder = nn.Linear(d + 8, task_dim)
            self.task_hypernetwork_hidden_gen = nn.Linear(
                task_dim,
                self.task_hypernetwork_dim * (ds + 1),
            )
            self.task_hypernetwork_value_gen = nn.Linear(
                task_dim, self.task_hypernetwork_dim
            )
            nn.init.zeros_(self.task_hypernetwork_value_gen.weight)
            nn.init.zeros_(self.task_hypernetwork_value_gen.bias)
        self.causal_subset_energy_dim = int(
            self.cfg.causal_subset_energy_dim
        )
        if self.causal_subset_energy_dim < 0:
            raise ValueError("causal_subset_energy_dim must be non-negative")
        if self.causal_subset_energy_dim > 0:
            energy_hidden = self.causal_subset_energy_dim
            # Shared prefix update and shared marginal-energy scorer.  The
            # context input is the existing public play_cls_proj(cls), so this
            # branch introduces no new state projection or critic dependency.
            self.play_causal_subset_energy_gru = nn.GRUCell(ds, energy_hidden)
            self.play_causal_subset_energy_mlp = nn.Sequential(
                nn.Linear(2 * ds + energy_hidden, energy_hidden),
                nn.GELU(),
                nn.Linear(energy_hidden, 1),
            )
            nn.init.zeros_(self.play_causal_subset_energy_mlp[-1].weight)
            nn.init.zeros_(self.play_causal_subset_energy_mlp[-1].bias)
        self.autoregressive_subset_dim = int(
            self.cfg.autoregressive_subset_dim
        )
        if self.autoregressive_subset_dim < 0:
            raise ValueError("autoregressive_subset_dim must be non-negative")
        if self.autoregressive_subset_dim not in (0, 32):
            raise ValueError(
                "autoregressive_subset_dim must be 0 or the fixed 32"
            )
        if self.autoregressive_subset_dim > 0:
            ar_h = self.autoregressive_subset_dim
            subset_rows = sub_mem_np.astype(bool)
            subset_lens = sub_lens_np.astype(np.int64)
            if (
                subset_rows.shape != (NUM_SUBSETS, HAND_WINDOW)
                or int(subset_lens.min()) != 1
                or int(subset_lens.max()) != 5
            ):
                raise ValueError("unexpected subset table for autoregressive policy")
            card_order = np.full(
                (NUM_SUBSETS, 5), -1, dtype=np.int64
            )
            prefix_mask = np.zeros(
                (5, NUM_SUBSETS, HAND_WINDOW), dtype=bool
            )
            size_membership = np.zeros((5, NUM_SUBSETS), dtype=np.float32)
            for subset_idx, row in enumerate(subset_rows):
                active = np.flatnonzero(row).astype(np.int64)
                card_order[subset_idx, : len(active)] = active
                cardinality = len(active) - 1
                size_membership[cardinality, subset_idx] = 1.0
                for step in range(1, 5):
                    if step < len(active):
                        prefix_mask[step, subset_idx, active[:step]] = True
            self.register_buffer(
                "autoregressive_subset_cards",
                torch.from_numpy(card_order),
                persistent=False,
            )
            self.register_buffer(
                "autoregressive_subset_prefix_mask",
                torch.from_numpy(prefix_mask),
                persistent=False,
            )
            self.register_buffer(
                "autoregressive_subset_cardinality_index",
                torch.from_numpy(subset_lens - 1),
                persistent=False,
            )
            self.register_buffer(
                "autoregressive_subset_size_membership",
                torch.from_numpy(size_membership),
                persistent=False,
            )
            # The size encoder emits both cardinality logits and the initial
            # recurrent state for that cardinality.  The shared GRU and card
            # key projection then score every canonical ascending card order.
            self.autoregressive_subset_size_hidden = nn.Linear(ds, ds)
            self.autoregressive_subset_size_out = nn.Linear(ds, 5)
            self.autoregressive_subset_state_out = nn.Linear(ds, 5 * ar_h)
            self.autoregressive_subset_card_key = nn.Linear(
                ds, ar_h, bias=False
            )
            self.autoregressive_subset_gru = nn.GRUCell(ds, ar_h)
            self.autoregressive_subset_gate = nn.Parameter(torch.zeros(1))
        self.tt_subset_bond = int(self.cfg.tt_subset_bond)
        if self.tt_subset_bond < 0:
            raise ValueError("tt_subset_bond must be non-negative")
        if self.tt_subset_bond > 0:
            bond = self.tt_subset_bond
            # Two transition kernels per fixed hand slot: absent(0)/present(1).
            # Linear(64, 4*4) maps the projected card state to an unnormalized
            # matrix-product-state core for that subset-membership bit.
            self.play_tt_subset_trans = nn.ModuleList(
                [
                    nn.ModuleList(
                        [nn.Linear(ds, bond * bond), nn.Linear(ds, bond * bond)]
                    )
                    for _ in range(HAND_WINDOW)
                ]
            )
            # The left boundary is the launching state of the matrix-product
            # chain.  The right boundary is the only zero-init output factor;
            # keeping the scalar scale at one avoids the dead 0*0 gradient.
            self.play_tt_subset_left = nn.Parameter(torch.ones(bond))
            self.play_tt_subset_right = nn.Parameter(torch.zeros(bond))
            self.play_tt_subset_scale = nn.Parameter(torch.ones(()))
        self.loo_counterfactual_dim = int(self.cfg.loo_counterfactual_dim)
        if self.loo_counterfactual_dim < 0:
            raise ValueError("loo_counterfactual_dim must be non-negative")
        if self.loo_counterfactual_dim > 0:
            # Precompute the child subset obtained by removing each present
            # card.  These tables are derived purely from the static 637-subset
            # membership table and are non-persistent buffers, so enabling the
            # branch adds no extra checkpoint keys beyond its learnable MLP.
            subset_rows = self.subset_mem.detach().to(
                device="cpu", dtype=torch.bool
            )
            subset_lookup: dict[tuple[int, ...], int] = {
                tuple(torch.nonzero(row, as_tuple=False).flatten().tolist()): idx
                for idx, row in enumerate(subset_rows)
            }
            child_index = torch.zeros(
                (subset_rows.shape[0], HAND_WINDOW), dtype=torch.long
            )
            child_static_valid = torch.zeros_like(
                child_index, dtype=torch.bool
            )
            for subset_idx, row in enumerate(subset_rows):
                active = torch.nonzero(row, as_tuple=False).flatten().tolist()
                if len(active) < 2:
                    continue
                for slot in active:
                    child_key = tuple(i for i in active if i != slot)
                    child_index[subset_idx, slot] = subset_lookup[child_key]
                    child_static_valid[subset_idx, slot] = True
            self.register_buffer(
                "loo_counterfactual_child_index",
                child_index,
                persistent=False,
            )
            self.register_buffer(
                "loo_counterfactual_child_valid",
                child_static_valid,
                persistent=False,
            )
            self.register_buffer(
                "loo_counterfactual_feature_index",
                torch.tensor(
                    [0, 1, 2, 3, 4, 5, 6, 7, 12, 14, 16, 17],
                    dtype=torch.long,
                ),
                persistent=False,
            )
            self.loo_counterfactual_mlp = nn.Sequential(
                nn.Linear(49, self.loo_counterfactual_dim),
                nn.GELU(),
                nn.Linear(self.loo_counterfactual_dim, 1),
            )
            nn.init.zeros_(self.loo_counterfactual_mlp[-1].weight)
            nn.init.zeros_(self.loo_counterfactual_mlp[-1].bias)
        self.hyperbolic_geometry_dim = int(self.cfg.hyperbolic_geometry_dim)
        if self.hyperbolic_geometry_dim < 0:
            raise ValueError("hyperbolic_geometry_dim must be non-negative")
        if self.hyperbolic_geometry_dim > 0:
            h = self.hyperbolic_geometry_dim
            # Keep two role-specific maps: subsets are action points and the
            # public CLS is the state goal.  Both weights are Frobenius-bounded
            # during the forward pass; this guarantees spectral norm <= 1
            # without mutable power-iteration buffers in the state dict.
            self.hyperbolic_geometry_candidate_proj = nn.Linear(
                ds, h, bias=False
            )
            self.hyperbolic_geometry_goal_proj = nn.Linear(
                ds, h, bias=False
            )
            self.hyperbolic_geometry_head = nn.Sequential(
                nn.Linear(h + 4, 16),
                nn.GELU(),
                nn.Linear(16, 1),
            )
            nn.init.zeros_(self.hyperbolic_geometry_head[-1].weight)
            nn.init.zeros_(self.hyperbolic_geometry_head[-1].bias)
        # [v3.3 · 结构] 子集内小注意力的门控（零初始化 ⇒ 初始对 logits 零贡献，行为同 v3.2）。
        # 只有打开 `sub_attn` 才建这两个参数 ⇒ `sub_attn=False` 的 state_dict 与 v3.2 **逐键一致**
        # （这样老 checkpoint 能原样载入，打开开关时由 `load_state_dict_compat` 补零初始化）。
        if self.cfg.sub_attn:
            self.play_attn_gate = nn.Parameter(torch.zeros(1))
            self.disc_attn_gate = nn.Parameter(torch.zeros(1))
        if self.cfg.sub_attn and self.cfg.sub_attn_slot_gates:
            self.play_attn_slot_gate = nn.Parameter(torch.ones(HAND_WINDOW))
            self.disc_attn_slot_gate = nn.Parameter(torch.ones(HAND_WINDOW))
        if self.cfg.sub_attn and self.cfg.sub_attn_dual_injection:
            self.play_attn_post_gate = nn.Parameter(torch.zeros(1))
            self.disc_attn_post_gate = nn.Parameter(torch.zeros(1))
        if self.cfg.sub_attn and self.cfg.sub_attn_learnable_temp:
            self.play_sub_attn_log_temp = nn.Parameter(torch.zeros(1))
            self.disc_sub_attn_log_temp = nn.Parameter(torch.zeros(1))
        if self.cfg.sub_attn and self.cfg.sub_attn_learned_qkv:
            self.play_sub_attn_q = nn.Linear(ds, ds)
            self.play_sub_attn_k = nn.Linear(ds, ds)
            self.play_sub_attn_v = nn.Linear(ds, ds)
            self.play_sub_attn_o = nn.Linear(ds, ds)
            self.disc_sub_attn_q = nn.Linear(ds, ds)
            self.disc_sub_attn_k = nn.Linear(ds, ds)
            self.disc_sub_attn_v = nn.Linear(ds, ds)
            self.disc_sub_attn_o = nn.Linear(ds, ds)
            for projection in (
                self.play_sub_attn_o,
                self.disc_sub_attn_o,
            ):
                nn.init.zeros_(projection.weight)
                nn.init.zeros_(projection.bias)

        # 2) Discard subset head (637): combines discarded card pool + kept card pool + cls.
        self.disc_sub_proj = nn.Linear(d, ds)
        self.disc_kept_proj = nn.Linear(d, ds, bias=False)
        self.disc_cls_proj = nn.Linear(d, ds, bias=False)
        self.disc_out = nn.Linear(ds, 1)

        # 3) Global meta head (9 actions: SelectBlind..SortHandSuit) + Target Confirm/Cancel (2).
        self.meta_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 9),
        )
        self.target_ctrl_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 2),
        )

        # 4) Entity pointer heads (conditioned on [token, cls]).
        self.buy_shop_head = self._make_pointer_head(d, 2)  # BuyCard + BuyAndUse
        self.voucher_head = self._make_pointer_head(d, 1)
        self.booster_head = self._make_pointer_head(d, 1)
        self.pack_head = self._make_pointer_head(d, 1)
        self.sell_joker_head = self._make_pointer_head(d, 1)
        self.consumable_head = self._make_pointer_head(d, 2)  # SellConsumable + UseConsumable
        self.target_card_head = self._make_pointer_head(d, 1)

        # 5) Pure-RL learned ordering heads (conditioned on adjacent pair [left, right, cls]).
        self.swap_joker_head = nn.Sequential(
            nn.Linear(3 * d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.swap_hand_head = nn.Sequential(
            nn.Linear(3 * d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        # ---- Dual-Phase Distributional Value Heads (HL-Gauss, fp32) ----
        self.v_tac_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, self.cfg.num_value_bins),
        )
        self.v_mac_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, self.cfg.num_value_bins),
        )
        self.phase_critic_residual_dim = int(self.cfg.phase_critic_residual_dim)
        if self.phase_critic_residual_dim < 0:
            raise ValueError("phase_critic_residual_dim must be non-negative")
        if self.phase_critic_residual_dim > 0:
            self.phase_critic_residual_proj = nn.Sequential(
                nn.Linear(d, self.phase_critic_residual_dim),
                nn.GELU(),
            )
            self.phase_critic_residual_tac = nn.ModuleList(
                [
                    nn.Linear(
                        self.phase_critic_residual_dim,
                        self.cfg.num_value_bins,
                    )
                    for _ in range(5)
                ]
            )
            self.phase_critic_residual_mac = nn.ModuleList(
                [
                    nn.Linear(
                        self.phase_critic_residual_dim,
                        self.cfg.num_value_bins,
                    )
                    for _ in range(5)
                ]
            )
            for head in (
                *self.phase_critic_residual_tac,
                *self.phase_critic_residual_mac,
            ):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

        # [v2] 非对称 critic：value/aux 头额外吃「特权特征」（真实牌堆顶、堆大小）——
        # AlphaDefect 的 asymmetric actor-critic 做法。策略头永远看不到 priv_feats。
        # 零初始化 → 旧 checkpoint（无 priv_proj/aux_head）行为与 v1 完全一致。
        self.priv_proj = nn.Linear(D_PRIV, d)
        nn.init.zeros_(self.priv_proj.weight)
        nn.init.zeros_(self.priv_proj.bias)
        # [v3] Boss 建模：boss id（0..29）用 embedding 而不是一个 0-1 浮点标量。
        # 零初始化 → 旧 checkpoint 行为不变（v3 从头学）。
        self.boss_emb = nn.Embedding(31, d)
        nn.init.zeros_(self.boss_emb.weight)
        # [v2.1] outcome 辅助头（训练时只当辅助损失）：
        #   0) 本局最终会不会赢；1) 当前这个盲注会不会通过（STS2 的 fight outcome，更本地更密）
        # [v3] 第 3 个输出 = **12 步之后手上还有多少钱（dollars/25）** → 金钱规划：
        #      让 trunk 显式学「花钱 → 未来现金/利息变少」的动力学（实测每 $1/底注 ≈ +2.8~3.3pp）
        # [v3.1] 第 4 个输出 = **本局最终底注 / 8**（长视野回归）——12 步的未来头看不远，
        #        买一张小丑的收益往往 50~150 步后才兑现，用「本局最终走到哪里」给 trunk 长视野梯度。
        self.aux_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, 9),
        )

        # [v2] future-readout head（AlphaDefect §2.2）：对每个出牌/弃牌候选，预测
        # 「接下来 12 个决策会发生什么」（12 步后的价值目标），把预测当作**零初始化**的
        # 修正加到候选分数上（初始修正=0，训练后逐渐学会前瞻）。
        self.future_play = nn.Sequential(nn.Linear(ds, ds), nn.GELU(), nn.Linear(ds, 1))
        self.future_disc = nn.Sequential(nn.Linear(ds, ds), nn.GELU(), nn.Linear(ds, 1))
        # [v3 · 动作 token 化 / 逐动作价值] 给**所有**动作族一个 12 步后的价值读数：
        #   meta(9) / target_ctrl(2) 用 cls；指针头用 [entity, cls]；swap 头用 [left, right, cls]。
        # 训练标签与 future_play 相同（returns[t+12]，同一窗口 mask），只在被选中的动作上监督。
        self.fut_meta = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 9))
        self.fut_target_ctrl = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 2))
        self.fut_buy_shop = self._make_pointer_head(d, 2)   # buy / buy&use 各一个价值
        self.fut_voucher = self._make_pointer_head(d, 1)
        self.fut_booster = self._make_pointer_head(d, 1)
        self.fut_pack = self._make_pointer_head(d, 1)
        self.fut_sell_joker = self._make_pointer_head(d, 1)
        self.fut_consumable = self._make_pointer_head(d, 2)  # sell / use 各一个价值
        self.fut_target_card = self._make_pointer_head(d, 1)
        self.fut_swap_joker = nn.Sequential(nn.Linear(3 * d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.fut_swap_hand = nn.Sequential(nn.Linear(3 * d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

        self.phase_head_lora_rank = int(self.cfg.phase_head_lora_rank)
        self.phase_head_lora_alpha = float(self.cfg.phase_head_lora_alpha)
        if self.phase_head_lora_rank < 0:
            raise ValueError("phase_head_lora_rank must be non-negative")
        if self.phase_head_lora_rank > 0 and self.phase_head_lora_alpha <= 0.0:
            raise ValueError("phase_head_lora_alpha must be positive when rank > 0")
        self.phase_head_lora_scale = (
            self.phase_head_lora_alpha / self.phase_head_lora_rank
            if self.phase_head_lora_rank > 0
            else 0.0
        )
        if self.phase_head_lora_rank > 0:
            self.phase_head_lora_A = nn.ParameterDict()
            self.phase_head_lora_B = nn.ParameterDict()

            def add_phase_head_lora(key: str, linear: nn.Linear) -> None:
                adapter_a = nn.Parameter(
                    torch.empty(self.phase_head_lora_rank, linear.in_features)
                )
                adapter_b = nn.Parameter(
                    torch.zeros(linear.out_features, self.phase_head_lora_rank)
                )
                nn.init.normal_(
                    adapter_a, mean=0.0, std=linear.in_features ** -0.5
                )
                self.phase_head_lora_A[key] = adapter_a
                self.phase_head_lora_B[key] = adapter_b

            # Final scores are specialized by phase, while all earlier/trunk
            # weights and every family's base output layer stay frozen.
            for route in range(5):
                add_phase_head_lora(f"r{route}_meta", self.meta_head[-1])
            add_phase_head_lora("r1_play", self.play_out)
            add_phase_head_lora("r1_discard", self.disc_out)
            add_phase_head_lora("r1_swap_joker", self.swap_joker_head[-1])
            add_phase_head_lora("r1_swap_hand", self.swap_hand_head[-1])
            add_phase_head_lora("r2_buy_shop", self.buy_shop_head[-1])
            add_phase_head_lora("r2_voucher", self.voucher_head[-1])
            add_phase_head_lora("r2_booster", self.booster_head[-1])
            add_phase_head_lora("r2_sell_joker", self.sell_joker_head[-1])
            add_phase_head_lora("r2_consumable", self.consumable_head[-1])
            add_phase_head_lora("r3_pack", self.pack_head[-1])
            add_phase_head_lora("r3_target_ctrl", self.target_ctrl_head[-1])
            add_phase_head_lora("r4_target_card", self.target_card_head[-1])
            add_phase_head_lora("r4_target_ctrl", self.target_ctrl_head[-1])

        self._init_weights()
        if self.cfg.extra_zero_block:
            # Net2DeeperNet-style function preservation for a residual block:
            # zero both output projections so the added block is exactly the
            # identity until gradients activate its final linear maps.
            new_block = self.blocks[-1]
            nn.init.zeros_(new_block.proj.weight)
            nn.init.zeros_(new_block.fc2.weight)
            if new_block.fc2.bias is not None:
                nn.init.zeros_(new_block.fc2.bias)

    @staticmethod
    def _availability_family_features(action_mask: torch.Tensor) -> torch.Tensor:
        slices = (
            (0, 637),
            (637, 1274),
            (1274, 1283),
            (1283, 1289),
            (1289, 1295),
            (1295, 1299),
            (1299, 1303),
            (1303, 1309),
            (1309, 1321),
            (1321, 1327),
            (1327, 1333),
            (1333, 1344),
            (1344, 1359),
            (1359, 1375),
            (1375, 1377),
        )
        counts = torch.stack(
            [action_mask[:, start:end].sum(dim=-1) for start, end in slices],
            dim=-1,
        ).float()
        return torch.cat([torch.log1p(counts), counts / 637.0], dim=-1)

    @staticmethod
    def _family_evidence_features(
        raw_logits: torch.Tensor, action_mask: torch.Tensor
    ) -> torch.Tensor:
        """Summarize each legal action family's public policy logits.

        Returns ``(B, 15, 6) -> (B, 90)`` with per-family ``max``, ``mean``,
        population ``std``, ``logsumexp``, ``log1p(count)`` and
        ``count / 637``.  Illegal actions are excluded.  An action family with
        no legal member receives six exact zeros, including safe backward
        gradients (never NaN from all-masked reductions).
        """
        family_counts = torch.tensor(
            (637, 637, 9, 6, 6, 4, 4, 6, 12, 6, 6, 11, 15, 16, 2),
            device=raw_logits.device,
            dtype=torch.long,
        )
        family_ids = torch.repeat_interleave(
            torch.arange(15, device=raw_logits.device, dtype=torch.long),
            family_counts,
        )
        valid = action_mask.to(dtype=torch.bool)
        logits = raw_logits.float()
        batch = logits.shape[0]
        ids = family_ids.unsqueeze(0).expand(batch, -1)

        counts = torch.zeros(
            (batch, 15), device=logits.device, dtype=torch.float32
        )
        counts.scatter_add_(1, ids, valid.float())
        safe_counts = counts.clamp_min(1.0)

        masked_logits = torch.where(valid, logits, torch.zeros_like(logits))
        logit_sums = torch.zeros_like(counts)
        logit_sums.scatter_add_(1, ids, masked_logits)
        mean = logit_sums / safe_counts

        mean_by_action = mean.gather(1, ids)
        centered = torch.where(
            valid, logits - mean_by_action, torch.zeros_like(logits)
        )
        variance_sums = torch.zeros_like(counts)
        variance_sums.scatter_add_(1, ids, centered.square())
        variance = (variance_sums / safe_counts).clamp_min(0.0)
        # Guard both the empty case and exact-zero variance so sqrt backward
        # never sees an infinite derivative.
        std = torch.where(
            (counts > 1.0) & (variance > 1e-12),
            torch.sqrt(variance.clamp_min(1e-12)),
            torch.zeros_like(variance),
        )

        max_inputs = torch.where(
            valid, logits, torch.full_like(logits, -1.0e9)
        )
        max_for_lse = torch.full_like(counts, -1.0e9)
        max_for_lse.scatter_reduce_(
            1, ids, max_inputs, reduce="amax", include_self=True
        )
        max_by_action = max_for_lse.gather(1, ids)
        shifted = (logits - max_by_action).clamp_max(0.0)
        exp_inputs = torch.where(
            valid, torch.exp(shifted), torch.zeros_like(logits)
        )
        exp_sums = torch.zeros_like(counts)
        exp_sums.scatter_add_(1, ids, exp_inputs)
        logsumexp = torch.where(
            counts > 0.0,
            max_for_lse + torch.log(exp_sums.clamp_min(1.0e-20)),
            torch.zeros_like(counts),
        )
        max_values = torch.where(
            counts > 0.0, max_for_lse, torch.zeros_like(counts)
        )

        features = torch.stack(
            [
                max_values,
                mean,
                std,
                logsumexp,
                torch.log1p(counts),
                counts / 637.0,
            ],
            dim=-1,
        )
        return features.flatten(1)

    def _family_evidence_offsets(
        self, raw_logits: torch.Tensor, action_mask: torch.Tensor
    ) -> torch.Tensor:
        features = self._family_evidence_features(raw_logits, action_mask)
        offsets = self.family_evidence_router_gate(features).float()
        family_present = features.reshape(offsets.shape[0], 15, 6)[:, :, 5] > 0
        return torch.where(
            family_present, offsets, torch.zeros_like(offsets)
        )

    @staticmethod
    def _preview_threshold_utility_features(
        play_previews: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        """Build 64 masked utility/context features from exact play previews.

        The first three blocks contain the 18 absolute preview values, their
        deviations from the legal-candidate masked mean, and their differences
        from the masked feature-wise maximum.  The last ten values encode
        explicit threshold and growth interactions.  Invalid candidates are
        exact zero and never enter the masked mean/max reductions.
        """
        if play_previews.shape[-1] != D_PREVIEW:
            raise ValueError(
                f"expected {D_PREVIEW} preview features, got {play_previews.shape[-1]}"
            )
        previews = play_previews.float()
        valid = valid.to(dtype=torch.bool)
        if valid.shape != previews.shape[:-1]:
            raise ValueError("preview validity mask must match candidate shape")

        valid_f = valid.float().unsqueeze(-1)
        legal_count = valid_f.sum(dim=1, keepdim=True)
        denominator = legal_count.clamp_min(1.0)
        absolute_previews = torch.where(
            valid.unsqueeze(-1), previews, torch.zeros_like(previews)
        )
        mean = absolute_previews.sum(dim=1, keepdim=True) / denominator
        mean_relative = (absolute_previews - mean) * valid_f

        max_source = absolute_previews.masked_fill(~valid.unsqueeze(-1), -1.0e4)
        feature_max = max_source.max(dim=1, keepdim=True).values
        has_legal = valid.any(dim=1, keepdim=True).unsqueeze(-1)
        feature_max = torch.where(
            has_legal, feature_max, torch.zeros_like(feature_max)
        )
        max_relative = (absolute_previews - feature_max) * valid_f

        # Engine preview rows used here (see crates/balatro-fast/src/preview.rs):
        # 2=score/remaining ratio, 3=guaranteed clear, 4=possible clear,
        # 7=dollars delta, 16=joker growth potential, 17=grown-joker count.
        ratio = absolute_previews[..., 2].clamp(min=0.0, max=4.0)
        shortfall = F.relu(1.0 - ratio)
        overkill = F.relu(ratio - 1.0).clamp_max(3.0)
        guaranteed = absolute_previews[..., 3].clamp(min=0.0, max=1.0)
        possible = absolute_previews[..., 4].clamp(min=0.0, max=1.0)
        growth = absolute_previews[..., 16].clamp(min=0.0, max=1.0)
        grown = absolute_previews[..., 17].clamp(min=0.0, max=1.0)
        dollars = absolute_previews[..., 7].clamp(min=-2.0, max=5.0)
        uncertainty = (possible - guaranteed).clamp_min(0.0)

        interactions = torch.stack(
            (
                shortfall,
                overkill,
                guaranteed * growth,
                possible * growth,
                guaranteed * overkill,
                guaranteed * dollars,
                guaranteed * grown,
                shortfall * growth,
                overkill * growth,
                uncertainty,
            ),
            dim=-1,
        )
        features = torch.cat(
            (absolute_previews, mean_relative, max_relative, interactions),
            dim=-1,
        )
        return features * valid_f

    def _preview_threshold_utility_residual(
        self, play_previews: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        features = self._preview_threshold_utility_features(
            play_previews, valid
        )
        residual = self.preview_threshold_utility_mlp(features).squeeze(-1)
        return residual * valid.to(dtype=residual.dtype)

    @staticmethod
    def _public_risk_dueling_features(
        play_previews: torch.Tensor,
        valid: torch.Tensor,
        global_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build public-only candidate risk facts and a state risk code.

        Only the exact play preview and public actor global features are read.
        The asymmetric critic inputs are deliberately absent from this
        interface.  Invalid candidates are removed before every reduction;
        their candidate facts and any resulting residual are exactly zero.
        """
        if play_previews.shape[-1] != D_PREVIEW:
            raise ValueError(
                f"expected {D_PREVIEW} preview features, got "
                f"{play_previews.shape[-1]}"
            )
        valid_b = valid.to(dtype=torch.bool)
        if valid_b.shape != play_previews.shape[:-1]:
            raise ValueError("public risk validity mask must match preview shape")
        if global_feats.ndim != 2 or global_feats.shape[1] <= 28:
            raise ValueError("public risk global_feats must have at least 29 columns")

        previews = torch.nan_to_num(
            play_previews.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        gf = torch.nan_to_num(
            global_feats.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        valid_f = valid_b.float().unsqueeze(-1)
        absolute = torch.where(
            valid_b.unsqueeze(-1), previews, torch.zeros_like(previews)
        )

        ratio = absolute[..., 2].clamp(min=0.0, max=4.0)
        guaranteed = absolute[..., 3].clamp(min=0.0, max=1.0)
        possible = absolute[..., 4].clamp(min=0.0, max=1.0)
        dollars = absolute[..., 7].clamp(min=-2.0, max=5.0)
        growth = absolute[..., 16].clamp(min=0.0, max=1.0)
        grown = absolute[..., 17].clamp(min=0.0, max=1.0)
        shortfall = F.relu(1.0 - ratio)
        overkill = F.relu(ratio - 1.0).clamp_max(3.0)
        uncertainty = (possible - guaranteed).clamp_min(0.0)

        # Twelve compact candidate facts.  This is intentionally smaller and
        # semantically different from O55's 64-feature absolute/mean/max set.
        candidate_facts = torch.stack(
            (
                ratio / 4.0,
                shortfall,
                overkill / 3.0,
                guaranteed,
                possible,
                uncertainty,
                growth,
                grown,
                dollars / 5.0,
                absolute[..., 0],       # log score lower bound
                absolute[..., 10],      # hand type id
                absolute[..., 12],      # target-normalized log score
            ),
            dim=-1,
        ) * valid_f

        raw_legal_count = valid_f.sum(dim=1).squeeze(-1)
        legal_count = raw_legal_count.clamp_min(1.0)

        def masked_max(values: torch.Tensor) -> torch.Tensor:
            source = values.masked_fill(~valid_b, -1.0e4)
            result = source.max(dim=1).values
            has_any = valid_b.any(dim=1)
            return torch.where(has_any, result, torch.zeros_like(result))

        max_ratio = masked_max(ratio)
        max_growth = masked_max(growth)
        max_uncertainty = masked_max(uncertainty)
        log_count = torch.where(
            raw_legal_count > 0.0,
            torch.log1p(raw_legal_count)
            / torch.log(torch.full_like(raw_legal_count, 638.0)),
            torch.zeros_like(raw_legal_count),
        )
        risk_stats = torch.stack(
            (
                max_ratio / 4.0,
                ratio.sum(dim=1) / legal_count / 4.0,
                shortfall.sum(dim=1) / legal_count,
                overkill.sum(dim=1) / legal_count / 3.0,
                guaranteed.sum(dim=1) / legal_count,
                possible.sum(dim=1) / legal_count,
                uncertainty.sum(dim=1) / legal_count,
                max_growth,
                growth.sum(dim=1) / legal_count,
                dollars.sum(dim=1) / legal_count / 5.0,
                max_uncertainty,
                log_count,
            ),
            dim=-1,
        )
        public_state = torch.stack(
            (
                gf[:, 18].clamp(0.0, 1.0),  # hands left / 6
                gf[:, 19].clamp(0.0, 1.0),  # discards left / 6
                gf[:, 16].clamp(-1.0, 2.0), # current blind progress
                gf[:, 17].clamp(0.0, 2.0),  # remaining target (log)
                gf[:, 28].clamp(-1.0, 4.0), # dollars / 25
                gf[:, 8].clamp(0.0, 2.0),   # ante / 8
            ),
            dim=-1,
        )
        risk_code = torch.cat((risk_stats, public_state), dim=-1)
        return candidate_facts, risk_code

    def _public_risk_dueling_residual(
        self,
        play_previews: torch.Tensor,
        valid: torch.Tensor,
        global_feats: torch.Tensor,
    ) -> torch.Tensor:
        candidate_facts, risk_code = self._public_risk_dueling_features(
            play_previews, valid, global_feats
        )
        valid_b = valid.to(dtype=torch.bool)
        valid_f = valid_b.float()
        risk_hidden = self.public_risk_dueling_risk_encoder(risk_code)
        state_value = self.public_risk_dueling_state_head(
            risk_hidden
        ).squeeze(-1)
        gamma, beta = self.public_risk_dueling_risk_film(risk_hidden).chunk(
            2, dim=-1
        )
        conditioned = (
            candidate_facts * (1.0 + torch.tanh(gamma).unsqueeze(1))
            + beta.unsqueeze(1)
        )
        advantage_input = torch.cat((candidate_facts, conditioned), dim=-1)
        advantage = self.public_risk_dueling_advantage_head(
            self.public_risk_dueling_candidate_encoder(advantage_input)
        ).squeeze(-1)
        advantage = advantage * valid_f
        legal_count = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_advantage = advantage.sum(dim=1, keepdim=True) / legal_count
        residual = state_value.unsqueeze(1) + advantage - mean_advantage
        residual = residual * valid_f
        return torch.nan_to_num(
            residual, nan=0.0, posinf=0.0, neginf=0.0
        )

    def _autoregressive_subset_policy_outputs(
        self,
        hand_play_p: torch.Tensor,
        cls_context: torch.Tensor,
        valid_hand: torch.Tensor,
        action_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact log distribution over the 637 canonical play subsets.

        A state encodes the legal cardinality distribution and an initial GRU
        state for each cardinality.  For every subset, selected cards are fed
        in their fixed ascending order to one shared GRU; a shared card pointer
        supplies each conditional log probability.  The factorized log mass is
        then renormalized over the actually legal play mask.  The policy enters
        through one scalar, zero-initialized gate, so the parent function is
        bitwise unchanged at startup.
        """
        if self.autoregressive_subset_dim <= 0:
            raise RuntimeError("autoregressive subset policy is disabled")
        b, n_slots, ds = hand_play_p.shape
        n_sub = int(self.subset_mem.shape[0])
        hidden = self.autoregressive_subset_dim
        valid_b = valid_hand.to(dtype=torch.bool)
        action_b = action_valid.to(dtype=torch.bool)
        if n_slots != HAND_WINDOW or n_sub != NUM_SUBSETS:
            raise ValueError(
                f"unexpected hand/subset shape {(n_slots, n_sub)}"
            )
        if valid_b.shape != (b, n_slots):
            raise ValueError(
                f"autoregressive validity must be {(b, n_slots)}, got "
                f"{tuple(valid_b.shape)}"
            )
        if action_b.shape != (b, n_sub):
            raise ValueError(
                f"autoregressive action mask must be {(b, n_sub)}, got "
                f"{tuple(action_b.shape)}"
            )
        if cls_context.shape != (b, ds):
            raise ValueError(
                f"autoregressive context must be {(b, ds)}, got "
                f"{tuple(cls_context.shape)}"
            )

        with torch.autocast(device_type=hand_play_p.device.type, enabled=False):
            clean_cards = torch.nan_to_num(
                hand_play_p.float(), nan=0.0, posinf=0.0, neginf=0.0
            )
            clean_cards = torch.where(
                valid_b.unsqueeze(-1),
                clean_cards,
                torch.zeros_like(clean_cards),
            )
            clean_cls = torch.nan_to_num(
                cls_context.float(), nan=0.0, posinf=0.0, neginf=0.0
            )

            size_hidden = F.gelu(
                self.autoregressive_subset_size_hidden(clean_cls).float()
            )
            size_logits = self.autoregressive_subset_size_out(size_hidden).float()
            initial_state = self.autoregressive_subset_state_out(
                size_hidden
            ).float().view(b, 5, hidden)
            card_keys = self.autoregressive_subset_card_key(
                clean_cards
            ).float()

            size_membership = self.autoregressive_subset_size_membership.to(
                device=clean_cards.device, dtype=torch.bool
            )
            size_legal = (
                action_b.unsqueeze(1)
                & size_membership.unsqueeze(0)
            ).any(dim=2)
            size_logits = size_logits.masked_fill(~size_legal, -1e4)
            log_size = F.log_softmax(size_logits, dim=-1)
            size_probs = log_size.exp()

            size_index = self.autoregressive_subset_cardinality_index.to(
                device=clean_cards.device, dtype=torch.long
            )
            log_q = log_size.gather(
                1, size_index.view(1, n_sub).expand(b, n_sub)
            )
            state = initial_state.index_select(1, size_index)
            subset_cards = self.autoregressive_subset_cards.to(
                device=clean_cards.device, dtype=torch.long
            )
            prefix_masks = self.autoregressive_subset_prefix_mask.to(
                device=clean_cards.device
            )
            pointer_entropies: list[torch.Tensor] = []
            scale = float(hidden) ** -0.5

            for step in range(5):
                cards = subset_cards[:, step]
                active = cards >= 0
                safe_cards = cards.clamp(0, n_slots - 1)
                available = (
                    valid_b.unsqueeze(1)
                    & ~prefix_masks[step].unsqueeze(
                        0
                    )
                )
                pointer_logits = torch.einsum(
                    "bsh,bdh->bsd", state, card_keys
                ) * scale
                pointer_logits = pointer_logits.masked_fill(
                    ~available, -1e4
                )
                log_pointer = F.log_softmax(pointer_logits, dim=-1)
                weights = log_pointer.exp()
                entropy = -(
                    weights * log_pointer.clamp(min=-100.0)
                ).sum(dim=-1)
                has_available = available.any(dim=-1)
                entropy_mask = (
                    active.unsqueeze(0) & has_available
                ).float()
                pointer_entropies.append(
                    (entropy * entropy_mask).sum(dim=1)
                    / entropy_mask.sum(dim=1).clamp_min(1.0)
                )

                selected_index = safe_cards.view(1, n_sub, 1).expand(
                    b, n_sub, 1
                )
                step_logp = log_pointer.gather(-1, selected_index).squeeze(-1)
                selected_valid = valid_b.gather(
                    1, safe_cards.view(1, n_sub).expand(b, n_sub)
                )
                step_valid = active.unsqueeze(0) & selected_valid
                step_logp = torch.where(
                    step_valid, step_logp, torch.zeros_like(step_logp)
                )
                log_q = log_q + step_logp

                if step < 4:
                    selected_cards = clean_cards.index_select(
                        1, safe_cards
                    )
                    updated = self.autoregressive_subset_gru(
                        selected_cards.reshape(b * n_sub, ds),
                        state.reshape(b * n_sub, hidden),
                    ).view(b, n_sub, hidden)
                    state = torch.where(
                        step_valid.unsqueeze(-1), updated, state
                    )

            masked_log_q = log_q.masked_fill(~action_b, -1e4)
            log_normalizer = torch.logsumexp(masked_log_q, dim=1)
            log_q_norm = log_q - log_normalizer.unsqueeze(1)
            has_action = action_b.any(dim=1, keepdim=True)
            log_q_norm = torch.where(
                has_action, log_q_norm, torch.zeros_like(log_q_norm)
            )
            log_q_norm = torch.nan_to_num(
                log_q_norm, nan=0.0, posinf=0.0, neginf=0.0
            )
            gate = torch.tanh(
                self.autoregressive_subset_gate.float()
            )
            residual = gate * log_q_norm * action_b.to(
                dtype=log_q_norm.dtype
            )
            pointer_entropy = torch.stack(pointer_entropies, dim=1)
            return residual, log_q_norm, size_probs, pointer_entropy

    def _play_causal_subset_energy_residual(
        self,
        hand_play_p: torch.Tensor,
        context: torch.Tensor,
        sub_mem: torch.Tensor,
        valid: torch.Tensor,
        action_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Causal prefix energy for each play subset.

        Cards are visited in their fixed ten-slot order.  A shared GRUCell only
        advances the prefix state of candidates that contain the current card,
        then a shared MLP emits that selected card's conditional marginal
        energy.  The accumulated scalar is a zero-initialized play-logit
        residual.  Invalid cards are sanitized before the GRU; illegal action
        rows are explicitly zeroed even when the final MLP bias is nonzero.
        """
        b, n_slots, ds = hand_play_p.shape
        n_sub = int(sub_mem.shape[0])
        hidden_dim = self.causal_subset_energy_dim
        valid_b = valid.to(dtype=torch.bool)
        action_b = action_valid.to(dtype=torch.bool)
        if valid_b.shape != (b, n_slots):
            raise ValueError(
                f"causal energy validity must be {(b, n_slots)}, got "
                f"{tuple(valid_b.shape)}"
            )
        if sub_mem.shape != (n_sub, n_slots):
            raise ValueError(
                f"causal energy subset table must be {(n_sub, n_slots)}, got "
                f"{tuple(sub_mem.shape)}"
            )

        clean_hand = torch.nan_to_num(
            hand_play_p.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        clean_hand = torch.where(
            valid_b.unsqueeze(-1), clean_hand, torch.zeros_like(clean_hand)
        )
        clean_context = torch.nan_to_num(
            context.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        if clean_context.shape != (b, ds):
            raise ValueError(
                f"causal energy context must be {(b, ds)}, got "
                f"{tuple(clean_context.shape)}"
            )

        membership = sub_mem.to(dtype=torch.bool).view(
            1, n_sub, n_slots
        ) & valid_b.view(b, 1, n_slots)
        hidden = torch.zeros(
            (b, n_sub, hidden_dim),
            device=clean_hand.device,
            dtype=torch.float32,
        )
        delta = torch.zeros(
            (b, n_sub), device=clean_hand.device, dtype=torch.float32
        )
        # Keep the sequential GRU/MLP path in explicit fp32 even when the
        # enclosing trunk is running under CUDA bf16 autocast.
        with torch.autocast(device_type=clean_hand.device.type, enabled=False):
            for slot in range(n_slots):
                card = clean_hand[:, slot, :].unsqueeze(1).expand(b, n_sub, ds)
                # GRUCell accepts batched 2-D inputs, so flatten (batch, subset)
                # for this shared prefix update and restore the subset axis.
                updated = self.play_causal_subset_energy_gru(
                    card.reshape(b * n_sub, ds),
                    hidden.reshape(b * n_sub, hidden_dim),
                ).view(b, n_sub, hidden_dim)
                energy_input = torch.cat(
                    [
                        card,
                        updated,
                        clean_context.unsqueeze(1).expand(b, n_sub, ds),
                    ],
                    dim=-1,
                )
                energy = self.play_causal_subset_energy_mlp(
                    energy_input
                ).squeeze(-1)
                selected = membership[:, :, slot]
                hidden = torch.where(
                    selected.unsqueeze(-1), updated, hidden
                )
                delta = delta + torch.where(
                    selected, energy, torch.zeros_like(energy)
                )
        return delta * action_b.to(dtype=delta.dtype)

    def _play_tt_subset_residual(
        self,
        hand_play_p: torch.Tensor,
        sub_mem: torch.Tensor,
        hand_valid: torch.Tensor,
        action_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Tensor-Train score for all play subsets.

        Each subset bit selects one 4x4 matrix per fixed hand slot and the
        ten matrices are contracted in a shared bond-4 state.  An invalid hand
        slot uses the identity transition, so padded positions neither consume
        learned parameters nor create state-dependent constant offsets.  The
        learned right boundary is zero at startup, making the parent residual
        exactly zero.  Keeping the scalar scale at one means this right
        boundary receives a non-zero first gradient instead of forming a dead
        0 * 0 product.
        """
        b, n_slots, ds = hand_play_p.shape
        n_sub = int(sub_mem.shape[0])
        bond = self.tt_subset_bond
        valid_b = hand_valid.to(dtype=torch.bool)
        action_b = action_valid.to(dtype=torch.bool)
        if valid_b.shape != (b, n_slots):
            raise ValueError(
                f"TT subset hand validity must be {(b, n_slots)}, got "
                f"{tuple(valid_b.shape)}"
            )
        if sub_mem.shape != (n_sub, n_slots):
            raise ValueError(
                f"TT subset membership must be {(n_sub, n_slots)}, got "
                f"{tuple(sub_mem.shape)}"
            )
        if action_b.shape != (b, n_sub):
            raise ValueError(
                f"TT subset action validity must be {(b, n_sub)}, got "
                f"{tuple(action_b.shape)}"
            )
        clean_hand = torch.nan_to_num(
            hand_play_p.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        clean_hand = torch.where(
            valid_b.unsqueeze(-1), clean_hand, torch.zeros_like(clean_hand)
        )
        membership = sub_mem.to(dtype=torch.bool).view(
            1, n_sub, n_slots
        ) & valid_b.view(b, 1, n_slots)

        identity = torch.eye(
            bond, device=clean_hand.device, dtype=torch.float32
        ).view(1, bond, bond)
        # Row-vector MPS state.  Expand is read-only; each where creates a new
        # tensor, so no in-place mutation of an expanded view occurs.
        state = self.play_tt_subset_left.float().view(1, 1, bond).expand(
            b, n_sub, bond
        )
        with torch.autocast(device_type=clean_hand.device.type, enabled=False):
            for slot in range(n_slots):
                card = clean_hand[:, slot, :]
                a0 = self.play_tt_subset_trans[slot][0](card).view(
                    b, bond, bond
                )
                a1 = self.play_tt_subset_trans[slot][1](card).view(
                    b, bond, bond
                )
                slot_valid = valid_b[:, slot].view(b, 1, 1)
                a0 = torch.where(slot_valid, a0, identity)
                a1 = torch.where(slot_valid, a1, identity)
                state0 = torch.einsum("bsi,bij->bsj", state, a0)
                state1 = torch.einsum("bsi,bij->bsj", state, a1)
                selected = membership[:, :, slot].unsqueeze(-1)
                state = torch.where(selected, state1, state0)
            score = torch.einsum(
                "bsi,i->bs", state, self.play_tt_subset_right.float()
            )
            score = score * self.play_tt_subset_scale.float()
        residual = torch.nan_to_num(
            score, nan=0.0, posinf=0.0, neginf=0.0
        )
        has_hand = valid_b.any(dim=1, keepdim=True)
        return (
            residual
            * has_hand.to(dtype=residual.dtype)
            * action_b.to(dtype=residual.dtype)
        )

    @staticmethod
    def _loo_preview_usable(
        play_previews: torch.Tensor, action_valid: torch.Tensor
    ) -> torch.Tensor:
        """Return legal candidates whose exact preview is not face-down."""
        action_b = action_valid.to(dtype=torch.bool)
        face_down = torch.nan_to_num(
            play_previews[..., 13].float(),
            nan=1.0,
            posinf=1.0,
            neginf=1.0,
        )
        return action_b & (face_down <= 0.5)

    def _loo_counterfactual_features(
        self,
        play_previews: torch.Tensor,
        action_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Pool public leave-one-out preview deltas for all play candidates.

        For every present card in subset ``S`` we compare the public preview
        of ``S`` with the preview of ``S - {card}``.  The 12 selected engine
        features are pooled into signed mean, mean absolute, maximum and
        minimum deltas, followed by the number of valid LOO children / 5.
        Removed-card previews are never read; only the public parent/child
        preview rows returned by the engine are used.
        """
        if play_previews.shape[-1] != D_PREVIEW:
            raise ValueError(
                f"expected {D_PREVIEW} preview features, got "
                f"{play_previews.shape[-1]}"
            )
        if action_valid.ndim != 2 or action_valid.shape[1] != 637:
            raise ValueError(
                f"LOO action validity must be (B, 637), got "
                f"{tuple(action_valid.shape)}"
            )
        b, n_sub, _ = play_previews.shape
        if action_valid.shape[0] != b or n_sub != int(self.subset_mem.shape[0]):
            raise ValueError(
                "LOO preview/validity batch or subset dimensions do not match"
            )

        valid_bool = self._loo_preview_usable(play_previews, action_valid)
        with torch.autocast(
            device_type=play_previews.device.type, enabled=False
        ):
            feature_index = self.loo_counterfactual_feature_index.long()
            parent = torch.nan_to_num(
                play_previews.index_select(-1, feature_index).float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            parent = torch.where(
                valid_bool.unsqueeze(-1), parent, torch.zeros_like(parent)
            )
            n_feat = int(parent.shape[-1])
            delta_sum = torch.zeros(
                (b, n_sub, n_feat), device=parent.device, dtype=torch.float32
            )
            delta_abs_sum = torch.zeros_like(delta_sum)
            delta_max = torch.full_like(delta_sum, -1.0e4)
            delta_min = torch.full_like(delta_sum, 1.0e4)
            valid_count = torch.zeros(
                (b, n_sub), device=parent.device, dtype=torch.float32
            )

            # Loop over the ten fixed hand slots to avoid materialising the
            # [B, 637, 10, 12] Cartesian gather all at once.
            for slot in range(HAND_WINDOW):
                child_index = self.loo_counterfactual_child_index[:, slot]
                child_static = self.loo_counterfactual_child_valid[:, slot]
                safe_index = child_index.clamp(0, n_sub - 1)
                child = parent.index_select(1, safe_index)
                child_valid = valid_bool.index_select(1, safe_index)
                run_valid = (
                    valid_bool
                    & child_static.view(1, n_sub)
                    & child_valid
                )
                delta = parent - child
                delta = torch.where(
                    run_valid.unsqueeze(-1), delta, torch.zeros_like(delta)
                )
                delta_sum = delta_sum + delta
                delta_abs_sum = delta_abs_sum + delta.abs()
                candidate_max = torch.where(
                    run_valid.unsqueeze(-1),
                    delta,
                    torch.full_like(delta, -1.0e4),
                )
                candidate_min = torch.where(
                    run_valid.unsqueeze(-1),
                    delta,
                    torch.full_like(delta, 1.0e4),
                )
                delta_max = torch.maximum(delta_max, candidate_max)
                delta_min = torch.minimum(delta_min, candidate_min)
                valid_count = valid_count + run_valid.float()

            denom = valid_count.clamp_min(1.0).unsqueeze(-1)
            mean_delta = delta_sum / denom
            mean_abs_delta = delta_abs_sum / denom
            has_child = valid_count > 0.0
            delta_max = torch.where(
                has_child.unsqueeze(-1), delta_max, torch.zeros_like(delta_max)
            )
            delta_min = torch.where(
                has_child.unsqueeze(-1), delta_min, torch.zeros_like(delta_min)
            )
            valid_fraction = (valid_count / 5.0).clamp(0.0, 1.0).unsqueeze(-1)
            features = torch.cat(
                (mean_delta, mean_abs_delta, delta_max, delta_min, valid_fraction),
                dim=-1,
            )
            features = torch.nan_to_num(
                features, nan=0.0, posinf=0.0, neginf=0.0
            )
            return features

    def _loo_counterfactual_residual(
        self,
        play_previews: torch.Tensor,
        action_valid: torch.Tensor,
    ) -> torch.Tensor:
        features = self._loo_counterfactual_features(
            play_previews, action_valid
        )
        with torch.autocast(
            device_type=features.device.type, enabled=False
        ):
            residual = self.loo_counterfactual_mlp(features).squeeze(-1)
        residual = torch.nan_to_num(
            residual, nan=0.0, posinf=0.0, neginf=0.0
        )
        usable = self._loo_preview_usable(play_previews, action_valid)
        return residual * usable.to(dtype=residual.dtype)

    @staticmethod
    def _hyperbolic_bounded_linear(
        layer: nn.Linear, x: torch.Tensor
    ) -> torch.Tensor:
        """Apply a weight map whose spectral norm is guaranteed to be <= 1.

        The Frobenius norm is a conservative differentiable upper bound on
        the spectral norm.  Scaling only when it exceeds one keeps the map
        untouched in the small-weight regime and needs no mutable
        power-iteration buffers in the checkpoint state dict.
        """
        weight = layer.weight.float()
        weight_bound = torch.linalg.vector_norm(
            weight.detach().reshape(-1), ord=2
        ).clamp_min(1.0)
        projected = F.linear(x.float(), weight / weight_bound, None)
        return torch.nan_to_num(
            projected, nan=0.0, posinf=0.0, neginf=0.0
        )

    @staticmethod
    def _hyperbolic_exp0(
        tangent: torch.Tensor, radius_max: float = 0.95
    ) -> torch.Tensor:
        """Map tangent vectors at zero into the unit Poincare ball."""
        clean = torch.nan_to_num(
            tangent.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        norm = torch.sqrt(
            clean.square().sum(dim=-1, keepdim=True) + 1e-12
        )
        radius = torch.tanh(norm).clamp_max(float(radius_max))
        mapped = clean * (radius / norm)
        return torch.nan_to_num(
            mapped, nan=0.0, posinf=0.0, neginf=0.0
        )

    @staticmethod
    def _hyperbolic_distance(
        point: torch.Tensor, goal: torch.Tensor
    ) -> torch.Tensor:
        """Closed-form geodesic distance in the unit Poincare ball."""
        p = point.float()
        q = goal.float()
        p2 = p.square().sum(dim=-1).clamp(max=1.0 - 1e-6)
        q2 = q.square().sum(dim=-1).clamp(max=1.0 - 1e-6)
        diff2 = (p - q).square().sum(dim=-1)
        denominator = (1.0 - p2) * (1.0 - q2)
        inner = 1.0 + 2.0 * diff2 / denominator.clamp_min(1e-6)
        distance = torch.acosh(inner.clamp_min(1.0 + 1e-5))
        return torch.nan_to_num(
            distance, nan=0.0, posinf=0.0, neginf=0.0
        )

    def _hyperbolic_geometry_residual(
        self,
        play_h: torch.Tensor,
        public_state: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Play logits from a public hyperbolic candidate/goal geometry."""
        valid_b = valid.to(dtype=torch.bool)
        if valid_b.shape != play_h.shape[:2]:
            raise ValueError(
                "hyperbolic candidate validity must match play candidates"
            )
        if public_state.ndim != 2 or public_state.shape[0] != play_h.shape[0]:
            raise ValueError(
                "hyperbolic public state must have shape (batch, d_subset)"
            )

        clean_play = torch.nan_to_num(
            play_h.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        clean_play = torch.where(
            valid_b.unsqueeze(-1),
            clean_play,
            torch.zeros_like(clean_play, dtype=torch.float32),
        )
        clean_state = torch.nan_to_num(
            public_state.float(), nan=0.0, posinf=0.0, neginf=0.0
        )

        with torch.autocast(device_type=clean_play.device.type, enabled=False):
            candidate_e = self._hyperbolic_bounded_linear(
                self.hyperbolic_geometry_candidate_proj, clean_play
            )
            goal_e = self._hyperbolic_bounded_linear(
                self.hyperbolic_geometry_goal_proj, clean_state
            )
            candidate_h = self._hyperbolic_exp0(candidate_e)
            goal_h = self._hyperbolic_exp0(goal_e).unsqueeze(1)

            candidate_radius = torch.linalg.vector_norm(
                candidate_h, ord=2, dim=-1
            )
            goal_radius = torch.linalg.vector_norm(
                goal_h, ord=2, dim=-1
            ).expand_as(candidate_radius)
            distance = self._hyperbolic_distance(candidate_h, goal_h)
            cosine = F.cosine_similarity(
                candidate_h, goal_h, dim=-1, eps=1e-8
            )
            geometry = torch.stack(
                (distance, candidate_radius, goal_radius, cosine), dim=-1
            )
            features = torch.cat((geometry, candidate_h), dim=-1)
            residual = self.hyperbolic_geometry_head(features).squeeze(-1)
            residual = torch.nan_to_num(
                residual, nan=0.0, posinf=0.0, neginf=0.0
            )
        return residual * valid_b.to(dtype=residual.dtype)

    def _preview_moe_routing(
        self, play_previews: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        """Return public-preview soft routes with invalid inputs isolated."""
        valid = valid.bool()
        previews = torch.where(
            valid.unsqueeze(-1),
            play_previews.float(),
            torch.zeros_like(play_previews, dtype=torch.float32),
        )
        router_logits = self.preview_moe_router(previews.float()).float()
        return F.softmax(router_logits, dim=-1)

    def _preview_moe_residual(
        self,
        play_h: torch.Tensor,
        play_previews: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Soft-route four zero-initialized play-candidate experts.

        Only the public play preview and candidate hidden state are read.  An
        invalid candidate is sanitized before the router/experts and the final
        correction is multiplied by the legality mask again, so it contributes
        exactly zero even after the expert output layers become nonzero.
        """
        valid = valid.bool()
        routes = self._preview_moe_routing(play_previews, valid)
        candidate_hidden = torch.where(
            valid.unsqueeze(-1),
            play_h.float(),
            torch.zeros_like(play_h, dtype=torch.float32),
        )
        expert_values = torch.stack(
            [
                expert(candidate_hidden).squeeze(-1).float()
                for expert in self.preview_moe_experts
            ],
            dim=-1,
        )
        residual = (routes * expert_values).sum(dim=-1)
        return residual * valid.to(dtype=residual.dtype)

    def _node_action_features(
        self,
        play_previews: torch.Tensor,
        global_feats: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble the fixed 34-dimensional public NODER feature vector.

        Order: exact public preview(18), ten fixed hand-slot membership bits,
        then six public global scalars.  No critical or private observation is
        accepted.  Invalid candidates are zeroed before any learned operation.
        """
        valid_b = valid.to(dtype=torch.bool)
        if play_previews.ndim != 3 or play_previews.shape[-1] != D_PREVIEW:
            raise ValueError(
                f"NODER previews must have last dimension {D_PREVIEW}"
            )
        b, n_sub, _ = play_previews.shape
        if valid_b.shape != (b, n_sub):
            raise ValueError(
                f"NODER validity must be {(b, n_sub)}, got "
                f"{tuple(valid_b.shape)}"
            )
        if global_feats.ndim != 2 or global_feats.shape[0] != b:
            raise ValueError("NODER global features must have shape (batch, D)")
        if global_feats.shape[-1] <= max(_NODE_ACTION_GLOBAL_INDICES):
            raise ValueError("NODER global feature vector is too short")

        clean_preview = torch.nan_to_num(
            play_previews.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        membership = torch.nan_to_num(
            self.subset_mem.to(
                device=clean_preview.device, dtype=torch.float32
            ),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if membership.shape != (n_sub, HAND_WINDOW):
            raise ValueError(
                "NODER requires the fixed ten-slot subset membership table"
            )
        membership = membership.unsqueeze(0).expand(b, -1, -1)
        clean_global = torch.nan_to_num(
            global_feats.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        public_global = clean_global[:, _NODE_ACTION_GLOBAL_INDICES]
        public_global = public_global.unsqueeze(1).expand(-1, n_sub, -1)
        features = torch.cat(
            (clean_preview, membership, public_global), dim=-1
        )
        if features.shape[-1] != _NODE_ACTION_TREE_FEATURE_DIM:
            raise RuntimeError("NODER feature width drifted from its contract")
        features = torch.nan_to_num(
            features, nan=0.0, posinf=0.0, neginf=0.0
        )
        return torch.where(
            valid_b.unsqueeze(-1),
            features,
            torch.zeros_like(features),
        )

    def _node_action_residual(
        self,
        play_previews: torch.Tensor,
        global_feats: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Fixed T=8, D=4 soft oblivious-tree residual over play subsets."""
        valid_b = valid.to(dtype=torch.bool)
        features = self._node_action_features(
            play_previews, global_feats, valid_b
        )
        with torch.autocast(
            device_type=features.device.type, enabled=False
        ):
            selector = F.softmax(
                self.node_action_selector.float(), dim=-1
            )
            thresholds = self.node_action_threshold.float().view(
                1, 1, self.node_action_trees, self.node_action_depth
            )
            # Temperature is intentionally fixed at one for this first branch.
            branches = torch.sigmoid(
                torch.einsum("bnf,tdf->bntd", features, selector)
                - thresholds
            )

            leaf_count = 1 << self.node_action_depth
            leaf_ids = torch.arange(
                leaf_count,
                device=features.device,
                dtype=torch.long,
            )
            leaf_bits = torch.stack(
                [
                    ((leaf_ids >> (self.node_action_depth - 1 - depth)) & 1).bool()
                    for depth in range(self.node_action_depth)
                ],
                dim=-1,
            )
            branch_path = branches.unsqueeze(-2)
            leaf_route = torch.where(
                leaf_bits.view(
                    1, 1, 1, leaf_count, self.node_action_depth
                ),
                branch_path,
                1.0 - branch_path,
            ).prod(dim=-1)
            tree_score = torch.einsum(
                "bntl,tl->bnt",
                leaf_route,
                self.node_action_leaf_value.float(),
            )
            residual = tree_score.mean(dim=-1) + self.node_action_bias.float()
            residual = torch.nan_to_num(
                residual, nan=0.0, posinf=0.0, neginf=0.0
            )
        return residual * valid_b.to(dtype=residual.dtype)

    def _discrete_diffusion_refiner_outputs(
        self,
        play_previews: torch.Tensor,
        public_cls: torch.Tensor,
        hand_valid: torch.Tensor,
        valid: torch.Tensor,
        base_scores: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Refine only the base top-K play candidates with masked denoising.

        One shared denoiser is applied at a deterministic bit position for
        each of ``R`` truncated denoising steps.  The requested bit is hidden
        in the input membership vector; the network predicts that binary bit
        from the remaining mask, public exact preview, public CLS and bit
        position.  The policy residual is the centered masked-bit
        log-likelihood, scattered only into the selected top-K indices.

        Returns ``bit_logits (B,K,R)``, ``bit_targets (B,K,R)``, ``top_idx
        (B,K)`` and the scattered ``play_delta (B,637)``.  The returned
        outputs also make the selected-action mask reconstruction loss
        available in PPO without adding rollout storage.
        """
        if self.diffusion_refiner_dim <= 0:
            raise RuntimeError("discrete diffusion refiner is disabled")
        valid_b = valid.to(dtype=torch.bool)
        hand_b = hand_valid.to(dtype=torch.bool)
        if play_previews.shape[-1] != D_PREVIEW:
            raise ValueError(
                f"expected {D_PREVIEW} preview features, got "
                f"{play_previews.shape[-1]}"
            )
        if valid_b.ndim != 2 or valid_b.shape[1] != NUM_SUBSETS:
            raise ValueError(
                f"diffusion validity must be (B,{NUM_SUBSETS}), got "
                f"{tuple(valid_b.shape)}"
            )
        b = valid_b.shape[0]
        k = min(self.diffusion_refiner_top_k, NUM_SUBSETS)
        with torch.autocast(
            device_type=play_previews.device.type,
            dtype=torch.bfloat16,
            enabled=False,
        ):
            clean_scores = torch.nan_to_num(
                base_scores.float(), nan=-1.0e4, posinf=1.0e4, neginf=-1.0e4
            )
            top_idx = clean_scores.masked_fill(~valid_b, -1.0e9).topk(
                k, dim=1
            ).indices
            selected_valid = torch.gather(valid_b, 1, top_idx)
            batch_idx = torch.arange(b, device=valid_b.device).unsqueeze(1)
            previews = play_previews[batch_idx, top_idx].float()
            previews = torch.nan_to_num(
                previews, nan=0.0, posinf=0.0, neginf=0.0
            )
            previews = torch.where(
                selected_valid.unsqueeze(-1),
                previews,
                torch.zeros_like(previews),
            )
            public_cls = torch.nan_to_num(
                public_cls.float(), nan=0.0, posinf=0.0, neginf=0.0
            )
            cls_ctx = public_cls.unsqueeze(1).expand(-1, k, -1)
            masks = self.subset_mem[top_idx].float()
            masks = masks * hand_b.unsqueeze(1).to(masks.dtype)
            masks = masks * selected_valid.unsqueeze(-1).to(masks.dtype)

            rank = torch.arange(k, device=valid_b.device)
            step_logits: list[torch.Tensor] = []
            step_targets: list[torch.Tensor] = []
            for step in range(self.diffusion_refiner_steps):
                # K>=2 and steps<=10; half-window offset guarantees distinct
                # positions for the first two steps used in the first recipe.
                pos = ((rank + step * (HAND_WINDOW // 2)) % HAND_WINDOW)
                pos_b = pos.unsqueeze(0).expand(b, -1).long()
                pos_onehot = F.one_hot(
                    pos_b, num_classes=HAND_WINDOW
                ).to(masks.dtype)
                target = torch.gather(masks, 2, pos_b.unsqueeze(-1)).squeeze(-1)
                masked = masks.scatter(2, pos_b.unsqueeze(-1), -1.0)
                denoise_input = torch.cat(
                    (masked, previews, cls_ctx, pos_onehot), dim=-1
                )
                bit_logit = self.diffusion_refiner_denoiser(
                    denoise_input
                ).squeeze(-1)
                bit_logit = torch.nan_to_num(
                    bit_logit, nan=0.0, posinf=0.0, neginf=0.0
                )
                bit_logit = bit_logit * selected_valid.to(bit_logit.dtype)
                step_logits.append(bit_logit)
                step_targets.append(target)
            bit_logits = torch.stack(step_logits, dim=-1)
            bit_targets = torch.stack(step_targets, dim=-1)
            bit_log_prob = -F.binary_cross_entropy_with_logits(
                bit_logits, bit_targets, reduction="none"
            )
            candidate_score = bit_log_prob.mean(dim=-1)
            valid_f = selected_valid.to(candidate_score.dtype)
            denom = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            centered = candidate_score - (
                candidate_score * valid_f
            ).sum(dim=1, keepdim=True) / denom
            gated = (
                self.diffusion_refiner_gate.to(centered.dtype)
                * centered
                * valid_f
            )
            delta = torch.zeros_like(base_scores, dtype=torch.float32)
            delta.scatter_(1, top_idx, gated)
        return bit_logits, bit_targets, top_idx, delta.to(base_scores.dtype)

    def _successor_future_play_residual(
        self, play_h: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return public successor features and their scalar future residual."""
        if self.successor_future_dim <= 0:
            raise RuntimeError("successor future branch is disabled")
        valid_b = valid.to(dtype=torch.bool)
        if valid_b.shape != play_h.shape[:2]:
            raise ValueError(
                f"successor future validity must be {tuple(play_h.shape[:2])}, "
                f"got {tuple(valid_b.shape)}"
            )
        with torch.autocast(
            device_type=play_h.device.type,
            dtype=torch.bfloat16,
            enabled=False,
        ):
            clean_h = torch.where(
                valid_b.unsqueeze(-1),
                torch.nan_to_num(
                    play_h.float(), nan=0.0, posinf=0.0, neginf=0.0
                ),
                torch.zeros_like(play_h, dtype=torch.float32),
            )
            features = self.successor_future_play_head(clean_h).float()
            features = torch.nan_to_num(
                features, nan=0.0, posinf=0.0, neginf=0.0
            )
            features = features * valid_b.unsqueeze(-1).to(dtype=features.dtype)
            delta = (
                features
                * self.successor_future_play_utility.float().view(1, 1, -1)
            ).sum(dim=-1) + self.successor_future_play_bias.float()
            delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
            delta = delta * valid_b.to(dtype=delta.dtype)
        return features, delta

    def _quantile_risk_outputs(
        self,
        play_h: torch.Tensor,
        cls: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return eight sorted play quantiles, public baseline, and CVaR delta.

        The same public CLS consumed by the policy baseline provides the
        state-conditioned reference value.  ``priv_feats`` and asymmetric
        critic outputs are absent from this interface.  At initialization the
        scalar gate is zero, so the residual is exactly zero even though the
        quantile head already has useful gradients from selected-action
        pinball loss.
        """
        if self.quantile_risk_dim <= 0:
            raise RuntimeError("quantile risk branch is disabled")
        valid_b = valid.to(dtype=torch.bool)
        if valid_b.shape != play_h.shape[:2]:
            raise ValueError(
                f"quantile risk validity must be {tuple(play_h.shape[:2])}, "
                f"got {tuple(valid_b.shape)}"
            )
        with torch.autocast(
            device_type=play_h.device.type,
            dtype=torch.bfloat16,
            enabled=False,
        ):
            clean_h = torch.nan_to_num(
                play_h.float(), nan=0.0, posinf=0.0, neginf=0.0
            )
            clean_h = torch.where(
                valid_b.unsqueeze(-1), clean_h, torch.zeros_like(clean_h)
            )
            raw_quantiles = self.quantile_risk_play_head(clean_h).float()
            quantiles = torch.sort(raw_quantiles, dim=-1).values
            quantiles = torch.nan_to_num(
                quantiles, nan=0.0, posinf=0.0, neginf=0.0
            )
            quantiles = quantiles * valid_b.unsqueeze(-1).float()

            clean_cls = torch.nan_to_num(
                cls.float(), nan=0.0, posinf=0.0, neginf=0.0
            )
            baseline = self.quantile_risk_baseline(clean_cls).squeeze(-1).float()
            baseline = torch.nan_to_num(
                baseline, nan=0.0, posinf=0.0, neginf=0.0
            )

            # Equal-probability mid-quantiles are 1/16, 3/16, ..., 15/16.
            # Averaging the lowest two approximates E[R | R <= Q_25(R)] on the
            # same equal-mass discretization used by the pinball loss.
            cvar25 = quantiles[..., :2].mean(dim=-1)
            gate = torch.tanh(self.quantile_risk_gate.float())
            delta = (cvar25 - baseline.unsqueeze(-1)) * gate
            delta = torch.nan_to_num(
                delta, nan=0.0, posinf=0.0, neginf=0.0
            )
            delta = delta * valid_b.to(dtype=delta.dtype)
        return quantiles, baseline, delta

    def _public_world_model_play_predictions(
        self, play_h: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict one-step public-state deltas and score them for play actions.

        The K-dimensional transition prediction is trained by the PPO update's
        next-public-state MSE.  Only the scalar composition into logits uses
        the zero-initialized utility/bias, preserving the parent policy exactly
        before its first optimizer step.
        """
        if self.public_world_model_dim <= 0:
            raise RuntimeError("public world-model branch is disabled")
        valid_b = valid.to(dtype=torch.bool)
        if valid_b.shape != play_h.shape[:2]:
            raise ValueError(
                f"public world-model validity must be {tuple(play_h.shape[:2])}, "
                f"got {tuple(valid_b.shape)}"
            )
        with torch.autocast(
            device_type=play_h.device.type,
            dtype=torch.bfloat16,
            enabled=False,
        ):
            clean_h = torch.where(
                valid_b.unsqueeze(-1),
                torch.nan_to_num(
                    play_h.float(), nan=0.0, posinf=0.0, neginf=0.0
                ),
                torch.zeros_like(play_h, dtype=torch.float32),
            )
            prediction = self.public_world_model_transition_head(clean_h).float()
            prediction = torch.nan_to_num(
                prediction, nan=0.0, posinf=0.0, neginf=0.0
            ).clamp(-4.0, 4.0)
            prediction = prediction * valid_b.unsqueeze(-1).to(
                dtype=prediction.dtype
            )
            bounded = torch.tanh(prediction)
            score = (
                bounded
                * self.public_world_model_utility.float().view(1, 1, -1)
            ).sum(dim=-1) + self.public_world_model_bias.float()
            score = torch.nan_to_num(
                score, nan=0.0, posinf=0.0, neginf=0.0
            ) * valid_b.to(dtype=score.dtype)
        return prediction, score

    def _q_guided_replanning_plan(
        self,
        play_h: torch.Tensor,
        play_logits_base: torch.Tensor,
        world_model_pred: torch.Tensor,
        cls: torch.Tensor,
        global_feats: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Soften a receding-horizon plan over the frozen world-model parent."""
        if self.q_guided_replanning_dim <= 0:
            raise RuntimeError("q-guided replanning is disabled")
        if self.public_world_model_dim != 12:
            raise RuntimeError(
                "q-guided replanning requires the frozen public world model"
            )
        b, n, dim = play_h.shape
        if n != 637 or play_logits_base.shape != (b, n):
            raise ValueError("replanning base logits must have shape (B, 637)")
        if world_model_pred.shape != (b, n, 12):
            raise ValueError(
                "replanning requires world-model predictions shaped (B, 637, 12)"
            )
        valid_b = valid.to(dtype=torch.bool)
        if valid_b.shape != (b, n):
            raise ValueError("replanning validity mask must have shape (B, 637)")
        if cls.ndim != 2 or cls.shape[0] != b:
            raise ValueError("replanning public CLS must have shape (B, D)")
        if global_feats.ndim != 2 or global_feats.shape[0] != b:
            raise ValueError(
                "replanning public global features must have shape (B, D_GLOBAL)"
            )
        with torch.autocast(
            device_type=play_h.device.type,
            dtype=torch.bfloat16,
            enabled=False,
        ):
            select_logits = torch.nan_to_num(
                play_logits_base.detach().float(),
                nan=-1e4,
                posinf=1e4,
                neginf=-1e4,
            ).masked_fill(~valid_b, -1e9)
            top_indices = select_logits.topk(
                self.q_guided_replanning_top_k, dim=-1
            ).indices
            top_valid = valid_b.gather(1, top_indices)
            top_valid_float = top_valid.to(dtype=torch.float32)

            clean_h = torch.where(
                valid_b.unsqueeze(-1),
                torch.nan_to_num(
                    play_h.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
                ),
                torch.zeros((b, n, dim), device=play_h.device),
            )
            top_h = clean_h.gather(
                1,
                top_indices.unsqueeze(-1).expand(
                    -1, -1, clean_h.shape[-1]
                ),
            )
            top_h = top_h * top_valid_float.unsqueeze(-1)

            clean_world = torch.nan_to_num(
                world_model_pred.detach().float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).clamp(-4.0, 4.0)
            clean_world = clean_world * valid_b.unsqueeze(-1).float()
            top_delta = clean_world.gather(
                1,
                top_indices.unsqueeze(-1).expand(-1, -1, 12),
            )
            top_delta = top_delta * top_valid_float.unsqueeze(-1)

            public_indices = torch.tensor(
                _Q_GUIDED_REPLANNING_PUBLIC_INDICES,
                dtype=torch.long,
                device=global_feats.device,
            )
            clean_global = torch.nan_to_num(
                global_feats.detach().float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            state = clean_global.index_select(1, public_indices).clamp(
                -4.0, 4.0
            )

            # A frozen critic head receives only public CLS and no privileged
            # input.  Its value anchors the imagined public state.
            public_cls = torch.nan_to_num(
                cls.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
            )
            with torch.no_grad():
                public_value_logits = self.v_mac_head(public_cls).float()
                public_value_probs = torch.softmax(
                    public_value_logits, dim=-1
                )
                public_value = (
                    public_value_probs
                    * self.value_bin_centers.float().view(1, -1)
                ).sum(dim=-1)
                public_value = torch.nan_to_num(
                    public_value, nan=0.0, posinf=0.0, neginf=0.0
                ).clamp(-4.0, 4.0)

            cumulative = torch.zeros(
                (b, self.q_guided_replanning_top_k),
                dtype=torch.float32,
                device=play_h.device,
            )
            final_weights = torch.zeros_like(cumulative)
            gamma_power = 1.0
            for horizon_index in range(self.q_guided_replanning_horizon):
                state_context = state.unsqueeze(1).expand(
                    -1, self.q_guided_replanning_top_k, -1
                )
                value_context = public_value.view(b, 1, 1).expand(
                    -1, self.q_guided_replanning_top_k, 1
                )
                horizon_code = (
                    self.q_guided_replanning_horizon_embedding[
                        horizon_index
                    ]
                    .float()
                    .view(1, 1, -1)
                    .expand(b, self.q_guided_replanning_top_k, -1)
                )
                plan_features = torch.cat(
                    (
                        state_context,
                        top_delta,
                        top_h,
                        value_context,
                        horizon_code,
                    ),
                    dim=-1,
                )
                step_score = self.q_guided_replanning_score(
                    plan_features
                ).squeeze(-1).float()
                step_score = torch.nan_to_num(
                    step_score, nan=0.0, posinf=0.0, neginf=0.0
                ) * top_valid_float
                cumulative = cumulative + gamma_power * step_score
                masked_step = step_score.masked_fill(~top_valid, -1e9)
                weights = torch.softmax(
                    masked_step / self.q_guided_replanning_temperature,
                    dim=-1,
                )
                weights = weights * top_valid_float
                weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(
                    1e-8
                )
                final_weights = weights
                mixture_delta = torch.einsum(
                    "bk,bkd->bd", weights, top_delta
                )
                state = (state + mixture_delta).clamp(-4.0, 4.0)
                gamma_power *= self.q_guided_replanning_gamma

            valid_sum = top_valid_float.sum(dim=-1, keepdim=True).clamp_min(1.0)
            centered = (
                cumulative
                - (cumulative * top_valid_float).sum(
                    dim=-1, keepdim=True
                )
                / valid_sum
            ) * top_valid_float
            gate = torch.tanh(self.q_guided_replanning_gate.float())
            top_residual = gate * centered
            residual = torch.zeros(
                (b, n), dtype=torch.float32, device=play_h.device
            ).scatter(1, top_indices, top_residual)
            residual = torch.nan_to_num(
                residual, nan=0.0, posinf=0.0, neginf=0.0
            )
        return residual, cumulative, final_weights, state

    def _q_guided_replanning_residual(
        self,
        play_h: torch.Tensor,
        play_logits_base: torch.Tensor,
        world_model_pred: torch.Tensor,
        cls: torch.Tensor,
        global_feats: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        residual, _, _, _ = self._q_guided_replanning_plan(
            play_h,
            play_logits_base,
            world_model_pred,
            cls,
            global_feats,
            valid,
        )
        return residual

    def _episodic_success_key(self, cls: torch.Tensor) -> torch.Tensor:
        """Return the public 64-d retrieval key from the shared CLS."""
        return torch.nan_to_num(
            self.play_cls_proj(cls).float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

    @staticmethod
    def _episodic_success_retrieve(
        key: torch.Tensor,
        bank_keys: torch.Tensor | None,
        bank_actions: torch.Tensor | None,
        bank_values: torch.Tensor | None,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Hard top-K cosine retrieval over completed winning episodes.

        Returned tensors have a fixed ``(B, top_k)`` width so PPO can save and
        replay the behavior policy's retrieval without consulting a mutable
        bank.  Empty or shorter banks are zero-padded; every padded weight and
        value is exactly zero and its action id is safely zero.
        """
        if top_k < 1:
            raise ValueError("episodic retrieval top_k must be positive")
        b = key.shape[0]
        device = key.device
        action_ids = torch.zeros(
            (b, top_k), dtype=torch.long, device=device
        )
        weights = torch.zeros(
            (b, top_k), dtype=torch.float32, device=device
        )
        values = torch.zeros_like(weights)
        max_sim = torch.zeros((b,), dtype=torch.float32, device=device)
        if (
            bank_keys is None
            or bank_actions is None
            or bank_values is None
            or bank_keys.numel() == 0
        ):
            return action_ids, weights, values, max_sim
        if bank_actions.shape[0] != bank_keys.shape[0] or bank_values.shape[0] != bank_keys.shape[0]:
            raise ValueError("episodic bank keys/actions/values lengths differ")
        keys = torch.nan_to_num(
            bank_keys.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        actions = bank_actions.long().clamp(0, 636)
        vals = torch.nan_to_num(
            bank_values.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        q = F.normalize(key.float(), dim=-1, eps=1e-8)
        kbank = F.normalize(keys, dim=-1, eps=1e-8)
        sim = q @ kbank.transpose(0, 1)
        kk = min(int(top_k), int(sim.shape[1]))
        top_sim, top_idx = sim.topk(kk, dim=-1)
        w = torch.softmax(top_sim / 0.1, dim=-1)
        action_ids[:, :kk] = actions[top_idx]
        weights[:, :kk] = w
        values[:, :kk] = vals[top_idx]
        max_sim = top_sim[:, 0]
        return action_ids, weights, values, max_sim

    def _episodic_success_residual(
        self,
        key: torch.Tensor,
        action_ids: torch.Tensor,
        weights: torch.Tensor,
        values: torch.Tensor,
        max_sim: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the zero-initialized gate to a retrieved action mixture."""
        if not self.episodic_success_memory:
            raise RuntimeError("episodic success memory is disabled")
        valid_b = valid.to(dtype=torch.bool)
        if valid_b.shape != (key.shape[0], 637):
            raise ValueError(
                f"episodic play validity must be {(key.shape[0], 637)}, got {tuple(valid_b.shape)}"
            )
        if action_ids.shape != weights.shape or values.shape != weights.shape:
            raise ValueError("saved episodic retrieval tensors must have equal shape")
        clean_key = torch.nan_to_num(
            key.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        w = torch.nan_to_num(
            weights.float(), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_min(0.0)
        w_sum = w.sum(dim=-1, keepdim=True)
        prob = torch.where(w_sum > 0.0, w / w_sum.clamp_min(1e-8), torch.zeros_like(w))
        vals = torch.nan_to_num(
            values.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        safe_ids = action_ids.long().clamp(0, 636)
        retrieved = clean_key.new_zeros((clean_key.shape[0], 637))
        retrieved.scatter_add_(1, safe_ids, prob * vals)
        entropy = -(
            prob * torch.log(prob.clamp_min(1e-8))
        ).sum(dim=-1) / math.log(max(2, int(w.shape[-1])))
        mean_value = (prob * vals).sum(dim=-1)
        key_unit = F.normalize(clean_key, dim=-1, eps=1e-8)
        features = torch.cat(
            (
                key_unit,
                torch.nan_to_num(
                    max_sim.float().reshape(-1, 1),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                ),
                entropy.reshape(-1, 1),
                mean_value.reshape(-1, 1),
            ),
            dim=-1,
        )
        gate = self.episodic_success_gate(features).squeeze(-1)
        delta = gate.unsqueeze(-1) * retrieved
        delta = torch.nan_to_num(
            delta, nan=0.0, posinf=0.0, neginf=0.0
        ) * valid_b.to(dtype=delta.dtype)
        return delta, gate

    def inverse_dynamics_project_transition(
        self,
        current_latent: torch.Tensor,
        next_latent: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project two public CLS latents and return inverse features.

        The inverse-dynamics supervision maps ``(z_t, z_{t+1})`` to the action
        that produced the transition.  This method is intentionally public so
        PPO can recompute the transition loss with current parameters from the
        behavior rollout's stored public latents.
        """
        if self.inverse_dynamics_dim <= 0:
            raise RuntimeError("inverse dynamics is disabled")
        clean_cur = torch.nan_to_num(
            current_latent.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        clean_next = torch.nan_to_num(
            next_latent.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        if clean_cur.shape != clean_next.shape:
            raise ValueError(
                "inverse dynamics current/next latents must have the same shape"
            )
        with torch.autocast(
            device_type=clean_cur.device.type, enabled=False
        ):
            u_cur = torch.nan_to_num(
                self.inverse_dynamics_current_proj(clean_cur).float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            u_next = torch.nan_to_num(
                self.inverse_dynamics_next_proj(clean_next).float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            diff = u_next - u_cur
            inv_input = torch.cat((u_cur, diff, u_cur * u_next), dim=-1)
            inv_features = torch.nan_to_num(
                self.inverse_dynamics_inv_proj(inv_input).float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
        return u_cur, u_next, inv_features

    def _inverse_dynamics_action_embeddings(
        self, play_h: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        if self.inverse_dynamics_dim <= 0:
            raise RuntimeError("inverse dynamics is disabled")
        valid_b = valid.to(dtype=torch.bool)
        clean_h = torch.nan_to_num(
            play_h.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        clean_h = torch.where(
            valid_b.unsqueeze(-1), clean_h, torch.zeros_like(clean_h)
        )
        with torch.autocast(
            device_type=clean_h.device.type, enabled=False
        ):
            embeddings = self.inverse_dynamics_action_proj(clean_h).float()
        embeddings = torch.nan_to_num(
            embeddings, nan=0.0, posinf=0.0, neginf=0.0
        )
        return embeddings * valid_b.unsqueeze(-1).to(embeddings.dtype)

    def _inverse_dynamics_policy_outputs(
        self,
        public_cls: torch.Tensor,
        play_h: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return u_cur, action embeddings, and the zero-gated policy delta."""
        if self.inverse_dynamics_dim <= 0:
            raise RuntimeError("inverse dynamics is disabled")
        clean_cls = torch.nan_to_num(
            public_cls.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        valid_b = valid.to(dtype=torch.bool)
        action_embed = self._inverse_dynamics_action_embeddings(
            play_h, valid_b
        )
        with torch.autocast(
            device_type=clean_cls.device.type, enabled=False
        ):
            u_cur = torch.nan_to_num(
                self.inverse_dynamics_current_proj(clean_cls).float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            dot = torch.einsum("bd,bnd->bn", u_cur, action_embed)
            gate = torch.tanh(self.inverse_dynamics_gate.float())
            delta = gate * torch.nan_to_num(
                dot, nan=0.0, posinf=0.0, neginf=0.0
            )
        delta = delta * valid_b.to(dtype=delta.dtype)
        return u_cur, action_embed, delta

    def _logged_q_lambda_outputs(
        self,
        play_h: torch.Tensor,
        public_cls: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return online Q, public V, EMA-target Q/V, and policy delta.

        Only public play representations and the public CLS context are used.
        The target coefficients are persistent buffers updated by Polyak
        averaging after each PPO call.  At initialization the final Q/V
        projections and the policy gate are zero, so all five outputs are
        exact zeros and the parent policy is bitwise unchanged.
        """
        if self.logged_q_lambda_dim <= 0:
            raise RuntimeError("logged Q(lambda) branch is disabled")
        valid_b = valid.to(dtype=torch.bool)
        if valid_b.shape != play_h.shape[:2]:
            raise ValueError(
                f"logged Q(lambda) validity must be {tuple(play_h.shape[:2])}, "
                f"got {tuple(valid_b.shape)}"
            )
        with torch.autocast(
            device_type=play_h.device.type,
            dtype=torch.bfloat16,
            enabled=False,
        ):
            clean_h = torch.nan_to_num(
                play_h.float(), nan=0.0, posinf=0.0, neginf=0.0
            )
            clean_h = torch.where(
                valid_b.unsqueeze(-1), clean_h, torch.zeros_like(clean_h)
            )
            clean_cls = torch.nan_to_num(
                public_cls.float(), nan=0.0, posinf=0.0, neginf=0.0
            )
            cls_ctx = torch.nan_to_num(
                self.play_cls_proj(clean_cls).float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).unsqueeze(1)
            q_input = torch.cat(
                (clean_h, cls_ctx.expand(-1, clean_h.shape[1], -1)), dim=-1
            )
            online_q = self.logged_q_lambda_q_head(q_input).squeeze(-1).float()
            public_v = self.logged_q_lambda_v_head(clean_cls).squeeze(-1).float()

            # Manual forward through the Polyak target copies.  Buffers use
            # fp32 regardless of autocast and therefore need no dtype casting
            # beyond matching the already-fp32 inputs above.
            t0w = self.logged_q_lambda_target_q0_weight.float()
            t0b = self.logged_q_lambda_target_q0_bias.float()
            t2w = self.logged_q_lambda_target_q2_weight.float()
            t2b = self.logged_q_lambda_target_q2_bias.float()
            target_q = F.linear(F.gelu(F.linear(q_input, t0w, t0b)), t2w, t2b)
            target_q = target_q.squeeze(-1)
            target_v = F.linear(
                clean_cls,
                self.logged_q_lambda_target_v_weight.float(),
                self.logged_q_lambda_target_v_bias.float(),
            ).squeeze(-1)

            online_q = torch.nan_to_num(
                online_q, nan=0.0, posinf=0.0, neginf=0.0
            ) * valid_b.to(dtype=online_q.dtype)
            target_q = torch.nan_to_num(
                target_q, nan=0.0, posinf=0.0, neginf=0.0
            ) * valid_b.to(dtype=target_q.dtype)
            public_v = torch.nan_to_num(
                public_v, nan=0.0, posinf=0.0, neginf=0.0
            )
            target_v = torch.nan_to_num(
                target_v, nan=0.0, posinf=0.0, neginf=0.0
            )

            advantage = online_q - public_v.unsqueeze(-1)
            denom = valid_b.sum(dim=-1).clamp_min(1).to(advantage.dtype)
            mean_adv = (advantage * valid_b.to(advantage.dtype)).sum(
                dim=-1, keepdim=True
            ) / denom.unsqueeze(-1)
            centered = torch.where(
                valid_b, advantage - mean_adv, torch.zeros_like(advantage)
            )
            delta = torch.tanh(self.logged_q_lambda_gate.float()) * centered
            delta = torch.nan_to_num(
                delta, nan=0.0, posinf=0.0, neginf=0.0
            ) * valid_b.to(dtype=delta.dtype)
        return online_q, public_v, target_q, target_v, delta

    @torch.no_grad()
    def sync_logged_q_lambda_target(self, decay: float) -> None:
        """Polyak-average the Q/V target buffers after a PPO update."""
        if self.logged_q_lambda_dim <= 0:
            return
        a = max(0.0, min(1.0, float(decay)))
        pairs = (
            (
                self.logged_q_lambda_target_q0_weight,
                self.logged_q_lambda_q_head[0].weight,
            ),
            (
                self.logged_q_lambda_target_q0_bias,
                self.logged_q_lambda_q_head[0].bias,
            ),
            (
                self.logged_q_lambda_target_q2_weight,
                self.logged_q_lambda_q_head[2].weight,
            ),
            (
                self.logged_q_lambda_target_q2_bias,
                self.logged_q_lambda_q_head[2].bias,
            ),
            (
                self.logged_q_lambda_target_v_weight,
                self.logged_q_lambda_v_head.weight,
            ),
            (
                self.logged_q_lambda_target_v_bias,
                self.logged_q_lambda_v_head.bias,
            ),
        )
        for target, source in pairs:
            target.mul_(a).add_(source.detach().float(), alpha=1.0 - a)

    def rudder_credit_sequence(
        self,
        global_feats: torch.Tensor,
        actions: torch.Tensor,
        return_target: torch.Tensor,
        return_mask: torch.Tensor,
        segment_start: torch.Tensor,
        segment_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal prefix return prediction and centered RUDDER contributions.

        Shapes are time-major ``(T, N)``.  ``return_mask`` is true only for
        steps in a completed rollout-local segment.  Contributions are centered
        independently inside every such segment, so their segment sum is zero.
        """
        if self.rudder_credit_dim <= 0:
            raise RuntimeError("RUDDER credit branch is disabled")
        if global_feats.ndim != 3 or global_feats.shape[-1] != D_GLOBAL:
            raise ValueError(
                f"RUDDER global_feats must have shape (T,N,{D_GLOBAL})"
            )
        t_steps, n_envs, _ = global_feats.shape
        expected = (t_steps, n_envs)
        if tuple(actions.shape) != expected:
            raise ValueError("RUDDER actions must have shape (T,N)")
        for name, value in (
            ("return_target", return_target),
            ("return_mask", return_mask),
            ("segment_start", segment_start),
            ("segment_id", segment_id),
        ):
            if tuple(value.shape) != expected:
                raise ValueError(
                    f"RUDDER {name} must have shape {(t_steps, n_envs)}, "
                    f"got {tuple(value.shape)}"
                )

        mask_b = return_mask.to(dtype=torch.bool)
        start_b = segment_start.to(dtype=torch.bool)
        action_i = torch.nan_to_num(
            actions.long(), nan=0, posinf=ACTION_DIM - 1, neginf=0
        ).clamp(0, ACTION_DIM - 1)
        clean_g = torch.nan_to_num(
            global_feats.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        clean_target = torch.nan_to_num(
            return_target.float(), nan=0.0, posinf=0.0, neginf=0.0
        )

        with torch.autocast(
            device_type=global_feats.device.type, enabled=False
        ):
            hidden = torch.zeros(
                (n_envs, self.rudder_credit_dim),
                device=global_feats.device,
                dtype=torch.float32,
            )
            previous_pred = torch.zeros(
                (n_envs,), device=global_feats.device, dtype=torch.float32
            )
            predictions = torch.zeros(
                (t_steps, n_envs),
                device=global_feats.device,
                dtype=torch.float32,
            )
            raw_contribution = torch.zeros_like(predictions)
            for t in range(t_steps):
                reset = start_b[t]
                hidden = torch.where(
                    reset.unsqueeze(-1), torch.zeros_like(hidden), hidden
                )
                prefix_input = torch.cat(
                    (
                        self.rudder_credit_feature_proj(clean_g[t]),
                        self.rudder_credit_action_embed(action_i[t]),
                    ),
                    dim=-1,
                )
                hidden = self.rudder_credit_return_gru(prefix_input, hidden)
                pred_t = self.rudder_credit_return_head(hidden).squeeze(-1)
                pred_t = torch.nan_to_num(
                    pred_t, nan=0.0, posinf=0.0, neginf=0.0
                )
                prev = torch.where(reset, torch.zeros_like(previous_pred), previous_pred)
                raw_contribution[t] = pred_t - prev
                predictions[t] = pred_t
                previous_pred = pred_t

            masked_contrib = torch.where(
                mask_b, raw_contribution, torch.zeros_like(raw_contribution)
            )
            total_b = t_steps * n_envs
            if bool(mask_b.any()):
                flat_mask = mask_b.reshape(-1)
                flat_contrib = masked_contrib.reshape(-1)
                # The trainer assigns globally unique nonnegative segment IDs
                # across all environments, so no per-environment offset is
                # needed (adding one could index past T*N at large N).
                flat_seg = segment_id.long().clamp(
                    0, t_steps * n_envs - 1
                ).reshape(-1)
                sums = torch.zeros(
                    total_b, device=global_feats.device, dtype=torch.float32
                )
                counts = torch.zeros_like(sums)
                live_idx = flat_seg[flat_mask]
                sums.index_add_(0, live_idx, flat_contrib[flat_mask])
                counts.index_add_(
                    0, live_idx, torch.ones_like(live_idx, dtype=torch.float32)
                )
                mean_at = sums[flat_seg] / counts[flat_seg].clamp_min(1.0)
                centered = torch.where(
                    mask_b,
                    raw_contribution - mean_at.view(t_steps, n_envs),
                    torch.zeros_like(raw_contribution),
                )
                return_loss = (
                    ((predictions - clean_target).square() * mask_b.float()).sum()
                    / mask_b.float().sum().clamp_min(1.0)
                )
            else:
                centered = torch.zeros_like(raw_contribution)
                return_loss = torch.zeros(
                    (), device=global_feats.device, dtype=torch.float32
                )
        centered = torch.nan_to_num(
            centered, nan=0.0, posinf=0.0, neginf=0.0
        ) * mask_b.to(dtype=torch.float32)
        return predictions, centered, return_loss

    def _task_hypernetwork_features(
        self, global_feats: torch.Tensor
    ) -> torch.Tensor:
        """Build the public task context used by the play hypernetwork.

        Only fields already exposed in the actor observation are read:
        ante (8), blind-slot one-hot (11..13), target-chip log (14), progress
        (16), remaining-chip log (17), hands/discards left (18/19), dollars
        (28), and the public boss embedding indexed from field 46.  Private
        deck state is deliberately excluded.
        """
        with torch.autocast(
            device_type=global_feats.device.type,
            dtype=torch.bfloat16,
            enabled=False,
        ):
            gf = torch.nan_to_num(
                global_feats.float(), nan=0.0, posinf=0.0, neginf=0.0
            )
            boss_id = torch.round(gf[:, 46] * 30.0).long().clamp(0, 30)
            boss_context = torch.nan_to_num(
                self.boss_emb(boss_id).float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            blind_slot = gf[:, 11:14].argmax(dim=-1).float() / 2.0
            task_scalars = torch.stack(
                (
                    gf[:, 8],       # ante / 8
                    blind_slot,     # small=0, big=0.5, boss=1
                    gf[:, 14],      # log target chips
                    gf[:, 16],      # current / target progress
                    gf[:, 17],      # log remaining chips
                    gf[:, 18],      # hands left
                    gf[:, 19],      # discards left
                    gf[:, 28],      # dollars
                ),
                dim=-1,
            )
            return torch.cat((boss_context, task_scalars), dim=-1)

    def _task_hypernetwork_outputs(
        self, global_feats: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return generated (weights, bias, value vector) in fp32.

        Shapes are ``(B, ds, H)``, ``(B, H)`` and ``(B, H)``.  Keeping the
        generated parameters explicit makes diagnostics and privacy audits
        straightforward.
        """
        with torch.autocast(
            device_type=global_feats.device.type,
            dtype=torch.bfloat16,
            enabled=False,
        ):
            raw_task = self._task_hypernetwork_features(global_feats)
            task_code = F.gelu(
                self.task_hypernetwork_task_encoder(raw_task.float()).float()
            )
            generated = self.task_hypernetwork_hidden_gen(task_code).float()
            h = self.task_hypernetwork_dim
            b = generated.shape[0]
            ds = int(self.play_sub_proj.out_features)
            generated = generated.view(b, h, ds + 1)
            bias = generated[..., -1]
            weights = generated[..., :-1].transpose(1, 2)
            value = self.task_hypernetwork_value_gen(task_code).float()
            return weights, bias, value

    def _task_hypernetwork_residual(
        self,
        play_h: torch.Tensor,
        valid: torch.Tensor,
        global_feats: torch.Tensor,
    ) -> torch.Tensor:
        with torch.autocast(
            device_type=global_feats.device.type,
            dtype=torch.bfloat16,
            enabled=False,
        ):
            valid = valid.bool()
            clean_h = torch.where(
                valid.unsqueeze(-1),
                torch.nan_to_num(
                    play_h.float(), nan=0.0, posinf=0.0, neginf=0.0
                ),
                torch.zeros_like(play_h, dtype=torch.float32),
            )
            weights, bias, value = self._task_hypernetwork_outputs(global_feats)
            sigma = torch.einsum("bnd,bdh->bnh", clean_h, weights)
            sigma = F.gelu(sigma + bias.unsqueeze(1))
            residual = torch.einsum("bnh,bh->bn", sigma, value)
            return torch.nan_to_num(
                residual, nan=0.0, posinf=0.0, neginf=0.0
            ) * valid.to(dtype=residual.dtype)

    def _play_card_joker_graph_residual(
        self,
        play_h: torch.Tensor,
        ent: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """One candidate-specific message-passing hop over public Joker tokens.

        Each play subset issues one query against the twelve ordered Joker
        tokens.  The resulting Joker message is fused with the candidate and
        scored by a zero-initialized head.  Invalid candidates/Jokers and rows
        with no valid Joker are forced to an exact zero contribution.
        """
        valid_b = valid.to(dtype=torch.bool)
        if play_h.ndim != 3:
            raise ValueError(
                f"play_h must have shape (B,N,G), got {tuple(play_h.shape)}"
            )
        b, _, graph_dim = play_h.shape
        if graph_dim != self.play_card_joker_graph_dim:
            raise ValueError(
                f"play_h width {graph_dim} != play_card_joker_graph_dim "
                f"{self.play_card_joker_graph_dim}"
            )
        if valid_b.shape != play_h.shape[:2]:
            raise ValueError(
                f"candidate validity must be {(b, play_h.shape[1])}, got "
                f"{tuple(valid_b.shape)}"
            )

        with torch.autocast(
            device_type=play_h.device.type,
            dtype=torch.bfloat16,
            enabled=False,
        ):
            joker_tokens = ent[:, JOKER_SLICE]
            joker_zone_valid = tok_valid[:, JOKER_SLICE].to(dtype=torch.bool)
            joker_kind_valid = (
                tok_kind[:, JOKER_SLICE].long() == TOKEN_KIND_JOKER
            )
            joker_valid = joker_zone_valid & joker_kind_valid

            clean_h = torch.where(
                valid_b.unsqueeze(-1),
                torch.nan_to_num(
                    play_h.float(), nan=0.0, posinf=0.0, neginf=0.0
                ),
                torch.zeros_like(play_h, dtype=torch.float32),
            )
            clean_j = torch.where(
                joker_valid.unsqueeze(-1),
                torch.nan_to_num(
                    joker_tokens.float(), nan=0.0, posinf=0.0, neginf=0.0
                ),
                torch.zeros_like(joker_tokens, dtype=torch.float32),
            )
            nodes = self.play_card_joker_graph_node_norm(clean_j)
            nodes = nodes * joker_valid.to(dtype=nodes.dtype).unsqueeze(-1)

            queries = self.play_card_joker_graph_query(clean_h)
            keys = self.play_card_joker_graph_key(nodes)
            values = self.play_card_joker_graph_value(nodes)
            scores = torch.einsum("bng,bjg->bnj", queries, keys)
            scores = scores * (graph_dim**-0.5)
            scores = scores.masked_fill(
                ~joker_valid.unsqueeze(1), -1.0e4
            )
            weights = torch.softmax(scores.float(), dim=-1)
            weights = weights * joker_valid.to(dtype=weights.dtype).unsqueeze(1)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            message = torch.einsum("bnj,bjg->bng", weights, values)

            merged = F.gelu(
                self.play_card_joker_graph_merge(
                    torch.cat(
                        (clean_h, message, clean_h * message), dim=-1
                    )
                )
            )
            residual = self.play_card_joker_graph_score(merged).squeeze(-1)
            residual = torch.nan_to_num(
                residual, nan=0.0, posinf=0.0, neginf=0.0
            )
            has_joker = joker_valid.any(dim=1).to(dtype=residual.dtype)
            return residual * valid_b.to(dtype=residual.dtype) * has_joker.unsqueeze(1)

    @staticmethod
    def _make_pointer_head(d: int, out_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(2 * d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, out_dim),
        )

    @staticmethod
    def _subset_max_pool(
        card_p: torch.Tensor, sub_mem: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        """[v3.3] 逐子集取成员的逐维最大：`(B,10,ds)` + `(637,10)` + `(B,10)` → `(B,637,ds)`。

        用 **0 初始化**（不是 -inf）：某个子集若没有合法成员，这一项就是 0，不会把 -inf 带进
        logits。成员资格 = `sub_mem`（静态 637×10）∧ 该牌位合法（`tok_valid`）。
        只是 10 次逐槽位 `torch.where/maximum`（bf16，成本约等于现有 einsum 的 10 倍但仍在
        毫秒级）；**不引入任何新参数**，所以 `pool_max` 开关共用同一份 state_dict。
        """
        b, n_slots, ds = card_p.shape
        n_sub = int(sub_mem.shape[0])
        out = torch.zeros((b, n_sub, ds), dtype=card_p.dtype, device=card_p.device)
        for slot in range(n_slots):
            member = sub_mem[:, slot].to(torch.bool).view(1, n_sub, 1)
            alive = valid[:, slot].to(torch.bool).view(b, 1, 1)
            m = member & alive
            cand = card_p[:, slot, :].unsqueeze(1).expand(b, n_sub, ds)
            out = torch.where(m, torch.maximum(out, cand), out)
        return out

    @staticmethod
    def _normalized_subset_max_delta(
        card_p: torch.Tensor,
        mean_emb: torch.Tensor,
        sub_mem: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``LayerNorm(max - mean)`` over each multi-card subset.

        The mask is intersected with per-example card validity before the
        extremum is taken.  Invalid/NaN sentinels therefore cannot influence a
        real subset, empty and singleton subsets return exact zero, and the
        parameter-free LayerNorm puts the statistic on a stable scale before
        its two zero-initialized family gates are applied by :meth:`forward`.
        """
        if card_p.ndim != 3:
            raise ValueError(
                f"card_p must have shape (B,slots,D), got {tuple(card_p.shape)}"
            )
        b, n_slots, dim = card_p.shape
        n_sub = int(sub_mem.shape[0])
        if tuple(sub_mem.shape) != (n_sub, n_slots):
            raise ValueError(
                f"sub_mem must have shape ({n_sub},{n_slots}), got "
                f"{tuple(sub_mem.shape)}"
            )
        if tuple(valid.shape) != (b, n_slots):
            raise ValueError(
                f"valid must have shape ({b},{n_slots}), got {tuple(valid.shape)}"
            )
        if tuple(mean_emb.shape) != (b, n_sub, dim):
            raise ValueError(
                f"mean_emb must have shape ({b},{n_sub},{dim}), got "
                f"{tuple(mean_emb.shape)}"
            )

        valid_b = valid.to(dtype=torch.bool)
        member = sub_mem.to(dtype=torch.bool).unsqueeze(0) & valid_b.unsqueeze(1)
        count = member.sum(dim=-1)
        has_member = count > 0
        multi_member = count > 1

        clean_cards = torch.nan_to_num(
            card_p.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        clean_cards = torch.where(
            valid_b.unsqueeze(-1),
            clean_cards,
            torch.zeros_like(clean_cards),
        )
        max_emb = torch.full(
            (b, n_sub, dim),
            -float("inf"),
            dtype=torch.float32,
            device=card_p.device,
        )
        for slot in range(n_slots):
            slot_member = member[:, :, slot].unsqueeze(-1)
            card = clean_cards[:, slot, :].unsqueeze(1).expand(b, n_sub, dim)
            max_emb = torch.where(
                slot_member, torch.maximum(max_emb, card), max_emb
            )
        max_emb = torch.where(
            has_member.unsqueeze(-1), max_emb, torch.zeros_like(max_emb)
        )

        clean_mean = torch.nan_to_num(
            mean_emb.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        clean_mean = torch.where(
            has_member.unsqueeze(-1), clean_mean, torch.zeros_like(clean_mean)
        )
        delta = torch.where(
            multi_member.unsqueeze(-1),
            max_emb - clean_mean,
            torch.zeros_like(max_emb),
        )
        delta = F.layer_norm(delta, (dim,), eps=1e-5)
        return torch.where(
            multi_member.unsqueeze(-1), delta, torch.zeros_like(delta)
        )

    @staticmethod
    def _subset_pair_interaction(
        hand_win: torch.Tensor,
        a_proj: nn.Module,
        b_proj: nn.Module,
        sub_mem: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Low-rank bilinear interaction summed over each legal subset.

        ``hand_win`` is ``(B, 10, D)``, ``sub_mem`` is ``(637, 10)`` and
        ``valid`` is ``(B, 10)``.  Invalid card slots contribute zero to both
        projected sums, and empty subsets are clamped to a finite divisor.
        Returned values are scalar logits of shape ``(B, 637)``.
        """
        a = a_proj(hand_win)
        b = b_proj(hand_win)
        dtype = a.dtype
        valid_f = valid.to(dtype=dtype).unsqueeze(-1)
        mem_f = sub_mem.to(dtype=dtype)
        a = a * valid_f
        b = b * valid_f
        a_sum = torch.einsum("sn,bnk->bsk", mem_f, a)
        b_sum = torch.einsum("sn,bnk->bsk", mem_f, b)
        subset_count = mem_f.sum(dim=1).view(1, -1, 1).clamp_min(1.0)
        pair_mean = (a_sum * b_sum) / subset_count.square()
        return pair_mean.sum(dim=-1)

    @staticmethod
    def _subset_hypergraph_residual(
        hand_win: torch.Tensor,
        valid: torch.Tensor,
        action_valid: torch.Tensor,
        sub_mem: torch.Tensor,
        pair_slots: torch.Tensor,
        triple_slots: torch.Tensor,
        pair_incidence: torch.Tensor,
        triple_incidence: torch.Tensor,
        vertex_proj: nn.Module,
        pair_proj: nn.Module,
        triple_proj: nn.Module,
        unary_out: nn.Module,
        pair_out: nn.Module,
        triple_out: nn.Module,
    ) -> torch.Tensor:
        """Fixed one/two/three-card hypergraph action residual for play subsets.

        ``hand_win`` is ``(B, 10, D)``.  Shared state-conditioned encoders score
        the 10 vertices, 45 unordered pairs and 120 unordered triples.  Each of
        the 637 play actions receives the sum of the factors for hyperedges
        fully contained in that action, so a factor learned from frequent
        actions is shared with every other action containing the same cards.

        Invalid card slots are replaced before every encoder and zero-masked
        again after each scalar head.  Illegal candidate rows are explicitly
        zeroed, including the all-masked case, so even a learned output bias or
        NaN on an invalid slot cannot leak into a legal logit.
        """
        dtype = hand_win.dtype
        valid_b = valid.to(dtype=torch.bool)
        action_b = action_valid.to(dtype=torch.bool)

        vertex = vertex_proj(hand_win)
        vertex = torch.where(
            valid_b.unsqueeze(-1), vertex, torch.zeros_like(vertex)
        )

        # Order-1 hyperedges.
        unary_scores = unary_out(F.gelu(vertex)).squeeze(-1)
        unary_scores = torch.where(
            valid_b, unary_scores, torch.zeros_like(unary_scores)
        )

        # Order-2 hyperedges: symmetric sum and product form a card-order
        # invariant factor for each unordered slot pair.
        pair_i = pair_slots[:, 0]
        pair_j = pair_slots[:, 1]
        pair_u = vertex[:, pair_i, :]
        pair_v = vertex[:, pair_j, :]
        pair_features = torch.cat(
            (pair_u + pair_v, pair_u * pair_v), dim=-1
        )
        pair_scores = pair_out(F.gelu(pair_proj(pair_features))).squeeze(-1)
        pair_valid = valid_b[:, pair_i] & valid_b[:, pair_j]
        pair_scores = torch.where(
            pair_valid, pair_scores, torch.zeros_like(pair_scores)
        )

        # Order-3 hyperedges include symmetric sum, all pairwise products, and
        # the three-way product.  This is the contribution absent from both
        # per-card additive heads and the bilinear action-pool branch.
        triple_i = triple_slots[:, 0]
        triple_j = triple_slots[:, 1]
        triple_k = triple_slots[:, 2]
        triple_u = vertex[:, triple_i, :]
        triple_v = vertex[:, triple_j, :]
        triple_w = vertex[:, triple_k, :]
        triple_features = torch.cat(
            (
                triple_u + triple_v + triple_w,
                triple_u * triple_v + triple_u * triple_w + triple_v * triple_w,
                triple_u * triple_v * triple_w,
            ),
            dim=-1,
        )
        triple_scores = triple_out(
            F.gelu(triple_proj(triple_features))
        ).squeeze(-1)
        triple_valid = (
            valid_b[:, triple_i]
            & valid_b[:, triple_j]
            & valid_b[:, triple_k]
        )
        triple_scores = torch.where(
            triple_valid, triple_scores, torch.zeros_like(triple_scores)
        )

        unary_delta = torch.einsum(
            "sn,bn->bs", sub_mem.to(dtype=dtype), unary_scores
        )
        pair_delta = torch.einsum(
            "sp,bp->bs", pair_incidence.to(dtype=dtype), pair_scores
        )
        triple_delta = torch.einsum(
            "st,bt->bs", triple_incidence.to(dtype=dtype), triple_scores
        )
        residual = unary_delta + pair_delta + triple_delta
        return torch.where(action_b, residual, torch.zeros_like(residual))

    @staticmethod
    def _subset_attn(
        card_p: torch.Tensor,
        query: torch.Tensor,
        sub_mem: torch.Tensor,
        valid: torch.Tensor,
        *,
        q_proj: nn.Module | None = None,
        k_proj: nn.Module | None = None,
        v_proj: nn.Module | None = None,
        o_proj: nn.Module | None = None,
        slot_gate: torch.Tensor | None = None,
        temperature_log: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """[v3.3] 子集内单头掩码注意力：`(B,10,ds)` + `(B,637,ds)` + `(637,10)` + `(B,10)` → `(B,637,ds)`。

        query = 子集均值嵌入（`play_sub_emb` / `disc_sub_emb`），key/value = 该子集的成员牌嵌入。
        成员资格 = `sub_mem ∧ valid`；**没有合法成员的行权重全 0**（不会出 NaN）。
        softmax 在 fp32 里做（bf16 softmax 容易溢），结果再转回 bf16。
        """
        b, n_slots, ds = card_p.shape
        n_sub = int(query.shape[1])
        scale = float(ds) ** -0.5
        if temperature_log is not None:
            scale = scale * torch.exp(-temperature_log)
        q = q_proj(query) if q_proj is not None else query
        k = k_proj(card_p) if k_proj is not None else card_p
        v = v_proj(card_p) if v_proj is not None else card_p
        if slot_gate is not None:
            v = v * slot_gate.view(1, n_slots, 1).to(v.dtype)
        logits = torch.einsum("bsd,bnd->bsn", q, k) * scale  # (B,637,10)
        member = sub_mem.to(torch.bool).view(1, n_sub, n_slots) & valid.to(torch.bool).view(
            b, 1, n_slots
        )
        # 用 -1e4 而不是 -inf：整行都被遮住时 softmax 仍能算（后面再用 has 归零）
        logits = logits.masked_fill(~member, -1e4)
        w = torch.softmax(logits.float(), dim=-1)
        has = member.any(dim=-1, keepdim=True)
        w = torch.where(has, w, torch.zeros_like(w)).to(card_p.dtype)
        context = torch.einsum("bsn,bnd->bsd", w, v)
        return o_proj(context) if o_proj is not None else context

    @staticmethod
    def _candidate_context(
        candidates: torch.Tensor,
        queries: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Summarize legal candidates with K prototypes and retrieve per candidate."""
        # candidates: (B,N,ds), queries: (K,ds), valid: (B,N)
        scale = float(candidates.shape[-1]) ** -0.5
        assign_logits = torch.einsum("bnd,kd->bnk", candidates, queries) * scale
        assign_logits = assign_logits.masked_fill(~valid.unsqueeze(-1), -1e4)
        assign = torch.softmax(assign_logits.float(), dim=1)
        assign = assign * valid.float().unsqueeze(-1)
        assign = assign / assign.sum(dim=1, keepdim=True).clamp_min(1e-8)
        summaries = torch.einsum(
            "bnk,bnd->bkd", assign.to(candidates.dtype), candidates
        )
        read_logits = torch.einsum("bnd,bkd->bnk", candidates, summaries) * scale
        read = torch.softmax(read_logits.float(), dim=-1).to(candidates.dtype)
        return torch.einsum("bnk,bkd->bnd", read, summaries)

    def _candidate_isab_update(
        self,
        queries: torch.Tensor,
        sources: torch.Tensor,
        source_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One shared multihead-attention + FFN block for ISAB hops."""
        b, qn, dim = queries.shape
        sn = sources.shape[1]
        heads = self.candidate_isab_heads
        head_dim = self.candidate_isab_head_dim
        qn_h = self.candidate_isab_norm(queries)
        sn_h = self.candidate_isab_norm(sources)
        q = self.candidate_isab_q(qn_h).view(b, qn, heads, head_dim).transpose(1, 2)
        k = self.candidate_isab_k(sn_h).view(b, sn, heads, head_dim).transpose(1, 2)
        v = self.candidate_isab_v(sn_h).view(b, sn, heads, head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (head_dim**-0.5)
        if source_valid is not None:
            key_valid = source_valid[:, None, None, :]
            scores = scores.masked_fill(~key_valid, -1e4)
            weights = torch.softmax(scores.float(), dim=-1).to(v.dtype)
            weights = weights * key_valid.to(weights.dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        else:
            weights = torch.softmax(scores.float(), dim=-1).to(v.dtype)
        context = torch.matmul(weights, v)
        context = context.transpose(1, 2).contiguous().view(b, qn, dim)
        attended = queries + self.candidate_isab_o(context)
        hidden = F.gelu(self.candidate_isab_fc1(self.candidate_isab_ff_norm(attended)))
        return attended + self.candidate_isab_fc2(hidden)

    def _candidate_isab_residual(
        self,
        candidates: torch.Tensor,
        valid: torch.Tensor,
        head: nn.Module,
    ) -> torch.Tensor:
        """Two-hop inducing-point update and candidate read-back, zero at init."""
        inducing = self.candidate_isab_inducing_points.to(candidates.dtype)
        inducing = inducing.unsqueeze(0).expand(candidates.shape[0], -1, -1)
        updated = self._candidate_isab_update(inducing, candidates, valid)
        contextual = self._candidate_isab_update(candidates, updated, None)
        return head(contextual).squeeze(-1) * valid.to(contextual.dtype)

    def _play_slot_attention_residual(
        self,
        candidates: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Masked iterative Slot Attention residual for play candidates.

        Candidate vectors are purified before every projection, so NaN sentinels
        in invalid candidates cannot leak through a masked matmul.  Attention is
        normalized across slots (the defining Slot Attention competition), then
        slots are updated with a shared GRUCell.  A second cross-attention lets
        each legal candidate read the refined slots.  The scalar output layer is
        zero-initialized, which makes the branch function-preserving at startup.
        """
        b, n, dim = candidates.shape
        m = self.slot_attention_slots
        valid_bool = valid.to(dtype=torch.bool)
        if valid_bool.shape != (b, n):
            raise ValueError(
                f"slot attention valid mask must be {(b, n)}, got "
                f"{tuple(valid_bool.shape)}"
            )
        zero_candidates = torch.zeros(
            (b, n, dim), device=candidates.device, dtype=torch.float32
        )
        clean = torch.where(
            valid_bool.unsqueeze(-1), candidates.float(), zero_candidates
        )
        slots = self.play_slot_attention_init.float().unsqueeze(0).expand(b, -1, -1)
        has_any = valid_bool.any(dim=1, keepdim=True)
        scale = float(dim) ** -0.5

        for _ in range(self.slot_attention_iterations):
            candidates_norm = self.play_slot_attention_candidate_norm(clean)
            slot_query = self.play_slot_attention_q(
                self.play_slot_attention_slot_norm(slots)
            )
            candidate_key = self.play_slot_attention_k(candidates_norm)
            candidate_value = self.play_slot_attention_v(candidates_norm)
            logits = torch.einsum(
                "bnd,bmd->bnm", candidate_key, slot_query
            ) * scale
            # Slot Attention normalizes over the slot axis for each candidate.
            weights = torch.softmax(logits.float(), dim=-1)
            weights = torch.where(
                valid_bool.unsqueeze(-1),
                weights,
                torch.zeros_like(weights),
            )
            denom = (
                weights.sum(dim=1, keepdim=True)
                .transpose(1, 2)
                .clamp_min(1e-6)
            )
            updates = torch.einsum(
                "bnm,bnd->bmd", weights, candidate_value
            ) / denom
            updates = self.play_slot_attention_update_norm(updates)
            gru_out = self.play_slot_attention_gru(
                updates.reshape(b * m, dim),
                slots.reshape(b * m, dim),
            ).reshape(b, m, dim)
            slots = torch.where(has_any.unsqueeze(-1), gru_out, slots)

        candidate_query = self.play_slot_attention_read_q(
            self.play_slot_attention_candidate_norm(clean)
        )
        slot_key = self.play_slot_attention_read_k(
            self.play_slot_attention_slot_norm(slots)
        )
        slot_value = self.play_slot_attention_read_v(
            self.play_slot_attention_slot_norm(slots)
        )
        read_logits = torch.einsum(
            "bnd,bmd->bnm", candidate_query, slot_key
        ) * scale
        read_weights = torch.softmax(read_logits.float(), dim=-1)
        context = torch.einsum("bnm,bmd->bnd", read_weights, slot_value)
        residual = self.play_slot_attention_out(
            self.play_slot_attention_out_norm(context)
        ).squeeze(-1)
        return residual * valid_bool.to(dtype=residual.dtype)

    def _hindsight_goal_outputs(
        self,
        play_h: torch.Tensor,
        cls: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return goal-conditioned Q/V logits and the current-goal residual."""
        if self.hindsight_goal_dim <= 0:
            raise RuntimeError("hindsight goal branch is disabled")
        valid_b = valid.to(dtype=torch.bool)
        if valid_b.shape != play_h.shape[:2]:
            raise ValueError(
                f"hindsight goal validity must be {tuple(play_h.shape[:2])}, "
                f"got {tuple(valid_b.shape)}"
            )
        b, n_candidates, ds = play_h.shape
        with torch.autocast(
            device_type=play_h.device.type,
            dtype=torch.bfloat16,
            enabled=False,
        ):
            clean_h = torch.where(
                valid_b.unsqueeze(-1),
                torch.nan_to_num(
                    play_h.float(), nan=0.0, posinf=0.0, neginf=0.0
                ),
                torch.zeros_like(play_h, dtype=torch.float32),
            )
            clean_cls = torch.nan_to_num(
                cls.float(), nan=0.0, posinf=0.0, neginf=0.0
            )
            cls_context = torch.nan_to_num(
                self.play_cls_proj(clean_cls).float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            goal = self.hindsight_goal_embedding.weight.float()
            state_emb = goal.unsqueeze(0).expand(b, -1, -1)
            state_features = torch.cat(
                (cls_context.unsqueeze(1).expand(-1, 3, -1), state_emb),
                dim=-1,
            )
            state_value = self.hindsight_goal_value_head(
                state_features.reshape(b * 3, ds + 16)
            ).reshape(b, 3)

            action_cls = cls_context.unsqueeze(1).unsqueeze(2).expand(
                b, n_candidates, 3, ds
            )
            action_state = clean_h.unsqueeze(2).expand(-1, -1, 3, -1)
            action_goal = goal.view(1, 1, 3, 16).expand(
                b, n_candidates, -1, -1
            )
            action_features = torch.cat(
                (action_state, action_cls, action_goal), dim=-1
            )
            action_value = self.hindsight_goal_action_head(
                action_features.reshape(b * n_candidates * 3, 2 * ds + 16)
            ).reshape(b, n_candidates, 3)
            action_value = torch.nan_to_num(
                action_value, nan=0.0, posinf=0.0, neginf=0.0
            )
            state_value = torch.nan_to_num(
                state_value, nan=0.0, posinf=0.0, neginf=0.0
            )

            advantage = action_value - state_value.unsqueeze(1)
            valid_f = valid_b.float()
            advantage_mean = (
                (advantage * valid_f.unsqueeze(-1)).sum(dim=1, keepdim=True)
                / valid_f.sum(dim=1, keepdim=True).clamp_min(1.0).unsqueeze(-1)
            )
            centered = (advantage - advantage_mean) * valid_f.unsqueeze(-1)
            gates = torch.tanh(self.hindsight_goal_gate.float()).view(1, 1, 3)
            residual = (centered[..., 0] * gates[..., 0]).to(play_h.dtype)
        return action_value, state_value, residual

    def _play_recurrent_refine_residual(
        self,
        play_h: torch.Tensor,
        cls_context: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Apply one weight-tied transition three times to play candidates.

        The transition never attends between individual candidates.  Each
        candidate sees only its current state, the masked global mean of all
        legal candidate states, and the public projected CLS context.  The same
        fusion/GRU parameters are reused at all three steps, so recurrent depth
        grows without adding per-step parameters.  Invalid candidates are
        zeroed before every reduction and never enter the global mean; the final
        scalar head is zero-initialized for exact parent-function preservation.
        """
        valid_bool = valid.to(dtype=torch.bool)
        b, n_candidates, input_dim = play_h.shape
        refine_dim = self.play_recurrent_refine_dim
        if valid_bool.shape != (b, n_candidates):
            raise ValueError(
                f"recurrent refine mask must be {(b, n_candidates)}, got "
                f"{tuple(valid_bool.shape)}"
            )
        if cls_context.shape != (b, input_dim):
            raise ValueError(
                f"recurrent refine context must be {(b, input_dim)}, got "
                f"{tuple(cls_context.shape)}"
            )

        with torch.autocast(device_type=play_h.device.type, enabled=False):
            clean_h = torch.nan_to_num(
                play_h.float(), nan=0.0, posinf=0.0, neginf=0.0
            )
            valid_f = valid_bool.to(dtype=torch.float32)
            context = torch.nan_to_num(
                cls_context.float(), nan=0.0, posinf=0.0, neginf=0.0
            )
            context_h = F.gelu(self.play_recurrent_refine_cls_proj(context))
            z0 = F.gelu(
                self.play_recurrent_refine_input_proj(
                    torch.where(
                        valid_bool.unsqueeze(-1),
                        clean_h,
                        torch.zeros_like(clean_h),
                    )
                )
            )
            z0 = torch.where(
                valid_bool.unsqueeze(-1), z0, torch.zeros_like(z0)
            )
            z = z0
            denom = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)

            # Three applications share exactly the same fuse/GRU parameters.
            for _ in range(3):
                z_norm = self.play_recurrent_refine_state_norm(z)
                z_norm = torch.where(
                    valid_bool.unsqueeze(-1),
                    z_norm,
                    torch.zeros_like(z_norm),
                )
                global_mean = (
                    (z_norm * valid_f.unsqueeze(-1)).sum(dim=1, keepdim=True)
                    / denom.unsqueeze(-1)
                ).squeeze(1)
                global_context = self.play_recurrent_refine_context_norm(
                    torch.cat((global_mean, context_h), dim=-1)
                )
                fused = F.gelu(
                    self.play_recurrent_refine_fuse(
                        torch.cat(
                            (
                                z_norm,
                                global_context.unsqueeze(1).expand(
                                    -1, n_candidates, -1
                                ),
                            ),
                            dim=-1,
                        )
                    )
                )
                updated = self.play_recurrent_refine_gru(
                    fused.reshape(b * n_candidates, refine_dim),
                    z.reshape(b * n_candidates, refine_dim),
                ).reshape(b, n_candidates, refine_dim)
                z = torch.where(
                    valid_bool.unsqueeze(-1), updated, torch.zeros_like(updated)
                )

            features = torch.cat((z, z0, z - z0), dim=-1)
            residual = self.play_recurrent_refine_out(features).squeeze(-1)
            residual = torch.nan_to_num(
                residual, nan=0.0, posinf=0.0, neginf=0.0
            )
            return residual * valid_f

    @staticmethod
    def _top_candidate_context(
        candidates: torch.Tensor,
        scores: torch.Tensor,
        valid: torch.Tensor,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k = min(int(top_k), candidates.shape[1])
        indices = scores.masked_fill(~valid, -1e9).topk(k, dim=1).indices
        selected_valid = torch.gather(valid, 1, indices)
        gather_index = indices.unsqueeze(-1).expand(-1, -1, candidates.shape[-1])
        selected = torch.gather(candidates, 1, gather_index)
        logits = torch.einsum("bkd,bjd->bkj", selected, selected)
        logits = logits * (float(candidates.shape[-1]) ** -0.5)
        logits = logits.masked_fill(~selected_valid.unsqueeze(1), -1e4)
        attention = torch.softmax(logits.float(), dim=-1).to(candidates.dtype)
        context = torch.einsum("bkj,bjd->bkd", attention, selected)
        return context, indices, selected_valid

    @staticmethod
    def _pairwise_difference_residual(
        candidates: torch.Tensor,
        scores: torch.Tensor,
        valid: torch.Tensor,
        top_k: int,
        pair_encoder: nn.Module,
        out_head: nn.Module,
    ) -> torch.Tensor:
        """Score directed pairs among top-K legal candidates.

        Top-K selection uses the current masked scores and is deliberately
        detached.  Pair residuals are scattered back only to the selected legal
        candidates; invalid and unselected positions remain exact zero.
        """
        k = min(int(top_k), int(candidates.shape[1]))
        if k < 2:
            return torch.zeros_like(scores)
        indices = scores.masked_fill(~valid, -1e9).topk(k, dim=1).indices
        selected_valid = torch.gather(valid, 1, indices)
        gather_index = indices.unsqueeze(-1).expand(
            -1, -1, candidates.shape[-1]
        )
        selected = torch.gather(candidates, 1, gather_index)
        selected = selected * selected_valid.unsqueeze(-1).to(selected.dtype)
        left = selected.unsqueeze(2).expand(-1, -1, k, -1)
        right = selected.unsqueeze(1).expand(-1, k, -1, -1)
        pair_input = torch.cat((left, right, left - right), dim=-1)
        pair_scores = out_head(pair_encoder(pair_input)).squeeze(-1)
        pair_valid = selected_valid.unsqueeze(1)
        pair_scores = pair_scores * pair_valid.to(pair_scores.dtype)
        denom = (
            pair_valid.to(pair_scores.dtype)
            .sum(dim=2, keepdim=True)
            .clamp_min(1.0)
        )
        delta = pair_scores.sum(dim=2, keepdim=True) / denom
        delta = delta.squeeze(-1) * selected_valid.to(delta.dtype)
        residual = scores.new_zeros(scores.shape)
        residual.scatter_(1, indices, delta.to(residual.dtype))
        return residual

    def _init_weights(self) -> None:
        # Small orthogonal / near-zero init on policy output layers keeps initial entropy high.
        for mod in (
            self.play_out,
            self.disc_out,
            self.meta_head[-1],
            self.target_ctrl_head[-1],
            self.buy_shop_head[-1],
            self.voucher_head[-1],
            self.booster_head[-1],
            self.pack_head[-1],
            self.sell_joker_head[-1],
            self.consumable_head[-1],
            self.target_card_head[-1],
            self.swap_joker_head[-1],
            self.swap_hand_head[-1],
        ):
            nn.init.orthogonal_(mod.weight, gain=0.01)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

        # Conservative negative prior on free-move actions (SwapJoker, SwapHand, SortHand) so
        # rarely-visited ordering heads don't outrank NextRound when BuyCard pushes NextRound down;
        # PPO remains 100% free to raise them whenever Joker/Hand ordering increases win rate.
        with torch.no_grad():
            self.swap_joker_head[-1].bias.fill_(-2.0)
            self.swap_hand_head[-1].bias.fill_(-2.0)
            self.meta_head[-1].bias[7:9].fill_(-2.0)

        # [v2] future-readout 修正量零初始化 → 初始不改变任何候选分数（与 v1 行为一致）。
        for fut in (self.future_play[-1], self.future_disc[-1]):
            nn.init.zeros_(fut.weight)
            nn.init.zeros_(fut.bias)
        # [v3] 逐动作价值头（12 步后价值读数）：小初始化即可（不做 0 初始化，否则梯度均匀）
        for head in (
            self.fut_meta, self.fut_target_ctrl, self.fut_buy_shop, self.fut_voucher,
            self.fut_booster, self.fut_pack, self.fut_sell_joker, self.fut_consumable,
            self.fut_target_card, self.fut_swap_joker, self.fut_swap_hand,
        ):
            nn.init.orthogonal_(head[-1].weight, gain=0.01)
            if head[-1].bias is not None:
                nn.init.zeros_(head[-1].bias)

        # [v2.1] 辅助头最后层小初始化 + 偏置按两个标签的先验（整局 ~5% / 盲注 ~90%）。
        aux_last = self.aux_head[-1]
        nn.init.orthogonal_(aux_last.weight, gain=0.01)
        with torch.no_grad():
            aux_last.bias[0] = -3.0  # 整局赢 ≈ 5%
            aux_last.bias[1] = 2.2  # 盲注通过 ≈ 90%
            aux_last.bias[2] = 0.4  # 12 步后的钱 ≈ $10（dollars/25）

        # Initialize HL-Gauss critic output heads centered at target=0.0 so E[V_init] ≈ 0.0
        # instead of uniform midpoint (~+3.85), avoiding artificial negative terminal TD errors.
        zero_probs = self.hl_gauss_probs(torch.zeros(1)).squeeze(0)
        init_bias = torch.log(zero_probs.clamp(min=1e-6))
        for v_head in (self.v_tac_head[-1], self.v_mac_head[-1]):
            nn.init.orthogonal_(v_head.weight, gain=0.01)
            with torch.no_grad():
                v_head.bias.copy_(init_bias)

    def _build_structural_bias(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Build static `(1, H, 55, 55)` relative-position bias for ordered Hand and Joker zones."""
        h = self.cfg.n_heads
        bias = torch.zeros((1, h, MAX_TOKENS + 1, MAX_TOKENS + 1), device=device, dtype=dtype)
        # Hand tokens sit at sequence positions 1..17
        h_idx = torch.arange(16, device=device)
        h_rel = (h_idx[:, None] - h_idx[None, :]) + 15  # 0..30
        bias[0, :, 1:17, 1:17] = self.hand_rel_bias[:, h_rel].to(dtype)
        # Joker tokens sit at sequence positions 17..29
        j_idx = torch.arange(12, device=device)
        j_rel = (j_idx[:, None] - j_idx[None, :]) + 11  # 0..22
        bias[0, :, 17:29, 17:29] = self.joker_rel_bias[:, j_rel].to(dtype)
        return bias

    def _mixture_of_depths_gate(
        self,
        layer_index: int,
        x: torch.Tensor,
        sequence_valid: torch.Tensor,
        skip_counts: torch.Tensor,
        phase_route: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a straight-through skip gate and its discrete local mask.

        ``gate`` is zero for every token at initialization.  A hard skip is
        allowed only when the router delta is strictly positive, the token is
        live, and it has not exhausted ``mod_max_skips``.  The local top-K
        cap limits how many tokens may skip this layer; ties at zero never
        skip anything.  The straight-through form supplies sigmoid gradients
        without changing the exact zero forward value.
        """
        valid = sequence_valid.to(dtype=torch.bool)
        b, s = valid.shape
        router = self.mod_routers[layer_index]
        safe_x = x.float().masked_fill(~valid.unsqueeze(-1), 0.0)
        delta = router(safe_x).squeeze(-1)
        eligible = valid & (skip_counts < self.mod_max_skips)
        if phase_route is not None:
            eligible = eligible & (phase_route >= 0).unsqueeze(1)

        # The top-K width is static (derived only from sequence length and the
        # configured capacity), so compile does not specialize on batch data.
        k = max(1, min(s, int(self.mod_capacity * s)))
        scores = delta.masked_fill(~eligible, -1.0e4)
        top_values, top_indices = torch.topk(scores, k=k, dim=1)
        picked = (top_values > 0.0) & torch.gather(eligible, 1, top_indices)
        hard_skip = torch.zeros((b, s), dtype=torch.bool, device=x.device)
        hard_skip.scatter_(1, top_indices, picked)

        soft_skip = torch.sigmoid(delta)
        straight_through = hard_skip.float() + soft_skip - soft_skip.detach()
        gate = straight_through * eligible.float()
        return gate, hard_skip

    def _phase_film_route(self, phase_onehot: torch.Tensor) -> torch.Tensor:
        """Map seven observed phase one-hots to active FiLM routes.

        Raw order is BlindSelect, SelectingHand, RoundEval, Shop, PackOpening,
        GameOver, TargetSelect.  Four-route mode merges TargetSelect into the
        tactical SelectingHand route; five-route mode gives it a dedicated
        route.  Automatic/terminal phases map to -1 and are left untouched.
        """
        raw = phase_onehot.argmax(dim=-1).long()
        if self.cfg.phase_film_routes == 5:
            lut = (0, 1, -1, 2, 3, -1, 4)
        elif self.cfg.phase_film_routes == 4:
            lut = (0, 1, -1, 2, 3, -1, 1)
        else:
            raise ValueError("phase FiLM is not enabled")
        route_lut = torch.tensor(lut, device=phase_onehot.device, dtype=torch.long)
        return route_lut[raw]

    @staticmethod
    def _phase_action_route(phase_onehot: torch.Tensor) -> torch.Tensor:
        """Map seven phases to five actionable structural routes."""
        raw = phase_onehot.argmax(dim=-1).long()
        # Blind, Hand, RoundEval, Shop, PackOpening, GameOver, TargetSelect.
        lut = (0, 1, -1, 2, 3, -1, 4)
        route_lut = torch.tensor(lut, device=phase_onehot.device, dtype=torch.long)
        return route_lut[raw]

    def _phase_head_lora_delta(
        self,
        key: str,
        hidden: torch.Tensor,
        route_id: int,
        phase_route: torch.Tensor,
    ) -> torch.Tensor:
        """Return a masked low-rank delta for one final policy head."""
        adapter_a = self.phase_head_lora_A[key]
        adapter_b = self.phase_head_lora_B[key]
        delta = self.phase_head_lora_scale * (
            (hidden @ adapter_a.t()) @ adapter_b.t()
        )
        active = (phase_route == route_id).to(delta.dtype)
        while active.ndim < delta.ndim:
            active = active.unsqueeze(-1)
        return delta * active

    def _apply_phase_logit_residual(
        self,
        raw_logits: torch.Tensor,
        cls: torch.Tensor,
        phase_onehot: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.phase_logit_residual_proj(cls).float()
        route = self._phase_action_route(phase_onehot)
        route_deltas = [{
            "delta": raw_logits.new_zeros(raw_logits.shape),
            "used": set(),
        } for _ in range(5)]

        def add(route_id: int, start: int, end: int, head_name: str) -> None:
            if head_name in route_deltas[route_id]["used"]:
                raise RuntimeError(f"duplicate phase residual head: {head_name}")
            route_deltas[route_id]["used"].add(head_name)
            route_deltas[route_id]["delta"][:, start:end] = (
                self.phase_logit_residual_heads[head_name](hidden)
                .to(raw_logits.dtype)
            )

        # Action offsets shared by the base head ordering.
        # 0 play, 637 disc, 1274 meta, 1283 buy, 1289 buy-and-use,
        # 1295 voucher, 1299 booster, 1303 pack, 1309 sell joker,
        # 1321 sell consumable, 1327 use consumable, 1333 swap joker,
        # 1344 swap hand, 1359 target card, 1375 target control.
        add(0, 1274, 1283, "r0_meta")
        add(1, 0, 637, "r1_play")
        add(1, 637, 1274, "r1_disc")
        add(1, 1274, 1283, "r1_meta")
        add(1, 1333, 1344, "r1_swap_joker")
        add(1, 1344, 1359, "r1_swap_hand")
        add(2, 1274, 1283, "r2_meta")
        add(2, 1283, 1289, "r2_buy")
        add(2, 1289, 1295, "r2_buy_use")
        add(2, 1295, 1299, "r2_voucher")
        add(2, 1299, 1303, "r2_booster")
        add(2, 1309, 1321, "r2_sell_joker")
        add(2, 1321, 1327, "r2_sell_cons")
        add(2, 1327, 1333, "r2_use_cons")
        add(3, 1303, 1309, "r3_pack")
        add(3, 1375, 1377, "r3_target_ctrl")
        add(3, 1274, 1283, "r3_meta")
        add(4, 1359, 1375, "r4_target_card")
        add(4, 1375, 1377, "r4_target_ctrl")
        add(4, 1274, 1283, "r4_meta")

        selected = raw_logits.new_zeros(raw_logits.shape)
        for route_id, packed in enumerate(route_deltas):
            selected = torch.where(
                (route == route_id).unsqueeze(1), packed["delta"], selected
            )
        return raw_logits + selected

    def _apply_phase_critic_residual(
        self,
        v_tac_logits: torch.Tensor,
        v_mac_logits: torch.Tensor,
        critic_hidden: torch.Tensor,
        phase_onehot: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add phase-specific zero-initialized deltas to both HL-Gauss critics."""
        hidden = self.phase_critic_residual_proj(critic_hidden)
        route = self._phase_action_route(phase_onehot)
        tac_delta = torch.zeros_like(v_tac_logits)
        mac_delta = torch.zeros_like(v_mac_logits)
        for route_id in range(5):
            active = (route == route_id).unsqueeze(-1)
            tac_delta = torch.where(
                active,
                self.phase_critic_residual_tac[route_id](hidden).to(v_tac_logits.dtype),
                tac_delta,
            )
            mac_delta = torch.where(
                active,
                self.phase_critic_residual_mac[route_id](hidden).to(v_mac_logits.dtype),
                mac_delta,
            )
        return v_tac_logits + tac_delta, v_mac_logits + mac_delta

    def _hyper_connection_block_input(
        self,
        layer_index: int,
        main: torch.Tensor,
        side_states: torch.Tensor,
    ) -> torch.Tensor:
        """Blend bounded auxiliary residual streams into one block input."""
        result = main
        if layer_index <= 0:
            return result
        coefficients = torch.tanh(
            self.hyper_connection_input_mix_raw[layer_index - 1].float()
        ).to(dtype=main.dtype)
        for stream_index in range(self.hyper_connection_side_streams):
            result = result + (
                coefficients[stream_index]
                * side_states[:, :, stream_index, :]
            )
        return result

    def _hyper_connection_stream_update(
        self,
        layer_index: int,
        block_input: torch.Tensor,
        main_output: torch.Tensor,
        side_states: torch.Tensor,
    ) -> torch.Tensor:
        """Inject the block residual, then mix side streams conservatively.

        The side-only mixer is

        ``R(alpha) = (1-alpha) I + alpha (11^T / m)``

        with ``alpha=tanh(raw)``.  Every row and column of ``R`` sums to one
        for all alpha, and alpha=0 at initialization gives exact identity.
        Residual injections are zero at startup, so side streams cannot alter
        the parent policy before optimization.
        """
        residual = main_output - block_input
        injection = torch.tanh(
            self.hyper_connection_inject_raw[layer_index].float()
        ).to(dtype=side_states.dtype).view(
            1, 1, self.hyper_connection_side_streams, 1
        )
        injected = side_states + residual.unsqueeze(2) * injection
        alpha = torch.tanh(
            self.hyper_connection_side_mix_raw[layer_index].float()
        ).to(dtype=side_states.dtype)
        if self.hyper_connection_side_streams == 1:
            return injected
        stream_mean = injected.mean(dim=2, keepdim=True)
        return (1.0 - alpha) * injected + alpha * stream_mean

    def _hyper_connection_output(
        self, main: torch.Tensor, side_states: torch.Tensor
    ) -> torch.Tensor:
        """Read the final main stream plus bounded auxiliary streams."""
        coefficients = torch.tanh(
            self.hyper_connection_output_mix_raw.float()
        ).to(dtype=main.dtype)
        result = main
        for stream_index in range(self.hyper_connection_side_streams):
            result = result + (
                coefficients[stream_index]
                * side_states[:, :, stream_index, :]
            )
        return result

    def _raw_entity_pma_context(
        self, raw_entities: torch.Tensor, tok_valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Masked single-query PMA over pre-Transformer raw entity tokens."""
        raw_ent = raw_entities.float()
        valid = tok_valid.to(dtype=torch.bool)
        query = self.raw_entity_pma_query.float()
        scores = torch.einsum("btd,d->bt", raw_ent, query) * (
            float(raw_ent.shape[-1]) ** -0.5
        )
        scores = scores.masked_fill(~valid, -1e4)
        weights = torch.softmax(scores, dim=-1)
        weights = weights * valid.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        context = torch.einsum("bt,btd->bd", weights, raw_ent)
        return context, weights

    def _raw_entity_pma_skip(
        self, raw_entities: torch.Tensor, tok_valid: torch.Tensor
    ) -> torch.Tensor:
        context, _ = self._raw_entity_pma_context(raw_entities, tok_valid)
        skip = self.raw_entity_pma_up(F.gelu(self.raw_entity_pma_down(context)))
        valid = tok_valid.to(dtype=torch.bool)
        return skip * valid.any(dim=-1, keepdim=True).float()

    @staticmethod
    def _cross_layer_memory_attend(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Finite masked single-head attention used by both memory valves."""
        valid = key_valid.to(dtype=torch.bool)
        scores = torch.matmul(query, key.transpose(1, 2)) * (
            float(query.shape[-1]) ** -0.5
        )
        scores = scores.masked_fill(~valid.unsqueeze(1), -1e4)
        weights = torch.softmax(scores, dim=-1) * valid.float().unsqueeze(1)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return torch.matmul(weights, value), weights

    def _cross_layer_memory_step(
        self,
        x: torch.Tensor,
        valid_seq: torch.Tensor,
        memory: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update a four-slot memory and read it back into live tokens.

        The memory retention valve blends the previous slot state with the
        observation read from the current block.  The token write-back is a
        separate zero-initialized projection, so enabling this branch is exactly
        the parent function until that projection learns a non-zero update.
        """
        valid = valid_seq.to(device=x.device, dtype=torch.bool)
        active = valid.any(dim=1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            live_x = x.float().masked_fill(~valid.unsqueeze(-1), 0.0)
            token_state = F.linear(
                live_x, self.cross_layer_memory_token_proj.weight.float()
            )
            old_memory = memory.float()
            obs_query = F.linear(
                old_memory, self.cross_layer_memory_obs_query.weight.float()
            )
            obs_key = F.linear(
                token_state, self.cross_layer_memory_obs_key.weight.float()
            )
            obs_value = F.linear(
                token_state, self.cross_layer_memory_obs_value.weight.float()
            )
            observation, _ = self._cross_layer_memory_attend(
                obs_query, obs_key, obs_value, valid
            )
            valve_input = torch.cat([old_memory, observation], dim=-1)
            retain = torch.sigmoid(
                F.linear(
                    valve_input,
                    self.cross_layer_memory_valve.weight.float(),
                    self.cross_layer_memory_valve.bias.float(),
                )
            )
            blended = retain * old_memory + (1.0 - retain) * observation
            new_memory = torch.where(active[:, None, None], blended, old_memory)

            read_key = F.linear(
                new_memory, self.cross_layer_memory_read_key.weight.float()
            )
            read_value = F.linear(
                new_memory, self.cross_layer_memory_read_value.weight.float()
            )
            memory_valid = torch.ones(
                (x.shape[0], self.cross_layer_memory_slots),
                device=x.device,
                dtype=torch.bool,
            )
            read, _ = self._cross_layer_memory_attend(
                token_state, read_key, read_value, memory_valid
            )
            delta = F.linear(
                read,
                self.cross_layer_memory_read_out.weight.float(),
                self.cross_layer_memory_read_out.bias.float(),
            )
            delta = delta * valid.unsqueeze(-1).float()
            delta = delta * active[:, None, None].float()
        return new_memory, delta.to(dtype=x.dtype)

    def _option_critic_control(
        self,
        cls_fp32: torch.Tensor,
        option_id: torch.Tensor | None,
        *,
        option_force_id: bool,
        option_sample: bool,
        manage_options: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Select/carry a persistent option and return its zero-init CLS delta.

        ``manage_options=False`` is the compatibility path used by callers that
        do not pass option state.  It deterministically applies option zero so a
        trained controller still has a defined, repeatable function without
        silently sampling inside search/live code.  Rollout, PPO and both eval
        paths pass ``manage_options=True`` and carry the returned option id.
        """
        b = int(cls_fp32.shape[0])
        k = self.option_critic_options
        base = torch.nan_to_num(
            cls_fp32.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        router_logits = self.option_critic_router(base).float()
        term_logits = self.option_critic_termination(base).squeeze(-1).float()
        zeros_sel = torch.zeros((b,), dtype=torch.bool, device=base.device)
        zeros_term = zeros_sel.clone()

        if not manage_options:
            selected = torch.zeros((b,), dtype=torch.long, device=base.device)
        else:
            if option_id is None:
                carried = torch.full(
                    (b,), -1, dtype=torch.long, device=base.device
                )
            else:
                carried = option_id.to(device=base.device, dtype=torch.long)
                if tuple(carried.shape) != (b,):
                    raise ValueError(
                        f"option_id must have shape {(b,)}, got "
                        f"{tuple(carried.shape)}"
                    )
                if bool(((carried < -1) | (carried >= k)).any()):
                    raise ValueError(
                        f"option_id entries must be in [-1, {k - 1}]"
                    )
            is_reset = carried < 0
            if option_force_id:
                if bool(is_reset.any()):
                    raise ValueError(
                        "option_force_id=True requires a valid carried option"
                    )
                selected = carried
                zeros_term = torch.zeros_like(zeros_term)
            else:
                router_probs = F.softmax(router_logits, dim=-1)
                if option_sample:
                    routed = torch.multinomial(router_probs, 1).squeeze(-1)
                    terminate = torch.rand_like(term_logits) < torch.sigmoid(
                        term_logits
                    )
                else:
                    routed = router_logits.argmax(dim=-1)
                    terminate = term_logits > 0.0
                terminate = terminate & (~is_reset)
                selected = torch.where(
                    is_reset | terminate,
                    routed,
                    carried.clamp(0, k - 1),
                )
                zeros_sel = is_reset | terminate
                zeros_term = terminate

        delta = self.option_critic_out(
            self.option_critic_embedding[selected.clamp(0, k - 1)]
        ).float()
        return (
            delta,
            router_logits,
            term_logits,
            selected,
            zeros_sel,
            zeros_term,
        )

    def _temporal_memory_step(
        self,
        cls_fp32: torch.Tensor,
        temporal_memory: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance the per-environment GRU memory once using public CLS."""
        b = cls_fp32.shape[0]
        h = self.temporal_memory_dim
        if temporal_memory is None:
            memory = cls_fp32.new_zeros((b, h))
        else:
            if tuple(temporal_memory.shape) != (b, h):
                raise ValueError(
                    "temporal_memory must have shape "
                    f"({b}, {h}), got {tuple(temporal_memory.shape)}"
                )
            memory = temporal_memory.to(device=cls_fp32.device, dtype=torch.float32)
            # A malformed caller must not poison every later timestep with NaN.
            memory = torch.where(
                torch.isfinite(memory), memory, torch.zeros_like(memory)
            )
        observed = self.temporal_memory_encoder(cls_fp32.float())
        memory_next = self.temporal_memory_gru(observed, memory)
        delta = self.temporal_memory_out(torch.tanh(memory_next))
        return memory_next, delta

    def _selective_ssm_memory_step(
        self,
        cls_fp32: torch.Tensor,
        state_prev: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one input-dependent diagonal selective state-space step.

        The recurrence is intentionally one truncated step.  Rollout carries
        the returned state per environment, while PPO recomputes the current
        transition from the stored pre-step state with current parameters.
        """
        if self.selective_ssm_memory_dim <= 0:
            raise RuntimeError("selective SSM memory is disabled")
        b = cls_fp32.shape[0]
        h = self.selective_ssm_memory_dim
        if state_prev is None:
            state = cls_fp32.new_zeros((b, h))
        else:
            if tuple(state_prev.shape) != (b, h):
                raise ValueError(
                    "selective_ssm_state must have shape "
                    f"({b}, {h}), got {tuple(state_prev.shape)}"
                )
            state = state_prev.to(device=cls_fp32.device, dtype=torch.float32)
            state = torch.where(
                torch.isfinite(state), state, torch.zeros_like(state)
            )
        x = torch.nan_to_num(
            cls_fp32.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        with torch.autocast(device_type=x.device.type, enabled=False):
            u = torch.tanh(self.selective_ssm_input(x)).float()
            delta = F.softplus(self.selective_ssm_delta(x).float()) + 1.0e-4
            decay = torch.exp(
                -delta * torch.exp(self.selective_ssm_a_log.float()).unsqueeze(0)
            )
            b_gate = torch.tanh(self.selective_ssm_b(x).float())
            c_gate = torch.tanh(self.selective_ssm_c(x).float())
            state_next = decay * state + b_gate * u
            readout = c_gate * state_next
            output_delta = self.selective_ssm_out(torch.tanh(readout)).float()
        state_next = torch.nan_to_num(
            state_next, nan=0.0, posinf=0.0, neginf=0.0
        )
        output_delta = torch.nan_to_num(
            output_delta, nan=0.0, posinf=0.0, neginf=0.0
        )
        return state_next, output_delta

    def _local_trajectory_step(
        self,
        cls_fp32: torch.Tensor,
        current_phase_onehot: torch.Tensor,
        prev_cls: torch.Tensor | None,
        prev_actions: torch.Tensor | None,
        prev_rewards: torch.Tensor | None,
        prev_phases: torch.Tensor | None,
        prev_valid: torch.Tensor | None,
    ) -> torch.Tensor:
        """Read a causal local history window and return a zero-init CLS delta.

        The current state is the final token in the window.  Previous tokens
        are completed public decisions supplied by rollout/PPO/evaluation.
        No private feature or critic output enters the memory.
        """
        if self.local_trajectory_dim <= 0:
            raise RuntimeError("local trajectory transformer is disabled")
        b = int(cls_fp32.shape[0])
        hist = self.local_trajectory_window - 1
        parts = (
            prev_cls,
            prev_actions,
            prev_rewards,
            prev_phases,
            prev_valid,
        )
        if any(part is None for part in parts):
            raise ValueError(
                "local trajectory requires prev_cls, prev_actions, "
                "prev_rewards, prev_phases and prev_valid"
            )
        assert prev_cls is not None
        assert prev_actions is not None
        assert prev_rewards is not None
        assert prev_phases is not None
        assert prev_valid is not None
        if tuple(prev_cls.shape) != (b, hist, cls_fp32.shape[-1]):
            raise ValueError(
                f"local trajectory prev_cls must have shape "
                f"{(b, hist, cls_fp32.shape[-1])}, got {tuple(prev_cls.shape)}"
            )
        if tuple(prev_actions.shape) != (b, hist) or tuple(prev_rewards.shape) != (b, hist):
            raise ValueError("local trajectory action/reward history shape mismatch")
        if tuple(prev_phases.shape) != (b, hist) or tuple(prev_valid.shape) != (b, hist):
            raise ValueError("local trajectory phase/valid history shape mismatch")

        device = cls_fp32.device
        base_cls = torch.nan_to_num(
            cls_fp32.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        valid = prev_valid.to(device=device, dtype=torch.bool)
        clean_prev = torch.where(
            valid.unsqueeze(-1),
            torch.nan_to_num(
                prev_cls.float().to(device), nan=0.0, posinf=0.0, neginf=0.0
            ),
            torch.zeros(
                (b, hist, cls_fp32.shape[-1]),
                device=device,
                dtype=torch.float32,
            ),
        )
        none_action = ACTION_DIM
        actions = prev_actions.long().to(device).clamp(0, ACTION_DIM - 1)
        actions = torch.where(
            valid, actions, torch.full_like(actions, none_action)
        )
        rewards = torch.nan_to_num(
            prev_rewards.float().to(device), nan=0.0, posinf=20.0, neginf=-20.0
        )
        rewards = torch.where(
            valid, torch.tanh(rewards * 0.25), torch.zeros_like(rewards)
        )
        phases = prev_phases.long().to(device).clamp(-1, 4) + 1
        phases = torch.where(valid, phases, torch.zeros_like(phases))
        prev_done = torch.zeros_like(phases)

        current_route = self._phase_action_route(
            current_phase_onehot.to(device)
        )
        current_actions = torch.full(
            (b,), none_action, dtype=torch.long, device=device
        )
        current_rewards = torch.zeros((b,), dtype=torch.float32, device=device)
        current_phases = current_route.clamp(-1, 4) + 1
        current_done = torch.zeros((b,), dtype=torch.long, device=device)

        def tokenize(
            state: torch.Tensor,
            action: torch.Tensor,
            reward: torch.Tensor,
            phase: torch.Tensor,
            done: torch.Tensor,
        ) -> torch.Tensor:
            state_part = self.local_trajectory_cls_proj(state.float())
            action_part = self.local_trajectory_action_embed(action)
            phase_part = self.local_trajectory_phase_embed(phase)
            reward_part = self.local_trajectory_reward_proj(
                reward.float().unsqueeze(-1)
            )
            done_part = self.local_trajectory_done_embed(done)
            return self.local_trajectory_merge(
                torch.cat(
                    (state_part, action_part, phase_part, reward_part, done_part),
                    dim=-1,
                )
            )

        past_tokens = tokenize(clean_prev, actions, rewards, phases, prev_done)
        current_token = tokenize(
            base_cls.unsqueeze(1),
            current_actions.unsqueeze(1),
            current_rewards.unsqueeze(1),
            current_phases.unsqueeze(1),
            current_done.unsqueeze(1),
        )
        tokens = torch.cat((past_tokens, current_token), dim=1)
        token_valid = torch.cat(
            (valid, torch.ones((b, 1), dtype=torch.bool, device=device)), dim=1
        )
        positions = torch.arange(
            self.local_trajectory_window, device=device, dtype=torch.long
        )
        tokens = (
            tokens
            + self.local_trajectory_position.to(device)[positions].unsqueeze(0)
        ) * token_valid.unsqueeze(-1).to(tokens.dtype)
        causal = torch.triu(
            torch.ones(
                (self.local_trajectory_window, self.local_trajectory_window),
                dtype=torch.bool,
                device=device,
            ),
            diagonal=1,
        )
        with torch.autocast(device_type=device.type, enabled=False):
            for layer in self.local_trajectory_layers_module:
                tokens = layer(tokens.float(), causal_mask=causal, valid=token_valid)
            delta = self.local_trajectory_out(tokens[:, -1])
        return torch.nan_to_num(
            delta, nan=0.0, posinf=0.0, neginf=0.0
        )
    def _associative_delta_memory_step(
        self,
        cls_fp32: torch.Tensor,
        memory_prev: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one associative delta-rule fast-weight memory step.

        ``memory`` has shape ``(B, H, 2H)``.  A unit-norm key locates a row
        vector, ``v - M k`` is written through an outer product, and a query
        reads the updated matrix.  The output projection is zero-initialized,
        so the branch is exactly function-preserving at startup.
        """
        if self.associative_delta_memory_dim <= 0:
            raise RuntimeError("associative delta memory is disabled")
        b = cls_fp32.shape[0]
        h = self.associative_delta_memory_dim
        key_dim = 2 * h
        if memory_prev is None:
            memory = cls_fp32.new_zeros((b, h, key_dim))
        else:
            if tuple(memory_prev.shape) != (b, h, key_dim):
                raise ValueError(
                    "associative_delta_memory must have shape "
                    f"{(b, h, key_dim)}, got {tuple(memory_prev.shape)}"
                )
            memory = memory_prev.to(
                device=cls_fp32.device, dtype=torch.float32
            )
            memory = torch.where(
                torch.isfinite(memory), memory, torch.zeros_like(memory)
            )
        x = torch.nan_to_num(
            cls_fp32.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        with torch.autocast(device_type=x.device.type, enabled=False):
            key = F.normalize(
                self.associative_delta_key(x).float(),
                p=2,
                dim=-1,
                eps=1.0e-6,
            )
            value = torch.tanh(self.associative_delta_value(x).float())
            query = self.associative_delta_query(x).float()
            old_at_key = torch.einsum(
                "bhk,bk->bh", memory, key
            )
            delta_rule = (value - old_at_key).unsqueeze(-1) * key.unsqueeze(1)
            decay = torch.sigmoid(
                self.associative_delta_lambda_logit.float()
            ).view(1, h, 1)
            memory_next = decay * memory + delta_rule
            readout = torch.einsum(
                "bhk,bk->bh", memory_next, query
            )
            output_delta = self.associative_delta_out(
                self.associative_delta_norm(readout)
            ).float()
        memory_next = torch.nan_to_num(
            memory_next, nan=0.0, posinf=0.0, neginf=0.0
        )
        output_delta = torch.nan_to_num(
            output_delta, nan=0.0, posinf=0.0, neginf=0.0
        )
        return memory_next, output_delta

    def _temporal_cpc_from_latent(
        self, latent: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map public CLS latents to CPC context and one-step prediction."""
        if self.temporal_cpc_dim <= 0:
            raise RuntimeError("temporal CPC is disabled")
        clean = torch.nan_to_num(
            latent.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        context = self.temporal_cpc_context(clean)
        prediction = self.temporal_cpc_predictor(context)
        prediction = torch.nan_to_num(
            prediction, nan=0.0, posinf=0.0, neginf=0.0
        )
        return context, prediction

    def _temporal_cpc_step(
        self, cls_fp32: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return context/prediction and a zero-initialized CLS delta."""
        context, prediction = self._temporal_cpc_from_latent(cls_fp32)
        delta = self.temporal_cpc_out(torch.tanh(prediction))
        return context, prediction, delta

    def _trunk_soft_moe_delta(
        self,
        token_states: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Return the single-layer Soft-MoE residual over live entity tokens.

        ``dispatch = softmax(Phi x, token)`` assigns each slot a distribution
        over live tokens, while ``combine = softmax(Phi x, expert)`` mixes the
        expert outputs for each token.  There is one slot per expert (p=1).
        Invalid padding is removed before both routing and expert evaluation;
        the all-invalid batch is explicitly zeroed even after training makes
        a zero-initialized output bias nonzero.
        """
        b, s, d = token_states.shape
        experts = int(self.trunk_soft_moe_experts)
        valid_b = valid.to(device=token_states.device, dtype=torch.bool)
        if valid_b.shape != (b, s):
            raise ValueError(
                f"trunk Soft-MoE validity must be {(b, s)}, got "
                f"{tuple(valid_b.shape)}"
            )
        with torch.autocast(
            device_type=token_states.device.type, enabled=False
        ):
            mask = valid_b.unsqueeze(-1)
            # masked_fill removes NaN/Inf padding sentinels before routing.
            live_x = token_states.float().masked_fill(~mask, 0.0)
            route_logits = self.trunk_soft_moe_phi(live_x)

            dispatch_scores = route_logits.masked_fill(~mask, -1e4)
            dispatch = torch.softmax(dispatch_scores, dim=1)  # (B,S,E)
            slot_input = torch.einsum("bse,bsd->bed", dispatch, live_x)

            expert_outputs = torch.stack(
                [
                    self.trunk_soft_moe_up[e](
                        F.gelu(self.trunk_soft_moe_down[e](slot_input[:, e]))
                    )
                    for e in range(experts)
                ],
                dim=1,
            )  # (B,E,D)
            combine = torch.softmax(route_logits, dim=-1)  # (B,S,E)
            delta = torch.einsum("bse,bed->bsd", combine, expert_outputs)
            has_live = valid_b.any(dim=1, keepdim=True).unsqueeze(-1)
            delta = torch.where(has_live, delta, torch.zeros_like(delta))
            delta = torch.where(mask, delta, torch.zeros_like(delta))
        return delta.to(dtype=token_states.dtype)

    def _swiglu_residual_delta(
        self,
        token_states: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Return the zero-initialized SwiGLU residual over live tokens.

        The residual is computed in fp32.  Invalid padding is sanitized before
        the learned LayerNorm and masked again at the output, so NaN sentinels
        and all-empty batches cannot leak into legal tokens.
        """
        b, s, d = token_states.shape
        valid_b = valid.to(device=token_states.device, dtype=torch.bool)
        if valid_b.shape != (b, s):
            raise ValueError(
                f"SwiGLU validity must be {(b, s)}, got {tuple(valid_b.shape)}"
            )
        with torch.autocast(
            device_type=token_states.device.type, enabled=False
        ):
            mask = valid_b.unsqueeze(-1)
            clean = torch.nan_to_num(
                token_states.float(), nan=0.0, posinf=0.0, neginf=0.0
            )
            live_x = clean.masked_fill(~mask, 0.0)
            u = self.swiglu_residual_norm(live_x)
            gate = self.swiglu_residual_gate(u)
            value = self.swiglu_residual_value(u)
            delta = self.swiglu_residual_out(F.silu(gate) * value)
            delta = torch.nan_to_num(
                delta, nan=0.0, posinf=0.0, neginf=0.0
            )
            delta = delta.masked_fill(~mask, 0.0)
        return delta.to(dtype=token_states.dtype)

    def _masked_entity_reconstruction_mask(
        self, valid: torch.Tensor
    ) -> torch.Tensor:
        """Deterministic ~15% entity mask shared by rollout and PPO replay."""
        if valid.ndim != 2:
            raise ValueError("MERA entity validity must have shape (B, S)")
        valid_b = valid.to(dtype=torch.bool)
        _, slots = valid_b.shape
        if slots != MAX_TOKENS:
            raise ValueError(
                f"MERA expects {MAX_TOKENS} entity positions, got {slots}"
            )
        if self.masked_entity_reconstruction_dim <= 0:
            raise RuntimeError("MERA is disabled")
        positions = torch.arange(slots, device=valid.device)
        # A fixed position permutation chooses across hand/Joker/shop/zone
        # slots without consuming RNG or using any private state.  The tiny
        # position increment makes the top-k order deterministic even when two
        # integer hashes tie.
        hashed = ((positions * 37 + 11) % 101).to(dtype=torch.float32)
        score = hashed + positions.float() / float(slots + 1) * 1.0e-3
        score = score.unsqueeze(0).expand(valid_b.shape[0], -1)
        score = score.masked_fill(~valid_b, -1.0e9)
        max_k = max(
            1,
            min(
                slots,
                int(math.ceil(slots * self.masked_entity_reconstruction_ratio)),
            ),
        )
        top_idx = score.topk(max_k, dim=-1).indices
        num_valid = valid_b.sum(dim=-1)
        count = torch.round(
            num_valid.to(dtype=torch.float32)
            * self.masked_entity_reconstruction_ratio
        ).to(dtype=torch.long)
        count = torch.where(
            num_valid > 0,
            count.clamp_min(1),
            torch.zeros_like(count),
        )
        rank = torch.arange(max_k, device=valid.device).unsqueeze(0)
        selected = rank < count.unsqueeze(-1)
        mask = torch.zeros_like(valid_b)
        mask.scatter_(1, top_idx, selected)
        return mask & valid_b

    def _masked_entity_reconstruction_step(
        self,
        cls: torch.Tensor,
        raw_public_tokens: torch.Tensor,
        entity_valid: torch.Tensor,
        *,
        compute_reconstruction: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Run MERA on frozen pre-trunk public tokens and inject its context.

        Masked positions are query-only in the reconstruction attention: they
        cannot be read as keys while their clean trunk-independent raw token
        target is hidden.  The learned query plus the unmasked public CLS/entity
        tokens therefore produce the masked-context representation.
        """
        if self.masked_entity_reconstruction_dim <= 0:
            raise RuntimeError("MERA is disabled")
        if raw_public_tokens.ndim != 3:
            raise ValueError("MERA raw public tokens must have shape (B, 55, D)")
        b, n_tokens, token_dim = raw_public_tokens.shape
        d = int(self.play_sub_proj.in_features)
        if n_tokens != MAX_TOKENS + 1 or token_dim != d:
            raise ValueError(
                "MERA raw public token shape mismatch: "
                f"got {(b, n_tokens, token_dim)}, expected {(b, MAX_TOKENS + 1, d)}"
            )
        entity_b = entity_valid.to(dtype=torch.bool)
        if entity_b.shape != (b, MAX_TOKENS):
            raise ValueError(
                "MERA entity validity shape mismatch: "
                f"got {tuple(entity_b.shape)}, expected {(b, MAX_TOKENS)}"
            )
        entity_mask = self._masked_entity_reconstruction_mask(entity_b)
        with torch.autocast(
            device_type=raw_public_tokens.device.type, enabled=False
        ):
            h = self.masked_entity_reconstruction_dim
            clean_tokens = torch.nan_to_num(
                raw_public_tokens.float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            raw_valid = torch.cat(
                (
                    torch.ones(
                        (b, 1), device=entity_b.device, dtype=torch.bool
                    ),
                    entity_b,
                ),
                dim=1,
            )
            clean_tokens = clean_tokens.masked_fill(
                ~raw_valid.unsqueeze(-1), 0.0
            )
            full_mask = torch.cat(
                (
                    torch.zeros(
                        (b, 1), device=entity_b.device, dtype=torch.bool
                    ),
                    entity_mask,
                ),
                dim=1,
            )
            position = (
                self.masked_entity_reconstruction_position.float()
                .unsqueeze(0)
                .expand(b, -1, -1)
            )
            token_hidden = (
                self.masked_entity_reconstruction_token_proj(clean_tokens)
                + position
            )
            masked_hidden = (
                self.masked_entity_reconstruction_mask_token.float().view(1, 1, h)
                + position
            )
            token_hidden = torch.where(
                full_mask.unsqueeze(-1), masked_hidden, token_hidden
            )
            token_hidden = token_hidden.masked_fill(
                ~raw_valid.unsqueeze(-1), 0.0
            )
            query = (
                self.masked_entity_reconstruction_query.float()
                .view(1, 1, h)
                .expand(b, 1, h)
            )
            sequence = torch.cat((query, token_hidden), dim=1)
            # The query is always visible.  Masked entity positions are valid
            # queries for reconstruction but are excluded from attention keys.
            key_valid_raw = raw_valid & ~full_mask
            key_valid = torch.cat(
                (
                    torch.ones((b, 1), device=entity_b.device, dtype=torch.bool),
                    key_valid_raw,
                ),
                dim=1,
            )
            transformed = self.masked_entity_reconstruction_layer(
                sequence, key_valid
            )
            query_context = transformed[:, 0]
            policy_delta = self.masked_entity_reconstruction_policy_out(
                query_context
            )
            has_entity = entity_b.any(dim=1, keepdim=True)
            policy_delta = torch.where(
                has_entity, policy_delta, torch.zeros_like(policy_delta)
            )
            cls_out = cls + policy_delta.to(dtype=cls.dtype)
            if not compute_reconstruction:
                return cls_out, None, None, None, None

            clean_entities = clean_tokens[:, 1:]
            normalized_entities = F.layer_norm(clean_entities, (d,))
            target_proj = self.masked_entity_reconstruction_target_proj.to(
                device=clean_entities.device, dtype=torch.float32
            )
            target = torch.matmul(normalized_entities, target_proj.t())
            target = F.layer_norm(target, (h,)).detach()
            target = target * entity_b.unsqueeze(-1).to(dtype=target.dtype)

            entity_outputs = transformed[:, 2:]
            predicted = self.masked_entity_reconstruction_decoder(
                entity_outputs
            )
            predicted = torch.nan_to_num(
                predicted, nan=0.0, posinf=0.0, neginf=0.0
            )
            predicted = predicted * entity_b.unsqueeze(-1).to(
                dtype=predicted.dtype
            )
            vicreg = self.masked_entity_reconstruction_vicreg_proj(
                entity_outputs
            )
            vicreg = torch.nan_to_num(
                vicreg, nan=0.0, posinf=0.0, neginf=0.0
            )
            vicreg = vicreg * entity_b.unsqueeze(-1).to(dtype=vicreg.dtype)
            return cls_out, predicted, target, entity_mask, vicreg

    def _encode_core(
        self,
        global_feats: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        tok_center: torch.Tensor,
        tok_slot: torch.Tensor,
        tok_feats: torch.Tensor,
        temporal_memory: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Run the trunk and optionally advance temporal memory."""
        b = global_feats.shape[0]
        device = global_feats.device
        use_bf16 = self.cfg.use_bf16_trunk and device.type == "cuda"

        center_idx = tok_center.long().clamp(0, CONTENT_ROWS - 1)
        kind_idx = tok_kind.long().clamp(0, NUM_KINDS - 1)
        slot_idx = (tok_slot.long() + 1).clamp(0, NUM_SLOTS - 1)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            content_vec = self.content_table[center_idx]  # (B, 54, 32)
            ent_in = (
                self.kind_emb(kind_idx)
                + self.center_emb(center_idx)
                + self.content_proj(content_vec)
                + self.slot_emb(slot_idx)
                + self.feat_proj(tok_feats)
            )
            cls_in = self.global_proj(global_feats).unsqueeze(1)  # (B, 1, D)
            if self.history_adapter_dim > 0:
                cls_in = cls_in + self.history_adapter(global_feats[:, -12:]).unsqueeze(1)
            # [v3] Boss 建模：把 boss id 的 learned embedding 加进 cls（零初始化，旧模型不受影响）
            boss_id = torch.round(global_feats[:, 46] * 30.0).long().clamp(0, 30)
            cls_in = cls_in + self.boss_emb(boss_id).unsqueeze(1)
            raw_public_tokens = (
                torch.cat([cls_in, ent_in], dim=1).detach().float()
                if self.masked_entity_reconstruction_dim > 0
                else None
            )
            x = self.in_norm(torch.cat([cls_in, ent_in], dim=1))  # (B, 55, D)

            # Build additive SDPA mask: structural bias + -inf on invalid key tokens.
            attn_bias = self._build_structural_bias(device, x.dtype)  # (1, H, 55, 55)
            valid_seq = torch.cat(
                [torch.ones((b, 1), device=device, dtype=torch.bool), tok_valid], dim=1
            )  # (B, 55)
            pad_bias = torch.zeros((b, 1, 1, MAX_TOKENS + 1), device=device, dtype=x.dtype)
            pad_bias = pad_bias.masked_fill(~valid_seq[:, None, None, :], float("-inf"))
            full_bias = attn_bias + pad_bias
            pair_kind_seq = None
            if self.cfg.entity_pair_bias:
                pair_kind_seq = torch.cat(
                    [
                        torch.full(
                            (b, 1),
                            NUM_KINDS,
                            device=device,
                            dtype=torch.long,
                        ),
                        kind_idx,
                    ],
                    dim=1,
                )

            phase = global_feats[:, :6].argmax(dim=-1).long()
            phase_film_route = (
                self._phase_film_route(global_feats[:, :7])
                if self.cfg.phase_film_routes > 0
                else None
            )
            phase_trunk_route = (
                self._phase_action_route(global_feats[:, :7])
                if self.cfg.phase_film_trunk_dim > 0
                else None
            )
            highway_source = None
            final_block_index = len(self.blocks) - 1
            memory_state = None
            if self.cross_layer_memory_dim > 0:
                memory_state = self.cross_layer_memory_init.float().unsqueeze(0).expand(
                    b, -1, -1
                )
            hc_side_states = None
            if self.hyper_connection_streams > 0:
                hc_side_states = torch.zeros(
                    (
                        b,
                        x.shape[1],
                        self.hyper_connection_side_streams,
                        x.shape[-1],
                    ),
                    device=x.device,
                    dtype=x.dtype,
                )
            mod_skip_counts = (
                torch.zeros(valid_seq.shape, dtype=torch.long, device=device)
                if self.mixture_of_depths
                else None
            )
            mod_phase_route = (
                self._phase_action_route(global_feats[:, :7])
                if self.mixture_of_depths
                else None
            )
            for block_index, blk in enumerate(self.blocks):
                if self.cross_layer_highway_dim > 0 and block_index == final_block_index:
                    x = x + self.cross_layer_highway_up(
                        F.gelu(
                            self.cross_layer_highway_down(
                                self.cross_layer_highway_norm(highway_source)
                            )
                        )
                    )
                block_in = x
                if self.hyper_connection_streams > 0:
                    assert hc_side_states is not None
                    block_in = self._hyper_connection_block_input(
                        block_index, x, hc_side_states
                    )
                block_out = blk(
                    block_in,
                    full_bias,
                    phase=phase,
                    phase_film_route=phase_film_route,
                    token_kinds=pair_kind_seq,
                    sequence_valid=valid_seq,
                    phase_trunk_route=phase_trunk_route,
                )
                if self.mixture_of_depths:
                    assert mod_skip_counts is not None
                    mod_gate, mod_hard_skip = self._mixture_of_depths_gate(
                        block_index,
                        block_in,
                        valid_seq,
                        mod_skip_counts,
                        mod_phase_route,
                    )
                    # Discrete forward value: gate=0 processes the full block,
                    # gate=1 preserves the pre-block residual.  Construct the
                    # branch with torch.where so the default hard_out equals
                    # ``block_out`` bitwise, then add a forward-zero
                    # straight-through correction to carry router gradients.
                    hard_out = torch.where(
                        mod_hard_skip.unsqueeze(-1), block_in, block_out
                    )
                    st_correction = (
                        (mod_gate - mod_gate.detach())
                        .to(block_out.dtype)
                        .unsqueeze(-1)
                        * (block_in - block_out)
                    )
                    x = hard_out + st_correction
                    mod_skip_counts = mod_skip_counts + mod_hard_skip.long()
                else:
                    x = block_out
                if (
                    self.cross_layer_memory_dim > 0
                    and block_index < final_block_index
                ):
                    memory_state, memory_delta = self._cross_layer_memory_step(
                        x, valid_seq, memory_state
                    )
                    x = x + memory_delta
                if self.hyper_connection_streams > 0:
                    assert hc_side_states is not None
                    hc_side_states = self._hyper_connection_stream_update(
                        block_index, block_in, x, hc_side_states
                    )
                if self.cross_layer_highway_dim > 0 and block_index == 0:
                    highway_source = x
            if self.hyper_connection_streams > 0:
                assert hc_side_states is not None
                x = self._hyper_connection_output(x, hc_side_states)
            if self.trunk_soft_moe_dim > 0:
                x = x + self._trunk_soft_moe_delta(x, valid_seq)
            if self.swiglu_residual_dim > 0:
                x = x + self._swiglu_residual_delta(x, valid_seq)
            x = self.out_norm(x)

        # Strictly upcast trunk outputs to fp32 for policy/value heads.
        x_fp32 = x.float()
        cls_fp32 = x_fp32[:, 0]
        if self.shared_ac_adapter_dim > 0:
            cls_fp32 = cls_fp32 + self.shared_ac_adapter(cls_fp32)
        if self.raw_entity_pma_skip_dim > 0:
            cls_fp32 = cls_fp32 + self._raw_entity_pma_skip(ent_in, tok_valid)
        temporal_memory_next: torch.Tensor | None = None
        if self.temporal_memory_dim > 0:
            temporal_memory_next, temporal_delta = self._temporal_memory_step(
                cls_fp32, temporal_memory
            )
            cls_fp32 = cls_fp32 + temporal_delta
        return cls_fp32, x_fp32[:, 1:], temporal_memory_next, raw_public_tokens

    def encode(
        self,
        global_feats: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        tok_center: torch.Tensor,
        tok_slot: torch.Tensor,
        tok_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the Entity Transformer trunk and return `(cls, ent)` in `fp32`."""
        if self.local_trajectory_dim > 0:
            raise RuntimeError(
                "local trajectory transformer requires forward() with carried "
                "history; memoryless encode() is intentionally unsupported"
            )
        cls, ent, _, raw_public_tokens = self._encode_core(
            global_feats,
            tok_valid,
            tok_kind,
            tok_center,
            tok_slot,
            tok_feats,
        )
        if self.masked_entity_reconstruction_dim > 0:
            assert raw_public_tokens is not None
            cls, _, _, _, _ = self._masked_entity_reconstruction_step(
                cls,
                raw_public_tokens,
                tok_valid,
                compute_reconstruction=False,
            )
        if self.selective_ssm_memory_dim > 0:
            _, selective_delta = self._selective_ssm_memory_step(cls, None)
            cls = cls + selective_delta
        if self.associative_delta_memory_dim > 0:
            _, associative_delta = self._associative_delta_memory_step(
                cls, None
            )
            cls = cls + associative_delta
        if self.temporal_cpc_dim > 0:
            _, _, delta = self._temporal_cpc_step(cls)
            cls = cls + delta
        return cls, ent

    def forward(
        self,
        global_feats: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        tok_center: torch.Tensor,
        tok_slot: torch.Tensor,
        tok_feats: torch.Tensor,
        play_previews: torch.Tensor,
        action_mask: torch.Tensor,
        priv_feats: torch.Tensor | None = None,
        temporal_memory: torch.Tensor | None = None,
        return_temporal_memory: bool = False,
        selective_ssm_state: torch.Tensor | None = None,
        return_selective_ssm_state: bool = False,
        associative_delta_memory: torch.Tensor | None = None,
        return_associative_delta_memory: bool = False,
        return_successor: bool = False,
        return_temporal_cpc_latent: bool = False,
        return_world_model: bool = False,
        return_quantile_risk: bool = False,
        option_id: torch.Tensor | None = None,
        option_force_id: bool = False,
        option_sample: bool = False,
        return_option_critic: bool = False,
        return_inverse_dynamics_action_embed: bool = False,
        return_logged_q_lambda: bool = False,
        episodic_bank_keys: torch.Tensor | None = None,
        episodic_bank_actions: torch.Tensor | None = None,
        episodic_bank_values: torch.Tensor | None = None,
        episodic_action_ids: torch.Tensor | None = None,
        episodic_weights: torch.Tensor | None = None,
        episodic_values: torch.Tensor | None = None,
        episodic_max_sim: torch.Tensor | None = None,
        episodic_top_k: int = 8,
        return_episodic_retrieval: bool = False,
        local_trajectory_prev_cls: torch.Tensor | None = None,
        local_trajectory_prev_actions: torch.Tensor | None = None,
        local_trajectory_prev_rewards: torch.Tensor | None = None,
        local_trajectory_prev_phases: torch.Tensor | None = None,
        local_trajectory_prev_valid: torch.Tensor | None = None,
        return_local_trajectory_base: bool = False,
        return_hindsight_goal: bool = False,
        return_diffusion_refiner: bool = False,
        return_autoregressive_subset: bool = False,
        return_masked_entity_reconstruction: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Return `(masked_logits, v_tac, v_mac, v_tac_logits, v_mac_logits, aux_logit, future_corr)`.

        [v2] `priv_feats` (可选) 只喂给 value / aux 头（非对称 critic）；策略头仍然只用
        `cls`（公开信息）。不传则与 v1 行为一致。
        """
        (
            cls,
            ent,
            temporal_memory_next,
            raw_public_tokens,
        ) = self._encode_core(
            global_feats,
            tok_valid,
            tok_kind,
            tok_center,
            tok_slot,
            tok_feats,
            temporal_memory=temporal_memory,
        )
        mera_prediction: torch.Tensor | None = None
        mera_target: torch.Tensor | None = None
        mera_mask: torch.Tensor | None = None
        mera_vicreg: torch.Tensor | None = None
        if self.masked_entity_reconstruction_dim > 0:
            if raw_public_tokens is None:
                raise RuntimeError("MERA raw public tokens were not captured")
            (
                cls,
                mera_prediction,
                mera_target,
                mera_mask,
                mera_vicreg,
            ) = self._masked_entity_reconstruction_step(
                cls,
                raw_public_tokens,
                tok_valid,
                compute_reconstruction=bool(
                    return_masked_entity_reconstruction
                ),
            )
        selective_ssm_state_next: torch.Tensor | None = None
        if self.selective_ssm_memory_dim > 0:
            selective_ssm_state_next, selective_delta = (
                self._selective_ssm_memory_step(cls, selective_ssm_state)
            )
            cls = cls + selective_delta
        associative_memory_next: torch.Tensor | None = None
        if self.associative_delta_memory_dim > 0:
            associative_memory_next, associative_delta = (
                self._associative_delta_memory_step(
                    cls, associative_delta_memory
                )
            )
            cls = cls + associative_delta
        inverse_dynamics_public_cls = cls
        local_trajectory_cls_base: torch.Tensor | None = None
        temporal_cpc_latent: torch.Tensor | None = None
        if self.temporal_cpc_dim > 0 or self.inverse_dynamics_dim > 0:
            temporal_cpc_latent = cls
        if self.local_trajectory_dim > 0:
            local_trajectory_cls_base = cls
            local_delta = self._local_trajectory_step(
                cls,
                global_feats[:, :7],
                local_trajectory_prev_cls,
                local_trajectory_prev_actions,
                local_trajectory_prev_rewards,
                local_trajectory_prev_phases,
                local_trajectory_prev_valid,
            )
            cls = cls + local_delta
        if self.temporal_cpc_dim > 0:
            _, _, cpc_delta = self._temporal_cpc_step(cls)
            cls = cls + cpc_delta
        b, _, d = ent.shape
        option_router_logits: torch.Tensor | None = None
        option_termination_logits: torch.Tensor | None = None
        option_selected: torch.Tensor | None = None
        option_selected_mask: torch.Tensor | None = None
        option_terminated_mask: torch.Tensor | None = None
        if self.option_critic_options > 0:
            manage_options = bool(
                return_option_critic
                or option_force_id
                or option_id is not None
            )
            (
                option_delta,
                option_router_logits,
                option_termination_logits,
                option_selected,
                option_selected_mask,
                option_terminated_mask,
            ) = self._option_critic_control(
                cls,
                option_id,
                option_force_id=bool(option_force_id),
                option_sample=bool(option_sample),
                manage_options=manage_options,
            )
            cls = cls + option_delta
        episodic_key: torch.Tensor | None = None
        episodic_action_ids_t: torch.Tensor | None = None
        episodic_weights_t: torch.Tensor | None = None
        episodic_values_t: torch.Tensor | None = None
        episodic_max_sim_t: torch.Tensor | None = None
        if self.episodic_success_memory:
            episodic_key = self._episodic_success_key(cls)
            saved_parts = (
                episodic_action_ids,
                episodic_weights,
                episodic_values,
                episodic_max_sim,
            )
            if any(part is not None for part in saved_parts):
                if not all(part is not None for part in saved_parts):
                    raise ValueError(
                        "saved episodic retrieval requires action_ids/weights/values/max_sim"
                    )
                episodic_action_ids_t = episodic_action_ids
                episodic_weights_t = episodic_weights
                episodic_values_t = episodic_values
                episodic_max_sim_t = episodic_max_sim
            else:
                (
                    episodic_action_ids_t,
                    episodic_weights_t,
                    episodic_values_t,
                    episodic_max_sim_t,
                ) = self._episodic_success_retrieve(
                    episodic_key,
                    episodic_bank_keys,
                    episodic_bank_actions,
                    episodic_bank_values,
                    int(episodic_top_k),
                )
        successor_play: torch.Tensor | None = None
        world_model_play: torch.Tensor | None = None
        quantile_play: torch.Tensor | None = None
        quantile_baseline: torch.Tensor | None = None
        hindsight_goal_q: torch.Tensor | None = None
        hindsight_goal_v: torch.Tensor | None = None
        diffusion_bit_logits: torch.Tensor | None = None
        diffusion_bit_targets: torch.Tensor | None = None
        diffusion_top_indices: torch.Tensor | None = None
        autoregressive_subset_log_q: torch.Tensor | None = None
        autoregressive_subset_size_probs: torch.Tensor | None = None
        autoregressive_subset_pointer_entropy: torch.Tensor | None = None
        inverse_dynamics_action_embed: torch.Tensor | None = None
        logged_q_lambda_online_q: torch.Tensor | None = None
        logged_q_lambda_public_v: torch.Tensor | None = None
        logged_q_lambda_target_q: torch.Tensor | None = None
        logged_q_lambda_target_v: torch.Tensor | None = None
        phase_head_route = (
            self._phase_action_route(global_feats[:, :7])
            if self.phase_head_lora_rank > 0
            else None
        )
        # [v2] 非对称 critic 输入：策略头用 cls，价值/辅助头用 cls + priv_proj(priv)
        # [v2.1] 没有特权信息时（评测 / 搜索 / 真游戏）只加 priv_proj 的偏置 —— 训练时 priv
        # 永远存在、偏置一直在用，不补上会让评测态的价值头整段偏掉。
        if priv_feats is not None:
            cls_priv = cls + self.priv_proj(priv_feats)
        else:
            cls_priv = cls + self.priv_proj.bias

        # ---- 1) Play & Discard Subset Heads (637 each) ----
        # Project hand_win (B, 10, D) -> (B, 10, ds) BEFORE subset pooling: mathematically
        # identical to pooling in D then projecting, while cutting VRAM & FLOPs by 4x
        # Run 637-subset hidden MLP in bf16 on CUDA, then upcast logits strictly to fp32.
        use_bf16 = self.cfg.use_bf16_trunk and global_feats.device.type == "cuda"
        with torch.autocast(
            device_type=global_feats.device.type, dtype=torch.bfloat16, enabled=use_bf16
        ):
            hand_win = ent[:, :HAND_WINDOW]  # (B, 10, D)
            hand_ms_summary = None
            if self.hand_summary_dim > 0:
                valid_hand = tok_valid[:, :HAND_WINDOW].bool()
                valid_float = valid_hand.to(hand_win.dtype).unsqueeze(-1)
                hand_mean = (hand_win * valid_float).sum(dim=1) / valid_float.sum(
                    dim=1
                ).clamp_min(1.0)
                masked_hand = hand_win.masked_fill(~valid_hand.unsqueeze(-1), -1e4)
                hand_max = masked_hand.max(dim=1).values
                has_hand = valid_hand.any(dim=1, keepdim=True)
                hand_max = torch.where(has_hand, hand_max, torch.zeros_like(hand_max))
                hand_ms_summary = self.hand_summary_encoder(
                    torch.cat([hand_mean, hand_max], dim=-1)
                )
            hand_play_p = self.play_sub_proj(hand_win)  # (B, 10, ds)
            sub_dtype = hand_play_p.dtype
            sub_mean_w = self.subset_mean_w.to(sub_dtype)
            sub_mem = self.subset_mem.to(sub_dtype)
            hand_win_valid = tok_valid[:, :HAND_WINDOW].to(sub_dtype)  # (B, 10)

            subset_pair_interaction = None
            if self.subset_pair_interaction_dim > 0:
                subset_pair_interaction = self._subset_pair_interaction(
                    hand_win,
                    self.subset_pair_interaction_a_proj,
                    self.subset_pair_interaction_b_proj,
                    sub_mem,
                    hand_win_valid,
                )

            subset_hypergraph_residual = None
            if self.subset_hypergraph_dim > 0:
                subset_hypergraph_residual = self._subset_hypergraph_residual(
                    hand_win,
                    tok_valid[:, :HAND_WINDOW],
                    action_mask[:, :637],
                    sub_mem,
                    self.subset_hypergraph_pair_slots,
                    self.subset_hypergraph_triple_slots,
                    self.subset_hypergraph_pair_inc,
                    self.subset_hypergraph_triple_inc,
                    self.subset_hypergraph_vertex_proj,
                    self.subset_hypergraph_pair_proj,
                    self.subset_hypergraph_triple_proj,
                    self.subset_hypergraph_unary_out,
                    self.subset_hypergraph_pair_out,
                    self.subset_hypergraph_triple_out,
                )

            pointer_subset_features = None
            if self.pointer_subset_dim > 0:
                pointer_roles = self.pointer_subset_role_encoder(hand_win)
                pointer_roles = pointer_roles * hand_win_valid.unsqueeze(-1)
                pointer_scores = self.pointer_subset_pointer_head(
                    pointer_roles
                ).squeeze(-1)
                pointer_scores = pointer_scores * hand_win_valid

                valid_pointer_count = hand_win_valid.sum(dim=1, keepdim=True)
                subset_count = sub_mem.sum(dim=1, keepdim=False).unsqueeze(0)
                kept_pointer_count = (
                    valid_pointer_count - subset_count
                ).clamp_min(1.0)

                member_pointer_role = torch.einsum(
                    "sn,bnd->bsd", sub_mean_w, pointer_roles
                )
                pointer_role_sum = pointer_roles.sum(dim=1, keepdim=True)
                member_pointer_role_sum = torch.einsum(
                    "sn,bnd->bsd", sub_mem, pointer_roles
                )
                kept_pointer_role = (
                    pointer_role_sum - member_pointer_role_sum
                ) / kept_pointer_count.unsqueeze(-1)

                member_pointer_score = torch.einsum(
                    "sn,bn->bs", sub_mean_w, pointer_scores
                )
                pointer_score_sum = pointer_scores.sum(dim=1, keepdim=True)
                member_pointer_score_sum = torch.einsum(
                    "sn,bn->bs", sub_mem, pointer_scores
                )
                kept_pointer_score = (
                    pointer_score_sum - member_pointer_score_sum
                ) / kept_pointer_count
                pointer_subset_features = torch.cat(
                    [
                        member_pointer_role,
                        kept_pointer_role,
                        member_pointer_score.unsqueeze(-1),
                        kept_pointer_score.unsqueeze(-1),
                    ],
                    dim=-1,
                )

            role_play_pool = None
            role_disc_input = None
            if self.card_role_future_dim > 0:
                # One shared role manifold serves policy and future readouts.
                # Invalid hand slots contribute exactly zero.
                role_latents = self.shared_card_role_future_encoder(hand_win)
                role_latents = role_latents * hand_win_valid.unsqueeze(-1)
                role_play_pool = torch.einsum(
                    "sn,bnd->bsd", sub_mean_w, role_latents
                )
                kept_role_sum = torch.einsum(
                    "sn,bnd->bsd", sub_mem, role_latents
                )
                valid_role_sum = role_latents.sum(dim=1, keepdim=True)
                valid_count = hand_win_valid.sum(dim=1, keepdim=True)
                subset_count = sub_mem.sum(dim=1, keepdim=False).unsqueeze(0)
                kept_count = (valid_count - subset_count).clamp(min=1.0).unsqueeze(-1)
                kept_role_pool = (valid_role_sum - kept_role_sum) / kept_count
                role_disc_input = torch.cat(
                    [role_play_pool, kept_role_pool], dim=-1
                )

            play_sub_emb = torch.einsum("sn,bnd->bsd", sub_mean_w, hand_play_p)  # (B, 637, ds)
            if self.gated_set_statistics:
                play_set_stat = self._normalized_subset_max_delta(
                    hand_play_p,
                    play_sub_emb,
                    self.subset_mem,
                    tok_valid[:, :HAND_WINDOW],
                )
                play_sub_emb = play_sub_emb + (
                    self.play_set_stat_gate.to(play_sub_emb.dtype)
                    * play_set_stat.to(play_sub_emb.dtype)
                )
            if hand_ms_summary is not None:
                if self.cfg.hand_summary_film:
                    summary_expanded = hand_ms_summary.unsqueeze(1).expand(
                        -1, play_sub_emb.shape[1], -1
                    )
                    play_sub_emb = play_sub_emb + self.play_hand_summary_film(
                        torch.cat([play_sub_emb, summary_expanded], dim=-1)
                    )
                else:
                    play_sub_emb = play_sub_emb + self.play_hand_summary_out(
                        hand_ms_summary
                    ).unsqueeze(1)
            # [v3.3 · 结构] 可选 mean+max 池化（`pool_max`）：逐槽位对「属于该子集且牌位合法」的
            # 牌取逐维最大，加到均值上。没有成员的子集该项为 0（不会出现 -inf 污染 logits）。
            if self.cfg.pool_max:
                play_sub_emb = play_sub_emb + self._subset_max_pool(
                    hand_play_p, sub_mem, tok_valid[:, :HAND_WINDOW]
                )
            # [v3.3 · 结构] 可选子集内小注意力（`sub_attn`）：query=子集均值，key/value=成员牌。
            # 门控零初始化 ⇒ 打开开关的初始行为与 v3.2 完全一致（梯度会自己决定要不要开）。
            if self.cfg.sub_attn:
                _attn_ctx = self._subset_attn(
                    hand_play_p,
                    play_sub_emb,
                    sub_mem,
                    tok_valid[:, :HAND_WINDOW],
                    q_proj=self.play_sub_attn_q if self.cfg.sub_attn_learned_qkv else None,
                    k_proj=self.play_sub_attn_k if self.cfg.sub_attn_learned_qkv else None,
                    v_proj=self.play_sub_attn_v if self.cfg.sub_attn_learned_qkv else None,
                    o_proj=self.play_sub_attn_o if self.cfg.sub_attn_learned_qkv else None,
                    slot_gate=self.play_attn_slot_gate if self.cfg.sub_attn_slot_gates else None,
                    temperature_log=self.play_sub_attn_log_temp if self.cfg.sub_attn_learnable_temp else None,
                )
                if not self.cfg.sub_attn_post_fusion:
                    play_sub_emb = play_sub_emb + self.play_attn_gate.to(_attn_ctx.dtype) * _attn_ctx
            if self.play_preview_film_dim > 0:
                preview_state = self.play_preview_film_encoder(
                    play_previews.to(sub_dtype)
                )
                preview_mod = self.play_preview_film_mod(preview_state)
                preview_gamma, preview_beta = preview_mod.chunk(2, dim=-1)
                play_sub_emb = (
                    play_sub_emb * (1.0 + torch.tanh(preview_gamma))
                    + preview_beta
                )
            play_h = F.silu(
                play_sub_emb
                + self.play_prev_proj(play_previews.to(sub_dtype))
                + self.play_cls_proj(cls).unsqueeze(1)
            )
            if self.cfg.sub_attn and self.cfg.sub_attn_post_fusion:
                play_h = play_h + self.play_attn_gate.to(_attn_ctx.dtype) * _attn_ctx
            if self.cfg.sub_attn and self.cfg.sub_attn_dual_injection:
                play_h = play_h + self.play_attn_post_gate.to(_attn_ctx.dtype) * _attn_ctx
            play_logits = self.play_out(play_h).squeeze(-1)  # (B, 637)
            if self.subset_cardinality_calibration:
                play_logits = play_logits + self.play_cardinality_bias.to(
                    play_logits.dtype
                )[self.subset_cardinality_index]
            if self.phase_head_lora_rank > 0:
                play_logits = play_logits + self._phase_head_lora_delta(
                    "r1_play", play_h, 1, phase_head_route
                ).squeeze(-1)
            if role_play_pool is not None:
                play_logits = play_logits + self.shared_card_role_future_play_head(
                    role_play_pool
                ).squeeze(-1)
            if pointer_subset_features is not None:
                play_logits = play_logits + self.pointer_subset_play_scorer(
                    pointer_subset_features
                ).squeeze(-1)
            if subset_pair_interaction is not None:
                play_logits = play_logits + (
                    self.subset_pair_interaction_play_gate.to(play_logits.dtype)
                    * subset_pair_interaction.to(play_logits.dtype)
                )
            shared_play_hidden = None
            if self.shared_candidate_projection_dim > 0:
                shared_play_hidden = self.shared_candidate_encoder(play_h)
                play_logits = play_logits + self.shared_candidate_play_head(
                    shared_play_hidden
                ).squeeze(-1)
            if self.card_subset_value_dim > 0:
                play_card_values = self.play_card_value_head(hand_win).squeeze(-1)
                play_card_values = play_card_values * hand_win_valid
                play_card_delta = torch.einsum(
                    "sn,bn->bs", sub_mean_w, play_card_values
                )
                play_logits = play_logits + play_card_delta
            if self.card_role_head_dim > 0:
                play_roles = self.play_card_role_encoder(hand_win)
                play_roles = play_roles * hand_win_valid.unsqueeze(-1)
                play_role_pool = torch.einsum(
                    "sn,bnd->bsd", sub_mean_w, play_roles
                )
                play_logits = play_logits + self.play_card_role_scorer(
                    play_role_pool
                ).squeeze(-1)
            if self.candidate_attn_queries > 0:
                play_context = self._candidate_context(
                    play_h,
                    self.play_candidate_queries,
                    action_mask[:, :637],
                )
                play_logits = play_logits + self.play_candidate_out(play_context).squeeze(-1)
            # [v2] future-readout 修正（零初始化 → 初始为 0，不改 v1 行为）
            if self.candidate_isab_dim > 0:
                play_logits = play_logits + self._candidate_isab_residual(
                    play_h, action_mask[:, :637], self.candidate_isab_play_out
                )
            if self.slot_attention_slots > 0:
                play_logits = play_logits + self._play_slot_attention_residual(
                    play_h, action_mask[:, :637]
                ).to(play_logits.dtype)
            fut_play = self.future_play(play_h).squeeze(-1)  # (B, 637)
            if role_play_pool is not None:
                fut_play = fut_play + self.shared_card_role_future_future_play_head(
                    role_play_pool
                ).squeeze(-1)
            if shared_play_hidden is not None:
                fut_play = fut_play + self.shared_candidate_future_play_head(
                    shared_play_hidden
                ).squeeze(-1)
            if self.successor_future_dim > 0:
                successor_play, successor_delta = (
                    self._successor_future_play_residual(
                        play_h, action_mask[:, :637]
                    )
                )
                fut_play = fut_play + successor_delta.to(fut_play.dtype)
            if self.public_world_model_dim > 0:
                world_model_play, world_model_delta = (
                    self._public_world_model_play_predictions(
                        play_h, action_mask[:, :637]
                    )
                )
                fut_play = fut_play + world_model_delta.to(fut_play.dtype)
            play_logits = play_logits + fut_play
            if self.quantile_risk_dim > 0:
                (
                    quantile_play,
                    quantile_baseline,
                    quantile_delta,
                ) = self._quantile_risk_outputs(
                    play_h, cls, action_mask[:, :637]
                )
                play_logits = play_logits + quantile_delta.to(play_logits.dtype)
            if self.episodic_success_memory:
                assert episodic_key is not None
                assert episodic_action_ids_t is not None
                assert episodic_weights_t is not None
                assert episodic_values_t is not None
                assert episodic_max_sim_t is not None
                episodic_delta, _ = self._episodic_success_residual(
                    episodic_key,
                    episodic_action_ids_t,
                    episodic_weights_t,
                    episodic_values_t,
                    episodic_max_sim_t,
                    action_mask[:, :637],
                )
                play_logits = play_logits + episodic_delta.to(play_logits.dtype)
            if self.top_candidate_attn_k > 0:
                top_context, top_idx, top_valid = self._top_candidate_context(
                    play_h,
                    play_logits,
                    action_mask[:, :637],
                    self.top_candidate_attn_k,
                )
                top_delta = torch.zeros_like(play_logits)
                top_delta.scatter_(
                    1,
                    top_idx,
                    self.play_top_candidate_out(top_context).squeeze(-1)
                    * top_valid.to(play_logits.dtype),
                )
                play_logits = play_logits + top_delta
            if self.pairwise_difference_dim > 0:
                play_logits = play_logits + self._pairwise_difference_residual(
                    play_h,
                    play_logits,
                    action_mask[:, :637],
                    self.pairwise_difference_top_k,
                    self.pairwise_difference_pair,
                    self.pairwise_difference_play_out,
                )
            if self.preview_threshold_utility_dim > 0:
                play_logits = play_logits + self._preview_threshold_utility_residual(
                    play_previews,
                    action_mask[:, :637],
                )
            if self.public_risk_dueling_dim > 0:
                play_logits = play_logits + self._public_risk_dueling_residual(
                    play_previews,
                    action_mask[:, :637],
                    global_feats,
                ).to(play_logits.dtype)
            if subset_hypergraph_residual is not None:
                play_logits = play_logits + subset_hypergraph_residual.to(
                    play_logits.dtype
                )
            if self.preview_moe_dim > 0:
                play_logits = play_logits + self._preview_moe_residual(
                    play_h,
                    play_previews,
                    action_mask[:, :637],
                )
            if self.task_hypernetwork_dim > 0:
                play_logits = play_logits + self._task_hypernetwork_residual(
                    play_h,
                    action_mask[:, :637],
                    global_feats,
                ).to(play_logits.dtype)
            if self.causal_subset_energy_dim > 0:
                play_logits = play_logits + (
                    self._play_causal_subset_energy_residual(
                        hand_play_p,
                        self.play_cls_proj(cls),
                        self.subset_mem,
                        tok_valid[:, :HAND_WINDOW],
                        action_mask[:, :637],
                    ).to(play_logits.dtype)
                )
            if self.tt_subset_bond > 0:
                play_logits = play_logits + self._play_tt_subset_residual(
                    hand_play_p,
                    self.subset_mem,
                    tok_valid[:, :HAND_WINDOW],
                    action_mask[:, :637],
                ).to(play_logits.dtype)
            if self.loo_counterfactual_dim > 0:
                play_logits = play_logits + self._loo_counterfactual_residual(
                    play_previews,
                    action_mask[:, :637],
                ).to(play_logits.dtype)
            if self.hyperbolic_geometry_dim > 0:
                play_logits = play_logits + self._hyperbolic_geometry_residual(
                    play_h,
                    self.play_cls_proj(cls),
                    action_mask[:, :637],
                ).to(play_logits.dtype)
            if self.play_card_joker_graph_dim > 0:
                play_logits = play_logits + (
                    self._play_card_joker_graph_residual(
                        play_h,
                        ent,
                        tok_valid,
                        tok_kind,
                        action_mask[:, :637],
                    ).to(play_logits.dtype)
                )
            if self.play_recurrent_refine_dim > 0:
                play_logits = play_logits + (
                    self._play_recurrent_refine_residual(
                        play_h,
                        self.play_cls_proj(cls),
                        action_mask[:, :637],
                    ).to(play_logits.dtype)
                )
            if self.inverse_dynamics_dim > 0:
                (
                    _,
                    inverse_dynamics_action_embed,
                    inverse_dynamics_policy_delta,
                ) = self._inverse_dynamics_policy_outputs(
                    inverse_dynamics_public_cls,
                    play_h,
                    action_mask[:, :637],
                )
                play_logits = play_logits + inverse_dynamics_policy_delta.to(
                    play_logits.dtype
                )
            if self.logged_q_lambda_dim > 0:
                (
                    logged_q_lambda_online_q,
                    logged_q_lambda_public_v,
                    logged_q_lambda_target_q,
                    logged_q_lambda_target_v,
                    logged_q_lambda_policy_delta,
                ) = self._logged_q_lambda_outputs(
                    play_h,
                    cls,
                    action_mask[:, :637],
                )
                play_logits = play_logits + logged_q_lambda_policy_delta.to(
                    play_logits.dtype
                )
            if self.hindsight_goal_dim > 0:
                (
                    hindsight_goal_q,
                    hindsight_goal_v,
                    hindsight_goal_delta,
                ) = self._hindsight_goal_outputs(
                    play_h,
                    cls,
                    action_mask[:, :637],
                )
                play_logits = play_logits + hindsight_goal_delta.to(
                    play_logits.dtype
                )
            if self.diffusion_refiner_dim > 0:
                (
                    diffusion_bit_logits,
                    diffusion_bit_targets,
                    diffusion_top_indices,
                    diffusion_delta,
                ) = self._discrete_diffusion_refiner_outputs(
                    play_previews,
                    self.play_cls_proj(cls),
                    tok_valid[:, :HAND_WINDOW],
                    action_mask[:, :NUM_SUBSETS],
                    play_logits,
                )
                play_logits = play_logits + diffusion_delta.to(play_logits.dtype)
            if self.q_guided_replanning_dim > 0:
                if world_model_play is None:
                    raise RuntimeError(
                        "q-guided replanning requires the public world model"
                    )
                play_logits = play_logits + (
                    self._q_guided_replanning_residual(
                        play_h,
                        play_logits,
                        world_model_play,
                        cls,
                        global_feats,
                        action_mask[:, :637],
                    ).to(play_logits.dtype)
                )
            if self.autoregressive_subset_dim > 0:
                (
                    autoregressive_subset_delta,
                    autoregressive_subset_log_q,
                    autoregressive_subset_size_probs,
                    autoregressive_subset_pointer_entropy,
                ) = self._autoregressive_subset_policy_outputs(
                    hand_play_p,
                    self.play_cls_proj(cls),
                    tok_valid[:, :HAND_WINDOW],
                    action_mask[:, :NUM_SUBSETS],
                )
                play_logits = play_logits + autoregressive_subset_delta.to(
                    play_logits.dtype
                )
            if self.node_action_trees > 0:
                play_logits = play_logits + self._node_action_residual(
                    play_previews,
                    global_feats,
                    action_mask[:, :NUM_SUBSETS],
                ).to(play_logits.dtype)

            # Kept-card embeddings after discarding subset s (also projected in ds=64 first).
            hand_disc_p = self.disc_sub_proj(hand_win)  # (B, 10, ds)
            hand_kept_p = self.disc_kept_proj(hand_win)  # (B, 10, ds)
            disc_sub_emb = torch.einsum("sn,bnd->bsd", sub_mean_w, hand_disc_p)
            if self.gated_set_statistics:
                disc_set_stat = self._normalized_subset_max_delta(
                    hand_disc_p,
                    disc_sub_emb,
                    self.subset_mem,
                    tok_valid[:, :HAND_WINDOW],
                )
                disc_sub_emb = disc_sub_emb + (
                    self.disc_set_stat_gate.to(disc_sub_emb.dtype)
                    * disc_set_stat.to(disc_sub_emb.dtype)
                )
            if hand_ms_summary is not None:
                if self.cfg.hand_summary_film:
                    summary_expanded = hand_ms_summary.unsqueeze(1).expand(
                        -1, disc_sub_emb.shape[1], -1
                    )
                    disc_sub_emb = disc_sub_emb + self.disc_hand_summary_film(
                        torch.cat([disc_sub_emb, summary_expanded], dim=-1)
                    )
                else:
                    disc_sub_emb = disc_sub_emb + self.disc_hand_summary_out(
                        hand_ms_summary
                    ).unsqueeze(1)
            if self.cfg.pool_max:
                disc_sub_emb = disc_sub_emb + self._subset_max_pool(
                    hand_disc_p, sub_mem, tok_valid[:, :HAND_WINDOW]
                )
            if self.cfg.sub_attn:
                _disc_ctx = self._subset_attn(
                    hand_disc_p,
                    disc_sub_emb,
                    sub_mem,
                    tok_valid[:, :HAND_WINDOW],
                    q_proj=self.disc_sub_attn_q if self.cfg.sub_attn_learned_qkv else None,
                    k_proj=self.disc_sub_attn_k if self.cfg.sub_attn_learned_qkv else None,
                    v_proj=self.disc_sub_attn_v if self.cfg.sub_attn_learned_qkv else None,
                    o_proj=self.disc_sub_attn_o if self.cfg.sub_attn_learned_qkv else None,
                    slot_gate=self.disc_attn_slot_gate if self.cfg.sub_attn_slot_gates else None,
                    temperature_log=self.disc_sub_attn_log_temp if self.cfg.sub_attn_learnable_temp else None,
                )
                if not self.cfg.sub_attn_post_fusion:
                    disc_sub_emb = disc_sub_emb + self.disc_attn_gate.to(_disc_ctx.dtype) * _disc_ctx
            kept_valid_sum = (hand_kept_p * hand_win_valid.unsqueeze(-1)).sum(dim=1, keepdim=True)
            kept_sub_sum = torch.einsum("sn,bnd->bsd", sub_mem, hand_kept_p)
            n_valid = hand_win_valid.sum(dim=1, keepdim=True)  # (B, 1)
            sub_lens = sub_mem.sum(dim=1, keepdim=False).unsqueeze(0)  # (1, 637)
            kept_cnt = (n_valid - sub_lens).clamp(min=1.0).unsqueeze(-1)  # (B, 637, 1)
            kept_emb = (kept_valid_sum - kept_sub_sum) / kept_cnt

            disc_h = F.silu(disc_sub_emb + kept_emb + self.disc_cls_proj(cls).unsqueeze(1))
            if self.cfg.sub_attn and self.cfg.sub_attn_post_fusion:
                disc_h = disc_h + self.disc_attn_gate.to(_disc_ctx.dtype) * _disc_ctx
            if self.cfg.sub_attn and self.cfg.sub_attn_dual_injection:
                disc_h = disc_h + self.disc_attn_post_gate.to(_disc_ctx.dtype) * _disc_ctx
            disc_logits = self.disc_out(disc_h).squeeze(-1)  # (B, 637)
            if self.subset_cardinality_calibration:
                disc_logits = disc_logits + self.disc_cardinality_bias.to(
                    disc_logits.dtype
                )[self.subset_cardinality_index]
            if self.phase_head_lora_rank > 0:
                disc_logits = disc_logits + self._phase_head_lora_delta(
                    "r1_discard", disc_h, 1, phase_head_route
                ).squeeze(-1)
            if role_disc_input is not None:
                disc_logits = disc_logits + self.shared_card_role_future_disc_head(
                    role_disc_input
                ).squeeze(-1)
            if pointer_subset_features is not None:
                disc_logits = disc_logits + self.pointer_subset_disc_scorer(
                    pointer_subset_features
                ).squeeze(-1)
            if subset_pair_interaction is not None:
                disc_logits = disc_logits + (
                    self.subset_pair_interaction_disc_gate.to(disc_logits.dtype)
                    * subset_pair_interaction.to(disc_logits.dtype)
                )
            shared_disc_hidden = None
            if self.shared_candidate_projection_dim > 0:
                shared_disc_hidden = self.shared_candidate_encoder(disc_h)
                disc_logits = disc_logits + self.shared_candidate_disc_head(
                    shared_disc_hidden
                ).squeeze(-1)
            if self.card_subset_value_dim > 0:
                disc_card_values = self.disc_card_value_head(hand_win).squeeze(-1)
                disc_card_values = disc_card_values * hand_win_valid
                disc_card_delta = torch.einsum(
                    "sn,bn->bs", sub_mean_w, disc_card_values
                )
                disc_logits = disc_logits + disc_card_delta
            if self.card_role_head_dim > 0:
                disc_roles = self.disc_card_role_encoder(hand_win)
                disc_roles = disc_roles * hand_win_valid.unsqueeze(-1)
                disc_role_pool = torch.einsum(
                    "sn,bnd->bsd", sub_mean_w, disc_roles
                )
                disc_logits = disc_logits + self.disc_card_role_scorer(
                    disc_role_pool
                ).squeeze(-1)
            if self.candidate_attn_queries > 0:
                disc_context = self._candidate_context(
                    disc_h,
                    self.disc_candidate_queries,
                    action_mask[:, 637:1274],
                )
                disc_logits = disc_logits + self.disc_candidate_out(disc_context).squeeze(-1)
            # [v2] future-readout 修正（零初始化）
            if self.candidate_isab_dim > 0:
                disc_logits = disc_logits + self._candidate_isab_residual(
                    disc_h, action_mask[:, 637:1274], self.candidate_isab_disc_out
                )
            fut_disc = self.future_disc(disc_h).squeeze(-1)  # (B, 637)
            if role_disc_input is not None:
                fut_disc = fut_disc + self.shared_card_role_future_future_disc_head(
                    role_disc_input
                ).squeeze(-1)
            if shared_disc_hidden is not None:
                fut_disc = fut_disc + self.shared_candidate_future_disc_head(
                    shared_disc_hidden
                ).squeeze(-1)
            disc_logits = disc_logits + fut_disc
            if self.top_candidate_attn_k > 0:
                top_context, top_idx, top_valid = self._top_candidate_context(
                    disc_h,
                    disc_logits,
                    action_mask[:, 637:1274],
                    self.top_candidate_attn_k,
                )
                top_delta = torch.zeros_like(disc_logits)
                top_delta.scatter_(
                    1,
                    top_idx,
                    self.disc_top_candidate_out(top_context).squeeze(-1)
                    * top_valid.to(disc_logits.dtype),
                )
                disc_logits = disc_logits + top_delta
            if self.counterfactual_compare_dim > 0:
                # Compare play(S) against discard(S) and the cards retained after
                # discard(S) at the same subset index.  The readout heads start
                # at zero, so this branch is a policy-preserving residual.
                compare_hidden = F.silu(
                    self.counterfactual_play_proj(play_h)
                    + self.counterfactual_disc_proj(disc_h)
                    + self.counterfactual_kept_proj(kept_emb)
                )
                compare_pair = torch.tanh(
                    self.counterfactual_pair_proj(compare_hidden)
                )
                play_logits = play_logits + self.counterfactual_play_out(
                    compare_pair
                ).squeeze(-1)
                disc_logits = disc_logits + self.counterfactual_disc_out(
                    compare_pair
                ).squeeze(-1)
                if self.counterfactual_future:
                    counterfactual_future_play = (
                        self.counterfactual_future_play_out(compare_pair).squeeze(-1)
                    )
                    counterfactual_future_disc = (
                        self.counterfactual_future_disc_out(compare_pair).squeeze(-1)
                    )
                    # These readouts are future-conditioned policy corrections:
                    # expose them both in the current logits and future_corr so
                    # future_coef can train the shared counterfactual pair.
                    fut_play = fut_play + counterfactual_future_play
                    fut_disc = fut_disc + counterfactual_future_disc
                    play_logits = play_logits + counterfactual_future_play
                    disc_logits = disc_logits + counterfactual_future_disc

        play_logits = play_logits.float()
        disc_logits = disc_logits.float()
        # [v2] 出牌/弃牌的 future-readout（后面与其它动作族的值一起拼进 future_corr）
        fut_play_f = fut_play.float()
        fut_disc_f = fut_disc.float()

        # ---- 2) Global Meta Actions (9) ----
        meta_logits = self.meta_head(cls)  # (B, 9)
        if self.phase_head_lora_rank > 0:
            meta_hidden = F.gelu(self.meta_head[0](cls))
            for route_id in range(5):
                meta_logits = meta_logits + self._phase_head_lora_delta(
                    f"r{route_id}_meta",
                    meta_hidden,
                    route_id,
                    phase_head_route,
                )

        # ---- 3) Entity Pointer Heads ----
        def score_zone(
            zone_slice: slice,
            head: nn.Module,
            lora_key: str | None = None,
            route_id: int | None = None,
        ) -> torch.Tensor:
            z = ent[:, zone_slice]  # (B, K, D)
            c = cls.unsqueeze(1).expand(-1, z.shape[1], -1)
            score_input = torch.cat([z, c], dim=-1)
            scores = head(score_input)
            if (
                self.phase_head_lora_rank > 0
                and lora_key is not None
                and route_id is not None
            ):
                hidden = F.gelu(head[0](score_input))
                scores = scores + self._phase_head_lora_delta(
                    lora_key, hidden, route_id, phase_head_route
                )
            return scores

        shop_pair = score_zone(
            SHOP_CARD_SLICE, self.buy_shop_head, "r2_buy_shop", 2
        )  # (B, 6, 2)
        buy_shop_logits = shop_pair[:, :, 0]  # (B, 6)
        buy_and_use_logits = shop_pair[:, :, 1]  # (B, 6)
        voucher_logits = score_zone(
            VOUCHER_SLICE, self.voucher_head, "r2_voucher", 2
        ).squeeze(-1)  # (B, 4)
        booster_logits = score_zone(
            BOOSTER_SLICE, self.booster_head, "r2_booster", 2
        ).squeeze(-1)  # (B, 4)
        pack_logits = score_zone(
            PACK_SLICE, self.pack_head, "r3_pack", 3
        ).squeeze(-1)  # (B, 6)
        sell_joker_logits = score_zone(
            JOKER_SLICE, self.sell_joker_head, "r2_sell_joker", 2
        ).squeeze(-1)  # (B, 12)
        cons_pair = score_zone(
            CONSUMABLE_SLICE, self.consumable_head, "r2_consumable", 2
        )  # (B, 6, 2)
        sell_cons_logits = cons_pair[:, :, 0]  # (B, 6)
        use_cons_logits = cons_pair[:, :, 1]  # (B, 6)

        # ---- 4) Pure-RL Learned Ordering Heads (adjacent pairs) ----
        jokers = ent[:, JOKER_SLICE]  # (B, 12, D)
        c_j = cls.unsqueeze(1).expand(b, 11, d)
        swap_joker_input = torch.cat([jokers[:, :-1], jokers[:, 1:], c_j], dim=-1)
        swap_joker_logits = self.swap_joker_head(swap_joker_input).squeeze(-1)
        if self.phase_head_lora_rank > 0:
            swap_joker_hidden = F.gelu(self.swap_joker_head[0](swap_joker_input))
            swap_joker_logits = swap_joker_logits + self._phase_head_lora_delta(
                "r1_swap_joker", swap_joker_hidden, 1, phase_head_route
            ).squeeze(-1)

        hand_all = ent[:, HAND_SLICE]  # (B, 16, D)
        c_h = cls.unsqueeze(1).expand(b, 15, d)
        swap_hand_input = torch.cat([hand_all[:, :-1], hand_all[:, 1:], c_h], dim=-1)
        swap_hand_logits = self.swap_hand_head(swap_hand_input).squeeze(-1)
        if self.phase_head_lora_rank > 0:
            swap_hand_hidden = F.gelu(self.swap_hand_head[0](swap_hand_input))
            swap_hand_logits = swap_hand_logits + self._phase_head_lora_delta(
                "r1_swap_hand", swap_hand_hidden, 1, phase_head_route
            ).squeeze(-1)

        # ---- 5) Consumable Target Selection (16 cards + Confirm + Cancel) ----
        target_card_logits = score_zone(
            HAND_SLICE, self.target_card_head, "r4_target_card", 4
        ).squeeze(-1)  # (B, 16)
        target_ctrl_logits = self.target_ctrl_head(cls)  # (B, 2)
        if self.phase_head_lora_rank > 0:
            target_ctrl_hidden = F.gelu(self.target_ctrl_head[0](cls))
            target_ctrl_logits = target_ctrl_logits + self._phase_head_lora_delta(
                "r3_target_ctrl", target_ctrl_hidden, 3, phase_head_route
            )
            target_ctrl_logits = target_ctrl_logits + self._phase_head_lora_delta(
                "r4_target_ctrl", target_ctrl_hidden, 4, phase_head_route
            )

        # ---- [v3] 逐动作价值读数（12 步后价值），按 action 顺序拼成 (B, ACTION_DIM) ----
        # 这样**每个动作族**（meta / 买商店卡 / 买券 / 开包 / 选包牌 / 卖小丑 / 卖·用消耗品 /
        # 交换 / 选目标 / 确认取消）都有逐候选的价值估算，训练时只在被选中的动作上监督。
        fut_meta_v = self.fut_meta(cls)  # (B, 9)
        fut_shop_pair = score_zone(SHOP_CARD_SLICE, self.fut_buy_shop)  # (B, 6, 2)
        fut_buy_v = fut_shop_pair[:, :, 0]
        fut_buy_use_v = fut_shop_pair[:, :, 1]
        fut_voucher_v = score_zone(VOUCHER_SLICE, self.fut_voucher).squeeze(-1)
        fut_booster_v = score_zone(BOOSTER_SLICE, self.fut_booster).squeeze(-1)
        fut_pack_v = score_zone(PACK_SLICE, self.fut_pack).squeeze(-1)
        fut_sell_joker_v = score_zone(JOKER_SLICE, self.fut_sell_joker).squeeze(-1)
        fut_cons_pair = score_zone(CONSUMABLE_SLICE, self.fut_consumable)  # (B, 6, 2)
        fut_sell_cons_v = fut_cons_pair[:, :, 0]
        fut_use_cons_v = fut_cons_pair[:, :, 1]
        fut_swap_joker_v = self.fut_swap_joker(
            torch.cat([jokers[:, :-1], jokers[:, 1:], c_j], dim=-1)
        ).squeeze(-1)
        fut_swap_hand_v = self.fut_swap_hand(
            torch.cat([hand_all[:, :-1], hand_all[:, 1:], c_h], dim=-1)
        ).squeeze(-1)
        fut_target_card_v = score_zone(HAND_SLICE, self.fut_target_card).squeeze(-1)
        fut_target_ctrl_v = self.fut_target_ctrl(cls)  # (B, 2)
        future_corr = torch.cat(
            [
                fut_play_f,        # 637
                fut_disc_f,        # 637
                fut_meta_v,        # 9
                fut_buy_v,         # 6
                fut_buy_use_v,     # 6
                fut_voucher_v,     # 4
                fut_booster_v,     # 4
                fut_pack_v,        # 6
                fut_sell_joker_v,  # 12
                fut_sell_cons_v,   # 6
                fut_use_cons_v,    # 6
                fut_swap_joker_v,  # 11
                fut_swap_hand_v,   # 15
                fut_target_card_v, # 16
                fut_target_ctrl_v, # 2
            ],
            dim=-1,
        )
        assert future_corr.shape[-1] == ACTION_DIM

        raw_logits = torch.cat(
            [
                play_logits,  # 637
                disc_logits,  # 637
                meta_logits,  # 9
                buy_shop_logits,  # 6
                buy_and_use_logits,  # 6
                voucher_logits,  # 4
                booster_logits,  # 4
                pack_logits,  # 6
                sell_joker_logits,  # 12
                sell_cons_logits,  # 6
                use_cons_logits,  # 6
                swap_joker_logits,  # 11
                swap_hand_logits,  # 15
                target_card_logits,  # 16
                target_ctrl_logits,  # 2
            ],
            dim=-1,
        )
        assert raw_logits.shape[-1] == ACTION_DIM
        if self.public_win_family_slope:
            # Intentionally call aux_head only with the public CLS. Never use
            # cls_priv here: policy logits must remain independent of private
            # deck-order features even though this reuses a critic-side head.
            public_win_logit = self.aux_head(cls)[:, 0].float()
            public_win_centered = 2.0 * torch.sigmoid(public_win_logit) - 1.0
            family_counts = torch.tensor(
                [637, 637, 9, 6, 6, 4, 4, 6, 12, 6, 6, 11, 15, 16, 2],
                device=raw_logits.device,
                dtype=torch.long,
            )
            family_scales = (
                self.public_win_slope.float().unsqueeze(0)
                * public_win_centered.unsqueeze(1)
            )
            raw_logits = raw_logits + torch.repeat_interleave(
                family_scales, family_counts, dim=1
            )
        if self.hierarchical_family_gate:
            family_offsets = self.family_gate(cls).float()
            family_counts = torch.tensor(
                [637, 637, 9, 6, 6, 4, 4, 6, 12, 6, 6, 11, 15, 16, 2],
                device=family_offsets.device,
                dtype=torch.long,
            )
            raw_logits = raw_logits + torch.repeat_interleave(
                family_offsets, family_counts, dim=1
            )
        if self.availability_family_router:
            availability_features = self._availability_family_features(action_mask)
            availability_offsets = self.availability_family_gate(
                availability_features
            ).float()
            availability_family_counts = torch.tensor(
                [637, 637, 9, 6, 6, 4, 4, 6, 12, 6, 6, 11, 15, 16, 2],
                device=availability_offsets.device,
                dtype=torch.long,
            )
            raw_logits = raw_logits + torch.repeat_interleave(
                availability_offsets, availability_family_counts, dim=1
            )
        if self.family_evidence_router:
            family_offsets = self._family_evidence_offsets(
                raw_logits, action_mask
            )
            family_counts = torch.tensor(
                [637, 637, 9, 6, 6, 4, 4, 6, 12, 6, 6, 11, 15, 16, 2],
                device=family_offsets.device,
                dtype=torch.long,
            )
            raw_logits = raw_logits + torch.repeat_interleave(
                family_offsets, family_counts, dim=1
            )
        if self.family_entity_attn:
            ent_fp32 = ent.float()
            valid_entities = tok_valid.to(dtype=torch.bool)
            family_queries = self.family_entity_attn_queries.float()
            attention_scores = torch.einsum(
                "fd,btd->bft", family_queries, ent_fp32
            ) * (float(d) ** -0.5)
            attention_scores = attention_scores.masked_fill(
                ~valid_entities[:, None, :], -1e4
            )
            attention_weights = torch.softmax(attention_scores, dim=-1)
            attention_weights = attention_weights * valid_entities[:, None, :].float()
            attention_weights = attention_weights / attention_weights.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-8)
            family_context = torch.einsum(
                "bft,btd->bfd", attention_weights, ent_fp32
            )
            family_offsets = self.family_entity_attn_out(
                family_context
            ).squeeze(-1).float()
            family_offsets = torch.where(
                valid_entities.any(dim=1, keepdim=True),
                family_offsets,
                torch.zeros_like(family_offsets),
            )
            family_counts = torch.tensor(
                [637, 637, 9, 6, 6, 4, 4, 6, 12, 6, 6, 11, 15, 16, 2],
                device=family_offsets.device,
                dtype=torch.long,
            )
            raw_logits = raw_logits + torch.repeat_interleave(
                family_offsets, family_counts, dim=1
            )
        if self.phase_logit_residual_dim > 0:
            raw_logits = self._apply_phase_logit_residual(
                raw_logits, cls, global_feats[:, :7]
            )

        # Strict fp32 legality masking.
        masked_logits = raw_logits.masked_fill(~action_mask, -1e9)

        # Dual-phase HL-Gauss value heads（[v2] 吃特权特征：非对称 critic）。
        v_tac_logits = self.v_tac_head(cls_priv)
        v_mac_logits = self.v_mac_head(cls_priv)
        if self.phase_critic_residual_dim > 0:
            v_tac_logits, v_mac_logits = self._apply_phase_critic_residual(
                v_tac_logits,
                v_mac_logits,
                cls_priv,
                global_feats[:, :7],
            )
        v_tac = (F.softmax(v_tac_logits, dim=-1) * self.value_bin_centers).sum(dim=-1)
        v_mac = (F.softmax(v_mac_logits, dim=-1) * self.value_bin_centers).sum(dim=-1)

        # [v2] outcome 辅助头：预测本局是否会赢（训练时用）。
        aux_logit = self.aux_head(cls_priv)

        outputs = (
            masked_logits,
            v_tac,
            v_mac,
            v_tac_logits,
            v_mac_logits,
            aux_logit,
            future_corr,
        )
        extras: list[torch.Tensor] = []
        if return_temporal_memory:
            if temporal_memory_next is None:
                raise ValueError(
                    "return_temporal_memory requires temporal_memory_dim > 0"
                )
            extras.append(temporal_memory_next)
        if return_selective_ssm_state:
            if selective_ssm_state_next is None:
                raise ValueError(
                    "return_selective_ssm_state requires selective_ssm_memory_dim > 0"
                )
            extras.append(selective_ssm_state_next)
        if return_associative_delta_memory:
            if associative_memory_next is None:
                raise ValueError(
                    "return_associative_delta_memory requires "
                    "associative_delta_memory_dim > 0"
                )
            extras.append(associative_memory_next)
        if return_successor:
            if successor_play is None:
                raise RuntimeError(
                    "return_successor=True requires successor_future_dim > 0"
                )
            extras.append(successor_play)
        if return_temporal_cpc_latent:
            if temporal_cpc_latent is None:
                raise ValueError(
                    "return_temporal_cpc_latent requires temporal_cpc_dim > 0 "
                    "or inverse_dynamics_dim > 0"
                )
            extras.append(temporal_cpc_latent.detach())
        if return_world_model:
            if world_model_play is None:
                raise RuntimeError(
                    "return_world_model=True requires public_world_model_dim > 0"
                )
            extras.append(world_model_play)
        if return_quantile_risk:
            if quantile_play is None or quantile_baseline is None:
                raise ValueError(
                    "return_quantile_risk requires quantile_risk_dim > 0"
                )
            extras.append(quantile_play)
            extras.append(quantile_baseline)
        if return_episodic_retrieval:
            if not self.episodic_success_memory:
                raise RuntimeError(
                    "return_episodic_retrieval requires episodic_success_memory"
                )
            assert episodic_key is not None
            assert episodic_action_ids_t is not None
            assert episodic_weights_t is not None
            assert episodic_values_t is not None
            assert episodic_max_sim_t is not None
            extras.extend(
                (
                    episodic_key.detach(),
                    episodic_action_ids_t,
                    episodic_weights_t,
                    episodic_values_t,
                    episodic_max_sim_t,
                )
            )
        if return_option_critic:
            if (
                option_router_logits is None
                or option_termination_logits is None
                or option_selected is None
                or option_selected_mask is None
                or option_terminated_mask is None
            ):
                raise ValueError(
                    "return_option_critic requires option_critic_options > 0"
                )
            extras.append(option_router_logits)
            extras.append(option_termination_logits)
            extras.append(option_selected)
            extras.append(option_selected_mask)
            extras.append(option_terminated_mask)
        if return_inverse_dynamics_action_embed:
            if inverse_dynamics_action_embed is None:
                raise RuntimeError(
                    "return_inverse_dynamics_action_embed requires "
                    "inverse_dynamics_dim > 0"
                )
            extras.append(inverse_dynamics_action_embed)
        if return_logged_q_lambda:
            if (
                logged_q_lambda_online_q is None
                or logged_q_lambda_public_v is None
                or logged_q_lambda_target_q is None
                or logged_q_lambda_target_v is None
            ):
                raise RuntimeError(
                    "return_logged_q_lambda requires logged_q_lambda_dim > 0"
                )
            extras.append(logged_q_lambda_online_q)
            extras.append(logged_q_lambda_public_v)
            extras.append(logged_q_lambda_target_q)
            extras.append(logged_q_lambda_target_v)
        if return_hindsight_goal:
            if hindsight_goal_q is None or hindsight_goal_v is None:
                raise RuntimeError(
                    "return_hindsight_goal requires hindsight_goal_dim > 0"
                )
            extras.append(hindsight_goal_q)
            extras.append(hindsight_goal_v)
        if return_diffusion_refiner:
            if (
                diffusion_bit_logits is None
                or diffusion_bit_targets is None
                or diffusion_top_indices is None
            ):
                raise RuntimeError(
                    "return_diffusion_refiner requires diffusion_refiner_dim > 0"
                )
            extras.append(diffusion_bit_logits)
            extras.append(diffusion_bit_targets)
            extras.append(diffusion_top_indices)
        if return_local_trajectory_base:
            if local_trajectory_cls_base is None:
                raise RuntimeError(
                    "return_local_trajectory_base requires local_trajectory_dim > 0"
                )
            extras.append(local_trajectory_cls_base.detach())
        if return_autoregressive_subset:
            if (
                autoregressive_subset_log_q is None
                or autoregressive_subset_size_probs is None
                or autoregressive_subset_pointer_entropy is None
            ):
                raise RuntimeError(
                    "return_autoregressive_subset requires "
                    "autoregressive_subset_dim > 0"
                )
            extras.append(autoregressive_subset_log_q)
            extras.append(autoregressive_subset_size_probs)
            extras.append(autoregressive_subset_pointer_entropy)
        if return_masked_entity_reconstruction:
            if (
                mera_prediction is None
                or mera_target is None
                or mera_mask is None
                or mera_vicreg is None
            ):
                raise RuntimeError(
                    "return_masked_entity_reconstruction requires "
                    "masked_entity_reconstruction_dim > 0"
                )
            extras.append(mera_prediction)
            extras.append(mera_target)
            extras.append(mera_mask)
            extras.append(mera_vicreg)
        return outputs + tuple(extras)

    def hl_gauss_probs(self, targets: torch.Tensor) -> torch.Tensor:
        """Convert scalar targets into HL-Gauss smoothed categorical probabilities."""
        t = targets.clamp(self.cfg.value_min, self.cfg.value_max).unsqueeze(-1)  # (..., 1)
        edges = self.value_bin_edges
        cdf = 0.5 * (1.0 + torch.erf((edges - t) / (self.value_sigma * (2.0**0.5))))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)
        return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    def hl_gauss_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute HL-Gauss smoothed categorical cross-entropy loss (Farebrother et al., 2024)."""
        probs = self.hl_gauss_probs(targets)
        log_p = F.log_softmax(logits, dim=-1)
        return -(probs * log_p).sum(dim=-1)


def load_state_dict_compat(
    model: "BalatroEntityNet", state: dict[str, torch.Tensor]
) -> list[str]:
    """[v2 兼容] 旧检查点（global_proj 输入 272 列）补 0 列后载入 279 列的新模型。

    [v2] 旧检查点也没有 `priv_proj.*` / `aux_head.*`（非对称 critic 与 outcome 辅助头的新参数）：
    这些键保留模型的当前初始化（priv_proj 零初始化 → 行为与 v1 完全一致）。
    返回被补齐/新增的键名列表（去重后）。
    """
    target = model.state_dict()
    fixed: dict[str, torch.Tensor] = {}
    patched: list[str] = []
    for k, t in target.items():
        v = state.get(k)
        if v is None:
            fixed[k] = t  # 新参数：保留模型初始化
            patched.append(k)
            continue
        subset_projection_keys = {
            "play_sub_proj.weight",
            "play_prev_proj.weight",
            "play_cls_proj.weight",
            "disc_sub_proj.weight",
            "disc_kept_proj.weight",
            "disc_cls_proj.weight",
        }
        subset_two_sided_keys = {
            "future_play.0.weight",
            "future_disc.0.weight",
        }
        if (
            torch.is_tensor(v)
            and k in subset_projection_keys
            and v.shape[1] == t.shape[1]
            and v.shape[0] < t.shape[0]
        ):
            newv = torch.zeros_like(t)
            newv[: v.shape[0]].copy_(v.to(t.dtype))
            fixed[k] = newv
            patched.append(k)
        elif (
            torch.is_tensor(v)
            and k in subset_two_sided_keys
            and v.shape[0] < t.shape[0]
            and v.shape[1] < t.shape[1]
        ):
            newv = torch.zeros_like(t)
            newv[: v.shape[0], : v.shape[1]].copy_(v.to(t.dtype))
            fixed[k] = newv
            patched.append(k)
        elif (
            torch.is_tensor(v)
            and v.dim() == 2
            and tuple(v.shape) != tuple(t.shape)
            and k.endswith("global_proj.0.weight")
        ):
            newv = torch.zeros_like(t)
            cols = min(int(v.shape[1]), int(t.shape[1]))
            newv[:, :cols] = v[:, :cols].to(t.dtype)
            fixed[k] = newv
            patched.append(k)
        elif (
            torch.is_tensor(v)
            and v.dim() == 2
            and tuple(v.shape) != tuple(t.shape)
            and v.shape[1] == t.shape[1]
        ):
            # [v2.1] 输出维变宽（如 aux_head 1 → 2）：旧行照抄，新行留模型初始化
            newv = t.clone()
            rows = min(int(v.shape[0]), int(t.shape[0]))
            newv[:rows] = v[:rows].to(t.dtype)
            fixed[k] = newv
            patched.append(k)
        elif (
            torch.is_tensor(v)
            and v.dim() == 2
            and tuple(v.shape) != tuple(t.shape)
            and v.shape[0] == t.shape[0]
            and v.shape[1] < t.shape[1]
        ):
            # [v3] 输入维变宽（如 priv_proj 42 → 86）：旧列照抄，新列留 0（零 = 没信息）
            newv = torch.zeros_like(t)
            cols = min(int(v.shape[1]), int(t.shape[1]))
            newv[:, :cols] = v[:, :cols].to(t.dtype)
            fixed[k] = newv
            patched.append(k)
        elif torch.is_tensor(v) and v.dim() == 1 and tuple(v.shape) != tuple(t.shape):
            newv = t.clone()
            rows = min(int(v.shape[0]), int(t.shape[0]))
            newv[:rows] = v[:rows].to(t.dtype)
            fixed[k] = newv
            patched.append(k)
        else:
            fixed[k] = v
    model.load_state_dict(fixed)
    patched_set = set(patched)
    for index, block in enumerate(getattr(model, "blocks", ())):
        prefix = f"blocks.{index}."
        if any(key.startswith(prefix + "dora_") for key in patched_set):
            block.reset_dora_magnitudes()
    return patched
