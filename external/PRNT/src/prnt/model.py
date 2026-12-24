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

from dataclasses import dataclass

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
    # [v3.3 · 结构] 子集内「小注意力」：query = 子集均值嵌入，key/value = 它的成员牌嵌入，
    # 走一次单头掩码注意力得到一个上下文向量，加到子集表示上（门控 `*_attn_gate` 零初始化）。
    # 相比 mean/max 池化：能按子集动态地「注意」某张牌（例如只对成对的那两张加权）。
    # ⚠️ 会多 2 个标量参数（gate）⇒ 打开后旧 ckpt 需要 `load_state_dict_compat` 补零（已支持）。
    sub_attn: bool = False


class EntityTransformerBlock(nn.Module):
    """Pre-Norm Transformer block using Flash/SDPA attention with additive structural bias."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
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

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, s, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, S, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        out = out.transpose(1, 2).contiguous().view(b, s, d)
        x = x + self.proj(out)

        h2 = self.norm2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2)))
        return x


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
        self.in_norm = nn.LayerNorm(d)

        # Learned relative-slot bias for Joker-Joker (offsets -11..+11) and Hand-Hand (-15..+15).
        # Unordered zones (Shop/Consumables/Vouchers/Boosters/Pack) get zero positional bias.
        self.joker_rel_bias = nn.Parameter(torch.zeros(self.cfg.n_heads, 23))
        self.hand_rel_bias = nn.Parameter(torch.zeros(self.cfg.n_heads, 31))

        # Transformer encoder stack.
        self.blocks = nn.ModuleList(
            [
                EntityTransformerBlock(d, self.cfg.n_heads, self.cfg.d_ff)
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d)

        # ---- Specialized Policy Heads (always evaluated in fp32) ----
        # 1) Play subset head (637): combines pooled subset cards + exact preview features + cls.
        self.play_sub_proj = nn.Linear(d, ds)
        self.play_prev_proj = nn.Linear(D_PREVIEW, ds)
        self.play_cls_proj = nn.Linear(d, ds, bias=False)
        self.play_out = nn.Linear(ds, 1)
        # [v3.3 · 结构] 子集内小注意力的门控（零初始化 ⇒ 初始对 logits 零贡献，行为同 v3.2）。
        # 只有打开 `sub_attn` 才建这两个参数 ⇒ `sub_attn=False` 的 state_dict 与 v3.2 **逐键一致**
        # （这样老 checkpoint 能原样载入，打开开关时由 `load_state_dict_compat` 补零初始化）。
        if self.cfg.sub_attn:
            self.play_attn_gate = nn.Parameter(torch.zeros(1))
            self.disc_attn_gate = nn.Parameter(torch.zeros(1))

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
            nn.Linear(d, 4),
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

        self._init_weights()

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
    def _subset_attn(
        card_p: torch.Tensor, query: torch.Tensor, sub_mem: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        """[v3.3] 子集内单头掩码注意力：`(B,10,ds)` + `(B,637,ds)` + `(637,10)` + `(B,10)` → `(B,637,ds)`。

        query = 子集均值嵌入（`play_sub_emb` / `disc_sub_emb`），key/value = 该子集的成员牌嵌入。
        成员资格 = `sub_mem ∧ valid`；**没有合法成员的行权重全 0**（不会出 NaN）。
        softmax 在 fp32 里做（bf16 softmax 容易溢），结果再转回 bf16。
        """
        b, n_slots, ds = card_p.shape
        n_sub = int(query.shape[1])
        scale = float(ds) ** -0.5
        logits = torch.einsum("bsd,bnd->bsn", query, card_p) * scale  # (B,637,10)
        member = sub_mem.to(torch.bool).view(1, n_sub, n_slots) & valid.to(torch.bool).view(
            b, 1, n_slots
        )
        # 用 -1e4 而不是 -inf：整行都被遮住时 softmax 仍能算（后面再用 has 归零）
        logits = logits.masked_fill(~member, -1e4)
        w = torch.softmax(logits.float(), dim=-1)
        has = member.any(dim=-1, keepdim=True)
        w = torch.where(has, w, torch.zeros_like(w)).to(card_p.dtype)
        return torch.einsum("bsn,bnd->bsd", w, card_p)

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
            # [v3] Boss 建模：把 boss id 的 learned embedding 加进 cls（零初始化，旧模型不受影响）
            boss_id = torch.round(global_feats[:, 46] * 30.0).long().clamp(0, 30)
            cls_in = cls_in + self.boss_emb(boss_id).unsqueeze(1)
            x = self.in_norm(torch.cat([cls_in, ent_in], dim=1))  # (B, 55, D)

            # Build additive SDPA mask: structural bias + -inf on invalid key tokens.
            attn_bias = self._build_structural_bias(device, x.dtype)  # (1, H, 55, 55)
            valid_seq = torch.cat(
                [torch.ones((b, 1), device=device, dtype=torch.bool), tok_valid], dim=1
            )  # (B, 55)
            pad_bias = torch.zeros((b, 1, 1, MAX_TOKENS + 1), device=device, dtype=x.dtype)
            pad_bias = pad_bias.masked_fill(~valid_seq[:, None, None, :], float("-inf"))
            full_bias = attn_bias + pad_bias

            for blk in self.blocks:
                x = blk(x, full_bias)
            x = self.out_norm(x)

        # Strictly upcast trunk outputs to fp32 for policy/value heads.
        x_fp32 = x.float()
        return x_fp32[:, 0], x_fp32[:, 1:]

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
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Return `(masked_logits, v_tac, v_mac, v_tac_logits, v_mac_logits, aux_logit, future_corr)`.

        [v2] `priv_feats` (可选) 只喂给 value / aux 头（非对称 critic）；策略头仍然只用
        `cls`（公开信息）。不传则与 v1 行为一致。
        """
        cls, ent = self.encode(global_feats, tok_valid, tok_kind, tok_center, tok_slot, tok_feats)
        b, _, d = ent.shape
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
            hand_play_p = self.play_sub_proj(hand_win)  # (B, 10, ds)
            sub_dtype = hand_play_p.dtype
            sub_mean_w = self.subset_mean_w.to(sub_dtype)
            sub_mem = self.subset_mem.to(sub_dtype)
            hand_win_valid = tok_valid[:, :HAND_WINDOW].to(sub_dtype)  # (B, 10)

            play_sub_emb = torch.einsum("sn,bnd->bsd", sub_mean_w, hand_play_p)  # (B, 637, ds)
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
                    hand_play_p, play_sub_emb, sub_mem, tok_valid[:, :HAND_WINDOW]
                )
                play_sub_emb = play_sub_emb + self.play_attn_gate.to(_attn_ctx.dtype) * _attn_ctx
            play_h = F.silu(
                play_sub_emb
                + self.play_prev_proj(play_previews.to(sub_dtype))
                + self.play_cls_proj(cls).unsqueeze(1)
            )
            play_logits = self.play_out(play_h).squeeze(-1)  # (B, 637)
            # [v2] future-readout 修正（零初始化 → 初始为 0，不改 v1 行为）
            fut_play = self.future_play(play_h).squeeze(-1)  # (B, 637)
            play_logits = play_logits + fut_play

            # Kept-card embeddings after discarding subset s (also projected in ds=64 first).
            hand_disc_p = self.disc_sub_proj(hand_win)  # (B, 10, ds)
            hand_kept_p = self.disc_kept_proj(hand_win)  # (B, 10, ds)
            disc_sub_emb = torch.einsum("sn,bnd->bsd", sub_mean_w, hand_disc_p)
            if self.cfg.pool_max:
                disc_sub_emb = disc_sub_emb + self._subset_max_pool(
                    hand_disc_p, sub_mem, tok_valid[:, :HAND_WINDOW]
                )
            if self.cfg.sub_attn:
                _disc_ctx = self._subset_attn(
                    hand_disc_p, disc_sub_emb, sub_mem, tok_valid[:, :HAND_WINDOW]
                )
                disc_sub_emb = disc_sub_emb + self.disc_attn_gate.to(_disc_ctx.dtype) * _disc_ctx
            kept_valid_sum = (hand_kept_p * hand_win_valid.unsqueeze(-1)).sum(dim=1, keepdim=True)
            kept_sub_sum = torch.einsum("sn,bnd->bsd", sub_mem, hand_kept_p)
            n_valid = hand_win_valid.sum(dim=1, keepdim=True)  # (B, 1)
            sub_lens = sub_mem.sum(dim=1, keepdim=False).unsqueeze(0)  # (1, 637)
            kept_cnt = (n_valid - sub_lens).clamp(min=1.0).unsqueeze(-1)  # (B, 637, 1)
            kept_emb = (kept_valid_sum - kept_sub_sum) / kept_cnt

            disc_h = F.silu(disc_sub_emb + kept_emb + self.disc_cls_proj(cls).unsqueeze(1))
            disc_logits = self.disc_out(disc_h).squeeze(-1)  # (B, 637)
            # [v2] future-readout 修正（零初始化）
            fut_disc = self.future_disc(disc_h).squeeze(-1)  # (B, 637)
            disc_logits = disc_logits + fut_disc

        play_logits = play_logits.float()
        disc_logits = disc_logits.float()
        # [v2] 出牌/弃牌的 future-readout（后面与其它动作族的值一起拼进 future_corr）
        fut_play_f = fut_play.float()
        fut_disc_f = fut_disc.float()

        # ---- 2) Global Meta Actions (9) ----
        meta_logits = self.meta_head(cls)  # (B, 9)

        # ---- 3) Entity Pointer Heads ----
        def score_zone(zone_slice: slice, head: nn.Module) -> torch.Tensor:
            z = ent[:, zone_slice]  # (B, K, D)
            c = cls.unsqueeze(1).expand(-1, z.shape[1], -1)
            return head(torch.cat([z, c], dim=-1))

        shop_pair = score_zone(SHOP_CARD_SLICE, self.buy_shop_head)  # (B, 6, 2)
        buy_shop_logits = shop_pair[:, :, 0]  # (B, 6)
        buy_and_use_logits = shop_pair[:, :, 1]  # (B, 6)
        voucher_logits = score_zone(VOUCHER_SLICE, self.voucher_head).squeeze(-1)  # (B, 4)
        booster_logits = score_zone(BOOSTER_SLICE, self.booster_head).squeeze(-1)  # (B, 4)
        pack_logits = score_zone(PACK_SLICE, self.pack_head).squeeze(-1)  # (B, 6)
        sell_joker_logits = score_zone(JOKER_SLICE, self.sell_joker_head).squeeze(-1)  # (B, 12)
        cons_pair = score_zone(CONSUMABLE_SLICE, self.consumable_head)  # (B, 6, 2)
        sell_cons_logits = cons_pair[:, :, 0]  # (B, 6)
        use_cons_logits = cons_pair[:, :, 1]  # (B, 6)

        # ---- 4) Pure-RL Learned Ordering Heads (adjacent pairs) ----
        jokers = ent[:, JOKER_SLICE]  # (B, 12, D)
        c_j = cls.unsqueeze(1).expand(b, 11, d)
        swap_joker_logits = self.swap_joker_head(
            torch.cat([jokers[:, :-1], jokers[:, 1:], c_j], dim=-1)
        ).squeeze(-1)  # (B, 11)

        hand_all = ent[:, HAND_SLICE]  # (B, 16, D)
        c_h = cls.unsqueeze(1).expand(b, 15, d)
        swap_hand_logits = self.swap_hand_head(
            torch.cat([hand_all[:, :-1], hand_all[:, 1:], c_h], dim=-1)
        ).squeeze(-1)  # (B, 15)

        # ---- 5) Consumable Target Selection (16 cards + Confirm + Cancel) ----
        target_card_logits = score_zone(HAND_SLICE, self.target_card_head).squeeze(-1)  # (B, 16)
        target_ctrl_logits = self.target_ctrl_head(cls)  # (B, 2)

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

        # Strict fp32 legality masking.
        masked_logits = raw_logits.masked_fill(~action_mask, -1e9)

        # Dual-phase HL-Gauss value heads（[v2] 吃特权特征：非对称 critic）。
        v_tac_logits = self.v_tac_head(cls_priv)
        v_mac_logits = self.v_mac_head(cls_priv)
        v_tac = (F.softmax(v_tac_logits, dim=-1) * self.value_bin_centers).sum(dim=-1)
        v_mac = (F.softmax(v_mac_logits, dim=-1) * self.value_bin_centers).sum(dim=-1)

        # [v2] outcome 辅助头：预测本局是否会赢（训练时用）。
        aux_logit = self.aux_head(cls_priv).squeeze(-1)

        return (
            masked_logits,
            v_tac,
            v_mac,
            v_tac_logits,
            v_mac_logits,
            aux_logit,
            future_corr,
        )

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
        if (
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
    return patched
