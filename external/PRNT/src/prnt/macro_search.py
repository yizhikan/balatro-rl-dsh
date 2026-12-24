"""Macro 1-step lookahead（"要不要花这笔钱 / 选哪个盲注 / 买哪张"）。

战术搜索（search.py，出牌阶段）实测无增益（400 局 +0.75pp，p=0.65），原因：
败局大多是**宏观决策**（选盲注/跳过/商店买卖/开包）造成的，而不是出牌。

这里做的是便宜得多的 **macro 1 步前瞻**：
  - 只在 macro 阶段（选盲注 phase 0 / 商店 phase 3 / 开包 phase 4）触发
  - 合法动作少（2–12 个），每个候选：把公开状态快照恢复到 scratch env → 走这一步 →
    用 critic 给「下一步状态」估值（宏阶段用 v_mac，战术阶段用 v_tac）→ 取 argmax
  - **不用 priv**（只看公开信息，避免偷看牌堆）

成本：每个 macro 决策 = 一次批量 restore + 一次批量 step + 一次 batched forward。
"""

from __future__ import annotations

import numpy as np
import torch

from prnt.env import FastBalatroVecEnv, StepBatch
from prnt.model import BalatroEntityNet

# 免费排序动作：不改变局面、只花一次 free move（reward −0.001）。
_ORDERING_ACTIONS: tuple[tuple[int, int], ...] = (
    (1281, 1282),  # SortHandRank / SortHandSuit
    (1333, 1343),  # SwapJokerRight
    (1344, 1358),  # SwapHandRight
)


def _is_ordering(a: int) -> bool:
    return any(lo <= a <= hi for lo, hi in _ORDERING_ACTIONS)


class MacroLookaheadAgent:
    """1-step lookahead over macro actions using the critic as the value function."""

    def __init__(
        self,
        model: BalatroEntityNet,
        *,
        device: torch.device | None = None,
        phases: tuple[int, ...] = (0, 3, 4),
        min_ante: int = 1,
        max_candidates: int = 12,
        max_free_moves: int = 6,
        extra_envs: int = 0,
        exclude_ordering: bool = True,
        tac_bias: float = 0.0,
    ) -> None:
        self.model = model
        self.model.eval()
        self.device = device or next(model.parameters()).device
        self.phases = tuple(phases)
        self.min_ante = int(min_ante)
        self.max_candidates = int(max_candidates)
        self.exclude_ordering = bool(exclude_ordering)
        # v_tac / v_mac 是两条不同 SMDP 链训练出来的两个头，绝对刻度并不一致：
        # 实测 phase0/3/4 的 v_mac 均值 ≈ 1.70，phase1/2/6 的 v_tac 均值 ≈ 1.32–1.45（差 ~0.25）。
        # 跨 phase 比 Q 时会把「v_tac 后继」系统性看低 ⇒ 必须对齐（tac_bias ≈ +0.25）
        self.tac_bias = float(tac_bias)
        self._pool_size = int(max_candidates) + 1 + int(extra_envs)
        self._scratch = FastBalatroVecEnv(
            num_envs=self._pool_size,
            num_threads=4,
            max_free_moves=max_free_moves,
            auto_reset=False,
        )
        self._scratch.reset(seeds=["AAAAAAA1"] * self._pool_size)
        self.searches = 0
        self.overrides = 0

    # ---- value head ---------------------------------------------------------
    @torch.inference_mode()
    def _value(self, sb: StepBatch, idx: np.ndarray) -> np.ndarray:
        """critic 估值（公开信息，不给 priv）：宏步用 v_mac，战术步用 v_tac。"""
        g = torch.from_numpy(sb.global_feats[idx]).to(self.device)
        out = self.model(
            g,
            torch.from_numpy(sb.tok_valid[idx]).to(self.device),
            torch.from_numpy(sb.tok_kind[idx]).to(self.device),
            torch.from_numpy(sb.tok_center[idx]).to(self.device),
            torch.from_numpy(sb.tok_slot[idx]).to(self.device),
            torch.from_numpy(sb.tok_feats[idx]).to(self.device),
            torch.from_numpy(sb.play_previews[idx]).to(self.device),
            torch.from_numpy(sb.action_mask[idx]).to(self.device),
            None,
        )
        v_tac, v_mac = out[1].cpu().numpy(), out[2].cpu().numpy()
        is_mac = sb.is_macro[idx]
        return np.where(is_mac, v_mac, v_tac + self.tac_bias)

    # ---- policy -------------------------------------------------------------
    def _eligible(self, g: np.ndarray) -> bool:
        phase = int(np.argmax(g[:7]))
        if phase not in self.phases:
            return False
        ante = int(round(float(g[8]) * 8.0))
        return ante >= self.min_ante

    def select_action(
        self,
        env: FastBalatroVecEnv,
        batch: StepBatch,
        env_idx: int,
        greedy: int,
        probs: np.ndarray | None = None,
    ) -> int:
        """在 macro 阶段做 1 步前瞻；不触发则返回 greedy。"""
        if self._pool_size < 2:
            return greedy
        g = batch.global_feats[env_idx]
        if not self._eligible(g):
            return greedy
        mask = batch.action_mask[env_idx]
        legal = np.flatnonzero(mask)
        cand = [int(a) for a in legal if a >= 1274]
        if self.exclude_ordering:
            # 排除「免费排序」动作（sort hand / swap joker / swap hand）：它们不改变局面、代价 -0.001，
            # 1 步前瞻会用「≈相等的 V」把它们当候选从而空转（实测 74% 覆盖率、−9pp）
            cand = [a for a in cand if not _is_ordering(a)]
        if len(cand) < 2:
            return greedy
        if probs is not None:
            cand.sort(key=lambda a: -float(probs[a]))
        cand = cand[: self.max_candidates]
        if greedy not in cand and not _is_ordering(greedy):
            cand.append(int(greedy))
        if len(cand) < 2:
            return greedy
        if len(cand) > self._pool_size:
            cand = cand[: self._pool_size]

        macro_legal = cand
        n = len(macro_legal)
        snap = env.snapshot_env(env_idx)
        for i in range(self._pool_size):
            self._scratch.restore_env(i, snap, None)
        acts = np.empty(self._pool_size, dtype=np.int64)
        acts[:n] = np.asarray(macro_legal, dtype=np.int64)
        acts[n:] = int(greedy)
        sb = self._scratch.step(acts)

        idx = np.arange(n)
        done = sb.terminated[:n] | sb.truncated[:n]
        q = sb.rewards[:n].astype(np.float64).copy()
        alive = np.flatnonzero(~done)
        if alive.size:
            q[alive] += self._value(sb, alive)
        best = int(np.argmax(q))
        chosen = int(macro_legal[best])
        self.searches += 1
        if chosen != greedy:
            self.overrides += 1
        return chosen
