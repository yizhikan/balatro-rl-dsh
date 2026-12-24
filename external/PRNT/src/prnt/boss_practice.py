"""AlphaDefect-inspired Saved-State Late-Ante Boss Practice buffer (`[p(1-p)]^3` priority).

Captures late-ante (Antes 5–8) blind-start and shop-start game snapshots during full-run
rollouts and replays them with freshly resampled hidden deck order & future RNG (`resample_seed`)
so the agent drills high-leverage endgame decisions without memorization or information leaks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SavedState:
    """One saved late-ante state with online Beta win-rate tracking."""

    state_id: int
    snapshot_json: str
    ante: int
    is_boss: bool
    is_shop: bool
    alpha: float  # Beta posterior successes (initialized from critic value proxy)
    beta: float  # Beta posterior failures
    replays: int = 0
    # [v3.1 · PLR²] 上次被采样时的 update 编号（算陈旧度用）
    last_seen: int = 0

    @property
    def win_prob(self) -> float:
        return self.alpha / max(1e-6, self.alpha + self.beta)

    @property
    def priority(self) -> float:
        p = self.win_prob
        # AlphaDefect Section 2.4: [p(1-p)]^3 focuses practice on 50/50 frontier fights.
        return float((p * (1.0 - p)) ** 3) + 1e-4


def value_to_win_prob(v_hat: float, *, reward_mode: str = "milestone") -> float:
    """Convert critic expected return into an initial win-probability proxy in [0.05, 0.95]."""
    if reward_mode == "win_only":
        return float(np.clip(v_hat, 0.05, 0.95))
    # Under Milestone rewards from Antes 5–8, terminal losses sit near ~0.0–0.8 while
    # winning trajectories earn ~4.2–5.5 remaining return (+4.0 win + remaining blinds).
    return float(np.clip((v_hat - 0.5) / 4.2, 0.05, 0.95))


class BossPracticeBuffer:
    """Priority replay buffer of late-ante snapshots weighted by `[p(1-p)]^3`."""

    def __init__(
        self,
        *,
        capacity: int = 4096,
        min_ante: int = 5,
        max_replays: int = 12,
        prior_strength: float = 2.0,
        boss_boost: float = 1.5,
        seed: int = 42,
        failure_driven: bool = False,
        temperature: float = 1.0,
        staleness: float = 0.25,
        band_low: float = 0.25,
        band_high: float = 0.75,
        shop_mix: float = 0.5,
    ) -> None:
        self.capacity = max(1, int(capacity))
        self.min_ante = int(min_ante)
        self.max_replays = max(1, int(max_replays))
        self.prior_strength = float(prior_strength)
        self.boss_boost = float(boss_boost)
        # [v2 · Phase 4a] 失败驱动重开：按「各底注死多少局」的直方图重新加权采样
        self.failure_driven = bool(failure_driven)
        # [v3.1 · PLR² / ADR]
        #   temperature: 优先级打分的 softmax 温度（0 = 直接用权重，不做 softmax）
        #   staleness:   陈旧度权重（越久没被采样越优先，PLR² 的标准做法）
        #   band:        ADR 难度带 —— 经验胜率落在带外（太易/太难）的条目降权
        #   shop_mix:    商店开局快照的采样占比（其余用盲注开局）
        self.temperature = float(temperature)
        self.staleness = float(staleness)
        self.band_low = float(band_low)
        self.band_high = float(band_high)
        self.shop_mix = float(np.clip(shop_mix, 0.0, 1.0))
        self._rng = np.random.default_rng(seed)
        self._update_idx = 0

        self._entries: list[SavedState] = []
        self._id_to_idx: dict[int, int] = {}
        self._next_id: int = 1
        self._total_added: int = 0
        self._total_sampled: int = 0

        # 失败直方图：ante -> 累计失败局数（再加权成采样先验）
        self._fail_counts: dict[int, float] = {}
        self._fail_total: float = 0.0
        self._fail_recent: list[int] = []

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def total_added(self) -> int:
        return self._total_added

    @property
    def total_sampled(self) -> int:
        return self._total_sampled

    def add(
        self,
        snapshot_json: str,
        *,
        ante: int,
        is_boss: bool,
        is_shop: bool,
        p_init: float,
    ) -> int:
        """Insert a late-ante snapshot, evicting the oldest entry if full."""
        p = float(np.clip(p_init, 0.05, 0.95))
        sid = self._next_id
        self._next_id += 1
        entry = SavedState(
            state_id=sid,
            snapshot_json=snapshot_json,
            ante=int(ante),
            is_boss=bool(is_boss),
            is_shop=bool(is_shop),
            alpha=self.prior_strength * p,
            beta=self.prior_strength * (1.0 - p),
        )

        if len(self._entries) >= self.capacity:
            # Evict oldest entry (index 0) so the buffer always tracks the current policy.
            evicted = self._entries.pop(0)
            self._id_to_idx.pop(evicted.state_id, None)
            # Rebuild index map cleanly after pop(0) — capacity <= 4096 is fast.
            self._id_to_idx = {e.state_id: i for i, e in enumerate(self._entries)}

        self._id_to_idx[sid] = len(self._entries)
        self._entries.append(entry)
        self._total_added += 1
        return sid

    # ── [v2 · Phase 4a] 失败驱动重开：按「死在哪」的直方图重新加权 ──────────────────

    def note_failure(self, ante: int, weight: float = 1.0) -> None:
        """Record a *complete run* that died at `ante` (i.e. failed to clear that ante's blind)."""
        a = int(ante)
        w = float(weight)
        if w <= 0.0:
            return
        self._fail_counts[a] = self._fail_counts.get(a, 0.0) + w
        self._fail_total += w
        self._fail_recent.append(a)
        if len(self._fail_recent) > 512:
            del self._fail_recent[:256]

    def failure_prior(self, ante: int) -> float:
        """Laplace-smoothed failure share for `ante`, normalized so a uniform profile ⇒ 1.0."""
        if not self.failure_driven or self._fail_total <= 0.0:
            return 1.0
        n_keys = max(1, len(self._fail_counts))
        share = (self._fail_counts.get(int(ante), 0.0) + 0.1) / (
            self._fail_total + 0.1 * n_keys
        )
        return float(max(0.05, share * n_keys))

    def failure_floor(self, *, frac: float = 0.05, hard_floor: int = 2) -> int | None:
        """Lowest ante carrying a meaningful share of failures (so practice can reach it)."""
        if self._fail_total <= 0.0 or not self._fail_counts:
            return None
        worst = max(self._fail_counts.values())
        anted = [a for a, c in self._fail_counts.items() if c >= frac * worst]
        if not anted:
            return None
        return max(hard_floor, min(anted))

    def failure_mode(self) -> int:
        """Ante where complete runs die most often (0 when nothing recorded yet)."""
        if not self._fail_counts:
            return 0
        return int(max(self._fail_counts.items(), key=lambda kv: kv[1])[0])

    def sample(self, update_idx: int | None = None) -> SavedState | None:
        """Sample a saved state (v3.1: PLR² 打分 + ADR 难度带 + 商店/盲注配比).

        基础权重 = `[p(1-p)]^3`（AlphaDefect，天然把练习压在「五五开」的边界局） ×
        Boss 加成 × 失败直方图先验（`failure_driven`）。

        [v3.1] 在此基础上：
          - **难度带**：经验胜率不在 `[band_low, band_high]` 的条目降权（ADR）→ 太简单/太难的少
            练，把预算留在「学得动」的区间；
          - **PLR² 打分**：`score = log(w) + staleness_weight · stale`，用 softmax(score/τ)
            采样，再和均匀分布混一点（防塌缩）；
          - **商店/盲注配比**：按 `shop_mix` 先选类别，再在类别内按上面的分数抽。
        """
        if not self._entries:
            return None
        if update_idx is not None:
            self._update_idx = int(update_idx)
        self._update_idx += 1 if update_idx is None else 0

        # 1) 先按类别分组（商店 / 盲注）；没有的那类自动退回全集
        shop_idx = [i for i, e in enumerate(self._entries) if e.is_shop]
        blind_idx = [i for i, e in enumerate(self._entries) if not e.is_shop]
        pool = list(range(len(self._entries)))
        if shop_idx and blind_idx and 0.0 < self.shop_mix < 1.0:
            pool = shop_idx if float(self._rng.random()) < self.shop_mix else blind_idx
        elif shop_idx and not blind_idx:
            pool = shop_idx
        elif blind_idx and not shop_idx:
            pool = blind_idx

        # 2) 打分
        scores = np.empty(len(pool), dtype=np.float64)
        for j, i in enumerate(pool):
            e = self._entries[i]
            w = e.priority
            if e.is_boss and not e.is_shop:
                w *= self.boss_boost
            if self.failure_driven:
                w *= self.failure_prior(e.ante)
            p = e.win_prob
            if not (self.band_low <= p <= self.band_high):
                w *= 0.15  # ADR：带外降权（不是禁掉，留一点探索）
            stale = 0.0
            if self.staleness > 0.0 and e.last_seen > 0:
                stale = float(np.clip((self._update_idx - e.last_seen) / 50.0, 0.0, 1.0))
            scores[j] = float(np.log(max(w, 1e-12)) + self.staleness * stale)

        if self.temperature > 0.0:
            z = scores / self.temperature
            z = z - float(z.max())
            p_raw = np.exp(z)
        else:
            p_raw = np.exp(scores)
        total = float(p_raw.sum())
        probs = p_raw / total if total > 0.0 and np.isfinite(total) else None

        # 3) 和均匀分布混 10%（PLR² 的 anti-collapse 混合）
        if probs is not None:
            probs = 0.9 * probs + 0.1 / len(pool)
            idx = int(self._rng.choice(pool, p=probs))
        else:
            idx = int(pool[int(self._rng.integers(0, len(pool)))])
        entry = self._entries[idx]
        entry.last_seen = self._update_idx
        self._total_sampled += 1
        return entry

    def record_outcome(self, state_id: int, won: bool) -> None:
        """Update empirical win probability of `state_id` and retire stale over-replayed states."""
        idx = self._id_to_idx.get(state_id)
        if idx is None:
            return
        entry = self._entries[idx]
        if won:
            entry.alpha += 1.0
        else:
            entry.beta += 1.0
        entry.replays += 1
        if entry.replays >= self.max_replays:
            self._remove_at(idx)

    def _remove_at(self, idx: int) -> None:
        last_idx = len(self._entries) - 1
        removed = self._entries[idx]
        self._id_to_idx.pop(removed.state_id, None)
        if idx != last_idx:
            moved = self._entries[last_idx]
            self._entries[idx] = moved
            self._id_to_idx[moved.state_id] = idx
        self._entries.pop()

    def stats(self) -> dict[str, float]:
        fail_stats = {
            "bp_fail_total": float(self._fail_total),
            "bp_fail_mode_ante": float(self.failure_mode()),
            "bp_fail_recent_mode": (
                float(max(set(self._fail_recent), key=self._fail_recent.count))
                if self._fail_recent
                else 0.0
            ),
            "bp_failure_driven": 1.0 if self.failure_driven else 0.0,
            "bp_floor": float(self.failure_floor() or self.min_ante),
        }
        if not self._entries:
            return {
                "bp_size": 0.0,
                "bp_mean_ante": 0.0,
                "bp_mean_p": 0.0,
                **fail_stats,
            }
        return {
            "bp_size": float(len(self._entries)),
            "bp_mean_ante": float(np.mean([e.ante for e in self._entries])),
            "bp_mean_p": float(np.mean([e.win_prob for e in self._entries])),
            # [v3.2] 池子里「商店开局」条目的自然占比：和 `--bp-shop-mix` 对照看才知道有没有真的偏。
            # （抓取时两类都按 0.35 收、Boss 盲按 0.7 ⇒ 自然占比 ~0.4–0.5，所以 shop-mix 0.5
            #   几乎等于「不干预」，0.25/0.0 才是真的往盲注开局偏。）
            "bp_shop_share": float(np.mean([1.0 if e.is_shop else 0.0 for e in self._entries])),
            **fail_stats,
        }
