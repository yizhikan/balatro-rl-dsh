"""Clean Python wrapper around the Rust zero-copy `prnt._fast` vectorized environment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from prnt import _fast

HAND_WINDOW: int = _fast.HAND_WINDOW
NUM_SUBSETS: int = _fast.NUM_SUBSETS
ACTION_DIM: int = _fast.ACTION_DIM
MAX_TOKENS: int = _fast.MAX_TOKENS
D_GLOBAL: int = _fast.D_GLOBAL
D_TOKEN: int = _fast.D_TOKEN
D_PREVIEW: int = _fast.D_PREVIEW
D_CONTENT: int = _fast.D_CONTENT
CONTENT_ROWS: int = _fast.CONTENT_ROWS
D_PRIV: int = _fast.D_PRIV


def load_content_table() -> np.ndarray:
    """Return static center content table of shape `(CONTENT_ROWS, D_CONTENT)` float32."""
    flat, rows, cols = _fast.get_content_table()
    return np.asarray(flat, dtype=np.float32).reshape(rows, cols)


def center_keys() -> list[str]:
    """`CENTERS` 的 key 列表（下标 = center id；`tok_center` 里存的是 id+1）。"""
    return list(_fast.get_center_keys())


def center_id_by_key() -> dict[str, int]:
    """key → center id（`tok_center - 1` 用）。"""
    return {k: i for i, k in enumerate(center_keys())}


def load_subset_table() -> tuple[np.ndarray, np.ndarray]:
    """Return `(membership, lengths)` of shapes `(637, 10)` float32 and `(637,)` uint8."""
    flat, lens = _fast.get_subset_table()
    mat = np.asarray(flat, dtype=np.float32).reshape(NUM_SUBSETS, HAND_WINDOW)
    return mat, np.frombuffer(lens, dtype=np.uint8).copy()


@dataclass(frozen=True)
class StepBatch:
    """Zero-copy views over the current batch buffers written directly by Rust."""

    global_feats: np.ndarray  # (N, D_GLOBAL) float32
    priv_feats: np.ndarray  # (N, D_PRIV) float32  [v2] 特权特征（只给 value/aux 头）
    tok_valid: np.ndarray  # (N, 54) bool
    tok_kind: np.ndarray  # (N, 54) int16
    tok_center: np.ndarray  # (N, 54) int16
    tok_slot: np.ndarray  # (N, 54) int16
    tok_feats: np.ndarray  # (N, 54, 32) float32
    play_previews: np.ndarray  # (N, 637, 16) float32
    action_mask: np.ndarray  # (N, 1377) bool
    is_macro: np.ndarray  # (N,) bool
    rewards: np.ndarray  # (N,) float32
    terminated: np.ndarray  # (N,) bool
    truncated: np.ndarray  # (N,) bool
    ep_won: np.ndarray  # (N,) bool
    ep_ante: np.ndarray  # (N,) float32
    ep_rounds: np.ndarray  # (N,) float32


class FastBalatroVecEnv:
    """Pre-allocated zero-copy vectorized Balatro environment backed by Rust (`jackdaw-core`)."""

    def __init__(
        self,
        num_envs: int,
        *,
        back_keys: list[str] | None = None,
        stakes: list[int] | None = None,
        seed: int = 0,
        num_threads: int = 4,
        max_steps: int = 2500,
        max_free_moves: int = 6,
        reward_mode: str = "milestone",
        zero_previews: bool = False,
        auto_reset: bool = True,
        endless: bool = False,
        growth_shaping: float = 0.0,
        score_margin_coef: float = 0.0,
    ) -> None:
        self.num_envs = num_envs
        self._env = _fast.FastVecEnv(
            num_envs,
            back_keys=back_keys,
            stakes=stakes,
            seed=seed,
            num_threads=num_threads,
            max_steps=max_steps,
            max_free_moves=max_free_moves,
            reward_mode=reward_mode,
            zero_previews=zero_previews,
            auto_reset=auto_reset,
            endless=endless,
            growth_shaping=growth_shaping,
            score_margin_coef=score_margin_coef,
        )

        # Pre-allocate contiguous buffers once; Rust writes directly into these memory blocks.
        self.global_feats = np.zeros((num_envs, D_GLOBAL), dtype=np.float32)
        self.priv_feats = np.zeros((num_envs, D_PRIV), dtype=np.float32)
        self.tok_valid = np.zeros((num_envs, MAX_TOKENS), dtype=np.bool_)
        self.tok_kind = np.zeros((num_envs, MAX_TOKENS), dtype=np.int16)
        self.tok_center = np.zeros((num_envs, MAX_TOKENS), dtype=np.int16)
        self.tok_slot = np.full((num_envs, MAX_TOKENS), -1, dtype=np.int16)
        self.tok_feats = np.zeros((num_envs, MAX_TOKENS, D_TOKEN), dtype=np.float32)
        self.play_previews = np.zeros((num_envs, NUM_SUBSETS, D_PREVIEW), dtype=np.float32)
        self.action_mask = np.zeros((num_envs, ACTION_DIM), dtype=np.bool_)
        self.is_macro = np.zeros((num_envs,), dtype=np.bool_)

        self.rewards = np.zeros((num_envs,), dtype=np.float32)
        self.terminated = np.zeros((num_envs,), dtype=np.bool_)
        self.truncated = np.zeros((num_envs,), dtype=np.bool_)
        self.ep_won = np.zeros((num_envs,), dtype=np.bool_)
        self.ep_ante = np.zeros((num_envs,), dtype=np.float32)
        self.ep_rounds = np.zeros((num_envs,), dtype=np.float32)

        self._batch = StepBatch(
            global_feats=self.global_feats,
            priv_feats=self.priv_feats,
            tok_valid=self.tok_valid,
            tok_kind=self.tok_kind,
            tok_center=self.tok_center,
            tok_slot=self.tok_slot,
            tok_feats=self.tok_feats,
            play_previews=self.play_previews,
            action_mask=self.action_mask,
            is_macro=self.is_macro,
            rewards=self.rewards,
            terminated=self.terminated,
            truncated=self.truncated,
            ep_won=self.ep_won,
            ep_ante=self.ep_ante,
            ep_rounds=self.ep_rounds,
        )

    def reset(self, seeds: list[str] | None = None) -> StepBatch:
        self.rewards.fill(0.0)
        self.terminated.fill(False)
        self.truncated.fill(False)
        self.ep_won.fill(False)
        self.ep_ante.fill(1.0)
        self.ep_rounds.fill(0.0)
        self._env.reset_into(
            self.global_feats,
            self.tok_valid.view(np.uint8),
            self.tok_kind,
            self.tok_center,
            self.tok_slot,
            self.tok_feats,
            self.play_previews,
            self.action_mask.view(np.uint8),
            self.is_macro.view(np.uint8),
            self.priv_feats,
            seeds,
        )
        return self._batch

    def step(self, actions: np.ndarray) -> StepBatch:
        act_arr = np.ascontiguousarray(actions, dtype=np.int64)
        try:
            self._env.step_into(
                act_arr,
                self.global_feats,
                self.tok_valid.view(np.uint8),
                self.tok_kind,
                self.tok_center,
                self.tok_slot,
                self.tok_feats,
                self.play_previews,
                self.action_mask.view(np.uint8),
                self.is_macro.view(np.uint8),
                self.priv_feats,
                self.rewards,
                self.terminated.view(np.uint8),
                self.truncated.view(np.uint8),
                self.ep_won.view(np.uint8),
                self.ep_ante,
                self.ep_rounds,
            )
        except BaseException as exc:  # noqa: BLE001
            # [v3.1] Rust 引擎里的 panic 会以 `pyo3_runtime.PanicException`（BaseException）
            # 冒出来，**会把整个训练进程带走**：2026-12-20 v3.1 S4 就是这样卡在
            # 「崩溃 → train_auto 5s 后重启 → 从同一检查点重放 → 同一步又崩」的死循环里，
            # 每轮白烧 ~3 分钟、step 永远停在 74.8M。
            # 兜底：把这批 env 全部重开（丢掉这一步），训练继续。真想查根因请看
            # RUST_BACKTRACE=1 打出来的 backtrace（`scripts/train_stages_start.sh` 已导出）。
            if type(exc).__name__ == "PanicException":
                self.panic_count = getattr(self, "panic_count", 0) + 1
                print(
                    f"[env] ⚠️ Rust panic #{self.panic_count}: {exc} —— 重开这批 env 继续训练"
                    f"（这一步的动作/奖励作废）",
                    flush=True,
                )
                self.reset()
                return self._batch
            raise
        return self._batch

    def set_zero_previews(self, zero: bool) -> None:
        self._env.set_zero_previews(zero)

    def set_reward_mode(self, mode: str) -> None:
        self._env.set_reward_mode(mode)

    def snapshot_env(self, idx: int) -> str:
        return self._env.snapshot_env(idx)

    def restore_env(self, idx: int, snapshot_json: str, resample_seed: int | None = None) -> None:
        self._env.restore_env(idx, snapshot_json, resample_seed)

    def restore_and_encode(
        self, idx: int, snapshot_json: str, resample_seed: int | None = None
    ) -> None:
        """Restore env `idx` from JSON, optionally resample hidden state, update buffers in place.

        `resample_seed=None` keeps the snapshot's hidden deck order and PRNG streams exactly
        (that is what the same-seed retry wants: same run, played again).
        """
        self._env.restore_env(idx, snapshot_json, None)
        obs = self.resample_and_encode(idx, resample_seed)
        self.global_feats[idx] = obs["global_feats"]
        self.priv_feats[idx] = obs["priv_feats"]
        self.tok_valid[idx] = obs["tok_valid"]
        self.tok_kind[idx] = obs["tok_kind"]
        self.tok_center[idx] = obs["tok_center"]
        self.tok_slot[idx] = obs["tok_slot"]
        self.tok_feats[idx] = obs["tok_feats"]
        self.play_previews[idx] = obs["play_previews"]
        self.action_mask[idx] = obs["action_mask"]
        # global_feats[7] is is_tactical (1.0 in SelectingHand, 0.0 in macro phases).
        self.is_macro[idx] = bool(obs["global_feats"][7] < 0.5)

    def state_hash(self, idx: int) -> str:
        return self._env.state_hash(idx)

    def resample_and_encode(self, idx: int, seed: int | None) -> dict[str, np.ndarray]:
        """Resample hidden state of env `idx` in place and return a fresh observation copy.

        `seed=None` skips the resample and only re-encodes the current state.
        """
        g = np.zeros((D_GLOBAL,), dtype=np.float32)
        tv = np.zeros((MAX_TOKENS,), dtype=np.bool_)
        tk = np.zeros((MAX_TOKENS,), dtype=np.int16)
        tc = np.zeros((MAX_TOKENS,), dtype=np.int16)
        ts = np.full((MAX_TOKENS,), -1, dtype=np.int16)
        tf = np.zeros((MAX_TOKENS, D_TOKEN), dtype=np.float32)
        pr = np.zeros((NUM_SUBSETS, D_PREVIEW), dtype=np.float32)
        mk = np.zeros((ACTION_DIM,), dtype=np.bool_)
        pv = np.zeros((D_PRIV,), dtype=np.float32)
        self._env.resample_env_into(
            idx,
            seed,
            g,
            tv.view(np.uint8),
            tk,
            tc,
            ts,
            tf,
            pr,
            mk.view(np.uint8),
        pv,
)
        return {
            "global_feats": g,
            "tok_valid": tv,
            "tok_kind": tk,
            "tok_center": tc,
            "tok_slot": ts,
            "tok_feats": tf,
            "play_previews": pr,
            "priv_feats": pv,
            "action_mask": mk,
        }
