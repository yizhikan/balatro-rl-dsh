"""v6 的**宏观头**钩子（numpy 版）：把宏观决策行的策略分布换成「候选集上的宏观策略」。

v6 = v4 主干 + 一个小的宏观决策头（`macro_head.onnx`，d192、2,961,606 参数）。
主干照旧出 1377 维 masked logits；**只有「宏观决策行」**（选盲注 / 商店 / 卡包）才不走
1377 个动作，而是：

    phase   = argmax(global_feats[:6])；phase ∈ {0, 3, 4} 且 global_feats[6] <= 0.5
              且主干的贪心动作**不是**排序类动作（排序类永远交给主干）
    候选    = legal × 1274 <= a < 1333 × not is_ordering(a)
              按主干 logit 降序（同分动作号小在前）取前 num_candidates 个
    prior   = log_softmax(主干 logits)[候选]
    policy_logit = prior + 宏观头输出的 residual
    整行 = 全 -1e9，只把 policy_logit 散射到候选位置上

这份逻辑是 `scratch_v6/macro_hook.py`（训练侧那份）的**逐字移植**，只是换成 numpy，
且宏观头本身走 ONNX（`scripts/export_onnx_macro.py` 导出，`pretrained` 的残差、候选规则
都和在训练器 eval 里跑的一模一样 —— 训练器 eval 量的 40.5% 就是这个策略）。
改规则之前先跑 `scripts/verify_onnx_parity.py --macro`（和 PyTorch 那份逐局面对拍）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

#: 动作空间（和 `prnt.env` / `scratch_v5/constants.py` 同一套常量）
ACTION_DIM = 1377
MACRO_START = 1274  # 前 1274 个是出牌/弃牌子集（tactical）
#: >=1333 是排序类动作，永远不进宏观候选
MACRO_ACTION_HI = 1333
#: 和非候选位置填充值（= `prnt.model` 里非法动作的填充值）
NEG_LOGIT = -1e9
#: 宏观阶段：0 = 选盲注，3 = 商店，4 = 开卡包（1 = 出牌中，2 = 结算）
MACRO_PHASES = (0, 3, 4)
#: 排序类动作的区间（含两端）；只用于「排序短路」那一条判定
ORDERING_RANGES: tuple[tuple[int, int], ...] = (
    (1281, 1282),
    (1333, 1343),
    (1344, 1358),
)


def is_ordering(action: int) -> bool:
    """这个动作号是不是「排序/换位」类（不改可玩内容，永远交给主干）。"""
    a = int(action)
    return any(lo <= a <= hi for lo, hi in ORDERING_RANGES)


def _allowed_mask() -> np.ndarray:
    """(ACTION_DIM,) bool：动作空间里「可以当宏观候选」的位置。"""
    row = np.zeros(ACTION_DIM, dtype=bool)
    hi = min(int(MACRO_ACTION_HI), ACTION_DIM)
    for a in range(int(MACRO_START), hi):
        if not is_ordering(a):
            row[a] = True
    return row


_ALLOWED = _allowed_mask()


def log_softmax(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=np.float32).reshape(-1)
    z = z - z.max()
    lse = np.float32(np.log(np.exp(z.astype(np.float64)).sum()))
    return (z - lse).astype(np.float32)


class MacroHook:
    """宏观头（ONNX 推理）+ 候选重排规则。`apply(base_logits, obs, mask) -> 整行 logits`。"""

    def __init__(self, onnx_path: str | Path, *, num_candidates: int = 32) -> None:
        import onnxruntime as ort

        path = Path(onnx_path)
        if not path.is_file():
            raise FileNotFoundError(f"宏观头 ONNX 不存在：{path}")
        self.path = path
        self.num_candidates = int(num_candidates)
        self.meta: dict[str, Any] = {}
        side = path.with_name("macro.json")
        if side.is_file():
            try:
                self.meta = json.loads(side.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                self.meta = {}
        if self.meta.get("model_config", {}).get("max_candidates"):
            self.num_candidates = int(self.meta["model_config"]["max_candidates"])
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._names = [i.name for i in self.session.get_inputs()]

    # -- 规则 ----------------------------------------------------------------

    def is_macro_row(self, global_feats: np.ndarray, base_logits: np.ndarray) -> bool:
        """这一局面是不是「宏观决策行」（含排序短路）。"""
        g = np.asarray(global_feats, dtype=np.float32).reshape(-1)
        phase = int(np.argmax(g[:6]))
        if phase not in MACRO_PHASES:
            return False
        if float(g[6]) > 0.5:  # 目标选择叠加层：整个动作表是另一套语义，交给主干
            return False
        # 排序短路：主干自己就想要「排序/换位」⇒ 这一行交给主干
        #（不然会把主干想要的排序动作从支持集里删掉、逼它改选候选）
        return not is_ordering(int(np.argmax(np.asarray(base_logits).reshape(-1))))

    def candidates(
        self, base_logits: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """挑宏观候选 → `(ids, valid)`，各 (K,)；不够 K 个的槽位 `valid=False`（ids 填 0）。"""
        base = np.asarray(base_logits, dtype=np.float32).reshape(-1)
        mk = np.asarray(mask).reshape(-1).astype(bool)
        k = max(1, self.num_candidates)
        lo = int(MACRO_START)
        hi = min(int(MACRO_ACTION_HI), base.size)
        legal = mk[lo:hi] & _ALLOWED[lo:hi]
        scores = np.where(legal, base[lo:hi], np.float32(-np.inf)).astype(np.float32)
        kk = min(k, hi - lo)
        # 降序 + 同分按动作号小在前（stable argsort）
        order = np.argsort(-scores, kind="stable")[:kk]
        valid = legal[order]
        ids = np.where(valid, order + lo, 0).astype(np.int64)
        if kk < k:  # 候选区间比 K 还窄：补空槽位，保持 (K,) 一致
            pad = k - kk
            ids = np.concatenate([ids, np.zeros(pad, dtype=np.int64)])
            valid = np.concatenate([valid, np.zeros(pad, dtype=bool)])
        return ids, valid

    # -- 前向 ----------------------------------------------------------------

    def apply(
        self,
        base_logits: np.ndarray,
        obs: dict[str, np.ndarray],
        mask: np.ndarray,
    ) -> np.ndarray:
        """宏观决策行 → 候选上的宏观策略（整行 -1e9 + 候选处 policy_logit）。

        不是宏观行、或一个合法候选都没有 → 原样返回 `base_logits`（交给主干）。
        """
        base = np.asarray(base_logits, dtype=np.float32).reshape(-1)
        if not self.is_macro_row(obs["global_feats"], base):
            return base
        ids, valid = self.candidates(base, mask)
        if not bool(valid.any()):
            return base
        prior = log_softmax(base)[ids]
        feed = {
            "global_feats": np.ascontiguousarray(obs["global_feats"][None], dtype=np.float32),
            "tok_valid": np.ascontiguousarray(obs["tok_valid"][None], dtype=np.bool_),
            "tok_kind": np.ascontiguousarray(obs["tok_kind"][None], dtype=np.int16),
            "tok_slot": np.ascontiguousarray(obs["tok_slot"][None], dtype=np.int16),
            "tok_feats": np.ascontiguousarray(obs["tok_feats"][None], dtype=np.float32),
            "play_previews": np.ascontiguousarray(obs["play_previews"][None], dtype=np.float32),
            "action_mask": np.ascontiguousarray(
                np.asarray(mask).reshape(1, -1).astype(np.bool_)
            ),
            "action_ids": ids[None],
            "action_valid": valid[None],
            "prior_log_prob": prior[None].astype(np.float32),
        }
        pol = self.session.run(None, {k: feed[k] for k in self._names})[0][0]
        pol = np.asarray(pol, dtype=np.float32).reshape(-1)
        full = np.full(base.size, np.float32(NEG_LOGIT), dtype=np.float32)
        full[ids] = np.where(valid, pol, np.float32(NEG_LOGIT))
        return full


def resolve_macro(onnx_path: str | Path | None) -> Path | None:
    """主干 ONNX 旁边的宏观头（`macro_head.onnx`）；没有 → None。"""
    if onnx_path is None:
        return None
    p = Path(onnx_path)
    base = p.parent if p.is_dir() else p.parent
    for name in ("macro_head.onnx", "macro.onnx"):
        cand = base / name
        if cand.is_file():
            return cand
    return None


def ckpt_has_macro_head(ckpt_path: str | Path) -> bool:
    """这个 `.pt` 里有没有 `macro_head.*` 权重（= 是不是 v6 那份）。

    只 peek 键名（mmap + weights_only），不真加载；出错就当没有。
    """
    try:
        import torch

        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(ck, dict):
            return False
        for key in ("ema", "model"):
            state = ck.get(key)
            if isinstance(state, dict) and any(k.startswith("macro_head.") for k in state):
                return True
        return any(str(k).startswith("macro_head.") for k in ck)
    except Exception:  # noqa: BLE001
        return False


__all__ = [
    "ACTION_DIM",
    "MACRO_ACTION_HI",
    "MACRO_PHASES",
    "MACRO_START",
    "NEG_LOGIT",
    "ORDERING_RANGES",
    "MacroHook",
    "ckpt_has_macro_head",
    "is_ordering",
    "log_softmax",
    "resolve_macro",
]
