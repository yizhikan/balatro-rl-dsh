"""[诊断] v3.1 的 ppo_update 多花的 ~2.2s/更新到底花在哪？先单独测 SIL 那段的成本。"""
from __future__ import annotations

import time

import torch

from prnt.train import (
    BUY_AND_USE_ACT_START, SHOP_BUY_ACT_START, SHOP_CARD_TOKEN_START, VOUCHER_BUY_ACT_START,
    VOUCHER_TOKEN_START, RolloutBuffer,
)

T, N = 128, 512
total_b = T * N
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", dev)

buf = RolloutBuffer(T, N, pin_memory=(dev.type == "cuda"))
buf.actions[:] = 1274
# 造 5% 的「买」动作，模拟真实分布
perm = torch.randperm(total_b)[: int(0.05 * total_b)]
buf.actions.reshape(-1)[perm] = SHOP_BUY_ACT_START + 1
buf.tok_center[:, :, SHOP_CARD_TOKEN_START + 1] = 57
buf.ep_won_step[:] = False
buf.ep_won_step[:, :256] = True  # 一半 env 的整局算「赢了」

flat_act = buf.actions.reshape(total_b)
flat_tc = buf.tok_center.reshape(total_b, 54)
flat_ep_won = buf.ep_won_step.reshape(total_b)
new_lp = torch.randn(1024, device=dev, requires_grad=True)
pc = {57: 3}
sil_rarity_boost = 1.0

mb, micro = 4096, 1024
perm_mb = torch.randperm(total_b)
t0 = time.perf_counter()
n_mb = 0
for start in range(0, total_b, mb):
    mb_idx = perm_mb[start:start + mb]
    for m_start in range(0, mb_idx.numel(), micro):
        idx = mb_idx[m_start:m_start + micro]
        chunk_len = int(idx.numel())
        if bool(flat_ep_won[idx].any()):
            won_mask = flat_ep_won[idx].to(dev)
            w_sil = won_mask.float()
            if sil_rarity_boost > 0.0 and pc is not None:
                tc_sub = flat_tc[idx]
                a_sub = flat_act[idx]
                rar = torch.ones_like(w_sil)
                for st, width, tok_start in (
                    (SHOP_BUY_ACT_START, 6, SHOP_CARD_TOKEN_START),
                    (BUY_AND_USE_ACT_START, 6, SHOP_CARD_TOKEN_START),
                    (VOUCHER_BUY_ACT_START, 4, VOUCHER_TOKEN_START),
                ):
                    m_buy = (a_sub >= st) & (a_sub < st + width)
                    if not bool(m_buy.any()):
                        continue
                    for j in torch.nonzero(m_buy, as_tuple=False).flatten().tolist():
                        slot = int(a_sub[j].item()) - st
                        tok = int(tc_sub[j, tok_start + slot].item())
                        if tok > 0:
                            rar[j] = 1.0 + sil_rarity_boost / (1.0 + pc.get(tok, 0))
                w_sil = w_sil * rar
            denom = w_sil.sum().clamp(min=1e-6)
            sil_loss = ((w_sil * (-new_lp[:chunk_len])) * 1.0).sum() / denom
            _ = sil_loss.item()
        n_mb += 1
dt = time.perf_counter() - t0
print(f"SIL 段：{n_mb} 个 microbatch 共 {dt * 1000:.0f} ms（每次 {dt / n_mb * 1000:.2f} ms）")
