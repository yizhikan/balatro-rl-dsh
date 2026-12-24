"""[一次性修补] 把 v3.3d 检查点里被「白注 eval」污染的最好成绩簿记清掉。

背景：v3.3d 第一次启动时漏了 `--eval-stake 8`，评测跑在白注上 ⇒
  · upd 20: win=0.00%（白注, mean_ante 3.57）→ best_wr 0.00
  · upd 40: win=45.00%（白注, mean_ante 6.98）→ best_wr 0.45
而金注真实水平只会在 20~25% 附近 ⇒ `improved = eval_wr > best_win_rate` 永远不会成立：
  · `best.pt` 再也不会刷新
  · `evals_since_improve` 每发 +1 ⇒ 过 12 发（≈4.4M 步）LR 会被误判成「平台期」砍半

修法：把 `best_win_rate / best_eval_ante` 复位成 -1、`evals_since_improve` 归零，
并删掉那两个白注 best.pt（它们的**权重**没问题，只是「最好成绩」的标签是白注的）。
学生权重、优化器状态、EMA、step/upd 一律不动。
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parent.parent / "runs/v33d/b_red/stage1"
RESET = {"best_win_rate": -1.0, "best_eval_ante": -1.0, "evals_since_improve": 0}


def main() -> int:
    for name in ("latest.pt", "latest.bak.pt"):
        p = RUN / name
        if not p.exists():
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        before = {k: ck.get(k) for k in RESET}
        ck.update(RESET)
        tmp = p.with_suffix(".pt.tmp")
        torch.save(ck, tmp)
        os.replace(tmp, p)
        print(f"  {name}: {before} → {RESET}  (step={int(ck.get('global_step', 0)):,})")

    for name in ("best.pt", "best.bak.pt"):
        p = RUN / name
        if p.exists():
            p.unlink()
            print(f"  删除 {name}（白注 eval 写出来的「最好」，标签有毒）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
