"""[v3.x] 看一个检查点里的「续训状态」：lr_scale / best_eval_ante / 距上次提升过了几次 eval。

用法（远端）： python src/_remote_ckpt_info.py runs/v32/b_red/stage4/latest.pt
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    for a in sys.argv[1:]:
        p = Path(a)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            print(f"缺检查点: {p}")
            continue
        import torch

        ck = torch.load(p, map_location="cpu", weights_only=False)
        print(f"== {p} ==")
        print(f"  global_step      {int(ck.get('global_step', -1)):,}")
        print(f"  update_idx       {ck.get('update_idx')}")
        print(f"  best_win_rate    {ck.get('best_win_rate')}")
        for k in ("best_eval_ante", "evals_since_improve", "lr_scale"):
            if k in ck:
                print(f"  {k:<16} {ck[k]}")
        mc = ck.get("model_config") or {}
        print(f"  model_config     d_model={mc.get('d_model')} n_layers={mc.get('n_layers')} "
              f"value=[{mc.get('value_min')}, {mc.get('value_max')}] bins={mc.get('num_value_bins')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
