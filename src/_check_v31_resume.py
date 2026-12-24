"""在远端跑：确认「旧 checkpoint（441 维）能被新扩展（467 维）零填续上」这件事真的成立。

S4 会从 stage3/latest.pt 续训，而 stage3 是用旧 .so（D_GLOBAL=441）训的；这里提前把
`load_state_dict_compat` 的零填路径验一遍，别等 S4 一启动才发现炸了。
"""
import sys

import torch

from prnt.env import D_GLOBAL, FastBalatroVecEnv
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "/root/balatro-rl/runs/v31/b_red/stage3/latest.pt"
ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
print("ckpt global_step:", ck.get("global_step"), "| 当前 D_GLOBAL:", D_GLOBAL)
mcfg = ModelConfig(**ck["model_config"])
model = BalatroEntityNet(mcfg)
sd = {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
gp = sd.get("global_proj.0.weight")
if gp is None:
    gp = sd.get("global_proj.weight")
if gp is not None:
    print("ckpt 里的 global 输入宽度:", tuple(gp.shape), "→ 模型要:", D_GLOBAL)
load_state_dict_compat(model, sd)
model.eval()

env = FastBalatroVecEnv(2, back_keys=["b_red"], stakes=[1], seed=3, num_threads=2)
b = env.reset()
with torch.inference_mode():
    out = model(
        torch.from_numpy(b.global_feats),
        torch.from_numpy(b.tok_valid),
        torch.from_numpy(b.tok_kind),
        torch.from_numpy(b.tok_center),
        torch.from_numpy(b.tok_slot),
        torch.from_numpy(b.tok_feats),
        torch.from_numpy(b.play_previews),
        torch.from_numpy(b.action_mask),
        None,
    )
print("forward ok | logits:", tuple(out[0].shape), "| aux:", tuple(out[5].shape))
print("RESUME_CHECK_OK")
