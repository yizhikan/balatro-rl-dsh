"""[v3.3 · 结构] `--pool-max`（子集 mean+max 池化）/ `--future-h`（future-readout 视界）/
`--lam-mac`（两时间尺度 GAE 的 λ）三项开关的测试。

⚠️ 三条红线（以前踩过的坑）：
  1. 默认值必须与 v3.2 **逐位一致**（不改默认 = 不影响正在跑的 v3.2）；
  2. `pool_max` 是 `ModelConfig` 的一部分 ⇒ 中途切换会让续训体检报
     `model_config 与当前参数不一致`（v3.1 那次 5 秒一轮重启的坑），所以它必须被
     写进 ckpt 的 `model_config`、并且**不引入任何新参数形状**（这样同一份 state_dict 能
     同时载入两种开关的模型）；
  3. 值域 `[-0.5, 9.0]` **不能动**（HL-Gauss 的 bin 边界是 model cfg 的一部分）。
"""

from __future__ import annotations

import numpy as np
import torch

from prnt.model import BalatroEntityNet, ModelConfig
from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_PRIV, D_TOKEN, MAX_TOKENS, NUM_SUBSETS


def _batch(n: int = 2, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return dict(
        global_feats=torch.randn(n, D_GLOBAL, generator=g),
        tok_valid=torch.ones(n, MAX_TOKENS, dtype=torch.bool),
        tok_kind=torch.zeros(n, MAX_TOKENS, dtype=torch.long),
        tok_center=torch.zeros(n, MAX_TOKENS, dtype=torch.long),
        tok_slot=torch.zeros(n, MAX_TOKENS, dtype=torch.long),
        tok_feats=torch.randn(n, MAX_TOKENS, D_TOKEN, generator=g),
        play_previews=torch.randn(n, NUM_SUBSETS, D_PREVIEW, generator=g),
        action_mask=torch.ones(n, ACTION_DIM, dtype=torch.bool),
        priv_feats=torch.randn(n, D_PRIV, generator=g),
    )


def test_defaults_are_v32_identical() -> None:
    """默认开关必须等于 v3.2：pool_max=False / future_h=12 / lam=0.95。"""
    from prnt.train import TrainConfig

    mc = ModelConfig()
    assert mc.pool_max is False, "pool_max 默认必须关（否则正在跑的 v3.2 行为变了）"
    assert mc.value_min == -0.5 and mc.value_max == 8.2  # 默认值；train.py 会按 reward_mode 显式给

    cfg = TrainConfig()
    assert cfg.pool_max is False
    assert cfg.future_h == 12
    assert cfg.lam_tac == 0.95 and cfg.lam_mac == 0.95


def test_pool_max_adds_no_parameters_and_keeps_shapes() -> None:
    """`pool_max` 不能引入新参数（否则同一份 state_dict 载不进另一种开关）。"""
    torch.manual_seed(0)
    off = BalatroEntityNet(ModelConfig(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
                                       value_min=-0.5, value_max=9.0, pool_max=False))
    torch.manual_seed(0)
    on = BalatroEntityNet(ModelConfig(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
                                      value_min=-0.5, value_max=9.0, pool_max=True))
    assert set(off.state_dict()) == set(on.state_dict()), "pool_max 引入了新参数/缓冲"
    for k, v in off.state_dict().items():
        assert tuple(v.shape) == tuple(on.state_dict()[k].shape), f"{k} 形状不一致"

    # 开关之间可以互相载入（v3.2 checkpoint → v3.3 新结构）
    on.load_state_dict(off.state_dict())

    b = _batch(2, seed=1)
    with torch.inference_mode():
        lg_off = on_with(off, b, pool_max=False)
        lg_on = on_with(on, b, pool_max=True)
    assert lg_off.shape == (2, ACTION_DIM) and lg_on.shape == (2, ACTION_DIM)
    assert torch.isfinite(lg_on).all(), "pool_max 产生了 NaN/Inf（可能是 -inf 没兜住）"
    assert not torch.allclose(lg_off, lg_on), "pool_max 打开了但 logits 和关闭时完全一样 —— 没生效"


def on_with(model: BalatroEntityNet, b: dict, *, pool_max: bool) -> torch.Tensor:
    """同一份权重、同一批输入，只在指定 pool_max 配置下跑前向。"""
    m = model
    if m.cfg.pool_max != pool_max:
        cfg = ModelConfig(**{**m.cfg.__dict__, "pool_max": pool_max})
        m = BalatroEntityNet(cfg)
        m.load_state_dict(model.state_dict())
    m.eval()
    with torch.inference_mode():
        return m(b["global_feats"], b["tok_valid"], b["tok_kind"], b["tok_center"],
                 b["tok_slot"], b["tok_feats"], b["play_previews"], b["action_mask"],
                 b["priv_feats"])[0]


def test_pool_max_handles_empty_and_padded_subsets() -> None:
    """手牌只有 3 张合法、其余 7 槽全 invalid 时不能出 NaN（max 池化的经典坑）。"""
    torch.manual_seed(0)
    m = BalatroEntityNet(ModelConfig(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
                                     value_min=-0.5, value_max=9.0, pool_max=True))
    b = _batch(2, seed=2)
    b["tok_valid"][:, :] = False
    b["tok_valid"][:, :3] = True  # 只有 3 张手牌
    with torch.inference_mode():
        lg = m(b["global_feats"], b["tok_valid"], b["tok_kind"], b["tok_center"],
               b["tok_slot"], b["tok_feats"], b["play_previews"], b["action_mask"],
               b["priv_feats"])[0]
    assert torch.isfinite(lg).all(), "手牌 <10 张时 pool_max 出了 NaN/Inf"
    assert lg.shape == (2, ACTION_DIM)


def test_value_range_untouched() -> None:
    """值域是 model cfg 的一部分，v3.3 不能动（HL-Gauss bin 边界）。"""
    from prnt.train import TrainConfig, _value_range

    vmin, vmax = _value_range(TrainConfig(reward_mode="milestone_ante"))
    assert (vmin, vmax) == (-0.5, 9.0), f"值域被改了: {(vmin, vmax)}"

    m = BalatroEntityNet(ModelConfig(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
                                     value_min=vmin, value_max=vmax))
    assert float(m.value_bin_edges[0]) == -0.5 and float(m.value_bin_edges[-1]) == 9.0


def test_pool_max_and_future_h_smoke_train(tmp_path) -> None:
    """真跑一小段 `train()`（不是只测纯函数）：两个开关同时打开也不能崩、指标要有限。"""
    from prnt.train import TrainConfig, train

    cfg = TrainConfig(
        num_envs=8, num_threads=2, rollout_steps=16, back_keys=("b_red",), stakes=(1,),
        total_steps=512, minibatch_size=64, microbatch_size=32, ppo_epochs=1,
        d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
        run_dir=str(tmp_path / "v33_smoke"), eval_every=0, save_every=0,
        reward_mode="milestone_ante",
        pool_max=True, future_h=8, lam_tac=0.95, lam_mac=0.98,
        future_coef=0.05, aux_coef=0.25,
    )
    rec = train(cfg)
    for k in ("v_loss", "pg_loss", "future_loss", "ent_tac", "ent_mac"):
        assert k in rec, f"指标缺 {k}"
        assert np.isfinite(rec[k]), f"{k} 不是有限值: {rec[k]}"


def test_subset_attn_flag_zero_gate_keeps_outputs_and_is_masked_safe() -> None:
    """`--sub-attn`：门控零初始化 ⇒ 打开开关初始输出与关闭一致；写门控后必须变化；空手牌别 NaN。"""
    from prnt.model import load_state_dict_compat

    torch.manual_seed(0)
    base = BalatroEntityNet(ModelConfig(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
                                        value_min=-0.5, value_max=9.0, pool_max=True))
    cfg_on = ModelConfig(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
                         value_min=-0.5, value_max=9.0, pool_max=True, sub_attn=True)
    on = BalatroEntityNet(cfg_on)
    patched = load_state_dict_compat(on, base.state_dict())
    assert any("attn_gate" in k for k in patched), "load_state_dict_compat 没给新 gate 补零"

    b = _batch(2, seed=3)
    with torch.inference_mode():
        lg_off = base(b["global_feats"], b["tok_valid"], b["tok_kind"], b["tok_center"],
                      b["tok_slot"], b["tok_feats"], b["play_previews"], b["action_mask"],
                      b["priv_feats"])[0]
        lg_on0 = on(b["global_feats"], b["tok_valid"], b["tok_kind"], b["tok_center"],
                    b["tok_slot"], b["tok_feats"], b["play_previews"], b["action_mask"],
                    b["priv_feats"])[0]
    assert torch.allclose(lg_off, lg_on0, atol=1e-5), "gate=0 时输出应与不开关完全一致"

    with torch.no_grad():
        on.play_attn_gate.fill_(1.0)
        on.disc_attn_gate.fill_(1.0)
    with torch.inference_mode():
        lg_on1 = on(b["global_feats"], b["tok_valid"], b["tok_kind"], b["tok_center"],
                    b["tok_slot"], b["tok_feats"], b["play_previews"], b["action_mask"],
                    b["priv_feats"])[0]
    assert torch.isfinite(lg_on1).all()
    assert not torch.allclose(lg_off, lg_on1, atol=1e-6), "gate=1 后注意力没有影响输出"

    # 只有 3 张合法手牌：整行被遮住的子集不能出 NaN
    b["tok_valid"][:, :] = False
    b["tok_valid"][:, :3] = True
    with torch.inference_mode():
        lg = on(b["global_feats"], b["tok_valid"], b["tok_kind"], b["tok_center"],
                b["tok_slot"], b["tok_feats"], b["play_previews"], b["action_mask"],
                b["priv_feats"])[0]
    assert torch.isfinite(lg).all(), "子集注意力在空手牌下出 NaN"


def test_history_features_layout_and_reset() -> None:
    """[v3.3 · Rust] g[467..479] 历史统计：开局全 0、跑起来会有非 0、restore 后清零、都在 [0,1]。"""
    import numpy as np

    from prnt.env import FastBalatroVecEnv

    HIST_START, D_HIST = 467, 12
    env = FastBalatroVecEnv(2, back_keys=["b_red"], stakes=[1], seed=3, num_threads=2,
                            auto_reset=False)
    b = env.reset()
    assert float(np.abs(b.global_feats[:, HIST_START:HIST_START + D_HIST]).max()) == 0.0, (
        "新开一局的历史统计应为 0"
    )

    rng = np.random.default_rng(0)
    snap0 = env.snapshot_env(0)
    moved = np.zeros(2, dtype=bool)
    for _ in range(400):
        acts = np.empty(2, dtype=np.int64)
        for i in range(2):
            legal = np.flatnonzero(b.action_mask[i])
            acts[i] = int(rng.choice(legal)) if legal.size else 1274
        b = env.step(acts)
        hist = b.global_feats[:, HIST_START:HIST_START + D_HIST]
        assert np.isfinite(hist).all() and float(hist.min()) >= 0.0 and float(hist.max()) <= 1.0 + 1e-6
        moved |= (hist > 0.0).any(axis=1)

    # 【v3.3 老坑复检】历史统计必须真的会动（恒 0 就是没接上）
    assert bool(moved.any()), "跑了 400 步历史统计全是 0 —— write_state 没写进 g[467..479]"

    # restore 快照后 env 侧计数清零（和 blinds_cleared 一样不在快照里）
    env.restore_and_encode(0, snap0, None)
    assert float(np.abs(env.global_feats[0, HIST_START:HIST_START + D_HIST]).max()) == 0.0, (
        "restore 之后历史统计没清零（会让新 episode 带着旧计数）"
    )


def test_sub_attn_smoke_train(tmp_path) -> None:
    """`--sub-attn` 真跑一小段 train()：不崩、指标有限。"""
    from prnt.train import TrainConfig, train

    cfg = TrainConfig(
        num_envs=4, num_threads=2, rollout_steps=8, back_keys=("b_red",), stakes=(1,),
        total_steps=64, minibatch_size=32, microbatch_size=16, ppo_epochs=1,
        d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
        run_dir=str(tmp_path / "v33_attn"), eval_every=0, save_every=1,
        reward_mode="milestone_ante", sub_attn=True, pool_max=True,
    )
    rec = train(cfg)
    assert np.isfinite(rec["v_loss"]) and np.isfinite(rec["pg_loss"])
    ck = torch.load(tmp_path / "v33_attn" / "latest.pt", map_location="cpu", weights_only=False)
    assert ck["model_config"].get("sub_attn") is True, "sub_attn 没写进 model_config"
    assert ck["model_config"].get("pool_max") is True


def test_old_467_checkpoint_still_loads_into_479_model() -> None:
    """[v3.3 · D_GLOBAL 467→479] 老权重（global_proj 输入 467 列）必须能被补零载入。

    这就是 v3 那次「模型 cfg 变了 → 续训体检报不一致」的正面用法：`load_state_dict_compat`
    会为多出来的 12 列补 0（= 历史特征在旧权重里是「没用过」），不会崩。
    """
    from prnt.model import load_state_dict_compat

    m = BalatroEntityNet(ModelConfig(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
                                     value_min=-0.5, value_max=9.0))
    old = dict(m.state_dict())
    w = old["global_proj.0.weight"]
    assert w.shape[1] == D_GLOBAL == 479, f"期望 D_GLOBAL=479，实际 {w.shape}"
    old["global_proj.0.weight"] = w[:, :467].clone()  # 模拟 v3.1/v3.2 的老权重
    patched = load_state_dict_compat(m, old)
    assert "global_proj.0.weight" in patched
    assert int(m.global_proj[0].weight.shape[1]) == 479
    assert float(m.global_proj[0].weight.detach()[:, 467:].abs().max()) == 0.0, "新补的 12 列不是 0"

    b = _batch(2, seed=5)
    with torch.inference_mode():
        out = m(b["global_feats"], b["tok_valid"], b["tok_kind"], b["tok_center"],
                b["tok_slot"], b["tok_feats"], b["play_previews"], b["action_mask"], b["priv_feats"])[0]
    assert torch.isfinite(out).all()


def test_future_h_beyond_rollout_is_clamped_not_silently_zero(tmp_path, capsys) -> None:
    """`--future-h` ≥ rollout 长度时必须夹回来并打警告 —— 否则 future 损失会静默变 0。"""
    from prnt.train import TrainConfig, train

    cfg = TrainConfig(
        num_envs=4, num_threads=2, rollout_steps=8, back_keys=("b_red",), stakes=(1,),
        total_steps=64, minibatch_size=32, microbatch_size=16, ppo_epochs=1,
        d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
        run_dir=str(tmp_path / "v33_h"), eval_every=0, save_every=0,
        reward_mode="milestone_ante", future_h=64, future_coef=0.05,
    )
    rec = train(cfg)
    out = capsys.readouterr().out
    assert "自动夹到" in out, "future_h ≥ rollout_steps 时没有夹回来/没有警告"
    assert np.isfinite(rec["future_loss"])


def test_pool_max_is_part_of_model_config_in_checkpoint(tmp_path) -> None:
    """`pool_max` 必须写进 ckpt 的 model_config —— 这样续训体检能拦住中途改结构的误操作。"""
    from prnt.train import TrainConfig, train
    import json

    cfg = TrainConfig(
        num_envs=4, num_threads=2, rollout_steps=8, back_keys=("b_red",), stakes=(1,),
        total_steps=64, minibatch_size=32, microbatch_size=16, ppo_epochs=1,
        d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
        run_dir=str(tmp_path / "v33_ckpt"), eval_every=0, save_every=1,
        reward_mode="milestone_ante", pool_max=True,
    )
    train(cfg)
    ck = torch.load(tmp_path / "v33_ckpt" / "latest.pt", map_location="cpu", weights_only=False)
    assert ck["model_config"].get("pool_max") is True, "pool_max 没写进 model_config"
    # 用这份 model_config 重建模型必须成功（不能有未知字段）
    m = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    assert m.cfg.pool_max is True
    saved = json.loads((tmp_path / "v33_ckpt" / "config.json").read_text(encoding="utf-8"))
    assert saved.get("pool_max") is True and saved.get("future_h") == 12
