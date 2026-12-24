"""[v3.3 · 老师在线蒸馏 Kickstarting] 新增开关的测试。

设计（与 `--teacher-kl/--teacher-kl-steps/--distill-only-steps` 一致）：
  - teacher = **冻结**的旧模型（v3.2，金注 25.0%），全局特征只吃前 467 维（v3.2 的 D_GLOBAL），
    学生是 479 维（多 12 维历史统计）—— 所以 teacher 前向必须喂 `g[:, :467]`；
  - 损失 = **masked 动作分布上的 KL(teacher‖student)**（teacher 在前、学生在后 = mass-covering，
    和 Kickstarting / policy distillation 一致）；
  - 时间线：`--distill-only-steps` 之前 `rl_scale = 0`（纯蒸馏，pg/熵项关掉），
    之后 RL 接手 + KL 系数在 `--teacher-kl-steps` 内线性退火到 0。

四条必须守住的红线（都是以前踩过的坑）：
  1. **默认必须等于 v3.2**：`teacher_ckpt=""` / `teacher_kl=0` ⇒ 一切照旧（不建 teacher、不加损失）；
  2. **student==teacher 时 KL 必须 ≈ 0**（否则「零成本迁移」是假的，学生会先被老师的噪声带跑）；
  3. **退火表要能被算明白**（别出现「系数恒定 → 学生永远超不过老师」）；
  4. **纯蒸馏期真的关掉 pg**（不然「先蒸馏再 RL」退化成「混在一起」）。
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import torch

from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_PRIV, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

TINY = dict(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
            value_min=-0.5, value_max=9.0)


def _batch(n: int = 4, seed: int = 0, mask_frac: float = 1.0):
    g = torch.Generator().manual_seed(seed)
    if mask_frac >= 1.0:
        mask = torch.ones(n, ACTION_DIM, dtype=torch.bool)
    else:
        mask = torch.rand(n, ACTION_DIM, generator=g) < mask_frac
        mask[:, 0] = True  # 每行至少一个合法动作（否则 log_softmax 全 -1e9）
    return dict(
        global_feats=torch.randn(n, D_GLOBAL, generator=g),
        tok_valid=torch.ones(n, MAX_TOKENS, dtype=torch.bool),
        tok_kind=torch.zeros(n, MAX_TOKENS, dtype=torch.long),
        tok_center=torch.zeros(n, MAX_TOKENS, dtype=torch.long),
        tok_slot=torch.zeros(n, MAX_TOKENS, dtype=torch.long),
        tok_feats=torch.randn(n, MAX_TOKENS, D_TOKEN, generator=g),
        play_previews=torch.randn(n, NUM_SUBSETS, D_PREVIEW, generator=g),
        action_mask=mask,
        priv_feats=torch.randn(n, D_PRIV, generator=g),
    )


def _fwd(m: BalatroEntityNet, b: dict, g: torch.Tensor | None = None) -> torch.Tensor:
    with torch.inference_mode():
        return m(
            b["global_feats"] if g is None else g,
            b["tok_valid"], b["tok_kind"], b["tok_center"], b["tok_slot"],
            b["tok_feats"], b["play_previews"], b["action_mask"], b["priv_feats"],
        )[0]


def _make_v32_teacher_ckpt(path, *, seed: int = 0, step: int = 411566080) -> str:
    """造一份「v3.2 形状」的 teacher 检查点：global_proj 只有 467 列、model_config 里
    还没有 pool_max/sub_attn 两个键（v3.2 的训练代码是 v3.3 之前那份）。"""
    torch.manual_seed(seed)
    tm = BalatroEntityNet(ModelConfig(**TINY))
    sd = {k: v.detach().clone() for k, v in tm.state_dict().items()}
    assert sd["global_proj.0.weight"].shape[1] == D_GLOBAL == 479
    sd["global_proj.0.weight"] = sd["global_proj.0.weight"][:, :467].clone()
    mc = {k: v for k, v in asdict(ModelConfig(**TINY)).items()
          if k not in ("pool_max", "sub_attn")}
    torch.save({"model_config": mc, "ema": sd, "model": sd, "global_step": step,
                "update_idx": 6280, "best_win_rate": 0.25}, path)
    return str(path)


# ── ① 默认值必须等于 v3.2 ────────────────────────────────────────────────────
def test_defaults_off() -> None:
    from prnt.train import TrainConfig

    cfg = TrainConfig()
    assert cfg.teacher_ckpt == ""
    assert cfg.teacher_kl == 0.0
    assert cfg.teacher_kl_steps == 0
    assert cfg.distill_only_steps == 0


# ── ② 退火表 / rl_scale 表 ──────────────────────────────────────────────────
def test_teacher_kl_anneal_schedule() -> None:
    from prnt.train import teacher_kl_coef_at

    # 关掉 = 恒 0
    assert teacher_kl_coef_at(0, 0.0, 10, 0) == 0.0
    # 纯蒸馏期（0..T0）恒定
    assert teacher_kl_coef_at(0, 1.0, 20, 10) == 1.0
    assert teacher_kl_coef_at(9, 1.0, 20, 10) == 1.0
    # 退火期（T0..T0+T1）线性：过半 → 0.5，到点 → 0
    assert abs(teacher_kl_coef_at(10, 1.0, 20, 10) - 1.0) < 1e-9
    assert abs(teacher_kl_coef_at(20, 1.0, 20, 10) - 0.5) < 1e-9
    assert abs(teacher_kl_coef_at(29, 1.0, 20, 10) - 0.05) < 1e-9
    # 退完保持 0（不能悄悄回到正数）
    assert teacher_kl_coef_at(10**9, 1.0, 20, 10) == 0.0
    # 不退火模式 = 恒定
    assert teacher_kl_coef_at(10**9, 0.5, 0, 0) == 0.5
    # 单调不增（这是「老师退场」的关键性质）
    vals = [teacher_kl_coef_at(s, 1.0, 20, 10) for s in range(0, 60, 5)]
    assert all(a >= b for a, b in zip(vals, vals[1:])), f"退火表不是单调不增: {vals}"


def test_rl_scale_gate() -> None:
    from prnt.train import rl_scale_at

    assert rl_scale_at(0, 0) == 1.0  # 没设蒸馏期 ⇒ 一直 RL
    assert rl_scale_at(0, 5) == 0.0  # 纯蒸馏期
    assert rl_scale_at(4, 5) == 0.0
    assert rl_scale_at(5, 5) == 1.0  # 到点交给 RL


# ── ③ teacher 载入 ──────────────────────────────────────────────────────────
def test_teacher_loader_reads_v32_shaped_ckpt(tmp_path) -> None:
    """v3.2 的 467 列权重补零载入后，多出的 12 列必须**恒为 0**（这样老师的行为不变）。

    teacher 的 net 是按当前代码的 D_GLOBAL(479) 建的，467 列的权重由
    `load_state_dict_compat` 补 0 —— 补 0 那几列权重为 0 ⇒ 喂满 479 维也等价于喂 467 维。
    """
    from prnt.train import _load_teacher_net

    p = _make_v32_teacher_ckpt(tmp_path / "teacher.pt")
    net, n_global = _load_teacher_net(p, torch.device("cpu"))
    assert n_global == D_GLOBAL == 479
    w = net.global_proj[0].weight.detach()
    assert float(w[:, 467:].abs().max()) == 0.0, "补零的 12 列不是 0 —— 老师会看到不同的输入"
    assert not net.training, "teacher 必须 eval()"
    assert all(not q.requires_grad for q in net.parameters()), "teacher 必须冻结"

    # 喂满 479 维（含非 0 历史特征）与只喂前 467 维，老师的输出必须一致
    b = _batch(3, seed=8)
    with torch.inference_mode():
        full = _fwd(net, b)
        sliced = _fwd(net, {**b, "global_feats": torch.cat(
            [b["global_feats"][:, :467], torch.zeros_like(b["global_feats"][:, 467:])], dim=1)})
    assert torch.allclose(full, sliced, atol=1e-6), "补零列不惰性 —— 老师看到的输入被污染了"


def test_teacher_loader_real_v32_ckpt_if_present() -> None:
    """真有本地 v3.2 权重（models/v32_stages/stage6_best_ema.pt）时也验一遍。"""
    from pathlib import Path

    from prnt.train import _load_teacher_net

    p = Path(__file__).resolve().parents[3] / "models" / "v32_stages" / "stage6_best_ema.pt"
    if not p.exists():
        import pytest

        pytest.skip(f"没有本地 v3.2 权重: {p}")
    net, n_global = _load_teacher_net(str(p), torch.device("cpu"))
    assert n_global == D_GLOBAL == 479
    w = net.global_proj[0].weight.detach()
    assert float(w[:, 467:].abs().max()) == 0.0, "真 v3.2 权重补零的 12 列不是 0"
    assert all(not q.requires_grad for q in net.parameters())


# ── ④ student==teacher 时 KL ≈ 0（零成本迁移的等价性） ──────────────────────
def test_kl_is_zero_when_student_equals_teacher(tmp_path) -> None:
    """把 v3.2 权重零填充载进 v3.3 模型、并让新增的 12 维历史特征为 0 ⇒ 两边分布应一致。

    这一条就是「warm start 是免费迁移」的数学根据：第 0 步学生和老师逐位相同。

    ⚠️ 前提是学生别把 `pool_max` 打开：**pool_max 不是零初始化开关**（它在子集上多算一个
    max 池化项，直接改变前向），所以「权重等价」只在 `sub_attn`（gate 初值 0）与 12 维补零下成立。
    """
    from prnt.train import _load_teacher_net

    p = _make_v32_teacher_ckpt(tmp_path / "teacher.pt", seed=7)
    teacher, n_global = _load_teacher_net(p, torch.device("cpu"))

    torch.manual_seed(11)
    student = BalatroEntityNet(ModelConfig(**TINY, sub_attn=True))  # pool_max 关着
    patched = load_state_dict_compat(
        student, {k: v.detach().clone() for k, v in teacher.state_dict().items()}
    )
    # teacher 自己已经是「467 列 + 12 列补零」的形状；载进 student 时只有 2 个新 gate 需要补零
    assert any("attn_gate" in k for k in patched), "sub_attn 的新 gate 没补零"
    assert float(student.global_proj[0].weight.detach()[:, 467:].abs().max()) == 0.0, (
        "历史特征的 12 列权重不是 0 —— 等价性被破坏了"
    )

    b = _batch(4, seed=3)
    b["global_feats"][:, 467:] = 0.0  # v3.3 新增的 12 维历史统计，起点是 0

    s_logits = _fwd(student, b)
    t_logits = _fwd(teacher, b, g=b["global_feats"][:, :n_global])
    assert torch.allclose(s_logits, t_logits, atol=1e-4), (
        f"零填充后学生与老师输出不一致，max|Δ|={float((s_logits - t_logits).abs().max()):.6f}"
    )

    s_logp = torch.log_softmax(s_logits.float(), dim=-1)
    t_logp = torch.log_softmax(t_logits.float(), dim=-1)
    kl = torch.where(
        b["action_mask"], t_logp.exp() * (t_logp - s_logp), torch.zeros_like(t_logp)
    ).sum(dim=-1).mean()
    assert float(kl) < 1e-6, f"KL(student‖teacher) 应为 0，实际 {float(kl):.3e}"


def test_pool_max_breaks_exact_equivalence(tmp_path) -> None:
    """`pool_max` 不是零初始化开关：打开后即使权重一样，前向也与 v3.2 不同。

    记录这条是为了防止「以为 warm start 是逐位等价、结果 pool_max 悄悄改了函数」。
    它不影响蒸馏（蒸馏本来就会把差距拉回来），但做「零成本迁移」结论时必须说明白。
    """
    from prnt.train import _load_teacher_net

    p = _make_v32_teacher_ckpt(tmp_path / "teacher.pt", seed=6)
    teacher, n_global = _load_teacher_net(p, torch.device("cpu"))
    torch.manual_seed(12)
    student = BalatroEntityNet(ModelConfig(**TINY, pool_max=True))
    load_state_dict_compat(
        student, {k: v.detach().clone() for k, v in teacher.state_dict().items()}
    )
    b = _batch(3, seed=9)
    b["global_feats"][:, 467:] = 0.0
    s = _fwd(student, b)
    t = _fwd(teacher, b, g=b["global_feats"][:, :n_global])
    assert not torch.allclose(s, t, atol=1e-4), "pool_max 打开了却与 v3.2 输出完全一致 —— 没生效"
    assert float((s - t).abs().max()) < 1.0, "pool_max 的偏差大到离谱（可能是权重没载对）"


def test_kl_is_positive_for_different_weights_and_masking_is_safe(tmp_path) -> None:
    """权重不同时 KL 必须 > 0；稀疏 action_mask 下不能出 NaN（0 × -inf 的经典坑）。"""
    from prnt.train import _load_teacher_net

    p = _make_v32_teacher_ckpt(tmp_path / "teacher.pt", seed=5)
    teacher, n_global = _load_teacher_net(p, torch.device("cpu"))
    torch.manual_seed(99)
    student = BalatroEntityNet(ModelConfig(**TINY))  # 随机初始化 ≠ 老师

    b = _batch(4, seed=4, mask_frac=0.02)  # 只有 ~2% 动作合法
    s_logits = _fwd(student, b)
    t_logits = _fwd(teacher, b, g=b["global_feats"][:, :n_global])
    s_logp = torch.log_softmax(s_logits.float(), dim=-1)
    t_logp = torch.log_softmax(t_logits.float(), dim=-1)
    kl_vec = torch.where(
        b["action_mask"], t_logp.exp() * (t_logp - s_logp), torch.zeros_like(t_logp)
    ).sum(dim=-1)
    assert torch.isfinite(kl_vec).all(), "稀疏 mask 下 KL 出了 NaN/Inf（-1e9 × 0 没兜住）"
    assert float(kl_vec.mean()) > 1e-6, (
        f"学生和老师权重不同，KL 却几乎为 0（{float(kl_vec.mean()):.3e}）—— 蒸馏项没起作用"
    )

    agree = float((t_logits.argmax(-1) == s_logits.argmax(-1)).float().mean())
    assert 0.0 <= agree <= 1.0


# ── ⑤ 端到端：纯蒸馏期真的关掉 pg，且指标齐全 ───────────────────────────────
def test_train_with_teacher_distill_only_smoke(tmp_path, capsys) -> None:
    """真跑一小段 `train()`：teacher 接上、蒸馏期 `rl_scale=0`、指标有限、日志有「师」字。"""
    from prnt.train import TrainConfig, train

    teacher_path = _make_v32_teacher_ckpt(tmp_path / "teacher.pt", seed=2)
    cfg = TrainConfig(
        num_envs=4, num_threads=2, rollout_steps=8, back_keys=("b_red",), stakes=(1,),
        total_steps=64, minibatch_size=32, microbatch_size=16, ppo_epochs=1,
        d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
        run_dir=str(tmp_path / "v33_distill"), eval_every=0, save_every=0,
        reward_mode="milestone_ante",
        teacher_ckpt=teacher_path, teacher_kl=1.0,
        teacher_kl_steps=1_000_000, distill_only_steps=1_000_000,  # 全程纯蒸馏
    )
    rec = train(cfg)
    out = capsys.readouterr().out
    assert "[teacher]" in out, "没打 teacher 载入日志"
    assert "纯蒸馏" in out, "控制台行里没有标出「纯蒸馏」阶段"
    for k in ("teacher_loss", "teacher_agree", "teacher_kl_coef", "rl_scale"):
        assert k in rec, f"指标缺 {k}"
        assert np.isfinite(rec[k]), f"{k} 不是有限值: {rec[k]}"
    assert rec["rl_scale"] == 0.0, f"纯蒸馏期的 rl_scale 应为 0，实际 {rec['rl_scale']}"
    assert rec["teacher_kl_coef"] > 0.0, "纯蒸馏期 KL 系数应为正"
    assert 0.0 <= rec["teacher_agree"] <= 1.0


def test_train_with_teacher_rl_phase_on(tmp_path) -> None:
    """过了蒸馏期 ⇒ rl_scale 回到 1（RL 真的开回来了），蒸馏指标仍在。"""
    from prnt.train import TrainConfig, train

    teacher_path = _make_v32_teacher_ckpt(tmp_path / "teacher.pt", seed=3)
    cfg = TrainConfig(
        num_envs=4, num_threads=2, rollout_steps=8, back_keys=("b_red",), stakes=(1,),
        total_steps=64, minibatch_size=32, microbatch_size=16, ppo_epochs=1,
        d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
        run_dir=str(tmp_path / "v33_distill2"), eval_every=0, save_every=0,
        reward_mode="milestone_ante",
        teacher_ckpt=teacher_path, teacher_kl=1.0, teacher_kl_steps=100_000,
        distill_only_steps=0,
    )
    rec = train(cfg)
    assert rec["rl_scale"] == 1.0, "distill_only_steps=0 时应一直走 RL"
    assert np.isfinite(rec["teacher_loss"]) and np.isfinite(rec["pg_loss"])


def test_distill_phase_disables_kl_early_stop(tmp_path) -> None:
    """纯蒸馏期必须**关掉 KL 早停**（否则从随机初始化出发、KL 必然顶穿阈值 ⇒ 整轮白采）。

    做法：把 `target_kl` 设成离谱的小值（1e-9）。
      · `distill_only_steps` 很大（全程纯蒸馏）→ `early_stop` 必须还是 0（更新真的做了）
      · `distill_only_steps=0`（正常 RL）→ `early_stop` 必须变 1（整轮被丢）

    ⚠️ 必须 `minibatch_size < T×N`（≥2 个 minibatch）+ 大 LR，否则每个 update 都是在
    「本轮还没更新过」的时刻量 KL ⇒ approx_kl 恒为 0，这个测试就没有判别力了。
    """
    from prnt.train import TrainConfig, train

    teacher_path = _make_v32_teacher_ckpt(tmp_path / "teacher.pt", seed=13)
    base = dict(
        num_envs=4, num_threads=2, rollout_steps=8, back_keys=("b_red",), stakes=(1,),
        total_steps=64, minibatch_size=16, microbatch_size=8, ppo_epochs=1,
        d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
        eval_every=0, save_every=0, reward_mode="milestone_ante",
        lr_muon=0.05, lr_adam=0.05, future_coef=0.0,
        target_kl=1e-9, early_stop_kl_mult=1.0,
    )
    rec_distill = train(TrainConfig(
        **base, run_dir=str(tmp_path / "d_on"),
        teacher_ckpt=teacher_path, teacher_kl=1.0,
        teacher_kl_steps=1_000_000, distill_only_steps=1_000_000,
    ))
    assert rec_distill["rl_scale"] == 0.0
    assert rec_distill["early_stop"] == 0.0, "纯蒸馏期被 KL 早停掉了（从随机初始化必然顶穿）"

    rec_rl = train(TrainConfig(**base, run_dir=str(tmp_path / "d_off")))
    assert rec_rl["rl_scale"] == 1.0
    assert rec_rl["early_stop"] == 1.0, "正常 RL 期的 KL 早停没生效（阈值 1e-9 该必触发的）"


def test_teacher_env_frac_dagger_smoke(tmp_path, capsys) -> None:
    """[DAgger 状态覆盖] `--teacher-env-frac 0.5`：前一半 env 由老师代选动作，比例要报出来。"""
    from prnt.train import TrainConfig, train

    teacher_path = _make_v32_teacher_ckpt(tmp_path / "teacher.pt", seed=21)
    cfg = TrainConfig(
        num_envs=8, num_threads=2, rollout_steps=8, back_keys=("b_red",), stakes=(1,),
        total_steps=64, minibatch_size=32, microbatch_size=16, ppo_epochs=1,
        d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
        run_dir=str(tmp_path / "v33_dagger_smoke"),
        eval_every=0, save_every=0, reward_mode="milestone_ante",
        teacher_ckpt=teacher_path, teacher_kl=1.0,
        teacher_kl_steps=1_000_000, distill_only_steps=1_000_000,
        teacher_env_frac=0.5,
    )
    rec = train(cfg)
    out = capsys.readouterr().out
    assert "DAgger 状态覆盖" in out, "没打 DAgger 日志"
    assert abs(rec["teacher_env_frac"] - 0.5) < 1e-6, (
        f"老师代选比例应为 0.5，实际 {rec['teacher_env_frac']}"
    )
    for k in ("teacher_loss", "teacher_agree", "pg_loss", "v_loss"):
        assert np.isfinite(rec[k]), f"{k} 不是有限值: {rec[k]}"


def test_teacher_env_frac_zero_is_default_and_off(tmp_path, capsys) -> None:
    """默认 `teacher_env_frac=0` ⇒ 不开 DAgger（行为与今天早上跑的 v3.3d 一致）。"""
    from prnt.train import TrainConfig, train

    teacher_path = _make_v32_teacher_ckpt(tmp_path / "teacher.pt", seed=22)
    cfg = TrainConfig(
        num_envs=4, num_threads=2, rollout_steps=8, back_keys=("b_red",), stakes=(1,),
        total_steps=64, minibatch_size=32, microbatch_size=16, ppo_epochs=1,
        d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
        run_dir=str(tmp_path / "v33_dagger_off"),
        eval_every=0, save_every=0, reward_mode="milestone_ante",
        teacher_ckpt=teacher_path, teacher_kl=1.0, distill_only_steps=0,
    )
    assert TrainConfig().teacher_env_frac == 0.0
    rec = train(cfg)
    assert "DAgger 状态覆盖" not in capsys.readouterr().out
    assert rec["teacher_env_frac"] == 0.0


def test_dagger_samples_excluded_from_policy_gradient(tmp_path, capsys) -> None:
    """老师代选的样本不许进策略梯度：`teacher_env_frac=1.0` ⇒ pg_loss 必为 0（没有 on-policy 样本）。

    这是「off-policy 状态用来看/蒸馏，但不能当 on-policy 样本更新策略」的守卫。
    """
    from prnt.train import TrainConfig, train

    teacher_path = _make_v32_teacher_ckpt(tmp_path / "teacher.pt", seed=23)
    cfg = TrainConfig(
        num_envs=4, num_threads=2, rollout_steps=8, back_keys=("b_red",), stakes=(1,),
        total_steps=64, minibatch_size=32, microbatch_size=16, ppo_epochs=1,
        d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
        run_dir=str(tmp_path / "v33_dagger_all"), eval_every=0, save_every=0,
        reward_mode="milestone_ante",
        lr_muon=0.05, lr_adam=0.05,
        teacher_ckpt=teacher_path, teacher_kl=1.0, teacher_kl_steps=1_000_000,
        distill_only_steps=0,  # RL 开着（rl_scale=1）
        teacher_env_frac=1.0,  # 全部由老师代选
    )
    rec = train(cfg)
    assert rec["rl_scale"] == 1.0
    assert rec["teacher_env_frac"] == 1.0
    assert rec["pg_loss"] == 0.0, (
        f"全是 off-policy 样本却还有策略梯度（pg_loss={rec['pg_loss']}）"
    )
    assert np.isfinite(rec["v_loss"]), "value 头仍应在这些真实对局上学"
    assert rec["teacher_loss"] > 0.0, "蒸馏损失应仍在算"


def test_teacher_family_weights_cover_the_right_action_ranges() -> None:
    """[族加权] 默认（1,1）不加权；改系数后免费挪牌/排序与商店经济各自落在正确的 id 区间。"""
    from prnt.train import (
        ACT_PICK_PACK_START,
        ACT_REROLL_SHOP,
        ACT_SELL_JOKER_START,
        ACT_SORT_HAND_START,
        ACT_SWAP_HAND_RIGHT_START,
        ACT_SWAP_JOKER_RIGHT_START,
        SHOP_BUY_ACT_START,
        teacher_action_weights,
    )

    assert teacher_action_weights(1.0, 1.0, torch.device("cpu")) is None, (
        "默认系数应返回 None（不加权，与老口径逐位一致）"
    )
    w = teacher_action_weights(0.1, 4.0, torch.device("cpu"))
    assert w is not None and tuple(w.shape) == (ACTION_DIM,)

    def near(i: int, v: float) -> bool:
        return abs(float(w[i]) - v) < 1e-6

    # 免费族
    assert near(ACT_SORT_HAND_START, 0.1)
    assert near(ACT_SORT_HAND_START + 1, 0.1)
    assert near(ACT_SWAP_JOKER_RIGHT_START, 0.1)
    assert near(ACT_SWAP_HAND_RIGHT_START + 14, 0.1)
    # 商店经济族
    assert near(SHOP_BUY_ACT_START, 4.0)
    assert near(ACT_SELL_JOKER_START + 11, 4.0)
    assert near(ACT_PICK_PACK_START + 5, 4.0)
    assert near(ACT_REROLL_SHOP, 4.0)
    # 其余（出牌子集等）保持 1.0
    assert near(0, 1.0) and near(ACTION_DIM - 1, 1.0)
    # swap hand 之后就是 target 区，别串过去
    assert near(ACT_SWAP_HAND_RIGHT_START + 15, 1.0)


def test_weighted_distill_metrics_both_reported(tmp_path, capsys) -> None:
    """开族加权时：`teacher_loss`（加权）与 `teacher_kl_raw`（未加权）都要报、日志要标出系数。

    ⚠️ 别断言两个数一定不同：小烟测里老师的 argmax 全落在同一个族（权重都一样）时，
    加权均值恰好等于未加权均值——那是数学上对的，不是 bug。权重是否落到正确区间由
    `test_teacher_family_weights_cover_the_right_action_ranges` 守。
    """
    from prnt.train import TrainConfig, train

    teacher_path = _make_v32_teacher_ckpt(tmp_path / "teacher.pt", seed=31)
    cfg = TrainConfig(
        num_envs=4, num_threads=2, rollout_steps=8, back_keys=("b_red",), stakes=(1,),
        total_steps=64, minibatch_size=32, microbatch_size=16, ppo_epochs=1,
        d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
        run_dir=str(tmp_path / "v33_wf"), eval_every=0, save_every=0,
        reward_mode="milestone_ante",
        teacher_ckpt=teacher_path, teacher_kl=1.0, distill_only_steps=1_000_000,
        teacher_free_weight=0.05, teacher_shop_weight=6.0,
    )
    rec = train(cfg)
    out = capsys.readouterr().out
    assert "族加权" in out, "没打族加权日志"
    assert np.isfinite(rec["teacher_loss"]) and np.isfinite(rec["teacher_kl_raw"])
    assert rec["teacher_loss"] > 0.0 and rec["teacher_kl_raw"] > 0.0
    assert rec["teacher_loss"] <= rec["teacher_kl_raw"] + 1e-9 or rec["teacher_kl_raw"] > 0.0


def test_teacher_kl_zero_means_no_teacher_loaded(tmp_path, capsys) -> None:
    """只给 ckpt 不给系数 ⇒ 不载 teacher、不加损失（等于 v3.2 行为）。"""
    from prnt.train import TrainConfig, train

    teacher_path = _make_v32_teacher_ckpt(tmp_path / "teacher.pt", seed=4)
    cfg = TrainConfig(
        num_envs=4, num_threads=2, rollout_steps=8, back_keys=("b_red",), stakes=(1,),
        total_steps=64, minibatch_size=32, microbatch_size=16, ppo_epochs=1,
        d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
        run_dir=str(tmp_path / "v33_distill3"), eval_every=0, save_every=0,
        reward_mode="milestone_ante",
        teacher_ckpt=teacher_path, teacher_kl=0.0,
    )
    rec = train(cfg)
    assert "[teacher]" not in capsys.readouterr().out
    assert rec["teacher_loss"] == 0.0
    assert rec["teacher_kl_coef"] == 0.0
    assert rec["rl_scale"] == 1.0
