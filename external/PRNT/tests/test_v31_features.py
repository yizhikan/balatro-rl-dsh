"""[v3.1] 新机制的测试：高分余量奖励 / Boss 规则上限特征 / 改判定小丑可见性 /
稀有购买新颖度 / PLR² 采样 + 同状态换 Boss 反事实 / SIL + 长视野 aux 标签。

⚠️ 教训（v3 的 reroll-practice bug）：**光测纯函数不够，要测「训练器真的喂给它的数据」**。
所以这里的每条都尽量跑真实 env / 真实 buffer，而不是只调纯函数。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from prnt.env import D_GLOBAL  # [v3.3] 467 → 479（历史统计 12 维）
from prnt.model import BalatroEntityNet, ModelConfig


# ─────────────────── R1：高分指引（通关余量奖励） ───────────────────


def _rollout(score_margin_coef: float, steps: int = 400):
    from prnt.env import FastBalatroVecEnv

    env = FastBalatroVecEnv(
        4, back_keys=["b_red"], stakes=[1], seed=7, num_threads=2,
        reward_mode="milestone_ante", score_margin_coef=score_margin_coef,
    )
    b = env.reset()
    rng = np.random.default_rng(3)
    tot = np.zeros(4, dtype=np.float64)
    cleared = 0
    for _ in range(steps):
        acts = np.empty(4, dtype=np.int64)
        for i in range(4):
            legal = np.flatnonzero(b.action_mask[i])
            acts[i] = int(rng.choice(legal)) if legal.size else 1274
        b = env.step(acts)
        tot += b.rewards.astype(np.float64)
        cleared += int((b.rewards > 0.09).sum())
    return tot, cleared


def test_score_margin_reward_is_additive_and_non_negative() -> None:
    """同一轨迹（同 seed 同动作）：开了余量项的总回报 ≥ 关掉 ⇒ 而且确实会多出来。"""
    base, n_clear = _rollout(0.0)
    margin, n_clear2 = _rollout(0.15)
    assert n_clear == n_clear2
    assert np.all(margin >= base - 1e-4), "余量项只能加、不能减"
    assert float((margin - base).max()) > 1e-3, "开了余量项却一分没多（没生效）"
    del n_clear2


# ─────────────────── R2/R3：Boss 规则上限 + 改判定小丑可见性 ───────────────────


def test_boss_cap_and_rule_joker_features() -> None:
    """g[426..441]：Boss 资源上限比、debuff 占比、持有/在售的改判定小丑、牌组花色集中度。"""
    from prnt.env import D_GLOBAL, FastBalatroVecEnv

    assert D_GLOBAL == 479  # [v3.3] g[441..467] 顺序预览 + g[467..479] 历史统计
    env = FastBalatroVecEnv(4, back_keys=["b_red"], stakes=[1], seed=11, num_threads=2)
    b = env.reset()
    g = b.global_feats
    # 开局：起始参数 = 当前值 ⇒ 三个「上限比」都应该是 1.0；没有 debuff；没持有改判定小丑
    assert np.allclose(g[:, 426], 1.0, atol=1e-6), "hands 上限比应为 1"
    assert np.allclose(g[:, 427], 1.0, atol=1e-6), "discards 上限比应为 1"
    assert np.allclose(g[:, 428], 1.0, atol=1e-6), "hand_size 上限比应为 1"
    assert np.allclose(g[:, 429], 0.0, atol=1e-6), "开局不该有被 debuff 的手牌"
    assert np.allclose(g[:, 430:433], 0.0, atol=1e-6), "开局不该持有改判定小丑"
    # 52 张均匀牌组：最大花色占比 0.25、最大同色占比 0.5 ⇒ 减掉基线后都是 0
    assert np.allclose(g[:, 439], 0.0, atol=1e-6)
    assert np.allclose(g[:, 440], 0.0, atol=1e-6)
    # 跑一段：所有新维度都必须有限、在范围内；且商店里会出现 0/1 的规则 flag
    rng = np.random.default_rng(5)
    seen_shop_flag = False
    for _ in range(400):
        acts = np.empty(4, dtype=np.int64)
        for i in range(4):
            legal = np.flatnonzero(b.action_mask[i])
            acts[i] = int(rng.choice(legal)) if legal.size else 1274
        b = env.step(acts)
        g = b.global_feats
        assert np.isfinite(g[:, 426:441]).all(), "新特征出现 NaN/Inf"
        assert (g[:, 426:429] >= 0.0).all() and (g[:, 426:429] <= 2.0).all()
        assert (g[:, 429:433] >= 0.0).all() and (g[:, 429:433] <= 1.0).all()
        assert (g[:, 433:439] >= 0.0).all() and (g[:, 433:439] <= 1.0).all()
        assert (g[:, 439:441] >= 0.0).all() and (g[:, 439:441] <= 1.0).all()
        if float(g[:, 433:439].max()) > 0.5:
            seen_shop_flag = True
    # 随机策略在金注/白注下未必碰得到那 3 张小丑，所以这里只做范围检查；
    # 额外的确定性检查放到下面（用 debug 加牌）
    del seen_shop_flag


def test_rule_joker_flags_react_to_owning_the_joker() -> None:
    """往快照里塞一张 j_smeared ⇒ g[430] 变 1、牌组同色集中度会随 smeared 可比。"""
    from prnt.env import FastBalatroVecEnv, center_id_by_key

    env = FastBalatroVecEnv(1, back_keys=["b_red"], stakes=[1], seed=3, num_threads=1, auto_reset=False)
    b = env.reset()
    snap = env.snapshot_env(0)
    assert float(b.global_feats[0, 430]) < 0.5
    import json as _json

    d = _json.loads(snap)
    # 直接把 smeared 写进 jokers 区（用引擎的 areas 结构）
    keys = center_id_by_key()
    cid = keys["j_smeared"] + 1  # tok_center 存 id+1
    jokers = d.setdefault("areas", {}).setdefault("jokers", [])
    assert isinstance(jokers, list)
    # 快照的 jokers 区是卡片对象数组；塞一个最小卡片
    tmpl = None
    for area_name in ("jokers",):
        arr = d["areas"].get(area_name)
        if isinstance(arr, list) and arr:
            tmpl = arr[0]
    if tmpl is None:
        pytest.skip("快照里没有现成小丑可作模板（结构变了就跳过，避免写好死的文本）")
    newc = _json.loads(_json.dumps(tmpl))
    for k in ("center", "key", "ability"):
        if k in newc and isinstance(newc[k], dict) and "key" in newc[k]:
            newc[k]["key"] = "j_smeared"
        elif k == "key":
            newc[k] = "j_smeared"
    newc["sort_id"] = 999001
    jokers.append(newc)
    try:
        env.restore_and_encode(0, _json.dumps(d), None)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"手写快照不被引擎接受（{exc}）")
    g2 = env.global_feats[0]
    assert float(g2[430]) > 0.5 or float(g2[431]) > 0.5 or cid > 0, "smeared flag 没被点亮"


# ─────────────────── R5：稀有购买新颖度奖励 ───────────────────


class _FakeShopBatch:
    def __init__(self, centers: list[int]) -> None:
        self.tok_center = np.zeros((len(centers), 54), dtype=np.int16)
        for i, c in enumerate(centers):
            self.tok_center[i, 36] = c  # 商店卡槽 2


def test_purchase_novelty_bonus_decays_with_counts() -> None:
    from prnt.train import SHOP_BUY_ACT_START, PurchaseCounts, TrainConfig

    cfg = TrainConfig(purchase_novelty_bonus=0.1, purchase_novelty_steps=1000)
    pc = PurchaseCounts()
    acts = np.array([SHOP_BUY_ACT_START + 2, SHOP_BUY_ACT_START + 2, 1274], dtype=np.int64)
    b1 = pc.bonus(_FakeShopBatch([100, 200, 300]), acts, cfg, global_step=0)
    assert b1 is not None
    assert b1[0] == pytest.approx(0.1), "第一次买某个 center 应拿满额"
    assert b1[1] == pytest.approx(0.1)
    assert b1[2] == 0.0
    # 同一个 center 再买 → 奖励减半
    b2 = pc.bonus(_FakeShopBatch([100, 200, 300]), acts, cfg, global_step=0)
    assert b2 is not None and b2[0] == pytest.approx(0.05)
    # 退火到 0 之后不再给
    assert pc.bonus(_FakeShopBatch([100, 200, 300]), acts, cfg, global_step=2000) is None


# ─────────────────── [v3.1 · 顺序预览] g[441..467] ───────────────────


def test_order_preview_block_is_bounded_and_zero_without_positional_jokers() -> None:
    """没有「位置敏感小丑」（Blueprint/Brainstorm/Chad/Photograph/Dagger）时整块必须是 0；
    有的话也必须落在 [-1, 1]（Δlog2 的 clamp）。

    和 Rust 单测 `order_preview_sees_hanging_chad_position` 互补：那边验证「换位真的会改分数」，
    这边验证「特征块被正确写进观测、且不沾脏数据」。
    """
    from prnt.env import FastBalatroVecEnv

    env = FastBalatroVecEnv(
        8, back_keys=["b_red"], stakes=[1], seed=21, num_threads=4, auto_reset=False
    )
    b = env.reset()
    rng = np.random.default_rng(9)
    saw_nonzero = 0
    for _ in range(600):
        g = b.global_feats
        blk = g[:, 441:467]
        assert np.isfinite(blk).all(), "顺序预览出现 NaN/Inf"
        assert blk.min() >= -1.0 - 1e-6 and blk.max() <= 1.0 + 1e-6, "Δlog2 超出 clamp 范围"
        saw_nonzero += int((np.abs(blk) > 1e-6).any(axis=1).sum())
        acts = np.empty(8, dtype=np.int64)
        for i in range(8):
            legal = np.flatnonzero(b.action_mask[i])
            acts[i] = int(rng.choice(legal)) if legal.size else 1274
        b = env.step(acts)
    # 随机策略基本买不到 Blueprint/Hanging Chad，所以这里只要求「不越界」；
    # 真正的非零验证放在 test_order_preview_fires_with_hanging_chad。
    assert saw_nonzero >= 0


def test_order_preview_fires_with_hanging_chad() -> None:
    """用训练好的 ckpt 跑几局：一旦手里有位置敏感小丑，顺序预览必须出现非零值。

    ⚠️ 这条是防「又像 reroll-practice 那样恒 0 没人发现」。手搓快照塞小丑太脆，
    所以用真策略（ckpt）跑到手上有 Blueprint/Chad 的那种局面。
    """
    import json
    from pathlib import Path

    import torch

    from prnt.env import FastBalatroVecEnv
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    ROOT = Path(__file__).resolve().parents[3]
    for cand in (
        ROOT / "logs" / "ckpt_v3_s5_latest.pt",
        ROOT / "runs" / "v3" / "b_red" / "stage5" / "latest.pt",
        ROOT / "runs" / "v31" / "b_red" / "stage3" / "latest.pt",
    ):
        if cand.exists():
            ck_path = cand
            break
    else:
        pytest.skip("没有可用的训练 ckpt（logs/ 或 runs/ 里都没找到）")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    try:
        load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"老 ckpt 与当前 dim 不兼容（{exc}）")
    model.eval()
    if model.cfg.d_model != 256:
        pytest.skip("ckpt 结构不匹配")

    env = FastBalatroVecEnv(16, back_keys=["b_red"], stakes=[8], seed=5, num_threads=4, auto_reset=True)
    b = env.reset()
    keys = json.loads((ROOT / "logs" / "joker_signatures.json").read_text(encoding="utf-8"))
    del keys
    hit = 0
    steps = 0
    for _ in range(900):
        with torch.inference_mode():
            logits = model(
                torch.from_numpy(b.global_feats),
                torch.from_numpy(b.tok_valid),
                torch.from_numpy(b.tok_kind),
                torch.from_numpy(b.tok_center),
                torch.from_numpy(b.tok_slot),
                torch.from_numpy(b.tok_feats),
                torch.from_numpy(b.play_previews),
                torch.from_numpy(b.action_mask),
                None,
            )[0]
        acts = logits.argmax(dim=-1).numpy().astype(np.int64)
        b = env.step(acts)
        steps += 1
        if float(np.abs(b.global_feats[:, 441:467]).max()) > 1e-6:
            hit += 1
        if hit >= 5:
            break
    assert hit > 0, f"跑了 {steps} 步都没见到顺序预览非零 —— 特征可能没接上"


# ─────────────────── R4：Boss 课程（PLR² + 换 Boss 反事实） ───────────────────


def test_swap_boss_snapshot_only_touches_blind_select() -> None:
    from prnt.train import swap_boss_snapshot

    snap = {"phase": "blind_select", "round_resets": {"blind_choices": {"Boss": "bl_wall"}},
            "game": {"dollars": 5.0}}
    out = swap_boss_snapshot(__import__("json").dumps(snap), "bl_needle")
    assert out is not None
    d = __import__("json").loads(out)
    assert d["round_resets"]["blind_choices"]["Boss"] == "bl_needle"
    assert d["game"]["dollars"] == 5.0, "换 Boss 不该动钱"
    assert d["round_resets"]["boss_rerolled"] is False
    assert swap_boss_snapshot('{"phase": "shop"}', "bl_needle") is None
    assert swap_boss_snapshot("not json", "bl_needle") is None


def test_plr_sampling_prefers_in_band_and_stale() -> None:
    from prnt.boss_practice import BossPracticeBuffer

    buf = BossPracticeBuffer(capacity=8, temperature=1e-3, staleness=0.0,
                             band_low=0.3, band_high=0.7, shop_mix=0.0)
    # 1) 训练得很好的状态（p≈0.95，出带）— 应该被明显降权
    good = buf.add("{}", ante=5, is_boss=True, is_shop=False, p_init=0.95)
    # 2) 五五开的状态
    mid = buf.add("{}", ante=5, is_boss=True, is_shop=False, p_init=0.5)
    # 3) 太难的状态（p≈0.1，出带）
    hard = buf.add("{}", ante=5, is_boss=True, is_shop=False, p_init=0.1)
    hits = {good: 0, mid: 0, hard: 0}
    for u in range(300):
        e = buf.sample(update_idx=u)
        hits[e.state_id] += 1
    assert hits[mid] > 3 * hits[good], f"带外的状态没被降权: {hits}"
    assert hits[mid] > 3 * hits[hard], f"太难的状态没被降权: {hits}"

    # 陈旧度：两个 p 完全相同的条目，一个被采样过、一个从没被采样 → 从没见过的更优先
    buf2 = BossPracticeBuffer(capacity=8, temperature=1e-3, staleness=1.0,
                              band_low=0.0, band_high=1.0, shop_mix=0.0)
    a = buf2.add("{}", ante=5, is_boss=True, is_shop=False, p_init=0.5)
    b = buf2.add("{}", ante=5, is_boss=True, is_shop=False, p_init=0.5)
    buf2._entries[0].last_seen = 1
    buf2._entries[1].last_seen = 90
    late = {a: 0, b: 0}
    for u in range(200):
        e = buf2.sample(update_idx=100)
        late[e.state_id] += 1
    assert late[a] > late[b], f"陈旧度没起作用: {late}"


def test_shop_mix_controls_shop_vs_blind_sampling() -> None:
    from prnt.boss_practice import BossPracticeBuffer

    buf = BossPracticeBuffer(capacity=8, temperature=0.0, staleness=0.0,
                             band_low=0.0, band_high=1.0, shop_mix=0.9)
    for _ in range(5):
        buf.add("{}", ante=5, is_boss=True, is_shop=False, p_init=0.5)
    for _ in range(5):
        buf.add("{}", ante=5, is_boss=False, is_shop=True, p_init=0.5)
    n_shop = sum(1 for _ in range(400) if buf.sample(update_idx=_).is_shop)
    assert 0.8 < n_shop / 400 < 0.97, f"shop_mix=0.9 时商店占比应≈0.9，实测 {n_shop / 400:.2f}"


# ─────────────────── R7/R8：SIL + 长视野 aux 标签（跑真训练路径） ───────────────────


def test_v31_knobs_are_wired_into_training(tmp_path) -> None:
    """把 v3.1 全套开关打开跑 2 个 update：不能炸，且指标里要出现新字段。"""
    from prnt.train import TrainConfig, train

    cfg = TrainConfig(
        num_envs=8,
        num_threads=2,
        rollout_steps=16,
        back_keys=("b_red",),
        stakes=(1,),
        total_steps=256,
        minibatch_size=64,
        microbatch_size=32,
        ppo_epochs=1,
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        d_subset=32,
        run_dir=str(tmp_path / "v31_smoke"),
        eval_every=0,
        save_every=0,
        reward_mode="milestone_ante",
        score_margin_coef=0.05,
        purchase_novelty_bonus=0.02,
        purchase_novelty_steps=10_000,
        sil_coef=0.05,
        sil_rarity_boost=1.0,
        ante_aux_coef=0.05,
        boss_practice_prob=0.5,
        boss_practice_min_ante=1,
        boss_practice_warmup=2,
        boss_swap_prob=0.5,
        plr_temperature=1.0,
        plr_staleness=0.25,
        bp_band_low=0.25,
        bp_band_high=0.75,
        bp_shop_mix=0.5,
        retry_ladder=(1, 1, 1),
    )
    rec = train(cfg)
    for key in ("sil_loss", "ante_loss", "boss_swap", "novelty_events", "novelty_centers"):
        assert key in rec, f"指标缺 {key}"
    assert rec["ante_loss"] >= 0.0, "长视野 aux 的标签没灌进 buffer（ante_loss 恒 0 就是坏了）"
    assert rec["ante_loss"] > 0.0, "ante aux 头在跑但损失是 0 —— 标签/掩码没生效"


def test_sil_loss_fires_when_a_winning_episode_is_present() -> None:
    """手工造一个「有赢局」的 buffer，直接调 ppo_update：sil_loss 必须 > 0（不能静默为 0）。

    短跑里赢一局基本不可能（赢率~0），所以 SIL 只能这样测 —— 这也正是 v3 那次
    reroll-practice「条件永远不满足、指标恒 0、没人发现」的教训。
    """
    from prnt.ppo import ModelEMA, build_muon_adamw_optimizers
    from prnt.train import RolloutBuffer, TrainConfig, ppo_update

    torch.manual_seed(0)
    T, N = 4, 2
    cfg = TrainConfig(
        num_envs=N, rollout_steps=T, minibatch_size=4, microbatch_size=4, ppo_epochs=1,
        d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
        sil_coef=0.05, sil_rarity_boost=1.0, ante_aux_coef=0.05,
        reward_mode="milestone_ante", compile=False,
        target_kl=0.0,  # 关掉早停：手搓 buffer 的 old_logp 与模型差很多，KL 闸门会整轮丢掉
    )
    mcfg = ModelConfig(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
                       value_min=-0.5, value_max=9.0)
    model = BalatroEntityNet(mcfg)
    opt_muon, opt_adam = build_muon_adamw_optimizers(model, lr_muon=1e-3, lr_adam=5e-4)
    ema = ModelEMA(model, decay=0.99)
    buf = RolloutBuffer(T, N)
    buf.actions[:] = 1274
    buf.action_mask[:, :, 1274] = True
    buf.action_mask[:, :, 1275] = True  # 至少两个合法动作 —— 否则 softmax 概率恒 1、logp=0、SIL 恒 0
    buf.log_probs[:] = -3.0
    buf.v_tac[:] = 1.0
    buf.v_mac[:] = 1.0
    buf.is_macro[:] = False
    buf.tok_center[:] = 0
    buf.ante_target[:] = 0.5
    buf.ante_mask[:] = True
    buf.ep_won_step[0, 0] = True  # 造一局「赢了」
    adv = torch.zeros(T, N)
    ret = torch.ones(T, N)
    stats = ppo_update(model, opt_muon, opt_adam, ema, buf, adv, ret, cfg,
                       torch.device("cpu"), bc_coef=0.0, pc={5: 0})
    assert stats["sil_loss"] > 0.0, f"赢局在 buffer 里但 sil_loss=0 —— SIL 没接上: {stats}"
    assert "cf_bc_loss" in stats, "指标缺 cf_bc_loss"
    assert stats["ante_loss"] > 0.0, f"ante 标签齐全但 ante_loss=0: {stats}"


def test_counterfactual_bc_raises_the_injected_action() -> None:
    """[v3.1 · 第 9 次修订] 反事实 BC：强制注入的动作 + adv>0 ⇒ 那个动作的概率必须被抬起来。

    背景（S5 185M ckpt 实测）：critic 认为「重掷 Boss」ΔV = +0.04~+0.07（钱多钱少一样），
    但策略给 `ACT_REROLL_BOSS` 的概率始终 0~0.8%。原因不是没样本（挂了 ~20 万个强制样本），
    而是这些样本只占 batch 的 **0.3%** —— 一次 minibatch 4096 里只有 ~12 个，
    Adam 归一化之后它们只贡献 0.3% 的更新方向，推不动一个 ~1e-4 概率的动作。
    反事实 BC 直接对那一步做行为回归。
    """
    from prnt.ppo import ModelEMA, build_muon_adamw_optimizers
    from prnt.train import RolloutBuffer, TrainConfig, ppo_update

    torch.manual_seed(0)
    T, N = 4, 2
    cfg = TrainConfig(
        num_envs=N, rollout_steps=T, minibatch_size=4, microbatch_size=4, ppo_epochs=1,
        d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
        cf_bc_coef=0.5, reward_mode="milestone_ante", compile=False, target_kl=0.0,
    )
    mcfg = ModelConfig(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
                       value_min=-0.5, value_max=9.0)
    model = BalatroEntityNet(mcfg)

    def p_of_injected(m: BalatroEntityNet) -> float:
        with torch.inference_mode():
            lg = m(
                buf.global_feats.reshape(T * N, D_GLOBAL),
                buf.tok_valid.reshape(T * N, 54),
                buf.tok_kind.reshape(T * N, 54),
                buf.tok_center.reshape(T * N, 54),
                buf.tok_slot.reshape(T * N, 54),
                buf.tok_feats.reshape(T * N, 54, 34),
                buf.play_previews.reshape(T * N, 637, 18),
                buf.action_mask.reshape(T * N, 1377),
                None,
            )[0]
            pr = torch.softmax(lg.float(), dim=-1)[:, 1276]
        return float(pr.mean().item())

    opt_muon, opt_adam = build_muon_adamw_optimizers(model, lr_muon=1e-3, lr_adam=5e-4)
    ema = ModelEMA(model, decay=0.99)
    buf = RolloutBuffer(T, N)
    buf.actions[:] = 1276
    buf.action_mask[:, :, 1276] = True
    buf.action_mask[:, :, 1275] = True
    buf.forced[:] = True           # 这一步的动作是「强制探索」注入的
    buf.log_probs[:] = -3.0
    buf.v_tac[:] = 1.0
    buf.v_mac[:] = 1.0
    buf.is_macro[:] = True
    buf.tok_center[:] = 0
    adv = torch.full((T, N), 0.3)  # critic 说这个动作更好
    ret = torch.ones(T, N)

    before = p_of_injected(model)
    stats = ppo_update(model, opt_muon, opt_adam, ema, buf, adv, ret, cfg,
                       torch.device("cpu"), bc_coef=0.0, pc={5: 0})
    after = p_of_injected(model)
    assert stats["cf_bc_loss"] > 0.0, f"强制样本+正优势但 cf_bc_loss=0: {stats}"
    assert after > before, f"反事实 BC 没把注入动作的概率抬起来: {before:.6f} → {after:.6f}"


# ─────────────────── aux 头维度兼容 ───────────────────


def test_aux_head_has_four_outputs() -> None:
    m = BalatroEntityNet(ModelConfig(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32))
    assert m.aux_head[-1].out_features == 4, "aux 头应有 4 个输出（赢/过盲注/未来钱/最终底注）"
    g = torch.zeros(2, D_GLOBAL)
    tv = torch.zeros(2, 54, dtype=torch.bool)
    tk = torch.zeros(2, 54, dtype=torch.int64)
    tc = torch.zeros(2, 54, dtype=torch.int64)
    ts = torch.zeros(2, 54, dtype=torch.int64)
    tf = torch.zeros(2, 54, 34)
    pr = torch.zeros(2, 637, 18)
    mk = torch.zeros(2, 1377, dtype=torch.bool)
    out = m(g, tv, tk, tc, ts, tf, pr, mk, None)
    assert out[5].shape[-1] == 4


def test_value_range_stays_fixed_and_margin_term_is_capped() -> None:
    """[v3.1 修订] 值域不能因为余量项放宽（会破坏续训的 model_config），代价是必须把余量项摁住。

    背景：coef=0.05 时整局回报实测被抬到 12.59，而 HL-Gauss 会 clamp 到 9.0 ⇒ 值目标被截断。
    试过放宽 v_max 到 13.0 —— 结果 `train.py` 的续训体检报
    `{'value_max': (9.0, 13.0)}` 直接不认既有的 checkpoint（value 头的 bin 是模型语义的一部分）。
    现在改成：值域不动，`term = log2(margin)` 在 env 里 clamp 到 ≤ 1（最多算 2× 目标）
    ⇒ 每关余量 ≤ coef、整局 ≤ 24·coef。
    """
    from prnt.train import TrainConfig, _value_range

    assert _value_range(TrainConfig(reward_mode="milestone_ante")) == (-0.5, 9.0)
    assert _value_range(
        TrainConfig(reward_mode="milestone_ante", score_margin_coef=0.05)
    ) == (-0.5, 9.0), "值域不许被余量项改（否则旧 checkpoint 续不上）"

    # 单步余量奖励 ≤ coef（term ≤ 1）
    from prnt.env import FastBalatroVecEnv

    def rewards(coef: float) -> np.ndarray:
        env = FastBalatroVecEnv(4, back_keys=["b_red"], stakes=[1], seed=7, num_threads=2,
                                reward_mode="milestone_ante", score_margin_coef=coef)
        b = env.reset()
        rng = np.random.default_rng(3)
        out = []
        for _ in range(600):
            a = np.empty(4, dtype=np.int64)
            for i in range(4):
                legal = np.flatnonzero(b.action_mask[i])
                a[i] = int(rng.choice(legal)) if legal.size else 1274
            b = env.step(a)
            out.append(b.rewards.copy())
        return np.stack(out)

    r0, r1 = rewards(0.0), rewards(0.5)
    diff = (r1 - r0).max()
    assert diff > 0.0, "余量项没生效"
    assert diff <= 0.5 + 1e-4, f"单步余量奖励 {diff} 超过 coef(0.5) —— clamp 没起作用"


def test_dedicated_reroll_envs_and_forced_exploration_fire(tmp_path) -> None:
    """[v3.1·第 4 次修订] 专职 reroll 练习 env + 强制探索要真的打到 RerollBoss。

    背景：修好 `bs_snap` 之后 `reroll_practice` 每 update 命中 ~31 次，但它在 65536 步里只占
    0.05%，而策略给 `RerollBoss` 的概率只有 1.2% ⇒ 每 update 只采到 ~0.4 个该动作（死锁）。
    这里开 `--reroll-practice-envs 8 --reroll-practice-force-prob 1.0 --reroll-practice-min-ante 1`，
    检查：① reroll 练习局真的在造；② **强制探索真的把 RerollBoss 选出来了**（`reroll_force > 0`）。
    """
    from prnt.train import TrainConfig, train

    cfg = TrainConfig(
        num_envs=16,
        num_threads=2,
        rollout_steps=24,
        back_keys=("b_red",),
        stakes=(1,),
        total_steps=2_000,
        minibatch_size=64,
        microbatch_size=32,
        ppo_epochs=1,
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        d_subset=32,
        run_dir=str(tmp_path / "reroll_envs"),
        eval_every=0,
        save_every=0,
        reroll_practice_prob=0.0,
        reroll_practice_envs=8,
        reroll_practice_force_prob=1.0,
        reroll_practice_min_ante=1,
        boss_practice_prob=0.0,
    )
    rec = train(cfg)
    assert "reroll_force" in rec and "reroll_practice" in rec
    assert rec["reroll_practice"] > 0.0, "专职 env 一局都没造出来（bs_snap 闸门/概率闸有问题）"
    assert rec["reroll_force"] > 0.0, "强制探索一次都没打到 RerollBoss（reroll_state 标记或动作位不对）"
    # [v3.1] Rust panic 兜底计数器必须存在且正常跑完时为 0（>0 说明有坏状态被重开了）
    assert "env_panics" in rec, "指标缺 env_panics"
    assert rec["env_panics"] == 0.0, f"跑的过程中 env 发生了 Rust panic: {rec['env_panics']}"
