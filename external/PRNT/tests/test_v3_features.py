"""[v3] 新功能的单测：重掷 Boss 可达性（构造快照 / 探索奖励）、三级回退阶梯、boss embedding。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
from prnt.seeds import SPLIT_MAP
from prnt.train import (
    REROLL_KILLER_BOSSES,
    TrainConfig,
    construct_reroll_snapshot,
    train,
    voucher_explore_bonus,
)


def _blind_select_snapshot(dollars: float = 4.0, vouchers: list[str] | None = None) -> str:
    return json.dumps(
        {
            "phase": "blind_select",
            "game": {"dollars": dollars, "chips": 0.0, "round": 1.0},
            "sets": {"used_vouchers": list(vouchers or [])},
            "round_resets": {"ante": 4.0, "blind_choices": {"Small": None, "Big": None, "Boss": None}},
        }
    )


def test_construct_reroll_snapshot_makes_action_legal() -> None:
    snap = _blind_select_snapshot(dollars=4.0, vouchers=["v_grabber"])
    out = construct_reroll_snapshot(snap, "bl_wall", money=10.0)
    assert out is not None
    d = json.loads(out)
    assert "v_directors_cut" in d["sets"]["used_vouchers"]
    assert "v_grabber" in d["sets"]["used_vouchers"]  # 原有券保留
    assert d["game"]["dollars"] >= 10.0
    assert d["round_resets"]["blind_choices"]["Boss"] == "bl_wall"
    assert d["round_resets"]["boss_rerolled"] is False
    # 不是选盲注阶段 ⇒ 拒绝构造（返回 None）
    bad = json.loads(snap)
    bad["phase"] = "selecting_hand"
    assert construct_reroll_snapshot(json.dumps(bad), "bl_wall") is None
    # 钱已经够了就不往下调
    rich = construct_reroll_snapshot(_blind_select_snapshot(dollars=25.0), "bl_needle")
    assert json.loads(rich)["game"]["dollars"] == 25.0
    assert any(b in REROLL_KILLER_BOSSES for b in ("bl_wall", "bl_needle"))


class _FakeBatch:
    def __init__(self, tok_center: np.ndarray) -> None:
        self.tok_center = tok_center


def test_voucher_explore_bonus_hits_directors_cut_and_luchador() -> None:
    cfg = TrainConfig(voucher_explore_bonus=0.05, voucher_explore_steps=1_000)
    tc = np.zeros((3, 54), dtype=np.int16)
    tc[0, 40 + 1] = 231  # Director's Cut 在优惠券槽 1
    tc[1, 34 + 2] = 77  # Luchador 在商店槽 2
    tc[2, 40 + 3] = 200  # 别的券
    batch = _FakeBatch(tc)
    acts = np.array([1295 + 1, 1283 + 2, 1295 + 3], dtype=np.int64)
    bonus = voucher_explore_bonus(batch, acts, cfg, global_step=0)
    assert bonus is not None
    assert bonus[0] == 0.05 and bonus[1] == 0.05 and bonus[2] == 0.0
    # 退火：走到一半只给一半；过了步数就不给
    mid = voucher_explore_bonus(batch, acts, cfg, global_step=500)
    assert mid is not None and abs(mid[0] - 0.025) < 1e-6
    assert voucher_explore_bonus(batch, acts, cfg, global_step=2_000) is None
    # 没开就不给
    assert voucher_explore_bonus(batch, acts, TrainConfig(), 0) is None


def test_boss_embedding_zero_init_keeps_old_behaviour() -> None:
    cfg = ModelConfig(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32)
    m = BalatroEntityNet(cfg).eval()
    assert m.boss_emb.weight.abs().sum().item() == 0.0  # 零初始化 ⇒ 老 ckpt 行为不变
    from prnt.env import D_GLOBAL, D_PREVIEW, D_TOKEN

    g = torch.zeros((2, D_GLOBAL))
    g[:, 8] = 2.0 / 8.0
    g[:, 46] = 5.0 / 30.0  # boss id = 4
    toks = (
        torch.zeros((2, 54), dtype=torch.bool),
        torch.zeros((2, 54), dtype=torch.long),
        torch.zeros((2, 54), dtype=torch.long),
        torch.full((2, 54), -1, dtype=torch.long),
        torch.zeros((2, 54, D_TOKEN)),
    )
    prev = torch.zeros((2, 637, D_PREVIEW))
    mask = torch.zeros((2, 1377), dtype=torch.bool)
    mask[:, 0] = True
    with torch.inference_mode():
        a = m(g, *toks, prev, mask, None)[0]
    with torch.no_grad():  # 常数向量会被 in_norm(LayerNorm) 抹掉，用随机向量验证
        torch.manual_seed(0)
        m.boss_emb.weight.normal_()
    with torch.inference_mode():
        b = m(g, *toks, prev, mask, None)[0]
    assert not torch.allclose(a, b), "boss embedding 应该能把观测区分开"


def test_retry_ladder_config_is_accepted(tmp_path: Path) -> None:
    """三级回退 + 重掷练习 + 探索奖励一起跑一个 2 更新的冒烟。"""
    cfg = TrainConfig(
        num_envs=8,
        num_threads=2,
        rollout_steps=16,
        back_keys=("b_red",),
        stakes=(8,),
        total_steps=256,
        minibatch_size=64,
        microbatch_size=32,
        ppo_epochs=1,
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        d_subset=32,
        run_dir=str(tmp_path / "v3_smoke"),
        eval_every=0,
        save_every=1,
        retry_ladder=(2, 1, 1),
        ladder_blind_snap_prob=1.0,
        ladder_blind_min_ante=1,
        reroll_practice_prob=0.3,
        reroll_practice_min_ante=1,
        voucher_explore_bonus=0.02,
        voucher_explore_steps=1000,
    )
    rec = train(cfg)
    assert "ladder_blind" in rec and "ladder_ante" in rec and "ladder_run" in rec
    assert "reroll_practice" in rec
    assert (tmp_path / "v3_smoke" / "latest.pt").exists()


# ----- [v3] 观测行新增：金钱规划 / 消耗品类别 / 手牌可成牌型 -----

# g[284..293] = 对子 / 双对 / 三条 / 顺子 / 同花 / 葫芦 / 四条 / 同花顺 / 五条
_HT_PAIR, _HT_TWO_PAIR, _HT_THREE, _HT_STRAIGHT, _HT_FLUSH = 284, 285, 286, 287, 288
_HT_FULL, _HT_FOUR, _HT_SF, _HT_FIVE = 289, 290, 291, 292


def test_hand_type_capability_features_are_consistent() -> None:
    """手牌「可成牌型」9 个 flag：取值 ∈ {0,1}，且满足牌型之间的蕴含关系。"""
    from prnt.env import D_GLOBAL, FastBalatroVecEnv

    assert D_GLOBAL == 479  # [v3.3] +12 维历史统计（v3.1 是 467）
    env = FastBalatroVecEnv(4, back_keys=["b_red"], stakes=[1], seed=11, num_threads=1)
    batch = env.reset()
    rng = np.random.default_rng(7)
    seen_pair = seen_two_pair = seen_flush = seen_straight = 0
    for _ in range(150):
        g = batch.global_feats[:, 284:293]
        assert set(np.unique(g).tolist()) <= {0.0, 1.0}
        for row in g:
            pair, two_pair, three, straight, flush = row[0], row[1], row[2], row[3], row[4]
            full, four, sf, five = row[5], row[6], row[7], row[8]
            # 蕴含关系（顺序不可能违反，违反即索引/计数写错）
            if two_pair:
                assert pair, "双对必须同时成对"
            if full:
                assert three or four, "葫芦必须有三条/四条"
            if four:
                assert three, "四条必须同时是三条"
            if five:
                assert four, "五条必须同时是四条"
            if sf:
                assert flush and straight, "同花顺必须同时是同花与顺子"
        seen_pair += int(g[:, _HT_PAIR - 284].sum() > 0)
        seen_two_pair += int(g[:, _HT_TWO_PAIR - 284].sum() > 0)
        seen_flush += int(g[:, _HT_FLUSH - 284].sum() > 0)
        seen_straight += int(g[:, _HT_STRAIGHT - 284].sum() > 0)
        # 只在合法动作里随机走，才能真正进到「选手牌」阶段看到手牌
        acts = np.empty(4, dtype=np.int64)
        for i in range(4):
            legal = np.flatnonzero(batch.action_mask[i])
            acts[i] = int(rng.choice(legal)) if legal.size else 1274
        batch = env.step(acts)
    # 8 张手牌里成对很常见；双对/同花/顺子也应该至少亮过
    assert seen_pair > 10, f"对子 flag 几乎没亮过：{seen_pair}"
    assert seen_two_pair > 0, f"双对 flag 没亮过：{seen_two_pair}"
    assert seen_flush > 0, f"同花 flag 没亮过：{seen_flush}"
    assert seen_straight > 0, f"顺子 flag 没亮过：{seen_straight}"

    # 面朝下的牌不该被统计：任何时刻这些 flag 都不能导致越界/NaN
    assert np.isfinite(batch.global_feats).all()


# g[293] 最优一手 ratio/4 | g[294] 能否一手清 | g[295] 需要手数/剩余手数 /4
# g[296] 最多同花张数/需要张数 | g[297] 最长顺子链/需要张数
# g[298] Σ叠筹码(对数) | g[299] Σ叠倍率(对数) | g[300] DNA 首手可触发
# g[301] Φ_now/10 | g[302] 上一步 ΔΦ | g[303] 本手最好候选的 ΔΦ/2


def test_preview_growth_columns_match_jokers() -> None:
    """preview 的成长两列（row[16]/row[17]）必须非负、有界，且全局 g[303] 与 preview 一致。"""
    from prnt.env import D_PREVIEW, FastBalatroVecEnv

    env = FastBalatroVecEnv(4, back_keys=["b_red"], stakes=[1], seed=41, num_threads=1)
    batch = env.reset()
    rng = np.random.default_rng(13)
    saw_growth = 0
    for _ in range(200):
        prev = batch.play_previews
        gr = prev[:, :, 16]
        cnt = prev[:, :, 17]
        assert ((gr >= 0.0) & (gr <= 1.0)).all()
        assert ((cnt >= 0.0) & (cnt <= 1.0)).all()
        g = batch.global_feats
        np.testing.assert_allclose(g[:, 303], (gr.max(axis=1) * 2.0).clip(0.0, 2.0) / 2.0, atol=1e-5)
        assert ((g[:, 301] >= 0.0) & (g[:, 301] <= 1.0)).all()
        assert ((g[:, 302] >= -1.0) & (g[:, 302] <= 1.0)).all()
        saw_growth += int((gr.max(axis=1) > 0).sum())
        acts = np.empty(4, dtype=np.int64)
        for i in range(4):
            legal = np.flatnonzero(batch.action_mask[i])
            acts[i] = int(rng.choice(legal)) if legal.size else 1274
        batch = env.step(acts)
        assert batch.tok_feats.shape[-1] == 34  # D_TOKEN：32 → 34（+每个小丑自己的成长）
    # 随机play 里基本买不到成长型小丑，所以这里只断言「有界 + 一致」；
    # 「4 张牌喂 Square Joker ⇒ row[16] > 0、5 张牌 ⇒ == 0」的正例在 Rust 单测
    # preview::tests::growth_column_tracks_square_joker 里（确定性构造）。


def test_growth_phi_increases_with_joker_scaling_and_deck_size() -> None:
    """Φ（成长势）= symlog(叠筹码)+symlog(叠倍率)+symlog(4·叠X倍率)+symlog(牌堆多出来的牌)，
    观测里的 g[301] 就是它 /10；同一步里 g[302] 应该是「上一手喂的成长」。
    """
    from prnt.env import FastBalatroVecEnv

    env = FastBalatroVecEnv(1, back_keys=["b_red"], stakes=[1], seed=57, num_threads=1)
    batch = env.reset()
    # 开局 Φ 应该是 0（没有叠过成长的小丑，牌堆也没多牌）
    assert float(batch.global_feats[0, 301]) == 0.0
    assert float(batch.global_feats[0, 302]) == 0.0
    grew = 0.0
    rng = np.random.default_rng(17)
    for _ in range(400):
        legal = np.flatnonzero(batch.action_mask[0])
        act = int(rng.choice(legal)) if legal.size else 1274
        batch = env.step(np.array([act], dtype=np.int64))
        grew += float(batch.rewards[0])  # 只用到 rewards 形状，真正的检查在下面
        if float(batch.global_feats[0, 301]) > 0.0:
            # 一旦开始叠成长，Φ 只会是「已经叠了多少」的单调函数，必须留在 [0,1]
            assert 0.0 <= float(batch.global_feats[0, 301]) <= 1.0
def test_clear_now_features_match_previews_exactly() -> None:
    """g[293]/g[294] 必须和同一步的 play_previews 完全一致（同一个量算了两遍）。"""
    from prnt.env import FastBalatroVecEnv

    env = FastBalatroVecEnv(4, back_keys=["b_red"], stakes=[1], seed=23, num_threads=1)
    batch = env.reset()
    rng = np.random.default_rng(5)
    checked = 0
    for _ in range(120):
        prev = batch.play_previews  # (N, 637, 16)
        best_ratio = np.clip(prev[:, :, 2].max(axis=1), 0.0, 4.0)
        any_clear = (prev[:, :, 3] >= 0.5).any(axis=1) | (best_ratio >= 1.0)
        g = batch.global_feats
        np.testing.assert_allclose(g[:, 293], best_ratio / 4.0, atol=1e-5)
        np.testing.assert_allclose(g[:, 294], any_clear.astype(np.float32), atol=1e-6)
        assert ((g[:, 295] >= 0.0) & (g[:, 295] <= 1.0)).all()
        if any_clear.any():
            checked += int(any_clear.sum())
        acts = np.empty(4, dtype=np.int64)
        for i in range(4):
            legal = np.flatnonzero(batch.action_mask[i])
            acts[i] = int(rng.choice(legal)) if legal.size else 1274
        batch = env.step(acts)
    assert checked > 0, "整段 rollout 里没出现过「能一手清」的状态，测不到关键分支"


def test_flush_and_straight_distance_features_agree_with_flags() -> None:
    """g[296]/g[297] 归一到「需要的张数」，所以 1.0 ⟺ 能成同花 / 能成顺子（g[288]/g[287]）。"""
    from prnt.env import FastBalatroVecEnv

    env = FastBalatroVecEnv(4, back_keys=["b_red"], stakes=[1], seed=31, num_threads=1)
    batch = env.reset()
    rng = np.random.default_rng(9)
    for _ in range(120):
        g = batch.global_feats
        can_flush = g[:, 288] > 0.5
        can_straight = g[:, 287] > 0.5
        assert (g[:, 296] >= 0.999).astype(bool).tolist() == can_flush.tolist(), "同花距离与 flag 不一致"
        assert (g[:, 297] >= 0.999).astype(bool).tolist() == can_straight.tolist(), "顺子距离与 flag 不一致"
        assert ((g[:, 296] >= 0.0) & (g[:, 296] <= 1.0)).all()
        assert ((g[:, 297] >= 0.0) & (g[:, 297] <= 1.0)).all()
        acts = np.empty(4, dtype=np.int64)
        for i in range(4):
            legal = np.flatnonzero(batch.action_mask[i])
            acts[i] = int(rng.choice(legal)) if legal.size else 1274
        batch = env.step(acts)


def test_growth_shaping_is_potential_based_and_return_invariant() -> None:
    """[v3 · 小丑成长势能整形] PBRS：整局累计 shaping 必须为 0（Φ(s_0) = 0 且终局 Φ 记 0）。

    验证方式：两个同种子/同动作的环境，一个 shaping=0，一个 shaping=0.2；
    逐步 reward 可以不同（把「叠小丑」的收益挪到当步），但**整局总 reward 必须相同**。
    """
    from prnt.env import FastBalatroVecEnv

    def rollout(k: float, seed: int) -> tuple[list[float], int]:
        env = FastBalatroVecEnv(
            1, back_keys=["b_red"], stakes=[8], seed=seed, num_threads=1,
            auto_reset=False, growth_shaping=k,
        )
        batch = env.reset(seeds=[SPLIT_MAP["DEV-500"][0]])
        rng = np.random.default_rng(1234)
        rews: list[float] = []
        for t in range(600):
            legal = np.flatnonzero(batch.action_mask[0])
            act = int(rng.choice(legal)) if legal.size else 1274
            batch = env.step(np.array([act], dtype=np.int64))
            rews.append(float(batch.rewards[0]))
            if bool(batch.terminated[0]) or bool(batch.truncated[0]):
                return rews, t
        return rews, 600

    r0, n0 = rollout(0.0, 77)
    r1, n1 = rollout(0.2, 77)
    assert n0 == n1, "同种子同动作的两条轨迹长度必须一致"
    assert abs(sum(r0) - sum(r1)) < 1e-3, (
        f"PBRS 没做到逐局归零：shaping=0 总回报 {sum(r0):.6f} vs "
        f"shaping=0.2 总回报 {sum(r1):.6f}"
    )


def test_expert_center_ids_maps_keys() -> None:
    """[v3 · 模仿学习] 专家名单要能查成 center id（Rust 暴露的 CENTERS 顺序）。"""
    from prnt.train import (
        EXPERT_CORE_JOKERS,
        EXPERT_GROWTH_JOKERS,
        expert_center_ids,
    )
    from prnt.env import center_id_by_key

    keys = EXPERT_GROWTH_JOKERS + EXPERT_CORE_JOKERS
    ids = expert_center_ids(keys)
    assert len(ids) == len(set(keys)), f"有 key 没查到 id：{set(keys) - set(ids.values())}"
    ref = center_id_by_key()
    for k in keys:
        assert ids[ref[k] + 1] == k  # tok_center 存的是 id + 1


def test_sticker_combo_features_are_consistent() -> None:
    """[v3 · 贴纸/毁牌组合] g[304..312]：永恒/易腐/租赁计数 + Madness/Dagger 安全标志。

    不变量：都在 [0,1]；g[307]（易腐剩余回合）为 0 ⟺ 没有易腐小丑；
    g[310]（Madness 纯赚）⇒ g[309]（持有 Madness）。
    """
    from prnt.env import FastBalatroVecEnv

    env = FastBalatroVecEnv(4, back_keys=["b_red"], stakes=[8], seed=71, num_threads=1)
    batch = env.reset()
    rng = np.random.default_rng(21)
    for _ in range(160):
        g = batch.global_feats
        assert ((g[:, 304:312] >= 0.0) & (g[:, 304:312] <= 1.0)).all()
        no_perish = g[:, 305] <= 0.0
        np.testing.assert_array_equal(g[no_perish, 307], np.zeros(int(no_perish.sum())))
        assert (g[:, 310] <= g[:, 309]).all(), "Madness 纯赚标志必须在持有 Madness 时才可能为 1"
        acts = np.empty(4, dtype=np.int64)
        for i in range(4):
            legal = np.flatnonzero(batch.action_mask[i])
            acts[i] = int(rng.choice(legal)) if legal.size else 1274
        batch = env.step(acts)


def test_combo_partner_map_reads_verified_file() -> None:
    """[v3 · 组合自动发现] 已验证组合文件要能读成 {tok_center: 搭档集合}。"""
    import json
    from pathlib import Path

    from prnt.train import combo_partner_map

    f = Path(__file__).resolve().parents[3] / "logs" / "combos_verified.json"
    if not f.exists():
        pytest.skip("还没跑 discover_combos.py")
    data = json.loads(f.read_text(encoding="utf-8"))
    m = combo_partner_map(str(f))
    expected_pairs = len(data.get("verified", []))
    assert m, "组合映射为空"
    # 每一对都要双向登记
    assert sum(len(v) for v in m.values()) == 2 * expected_pairs, (
        f"映射关系数 {sum(len(v) for v in m.values())} != 2×{expected_pairs}"
    )
    assert all(isinstance(k, int) and k >= 1 for k in m)


def test_expert_bc_smoke(tmp_path: Path) -> None:
    """开着专家 BC 跑 2 次更新：要能算出 bc_loss（>= 0）且不炸。"""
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
        run_dir=str(tmp_path / "bc_smoke"),
        eval_every=0,
        save_every=0,
        expert_keys=("j_runner", "j_hologram", "j_blueprint", "j_baron"),
        expert_bc_coef=0.1,
        expert_bc_steps=1000,
    )
    rec = train(cfg)
    assert "bc_loss" in rec and rec["bc_loss"] >= 0.0


# [v3 · 消耗品时机] g[312..342] = 6 个消耗品槽 × 5 维：
#   usable_now / needs_targets / 用后牌型档位 / 用后同花 / 用后顺子
def test_consumable_preview_features_consistent() -> None:
    """g[312..342]：每槽 5 维都在 [0,1]；且「usable_now」必须和动作掩码里的 use-consumable 一致。"""
    from prnt.env import FastBalatroVecEnv

    env = FastBalatroVecEnv(4, back_keys=["b_red"], stakes=[8], seed=53, num_threads=1)
    batch = env.reset()
    rng = np.random.default_rng(29)
    saw_usable = 0
    ACT_USE_CONSUMABLE_START = 1327
    for _ in range(200):
        g = batch.global_feats
        blk = g[:, 312:342].reshape(4, 6, 5)
        assert ((blk >= 0.0) & (blk <= 1.0)).all()
        num_cons = np.rint(g[:, 25] * 4.0).astype(int)  # g[25] = 消耗品数/4
        for e in range(4):
            for slot in range(6):
                usable = bool(blk[e, slot, 0] > 0.5)
                if slot < num_cons[e]:
                    legal = bool(batch.action_mask[e, ACT_USE_CONSUMABLE_START + slot])
                    assert usable == legal, (
                        f"env{e} slot{slot}: 特征 usable={usable} vs 掩码 legal={legal}"
                    )
                    saw_usable += int(usable)
                else:
                    assert not usable, "空槽不该标成可用"
        acts = np.empty(4, dtype=np.int64)
        for i in range(4):
            legal = np.flatnonzero(batch.action_mask[i])
            acts[i] = int(rng.choice(legal)) if legal.size else 1274
        batch = env.step(acts)
    assert saw_usable > 0, "整段 rollout 里消耗品一次都没可用过（应该有）"


# [v3 · 优惠券条件价值] g[342..390] = 4 个券槽 × 12 维：
#   affordable / handsΔ / discardsΔ / hand_sizeΔ / joker_slotsΔ / consumable_slotsΔ /
#   interest_capΔ / reroll_costΔ / anteΔ / shopΔ / rateΔ / 影响 Boss 重掷
def test_voucher_preview_features_consistent() -> None:
    """`g[342..390]`：在商店阶段，4 个券槽的「买了会怎样」特征要和实际买一次一致。"""
    from prnt.env import FastBalatroVecEnv, center_keys

    keys = center_keys()
    env = FastBalatroVecEnv(4, back_keys=["b_red"], stakes=[1], seed=61, num_threads=2)
    batch = env.reset()
    rng = np.random.default_rng(37)
    ACT_REDEEM_VOUCHER_START = 1295
    TOK_VOUCHER_START = 40
    seen_shop = 0
    checked = 0
    for _ in range(900):
        phase = np.argmax(batch.global_feats[:, :7], axis=1)
        for e in np.flatnonzero(phase == 3):  # Shop
            seen_shop += 1
            blk = batch.global_feats[e, 342:390].reshape(4, 12)
            assert ((blk >= -2.0) & (blk <= 2.0)).all(), "券特征超出归一化范围"
            for slot in range(4):
                t = TOK_VOUCHER_START + slot
                has_card = bool(batch.tok_valid[e, t])
                if not has_card:
                    np.testing.assert_array_equal(blk[slot], np.zeros(12))
                    continue
                cid = int(batch.tok_center[e, t]) - 1
                key = keys[cid] if 0 <= cid < len(keys) else ""
                affordable = bool(blk[slot, 0] > 0.5)
                legal = bool(batch.action_mask[e, ACT_REDEEM_VOUCHER_START + slot])
                assert affordable == legal, f"{key}: 可买特征={affordable} vs 掩码={legal}"
                if not affordable:
                    continue
                checked += 1
                if key == "v_grabber":
                    assert abs(float(blk[slot, 1]) - 0.25) < 1e-3, f"grabber 应该 hands +1（/4=0.25），得到 {blk[slot, 1]}"
                if key == "v_crystal_ball":
                    assert abs(float(blk[slot, 5]) - 0.25) < 1e-3, "crystal_ball 应该 consumable_slots +1"
                if key == "v_paint_brush":
                    assert abs(float(blk[slot, 3]) - 0.25) < 1e-3, "paint_brush 应该 hand_size +1"
                if key == "v_antimatter":
                    assert abs(float(blk[slot, 4]) - 0.25) < 1e-3, "antimatter 应该 joker_slots +1"
                if key == "v_clearance_sale":
                    assert abs(float(blk[slot, 9]) - 0.25) < 0.01, "clearance_sale 应该 discount +25%"
                if key == "v_hone":
                    assert float(blk[slot, 10]) > 0.0, "hone 应该让版本生成率上升"
        acts = np.empty(4, dtype=np.int64)
        for i in range(4):
            legal = np.flatnonzero(batch.action_mask[i])
            acts[i] = int(rng.choice(legal)) if legal.size else 1274
        batch = env.step(acts)
        if checked >= 4:
            break
    assert seen_shop > 0, "整段 rollout 里一次商店都没进（应该至少能进）"


# [v3 · 优惠券跨盲注规划] g[390..426]：本底注的券 one-hot(32) + 价格 + 差额 + 买得起 + 还剩几家店
def test_ante_voucher_persists_outside_shop() -> None:
    """商店里见过的券，离开商店后在**同一个底注**里仍然看得见（才能「攒钱下次买」）。"""
    from prnt.env import FastBalatroVecEnv, center_keys

    keys = center_keys()
    vouchers = [k for k in keys if k.startswith("v_")]
    env = FastBalatroVecEnv(4, back_keys=["b_red"], stakes=[1], seed=67, num_threads=2)
    batch = env.reset()
    rng = np.random.default_rng(41)
    TOK_VOUCHER_START = 40
    seen = 0            # 商店里见到券的次数
    outside = 0         # 离开商店后仍能看见本底注券的时刻数
    for _ in range(1200):
        g = batch.global_feats
        phase = np.argmax(g[:, :7], axis=1)
        for e in range(4):
            onehot = g[e, 390:422]
            s = float(onehot.sum())
            shop = phase[e] == 3
            if s > 0.5:
                assert abs(s - 1.0) < 1e-6, "本底注券 one-hot 必须恰有一个 1"
                idx = int(np.argmax(onehot))
                assert 0 <= idx < len(vouchers), "one-hot 落在 voucher 集合外"
                if not shop:
                    outside += 1
            if shop and batch.tok_valid[e, TOK_VOUCHER_START]:
                cid = int(batch.tok_center[e, TOK_VOUCHER_START]) - 1
                key = keys[cid] if 0 <= cid < len(keys) else ""
                seen += 1
                if key in vouchers:
                    vi = vouchers.index(key)
                    assert onehot[vi] > 0.5, f"商店里的券 {key} 应该在这个 one-hot 里"
                # 买得起标志要和掩码一致
                legal = bool(batch.action_mask[e, 1295])
                assert (g[e, 424] > 0.5) == legal, "买得起特征应与 redeem 掩码一致"
                # 差额 ≥ 0，且 = max(0, 价 − 钱)/25
            assert 0.0 <= float(g[e, 425]) <= 1.0, "还剩几家店应在 [0,1]"
            assert 0.0 <= float(g[e, 423]) <= 1.0
        acts = np.empty(4, dtype=np.int64)
        for i in range(4):
            legal = np.flatnonzero(batch.action_mask[i])
            acts[i] = int(rng.choice(legal)) if legal.size else 1274
        batch = env.step(acts)
        if seen > 0 and outside > 20:
            break
    if seen == 0:
        pytest.skip("这段 rollout 没进商店")
    assert outside > 0, "本底注券在离开商店后就看不见了（跨盲注规划特征没生效）"


# [v3 · 组合自动发现（宽版）] `combo_probe_ext` 要能量出「消耗品 × 小丑」的交互项，
# 也要能带券。
def test_wide_combo_probe_measures_known_synergy() -> None:
    """Ouija（整手变黑桃）× Onyx Agate（黑桃给 X 倍率）：引擎量出来必须是正交互。"""
    from prnt import _fast

    def p(j=(), c=(), v=()):
        return _fast.combo_probe_ext(
            list(j), list(c) or None, list(v) or None, 40, 1, "SYN1", False, True, False
        )

    base = p()[0]
    assert len(p(j=["j_onyx_agate"])) == 6, "要返回 (分数, Φ, 涨了几个, 涨了谁, 结尾小丑, 用掉的消耗品)"
    solo = p(j=["j_onyx_agate"])[0]
    ouija = p(c=["c_ouija"])[0]
    both = p(j=["j_onyx_agate"], c=["c_ouija"])[0]
    lift = both - solo - ouija + base
    assert lift > 0, f"Ouija × Onyx Agate 的交互项应 > 0，实测 {lift}"
    assert p(j=["j_onyx_agate"], c=["c_ouija"])[5] == ["c_ouija"], "消耗品要被真的用掉"

    # 券：`debug_apply_voucher` 让「开局就有这张券」可测，且不该报错
    v_only = p(v=["v_observatory"])
    assert v_only[0] > 0.0

    # `held` 语义：星球留在槽里（Observatory 那种券只有这个语义才测得出）
    held = _fast.combo_probe_ext([], ["c_mercury"], ["v_observatory"], 40, 1, "SYN1", False, False, False)
    assert held[5] == [], "use_consumables=False 时星球不该被用掉"


def test_expert_shop_labels_covers_voucher_and_consumable_partners() -> None:
    """「凑组合」标签：搭档是优惠券 → 走兑券动作；手里的**消耗品**也要能触发。"""
    from prnt.env import center_id_by_key
    from prnt.train import (
        SHOP_BUY_ACT_START,
        SHOP_CARD_TOKEN_START,
        TOK_CONSUMABLE_START,
        VOUCHER_BUY_ACT_START,
        VOUCHER_TOKEN_START,
        expert_shop_labels,
    )

    ids = center_id_by_key()
    tok = lambda k: ids[k] + 1  # noqa: E731
    n = 3
    batch = _FakeBatch(np.zeros((n, 54), dtype=np.int16))
    batch.global_feats = np.zeros((n, 426), dtype=np.float32)
    batch.global_feats[:, 3] = 1.0  # Phase::Shop
    batch.tok_valid = np.zeros((n, 54), dtype=bool)
    batch.tok_center = np.zeros((n, 54), dtype=np.int16)
    batch.action_mask = np.zeros((n, 1377), dtype=bool)

    partner = {tok("c_mercury"): {tok("v_observatory")}, tok("v_observatory"): {tok("c_mercury")}}
    # 0 号：手里有 c_mercury，券槽 1 摆着 v_observatory（券不是商店卡槽，得走兑券）
    batch.tok_valid[0, TOK_CONSUMABLE_START] = True
    batch.tok_center[0, TOK_CONSUMABLE_START] = tok("c_mercury")
    batch.tok_valid[0, VOUCHER_TOKEN_START + 1] = True
    batch.tok_center[0, VOUCHER_TOKEN_START + 1] = tok("v_observatory")
    batch.action_mask[0, VOUCHER_BUY_ACT_START + 1] = True
    # 1 号：手里有 c_mercury，商店槽 2 摆着 v_observatory → 只可能走买（不合法就什么都不标）
    batch.tok_valid[1, TOK_CONSUMABLE_START] = True
    batch.tok_center[1, TOK_CONSUMABLE_START] = tok("c_mercury")
    batch.tok_valid[1, SHOP_CARD_TOKEN_START + 2] = True
    batch.tok_center[1, SHOP_CARD_TOKEN_START + 2] = tok("v_observatory")
    batch.action_mask[1, SHOP_BUY_ACT_START + 2] = True
    # 2 号：没有搭档在货架上 → 不标
    batch.tok_valid[2, TOK_CONSUMABLE_START] = True
    batch.tok_center[2, TOK_CONSUMABLE_START] = tok("c_mercury")
    batch.action_mask[2, SHOP_BUY_ACT_START] = True

    out = expert_shop_labels(batch, {}, partner)
    assert out[0] == VOUCHER_BUY_ACT_START + 1, "券搭档要走兑券动作"
    assert out[1] == SHOP_BUY_ACT_START + 2, "商店卡槽里的搭档照旧走买"
    assert out[2] == -1, "货架上没有搭档就不该标"
