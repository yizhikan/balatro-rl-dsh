//! Leak-free exact subset score previewer using jackdaw-core's RollBound::Low/High engine.
//!
//! Zero-leak guarantees:
//! 1. Subsets containing any face-down card (`Facing::Back`) are NOT scored; their preview
//!    features stay zero except `contains_face_down = 1.0`.
//! 2. `RollBound::Low` and `RollBound::High` never read from the run's PRNG for chance checks,
//!    and we run on a reusable scratch clone so the live `Game` state is never mutated.
//! 3. Face-down HELD cards are removed from the scratch hand before scoring, so held-card
//!    effects (Steel, Baron, Shoot the Moon, Raised Fist, Blackboard, Mime...) cannot reveal
//!    their identity through the preview score.

use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::card::{Facing, Suit};
use jackdaw_core::game::Game;
use jackdaw_core::hand_eval::HandType;
use jackdaw_core::rng::RollBound;
use jackdaw_core::state::Phase;
use jackdaw_data::centers;

use crate::constants::{D_PREVIEW, HAND_WINDOW, NUM_SUBSETS, SUBSETS};

/// True if the current hand/jokers can produce a different score between RollBound::Low and High.
fn has_stochastic_scoring(game: &Game) -> bool {
    let hand = game.gs.areas.hand();
    for c in hand.iter() {
        if c.facing == Facing::Front && c.center == centers::M_LUCKY {
            return true;
        }
    }
    for j in game.gs.areas.jokers().iter() {
        if j.debuff || j.facing == Facing::Back {
            continue;
        }
        if matches!(
            j.center,
            centers::J_BLOODSTONE
                | centers::J_SPACE
                | centers::J_MISPRINT
                | centers::J_BUSINESS
                | centers::J_RESERVED_PARKING
                | centers::J_8_BALL
                | centers::J_GROS_MICHEL
                | centers::J_CAVENDISH
        ) {
            return true;
        }
    }
    false
}

/// [v3 · 斩杀感知] 把整张 preview 表压成几个全局数字，塞进 global_feats：
/// 让 trunk 不用先枚举 637 个候选就知道「我现在能不能一手清掉这个盲注 / 离能清差多远」，
/// 以及「这一手最多能喂多少小丑成长」。这是「留手叠 buff 还是现在收掉」这个决策的前提。
#[derive(Clone, Copy, Debug, Default)]
pub struct PlayPreviewSummary {
    /// 最优合法候选的 `本手得分 / 剩余需求`，clamp 到 0..4
    pub best_ratio: f32,
    /// 是否存在能**保证**一手过掉本盲注的候选
    pub any_clear: bool,
    /// 哪个候选能让小丑长得最多（ΔΦ，见 `obs::growth_phi`）
    pub best_growth: f32,
}

/// 从 `compute_play_previews` 写好的表里聚合出摘要（非法/面朝下候选的 ratio 是 0，不干扰）。
pub fn summarize_play_previews(out: &[f32]) -> PlayPreviewSummary {
    let mut best = 0.0f32;
    let mut any_clear = false;
    let mut best_growth = 0.0f32;
    for row in out.chunks_exact(D_PREVIEW) {
        let r = row[2];
        if r > best {
            best = r;
        }
        if row[3] >= 0.5 {
            any_clear = true;
        }
        let gr = row[16] * 2.0; // row[16] 存的是 clamp(ΔΦ/2, 0, 1)
        if gr > best_growth {
            best_growth = gr;
        }
    }
    if best >= 1.0 {
        any_clear = true;
    }
    PlayPreviewSummary {
        best_ratio: best.clamp(0.0, 4.0),
        any_clear,
        best_growth: best_growth.clamp(0.0, 2.0),
    }
}

/// [v3 · 优惠券条件价值] 商店里 4 个券槽，每槽 12 维：
///   [0]  现在能买（合法且买得起）
///   [1]  hands Δ /4        [2]  discards Δ /4      [3]  hand_size Δ /4
///   [4]  joker_slots Δ /4  [5]  consumable_slots Δ /4  [6]  interest_cap Δ /25
///   [7]  reroll_cost Δ /10 [8]  ante Δ /8
///   [9]  商店友好度 Δ = discount_percent Δ/100 + shop_joker_max Δ/4
///   [10] 生成率 Δ = Σ log2((after+1)/(before+1)) over edition/tarot/planet/playing_card 速率 /2
///   [11] 是否能影响「本底注 Boss」（= 重掷 Boss 类券：Director's Cut / Retcon 之类的信号，靠 diff 数值得出）
///
/// 做法和别的预览一样：在 scratch 上**真的买一次**（`Action::RedeemVoucher`），
/// 再把关键状态的差摆给模型看 —— 「这张券买了会发生什么」不用手写 32 张券的规则表。
#[derive(Clone, Copy, Debug, Default)]
pub struct VoucherPreview {
    pub rows: [[f32; 12]; 4],
}

pub fn compute_voucher_previews(game: &Game, scratch: &mut Game) -> VoucherPreview {
    let mut out = VoucherPreview::default();
    if game.gs.phase != Phase::Shop {
        return out;
    }
    let n = game.gs.areas.shop_vouchers().len().min(4);
    if n == 0 {
        return out;
    }
    let gs = &game.gs;
    let rate_sum = |st: &jackdaw_core::state::GameState| -> f32 {
        [st.edition_rate, st.tarot_rate, st.planet_rate, st.playing_card_rate]
            .iter()
            .map(|&v| (v as f32 + 1.0).log2())
            .sum()
    };
    let before_rates = rate_sum(gs);
    // 「买了之后能不重掷 Boss」——`can_reroll_boss()` 需要 有券 + 买完还剩 $10，所以用 diff 判
    let before_boss_reroll = game.boss_reroll_allowed();
    for i in 0..n {
        scratch.clone_from(game);
        scratch.set_roll_bound(Some(RollBound::Low));
        if scratch.step(&Action::RedeemVoucher(i)).is_err() {
            out.rows[i] = [0.0; 12];
            continue;
        }
        let a = &scratch.gs;
        let d = |x: f64, y: f64, scale: f32| -> f32 { ((x - y) as f32 / scale).clamp(-2.0, 2.0) };
        let shop_delta = ((a.discount_percent - gs.discount_percent) as f32 / 100.0
            + (a.shop_joker_max - gs.shop_joker_max) as f32 / 4.0)
            .clamp(-2.0, 2.0);
        let rate_delta = ((rate_sum(a) - before_rates) / 2.0).clamp(-2.0, 2.0);
        out.rows[i] = [
            1.0,
            d(a.round_resets.hands, gs.round_resets.hands, 4.0),
            d(a.round_resets.discards, gs.round_resets.discards, 4.0),
            d(a.hand_size, gs.hand_size, 4.0),
            d(a.joker_slots, gs.joker_slots, 4.0),
            d(a.consumable_slots, gs.consumable_slots, 4.0),
            d(a.interest_cap, gs.interest_cap, 25.0),
            d(a.current_round.reroll_cost, gs.current_round.reroll_cost, 10.0),
            d(a.round_resets.ante, gs.round_resets.ante, 8.0),
            shop_delta,
            rate_delta,
            if scratch.boss_reroll_allowed() != before_boss_reroll {
                1.0
            } else {
                0.0
            },
        ];
    }
    out
}

/// [v3 · 消耗品时机建模] 手里每张消耗品「现在用它对当前手牌最好能变成什么」的预览。
///
/// 每槽 5 维：
///   [0] usable_now       —— 现在能不能用（合法动作存在）
///   [1] needs_targets    —— 要不要选手牌当目标（1/0）
///   [2] best_tier_after  —— 用掉之后手牌能组的**最强牌型档位** /9（0 高牌 … 9 五条）
///   [3] can_flush_after  —— 用掉之后能不能凑同花
///   [4] can_straight_after —— 用掉之后能不能凑顺子
///
/// 用途：让模型看得出「手里这张转花色塔罗 + 现在这手牌 = 用掉就能凑同花」——也就是
/// 「留到 Boss 关再用」这种时机决策的前提。不是硬编码规则表：直接拿候选目标在 scratch
/// 上**真的用一次** consumable，再看结果手牌的能力（和 `g[284..292]` 同一套判定）。
#[derive(Clone, Copy, Debug, Default)]
pub struct ConsumablePreview {
    pub rows: [[f32; 5]; 6],
}

/// 候选目标组合：最多 ~6 组，保证覆盖「前 k 张 / 后 k 张 / 多色同花 / 非同花 / 大牌 / 小牌」。
fn target_candidates(game: &Game, min_cards: usize, max_cards: usize) -> Vec<Vec<usize>> {
    let n = game.gs.areas.hand().len().min(crate::constants::MAX_HAND_TOKENS);
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut push = |mut v: Vec<usize>| {
        v.sort_unstable();
        v.dedup();
        if v.len() >= min_cards && v.len() <= max_cards && !out.contains(&v) {
            out.push(v);
        }
    };
    if n == 0 {
        return out;
    }
    // 前 k / 后 k（k = min_cards）
    push((0..n.min(min_cards)).collect());
    push((n.saturating_sub(min_cards)..n).collect());
    // 手牌里「最多的那个花色」和「不是那个花色」的各取 up to max
    let mut suit_of: Vec<Option<u8>> = Vec::with_capacity(n);
    let mut suit_cnt = [0u8; 4];
    let mut rank_of: Vec<u8> = Vec::with_capacity(n);
    for i in 0..n {
        let c = game.gs.areas.hand().at(i);
        let base = c.base.as_ref();
        let s = base.map(|b| match b.suit {
            Suit::Hearts => 0u8,
            Suit::Diamonds => 1,
            Suit::Clubs => 2,
            Suit::Spades => 3,
        });
        if let Some(s) = s {
            suit_cnt[s as usize] += 1;
        }
        suit_of.push(s);
        rank_of.push(base.map_or(0, |b| u8::from(b.value.id())));
    }
    let top_suit = (0..4)
        .max_by_key(|&i| suit_cnt[i])
        .unwrap_or(0) as u8;
    let mut same: Vec<usize> = (0..n).filter(|&i| suit_of[i] == Some(top_suit)).collect();
    same.truncate(max_cards);
    push(same);
    let mut diff: Vec<usize> = (0..n).filter(|&i| suit_of[i].is_some_and(|s| s != top_suit)).collect();
    diff.truncate(max_cards);
    push(diff);
    // 最大 / 最小点数的 k 张
    let mut by_rank: Vec<usize> = (0..n).collect();
    by_rank.sort_by_key(|&i| rank_of[i]);
    push(by_rank.iter().rev().take(min_cards).copied().collect());
    push(by_rank.iter().take(min_cards).copied().collect());
    out.truncate(6);
    out
}

pub fn compute_consumable_previews(
    game: &Game,
    scratch: &mut Game,
    allow_use: bool,
) -> ConsumablePreview {
    let mut out = ConsumablePreview::default();
    let in_hand_phase = game.gs.phase == Phase::SelectingHand
        && game.gs.areas.hand().len() > 0;
    for (slot, card) in game.gs.areas.consumables().iter().take(6).enumerate() {
        let sid = card.sort_id;
        let usable = allow_use && game.consumable_usable(sid, true);
        let min_cards = game.selection_size(sid);
        let needs = if min_cards.is_some() { 1.0 } else { 0.0 };
        // 不在「选手牌」阶段就没法预览手牌结果（只能用不能用这维有意义）
        if !usable || !in_hand_phase {
            out.rows[slot] = [
                if usable { 1.0 } else { 0.0 },
                needs,
                0.0,
                0.0,
                0.0,
            ];
            continue;
        }
        let mut cands: Vec<Option<Vec<usize>>> = Vec::new();
        match min_cards {
            None => cands.push(None),
            Some(min) => {
                let max_hl = card
                    .center
                    .get()
                    .config_num("max_highlighted")
                    .map_or(min, |v| v as usize);
                let max_cards = max_hl.max(min);
                for set in target_candidates(game, min, max_cards) {
                    cands.push(Some(set));
                }
            }
        }
        let mut best_tier = 0.0f32;
        let mut any_flush = false;
        let mut any_straight = false;
        for targets in cands {
            scratch.clone_from(game);
            scratch.set_roll_bound(Some(RollBound::Low));
            let act = Action::UseConsumable {
                index: slot,
                targets,
            };
            if scratch.step(&act).is_err() {
                continue;
            }
            let cap = crate::obs::hand_capability(scratch);
            best_tier = best_tier.max(cap.tier);
            any_flush |= cap.flush;
            any_straight |= cap.straight;
        }
        out.rows[slot] = [
            1.0,
            needs,
            (best_tier / 9.0).clamp(0.0, 1.0),
            if any_flush { 1.0 } else { 0.0 },
            if any_straight { 1.0 } else { 0.0 },
        ];
    }
    out
}

/// Compute leak-free exact play previews for all legal subsets in `0..NUM_SUBSETS`.
///
/// Writes `NUM_SUBSETS * D_PREVIEW` floats into `out` (zero-initialized first).
/// Only active in `Phase::SelectingHand` when `hands_left > 0` and `!zero_previews`.
pub fn compute_play_previews(
    game: &Game,
    scratch: &mut Game,
    forced_card: Option<usize>,
    zero_previews: bool,
    deck_base_cards: f32,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), NUM_SUBSETS * D_PREVIEW);
    out.fill(0.0);

    if zero_previews
        || game.gs.phase != Phase::SelectingHand
        || game.gs.current_round.hands_left <= 0.0
    {
        return;
    }

    let hand = game.gs.areas.hand();
    let n_hand = hand.len().min(HAND_WINDOW);
    if n_hand == 0 {
        return;
    }

    // Bitmask of face-down cards within the 10-card window.
    let mut face_down_mask: u16 = 0;
    for i in 0..n_hand {
        if hand[i].facing == Facing::Back {
            face_down_mask |= 1u16 << i;
        }
    }

    // Any face-down card anywhere in hand (also beyond the window) must be hidden from scoring.
    // Scratch-hand positions after removing them: `remap[i]` for face-up card `i`.
    let any_face_down = hand.iter().any(|c| c.facing == Facing::Back);
    let mut remap = [0usize; HAND_WINDOW];
    {
        let mut k = 0usize;
        for i in 0..n_hand {
            remap[i] = k;
            if hand[i].facing != Facing::Back {
                k += 1;
            }
        }
    }

    let forced_bit: u16 = match forced_card {
        Some(f) if f < HAND_WINDOW => 1u16 << f,
        Some(_) => return, // Forced card is outside window; no window play is legal.
        None => 0,
    };

    let target = game.gs.blind.as_ref().map_or(1.0, |b| b.chips.max(1.0));
    let remaining = (target - game.gs.chips).max(1.0);
    let check_high = has_stochastic_scoring(game);
    let start_dollars = game.gs.dollars;
    // [v3 · 小丑成长建模] 真实局面上的 Φ（成长势），后面每个候选打完 scratch 之后再算一次，
    // 差值就是这个候选「喂给小丑的成长」。不用手写规则表 —— jackdaw 自己打一遍才是对的。
    // [v3 · 小丑成长建模] 真实局面上的 Φ（成长势）与小丑快照；后面每个候选打完 scratch 之后
    // 再算一次，差值就是这个候选「喂给小丑的成长」。不用手写规则表 —— jackdaw 自己打一遍才是对的。
    let mut parts_game: Vec<(u32, f32, f32, f32)> = Vec::with_capacity(12);
    let (gc, gm, gx) = crate::obs::fill_joker_parts(game, &mut parts_game);
    let cards_game = crate::obs::total_playing_cards(game);
    let phi_before = crate::obs::phi_from_totals(gc, gm, gx, (cards_game - deck_base_cards).max(0.0));
    let mut parts_after: Vec<(u32, f32, f32, f32)> = Vec::with_capacity(12);

    let mut sel_buf: Vec<usize> = Vec::with_capacity(5);
    let mut scores_lo = [f64::NEG_INFINITY; NUM_SUBSETS];
    let mut valid_scored_count = 0usize;
    let mut max_score_lo = f64::NEG_INFINITY;

    let subsets = &*SUBSETS;
    for (s_idx, entry) in subsets.iter().enumerate() {
        if usize::from(entry.max_idx) >= n_hand {
            continue;
        }
        if forced_bit != 0 && (entry.bitmask & forced_bit) == 0 {
            continue;
        }

        let row = &mut out[s_idx * D_PREVIEW..(s_idx + 1) * D_PREVIEW];
        row[11] = f32::from(entry.len) / 5.0;

        // Strictly refuse to preview any subset containing a face-down card (zero-leak guarantee).
        if (entry.bitmask & face_down_mask) != 0 {
            row[13] = 1.0; // contains_face_down
            continue;
        }

        sel_buf.clear();
        for &c in &entry.cards[..usize::from(entry.len)] {
            let c = usize::from(c);
            sel_buf.push(if any_face_down { remap[c] } else { c });
        }
        let prep = |scratch: &mut Game| {
            scratch.clone_from(game);
            if any_face_down {
                scratch
                    .gs
                    .areas
                    .retain(AreaId::Hand, |c| c.facing != Facing::Back);
            }
        };

        // Low roll bound (deterministic floor, zero RNG reads).
        prep(scratch);
        scratch.set_roll_bound(Some(RollBound::Low));
        let action = Action::PlayHand(sel_buf.clone());
        if scratch.step_in_place(&action).is_err() {
            continue;
        }
        let Some(ls_lo) = scratch.gs.sim.last_score else {
            continue;
        };
        let score_lo = ls_lo.total.max(0.0);
        let chips_lo = ls_lo.chips.max(0.0);
        let mult_lo = ls_lo.mult.max(0.0);
        let delta_dollars_lo = (scratch.gs.dollars - start_dollars) as f32;
        let hand_type_i = ls_lo.hand_type.index() as f32;
        let debuffed_play = if ls_lo.debuffed { 1.0 } else { 0.0 };

        let score_hi = if check_high {
            prep(scratch);
            scratch.set_roll_bound(Some(RollBound::High));
            if scratch.step_in_place(&action).is_ok() {
                scratch
                    .gs
                    .sim
                    .last_score
                    .map_or(score_lo, |s| s.total.max(score_lo))
            } else {
                score_lo
            }
        } else {
            score_lo
        };

        scores_lo[s_idx] = score_lo;
        valid_scored_count += 1;
        if score_lo > max_score_lo {
            max_score_lo = score_lo;
        }

        let ratio = (score_lo / remaining).clamp(0.0, 4.0) as f32;
        row[0] = (1.0 + score_lo).ln() as f32 / 15.0; // scaled log score_lo
        row[1] = (1.0 + score_hi).ln() as f32 / 15.0; // scaled log score_hi
        row[2] = ratio; // fraction of remaining blind cleared (capped at 4.0)
        row[3] = if score_lo >= remaining { 1.0 } else { 0.0 }; // guaranteed clear
        row[4] = if score_hi >= remaining { 1.0 } else { 0.0 }; // possible clear on high roll
        row[5] = (1.0 + chips_lo).ln() as f32 / 10.0;
        row[6] = (1.0 + mult_lo).ln() as f32 / 10.0;
        row[7] = (delta_dollars_lo / 10.0).clamp(-2.0, 5.0);
        row[8] = if score_hi > score_lo + 0.5 { 1.0 } else { 0.0 }; // has_rng_spread
        row[9] = debuffed_play;
        row[10] = (hand_type_i + 1.0) / (HandType::ALL.len() as f32);
        // row[11] already set to len / 5.0
        row[12] = if score_lo > 0.0 {
            ((score_lo / target.max(1.0)).ln_1p() as f32).clamp(0.0, 5.0) / 5.0
        } else {
            0.0
        };
        // row[13] = 0.0 (no face-down card)

        // [v3 · 小丑成长建模] 这个候选打完，小丑涨了多少（含 DNA/Hologram 往牌堆加牌）：
        //   row[16] = clamp(ΔΦ / 2, 0, 1) —— 「这一手能喂多少成长」
        //   row[17] = 涨了的**小丑个数** / 4 —— 「喂了几个小丑」（按 sort_id 对齐逐个小丑比）
        let (ac, am, ax) = crate::obs::fill_joker_parts(scratch, &mut parts_after);
        let cards_after = crate::obs::total_playing_cards(scratch);
        let phi_after =
            crate::obs::phi_from_totals(ac, am, ax, (cards_after - deck_base_cards).max(0.0));
        let grown = crate::obs::count_grown(&parts_game, &parts_after);
        let dphi = (phi_after - phi_before).max(0.0);
        row[16] = (dphi / 2.0).clamp(0.0, 1.0);
        row[17] = (grown as f32 / 4.0).clamp(0.0, 1.0);
    }

    // Second pass: relative rank & max-score indicator across legal scored subsets.
    if valid_scored_count > 0 && max_score_lo >= 0.0 {
        let log_max = (1.0 + max_score_lo).ln().max(1e-6);
        for (s_idx, &sc) in scores_lo.iter().enumerate() {
            if sc.is_finite() {
                let row = &mut out[s_idx * D_PREVIEW..(s_idx + 1) * D_PREVIEW];
                row[14] = ((1.0 + sc).ln() / log_max) as f32; // relative log-score vs best play
                row[15] = if (sc - max_score_lo).abs() <= 1e-3 {
                    1.0
                } else {
                    0.0
                };
            }
        }
    }
}

/// [v3.1 · 顺序预览] 「把相邻两张小丑 / 相邻两张手牌对调之后，**当前最优那一手**能打多少分」
/// 的引擎差分（真打一遍量出来）。
///
/// 为什么需要它：小丑/手牌的顺序在 `play_previews` 里是**隐式**的（只对当前顺序算分），
/// 所以模型看不出「换个顺序能多打多少」。而 Balatro 里位置效应很值钱：
///   - `j_blueprint` / `j_brainstorm` 复制邻居（放错边 = 白拿一张白板）
///   - `j_hanging_chad` / `j_photograph` 看「**最先打出的那张**」⇒ 手牌顺序决定谁先出手
/// 只在持有这 4 张之一时才算（其余情况全 0），所以几乎不摊吞吐。
pub const ORDER_JOKER_SLOTS: usize = 11;
pub const ORDER_HAND_SLOTS: usize = 15;

#[derive(Clone, Copy, Debug, Default)]
pub struct OrderPreview {
    /// 相邻小丑对调 i↔i+1 后「最优那一手」的 Δlog2(分数)，clamp ±1
    pub joker: [f32; ORDER_JOKER_SLOTS],
    /// 相邻手牌对调 i↔i+1 后（打同一批牌）的 Δlog2(分数)
    pub hand: [f32; ORDER_HAND_SLOTS],
    /// 这次有没有真的算（= 场上存在位置敏感小丑）
    pub relevant: bool,
}

/// 场上有没有「效果取决于位置」的小丑（引擎事实，不是策略表）：
///   - `j_blueprint` / `j_brainstorm`：复制邻居
///   - `j_hanging_chad` / `j_photograph`：看「最先打出的那张」→ 手牌顺序有影响
///   - `j_ceremonial`（Ceremonial Dagger）：吃掉**右边**那张小丑
pub fn order_preview_relevant(game: &Game) -> bool {
    game.gs.areas.jokers().iter().any(|c| {
        c.facing != Facing::Back
            && matches!(
                c.center.key(),
                "j_blueprint" | "j_brainstorm" | "j_hanging_chad" | "j_photograph" | "j_ceremonial"
            )
    })
}

pub fn compute_order_previews(
    game: &Game,
    scratch: &mut Game,
    best_cards: &[usize],
    cur_score: f64,
    out: &mut OrderPreview,
) {
    *out = OrderPreview::default();
    if best_cards.is_empty() || cur_score <= 1.0 || !order_preview_relevant(game) {
        return;
    }
    // 有背面朝上的牌时不猜（下标映射会变，宁可不给信号）
    if game.gs.areas.hand().iter().any(|c| c.facing == Facing::Back) {
        return;
    }
    out.relevant = true;
    let cur_log = cur_score.log2();

    let n_j = game.gs.areas.jokers().len().min(ORDER_JOKER_SLOTS + 1);
    for i in 0..n_j.saturating_sub(1) {
        scratch.clone_from(game);
        scratch.set_roll_bound(Some(RollBound::Low));
        if scratch.step_in_place(&Action::SwapJokersRight(i)).is_err() {
            continue;
        }
        let sel: Vec<usize> = best_cards.to_vec();
        if scratch.step_in_place(&Action::PlayHand(sel)).is_err() {
            continue;
        }
        if let Some(ls) = scratch.gs.sim.last_score {
            let s = ls.total.max(1.0);
            out.joker[i] = ((s.log2() - cur_log) as f32).clamp(-1.0, 1.0);
        }
    }

    let n_h = game.gs.areas.hand().len().min(ORDER_HAND_SLOTS + 1);
    for i in 0..n_h.saturating_sub(1) {
        scratch.clone_from(game);
        scratch.set_roll_bound(Some(RollBound::Low));
        if scratch.step_in_place(&Action::SwapHandRight(i)).is_err() {
            continue;
        }
        // 打「同一批牌」，只是它们在新顺序下的下标换了：i ↔ i+1
        let mut sel: Vec<usize> = best_cards
            .iter()
            .map(|&c| if c == i { i + 1 } else if c == i + 1 { i } else { c })
            .collect();
        sel.sort_unstable();
        if scratch.step_in_place(&Action::PlayHand(sel)).is_err() {
            continue;
        }
        if let Some(ls) = scratch.gs.sim.last_score {
            let s = ls.total.max(1.0);
            out.hand[i] = ((s.log2() - cur_log) as f32).clamp(-1.0, 1.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jackdaw_core::run::RunSpec;
    use jackdaw_data::center_by_key;

    fn selecting_hand_game() -> Game {
        let mut g = Game::new_run(&RunSpec {
            back: center_by_key("b_red").unwrap(),
            stake: 1,
            seed: "LEAKTEST".to_string(),
            challenge: None,
        })
        .unwrap();
        g.step_in_place(&Action::SelectBlind).unwrap();
        assert_eq!(g.gs.phase, Phase::SelectingHand);
        g
    }

    fn previews(game: &Game) -> Vec<f32> {
        let mut scratch = game.clone();
        let mut out = vec![0.0f32; NUM_SUBSETS * D_PREVIEW];
        compute_play_previews(game, &mut scratch, None, false, 52.0, &mut out);
        out
    }

    /// A face-down held card's enhancement must not change any preview row.
    #[test]
    fn face_down_held_steel_does_not_leak() {
        let mut plain = selecting_hand_game();
        let last = plain.gs.areas.hand().len() - 1;
        plain.gs.areas.get_mut(AreaId::Hand).get_mut(last).unwrap().facing = Facing::Back;
        let mut steel = plain.clone();
        steel
            .gs
            .areas
            .get_mut(AreaId::Hand)
            .get_mut(last)
            .unwrap()
            .set_ability(centers::M_STEEL, 0.0);

        // Sanity: face-up, the Steel card does change scores of plays that hold it.
        let mut steel_up = steel.clone();
        steel_up.gs.areas.get_mut(AreaId::Hand).get_mut(last).unwrap().facing = Facing::Front;
        let mut plain_up = plain.clone();
        plain_up.gs.areas.get_mut(AreaId::Hand).get_mut(last).unwrap().facing = Facing::Front;
        assert_ne!(previews(&steel_up), previews(&plain_up), "Steel should matter face up");

        let (a, b) = (previews(&plain), previews(&steel));
        assert!(a.iter().any(|&x| x > 0.0), "some face-up subsets are scored");
        assert_eq!(a, b, "face-down held Steel leaked into previews");
    }

    /// [v3] 「消耗品效果预览」要能看出「手里这张转花色塔罗 + 现在这手牌 = 用掉就能凑同花」。
    #[test]
    fn consumable_preview_predicts_flush_after_sun() {
        use jackdaw_core::card::Suit;
        let mut g = selecting_hand_game();
        // 手牌改成：4 张红桃 + 其余黑桃 ⇒ 用之前不能成同花（最佳档位 = 对子/高牌那档）
        let n = g.gs.areas.hand().len();
        for i in 0..n {
            let some_suit = if i < 4 { Suit::Hearts } else { Suit::Spades };
            let mut hand = g.gs.areas.get_mut(AreaId::Hand);
            let c = hand.get_mut(i).unwrap();
            if let Some(b) = c.base.as_mut() {
                b.suit = some_suit;
            }
        }
        let before = crate::obs::hand_capability(&g);
        assert!(!before.flush, "造的场景本身不该已经能同花");

        // 往消耗品区塞一张 The Sun（最多把 3 张牌变红桃）
        let add = jackdaw_core::debug::AddKey::parse("c_sun").expect("c_sun");
        g.debug_add(&jackdaw_core::debug::AddSpec::new(add)).expect("debug_add sun");
        assert_eq!(g.gs.areas.consumables().len(), 1);

        let mut scratch = g.clone();
        let p = compute_consumable_previews(&g, &mut scratch, true);
        assert_eq!(p.rows[0][0], 1.0, "usable_now 应该是 1");
        assert_eq!(p.rows[0][1], 1.0, "The Sun 需要选目标");
        assert_eq!(p.rows[0][3], 1.0, "用掉之后应该能凑同花");
        // 空槽必须是全 0
        assert_eq!(p.rows[1], [0.0; 5]);
        // 不允许用的时候（选目标子阶段）usable 要关掉
        let p2 = compute_consumable_previews(&g, &mut scratch, false);
        assert_eq!(p2.rows[0][0], 0.0);
    }

    /// [v3 · 小丑成长建模] preview 的成长列（row[16]/row[17]）必须反映「这一手会不会喂小丑」：
    /// Square Joker 只在**正好 4 张**的出牌上 +4 筹码 ⇒ 4 张候选的 row[16] > 0，5 张的 == 0。
    #[test]
    fn growth_column_tracks_square_joker() {
        let mut g = selecting_hand_game();
        let mut joker = g.gs.areas.hand().at(0).clone();
        joker.sort_id = 999_999;
        joker.base = None;
        joker.set_ability(centers::J_SQUARE, 0.0);
        g.gs.areas.push(AreaId::Jokers, joker);

        let p = previews(&g);
        let mut saw_four = false;
        let mut saw_five = false;
        let mut grew_five = false;
        for (s_idx, entry) in SUBSETS.iter().enumerate() {
            let row = &p[s_idx * D_PREVIEW..(s_idx + 1) * D_PREVIEW];
            // 只看正常打出的候选（row[0] > 0 表示真的算过分）
            if row[0] <= 0.0 {
                continue;
            }
            match entry.len {
                4 => {
                    saw_four = true;
                    assert!(row[16] > 0.0, "4 张牌该喂 Square Joker，row[16] 却是 0");
                    assert!(row[17] > 0.0, "4 张牌该让 1 个小丑成长，row[17] 却是 0");
                }
                5 => {
                    saw_five = true;
                    if row[16] > 0.0 {
                        grew_five = true;
                    }
                }
                _ => {}
            }
        }
        assert!(saw_four && saw_five, "没有 4 张/5 张候选，测试场景不对");
        assert!(!grew_five, "5 张牌不该喂 Square Joker，row[16] 却是 > 0");
    }

    /// [v3.1] 顺序预览：拿 Hanging Chad（最先打出的那张再触发 2 次）做探针，
    /// 手牌顺序换一下分数必须变；而没有位置敏感小丑时整块必须是 0。
    #[test]
    fn order_preview_sees_hanging_chad_position() {
        use jackdaw_core::debug::{AddKey, AddSpec};

        let g = selecting_hand_game();
        // 没有位置敏感小丑 ⇒ relevant = false，全 0
        let mut scratch = g.clone();
        let mut out = OrderPreview::default();
        let n = g.gs.areas.hand().len();
        compute_order_previews(&g, &mut scratch, &[0usize], 100.0, &mut out);
        assert!(!out.relevant, "空场不该 relevant");
        assert!(out.joker.iter().all(|&x| x == 0.0) && out.hand.iter().all(|&x| x == 0.0));

        // 塞一张 Hanging Chad ⇒ 手牌顺序应该开始影响分数
        let mut g2 = g.clone();
        let add = AddKey::parse("j_hanging_chad").unwrap();
        g2.debug_add(&AddSpec::new(add)).expect("debug_add chad");
        assert!(order_preview_relevant(&g2));

        // 把手牌弄成同花（5 张红桃）：这样 5 张都进 scoring_hand，「最先打出的那张」
        // 由手牌顺序决定 —— Chad 会把它再触发两次，分数随顺序变化。
        {
            use jackdaw_core::card::Suit;
            let n_hand = g2.gs.areas.hand().len();
            for i in 0..n_hand {
                let s = if i < 5 { Suit::Hearts } else { Suit::Spades };
                let mut hand = g2.gs.areas.get_mut(AreaId::Hand);
                if let Some(b) = hand.get_mut(i).unwrap().base.as_mut() {
                    b.suit = s;
                }
            }
        }
        let best: Vec<usize> = (0..n.min(5)).collect();
        let mut scratch2 = g2.clone();
        scratch2.set_roll_bound(Some(RollBound::Low));
        scratch2.step_in_place(&Action::PlayHand(best.clone())).unwrap();
        let cur = scratch2.gs.sim.last_score.map_or(0.0, |s| s.total);
        assert!(cur > 0.0, "基准分数应该 > 0");

        let mut out2 = OrderPreview::default();
        compute_order_previews(&g2, &mut scratch2, &best, cur, &mut out2);
        assert!(out2.relevant);
        // 手牌相邻对调里至少有一个会让分数变化（Chad 看「最先打出的那张」）
        assert!(
            out2.hand.iter().any(|&x| x.abs() > 1e-6),
            "Hanging Chad + 同花 时手牌顺序居然没有影响: {:?}",
            out2.hand
        );
    }
}
