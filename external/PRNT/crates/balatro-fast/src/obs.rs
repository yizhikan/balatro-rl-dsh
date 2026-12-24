//! AlphaDefect-style zero-leak entity-record observation encoder.
//!
//! Writes fixed-shape packed arrays:
//! - `global_feats[D_GLOBAL]` (272 floats)
//! - `token_valid[MAX_TOKENS]` (54 bools)
//! - `token_kind[MAX_TOKENS]` (54 i16)
//! - `token_center_id[MAX_TOKENS]` (54 i16; 0 = pad or face-down)
//! - `token_slot_pos[MAX_TOKENS]` (54 i16; 0..15 for ordered zones Hand/Joker, -1 for unordered)
//! - `token_feats[MAX_TOKENS * D_TOKEN]` (54 * 32 floats)

use jackdaw_core::area::AreaId;
use jackdaw_core::card::{Card, EditionKind, Extra, ExtraVal, Facing, Seal, Suit};
use jackdaw_core::game::Game;
use jackdaw_core::legal::can_sell;
use jackdaw_core::state::{BlindSlot, Phase};
use jackdaw_data::{BLINDS, CenterId, TAGS, centers};

use crate::constants::{
    D_GLOBAL, D_TOKEN, KIND_BOOSTER, KIND_CONSUMABLE, KIND_HAND, KIND_JOKER, KIND_PACK_CARD,
    PRIV_DIM,
    KIND_PAD, KIND_SHOP_CARD, KIND_VOUCHER, MAX_BOOSTER_TOKENS, MAX_CONSUMABLE_TOKENS,
    MAX_HAND_TOKENS, MAX_JOKER_TOKENS, MAX_PACK_TOKENS, MAX_SHOP_CARD_TOKENS, MAX_TOKENS,
    MAX_VOUCHER_TOKENS, TOK_BOOSTER_START, TOK_CONSUMABLE_START, TOK_HAND_START, TOK_JOKER_START,
    TOK_PACK_START, TOK_SHOP_CARD_START, TOK_VOUCHER_START, symlog,
};

/// Optional active consumable-targeting context (when in `TargetSelect` sub-phase).
#[derive(Clone, Copy, Debug, Default)]
pub struct TargetSelectView {
    pub active: bool,
    pub selected_mask: u32,
    pub min_cards: usize,
    pub max_cards: usize,
    pub source_center: Option<CenterId>,
}

/// [v2] Privileged vector layout: top-of-draw-pile cards × 5 features + 2 pile sizes.
/// [v3] 常量挪到 constants.rs（16 张牌 + 下一底注 Boss/跳盲），这里转出去保持引用不变。
pub use crate::constants::{PRIV_CARD_FEATS, PRIV_TOP_CARDS};

/// Output slices for one env's observation.
pub struct ObsOut<'a> {
    pub global: &'a mut [f32],
    /// [v2] Privileged (training-only) features — read ONLY by the value / aux heads.
    pub priv_feats: &'a mut [f32],
    pub tok_valid: &'a mut [u8],
    pub tok_kind: &'a mut [i16],
    pub tok_center: &'a mut [i16],
    pub tok_slot: &'a mut [i16],
    pub tok_feats: &'a mut [f32],
}

// ───────────────────────────── [v3 · 小丑成长建模] ─────────────────────────────
//
// 小丑的「成长」（Square Joker 叠筹码、Green Joker 叠倍率、Hologram 叠 X 倍率、
// DNA 往牌堆里复制牌……）是 Balatro 的核心收益来源，但它在奖励里是**延迟**的：
// 现在出一手弱牌喂小丑，好处要到几个盲注之后才兑现。这里做四件事：
//   1. 一个统一的势函数 `growth_phi`（叠筹码 + 叠倍率 + 叠X倍率 + 牌堆多出来的牌）；
//   2. 每个候选出牌**打完之后** joker 涨了多少（`preview.rs` 里在 scratch 上真打了，
//      所以不用手写规则表，jackdaw 自己算的就是对的）→ preview row[16]/[17]；
//   3. 全局：Φ_now / 上一步 ΔΦ / 本手最好候选的 ΔΦ；
//   4. 每个 joker token：上一步它自己长了多少（能对上 sort_id 才算）。
//
// 势函数同时被 `env.rs` 用作 PBRS 的势（`r += k·(Φ(s') − Φ(s))`，终局 Φ 记 0 ⇒ 逐局归零）。

/// 一个小丑的「成长量」三元组（叠筹码 / 叠倍率 / 叠 X 倍率）。
pub fn joker_growth_parts(game: &Game) -> (f32, f32, f32) {
    let mut chips = 0.0f32;
    let mut mult = 0.0f32;
    let mut xmult = 0.0f32;
    for c in game.gs.areas.jokers().iter() {
        let (ch, mu, xm) = card_growth_parts(c);
        chips += ch;
        mult += mu;
        xmult += xm;
    }
    (chips, mult, xmult)
}

/// 单个小丑（卡）的成长量三元组（叠筹码 / 叠倍率 / 叠 X 倍率）。面朝下的小丑不生效。
///
/// 注意：Balatro 里「叠出来的值」并不全在 `t_chips/t_mult` 上 —— 比如 Square Joker 把累计筹码
/// 存在 `ability.extra.chips`（jackdaw 用 `set_extra_num(id, "chips", …)` 累加）。
/// 所以这里把 `extra` 表里**是累加器的键**（chips / mult / x_mult / value）也算进来；
/// `extra` 里的常量（chip_mod 这类「每次加多少」）不参与（否则买一张小丑 Φ 会凭空跳一下）。
pub fn card_growth_parts(c: &Card) -> (f32, f32, f32) {
    if c.facing == Facing::Back {
        return (0.0, 0.0, 0.0);
    }
    let a = &c.ability;
    let mut chips = (a.t_chips + a.bonus + a.perma_bonus) as f32;
    let mut mult = (a.mult + a.t_mult + a.h_mult + a.extra_value) as f32;
    let mut xmult = {
        let x = if a.caino_xmult.is_some() {
            a.caino_xmult.unwrap_or(1.0)
        } else if a.h_x_mult > 1.0 {
            a.h_x_mult
        } else {
            a.x_mult
        };
        ((x - 1.0) as f32).max(0.0)
    };
    if let Extra::Table(t) = a.extra {
        for (k, v) in t.entries() {
            let ExtraVal::Num(x) = *v else { continue };
            match k {
                "chips" => chips += x as f32,
                "mult" => mult += x as f32,
                "x_mult" | "xmult" => xmult += x as f32,
                "value" => mult += x as f32,
                _ => {}
            }
        }
    }
    (chips, mult, xmult)
}

/// 手上所有「玩家拥有的扑克牌」张数（牌堆 + 手牌 + 弃牌堆 + 打出的牌）。
/// 用它和开局张数比较，就能看到 DNA / Hologram / 卡包**往牌堆里加牌**这种成长。
pub fn total_playing_cards(game: &Game) -> f32 {
    let a = &game.gs.areas;
    (a.deck().len() + a.hand().len() + a.discard().len() + a.play().len()) as f32
}

/// [v3] 成长势 Φ(s)：小丑叠出来的数值 + 牌堆多出来的牌（都是公开信息）。
pub fn growth_phi(game: &Game, deck_base_cards: f32) -> f32 {
    let (chips, mult, xmult) = joker_growth_parts(game);
    let extra_cards = (total_playing_cards(game) - deck_base_cards).max(0.0);
    phi_from_totals(chips, mult, xmult, extra_cards)
}

/// 由三元组之和 + 牌堆多出来的牌算 Φ（`preview` 里每个候选要算一遍，省一次遍历）。
pub fn phi_from_totals(chips: f32, mult: f32, xmult: f32, extra_cards: f32) -> f32 {
    symlog(chips) + symlog(mult) + symlog(4.0 * xmult) + symlog(extra_cards)
}

/// 把一个小丑区的成长快照写进 `out`（不重新分配），返回 `(Σchips, Σmult, Σxmult)`。
/// 每个候选出牌都要用一次，所以避免 `Vec` 分配。
pub fn fill_joker_parts(game: &Game, out: &mut Vec<(u32, f32, f32, f32)>) -> (f32, f32, f32) {
    out.clear();
    let mut tot = (0.0f32, 0.0f32, 0.0f32);
    for c in game.gs.areas.jokers().iter().take(12) {
        let (ch, mu, xm) = card_growth_parts(c);
        out.push((c.sort_id, ch, mu, xm));
        tot.0 += ch;
        tot.1 += mu;
        tot.2 += xm;
    }
    tot
}

/// 数 `after` 里比 `before`（按 sort_id 对齐）涨了的小丑个数。
pub fn count_grown(before: &[(u32, f32, f32, f32)], after: &[(u32, f32, f32, f32)]) -> u32 {
    let mut grown = 0u32;
    for (sid, ch, mu, xm) in after {
        if let Some((_, bch, bmu, bxm)) = before.iter().find(|(b, _, _, _)| b == sid)
            && (*ch > bch + 1e-6 || *mu > bmu + 1e-6 || *xm > bxm + 1e-6)
        {
            grown += 1;
        }
    }
    grown
}

/// [v3] 观测里跟「成长」有关的上下文（都由 env 维护，`encode_obs` 只读）。
#[derive(Clone, Copy)]
pub struct GrowthCtx<'a> {
    /// 当前 Φ
    pub phi_now: f32,
    /// 上一步的 ΔΦ（可负：卖小丑/毁牌会让它掉）
    pub phi_delta: f32,
    /// 上一步每个小丑的 `(sort_id, chips, mult, xmult)`，用来算「这个小丑长了多少」
    pub prev_jokers: &'a [(u32, f32, f32, f32)],
}

impl Default for GrowthCtx<'_> {
    fn default() -> Self {
        GrowthCtx {
            phi_now: 0.0,
            phi_delta: 0.0,
            prev_jokers: &[],
        }
    }
}

/// [v3.3 · 历史统计] 本局累计的**行为计数**（全部是公开信息、零泄漏）。
///
/// 动机：`global_feats` 原来只有「当前快照」，推不出「这一局已经花了多少钱 / 重掷了几次商店 /
/// 买了几张小丑 / 本底注清了几个盲注」这类**历史**信息 —— 而金注的成败很大程度就在经济纪律
/// （重掷商店的手感、什么时候该攒钱、买几张成长型小丑）与节奏上。
/// env 在 `step()` 里维护这些计数，`encode_obs` 只读，写到 `g[467..479]`（见 constants）。
#[derive(Clone, Copy, Default)]
pub struct HistCtx {
    pub hands: u32,
    pub discards: u32,
    pub money_spent: f32,
    pub jokers_bought: u32,
    pub jokers_sold: u32,
    pub cons_used: u32,
    pub shop_rerolls: u32,
    pub skipped: u32,
    pub packs: u32,
    pub ante_cleared: u32,
    pub boss_rerolls: u32,
    pub steps_since_clear: u32,
}

/// [v3 · 手牌能力] 当前手牌「能组出哪些牌型 / 离同花顺子还差几张」的摘要。
/// 会被 `encode_obs`（g[284..292]、g[296..297]）和「消耗品效果预览」（preview.rs）共用。
/// 按会改判定的小丑修正：Four Fingers（同花/顺子只要 4 张）、Smeared（红桃=方块、黑桃=梅花）、
/// Shortcut（顺子可跳一个点）。面朝下的牌、石头牌不计（零泄漏）。
pub struct HandCap {
    pub n_pair: u8,
    pub two_pair: bool,
    pub three: bool,
    pub four: bool,
    pub five: bool,
    pub full_house: bool,
    pub straight: bool,
    pub flush: bool,
    pub straight_flush: bool,
    /// 0..=9：0 高牌 / 1 对子 / 2 双对 / 3 三条 / 4 顺子 / 5 同花 / 6 葫芦 / 7 四条 / 8 同花顺 / 9 五条
    pub tier: f32,
    pub best_suit: u8,
    pub best_run: u8,
    pub need_flush: u8,
    pub need_straight: u8,
}

pub fn hand_capability(game: &Game) -> HandCap {
    let gs = &game.gs;
    let mut four_fingers = false;
    let mut smeared = false;
    let mut shortcut = false;
    for c in gs.areas.jokers().iter() {
        if c.facing == Facing::Back {
            continue;
        }
        match c.center.key() {
            "j_four_fingers" => four_fingers = true,
            "j_smeared" => smeared = true,
            "j_shortcut" => shortcut = true,
            _ => {}
        }
    }
    let need_flush = if four_fingers { 4u8 } else { 5u8 };
    let need_straight = need_flush;
    let max_gap = if shortcut { 2u8 } else { 1u8 };

    let mut rank_cnt = [0u8; 15]; // index 2..=14
    let mut suit_cnt = [0u8; 4];
    let mut suit_ranks = [0u16; 4];
    let mut rank_mask: u16 = 0;
    for c in gs.areas.hand().iter() {
        if c.facing == Facing::Back || c.is_stone() {
            continue;
        }
        let Some(base) = &c.base else { continue };
        let r = u8::from(base.value.id());
        if !(2..=14).contains(&r) {
            continue;
        }
        let s = match base.suit {
            Suit::Hearts => 0u8,
            Suit::Diamonds => 1,
            Suit::Clubs => 2,
            Suit::Spades => 3,
        };
        rank_cnt[r as usize] += 1;
        suit_cnt[s as usize] += 1;
        suit_ranks[s as usize] |= 1u16 << r;
        rank_mask |= 1u16 << r;
    }
    // Smeared：红桃=方块、黑桃=梅花 ⇒ 合并成两个花色桶
    if smeared {
        suit_cnt = [
            suit_cnt[0] + suit_cnt[1],
            suit_cnt[2] + suit_cnt[3],
            suit_cnt[0] + suit_cnt[1],
            suit_cnt[2] + suit_cnt[3],
        ];
        let hd = suit_ranks[0] | suit_ranks[1];
        let sc = suit_ranks[2] | suit_ranks[3];
        suit_ranks = [hd, hd, sc, sc];
    }
    // 最长「顺子链」：允许相邻点数差 ≤ max_gap（Shortcut 时 ≤2），含 A-2-3-4-5 轮子。
    let chain_len = |mask: u16, start: u8| -> u8 {
        let mut len = 1u8;
        let mut cur = start;
        loop {
            let mut next: Option<u8> = None;
            for step in 1..=max_gap {
                let cand = cur.saturating_add(step);
                if cand <= 14 && mask & (1u16 << cand) != 0 {
                    next = Some(cand);
                    break;
                }
            }
            match next {
                Some(n) => {
                    len += 1;
                    cur = n;
                    if len >= 13 {
                        break;
                    }
                }
                None => break,
            }
        }
        len
    };
    let straight_len_in = |mask: u16| -> u8 {
        let mut best = 0u8;
        for r in 2..=14u8 {
            if mask & (1u16 << r) != 0 {
                best = best.max(chain_len(mask, r));
            }
        }
        // A 当 1 的轮子：A 之后从 2 开始接
        if mask & (1u16 << 14) != 0 && mask & (1u16 << 2) != 0 {
            best = best.max(1 + chain_len(mask, 2));
        }
        best
    };
    let mut n_pair = 0u8;
    let mut has_three = false;
    let mut has_four = false;
    let mut has_five = false;
    for &c in rank_cnt.iter() {
        if c >= 2 {
            n_pair += 1;
        }
        if c >= 3 {
            has_three = true;
        }
        if c >= 4 {
            has_four = true;
        }
        if c >= 5 {
            has_five = true;
        }
    }
    let has_two_pair = n_pair >= 2;
    let has_full_house = (has_three && n_pair >= 2) || has_four;
    let best_suit = suit_cnt.iter().copied().max().unwrap_or(0);
    let best_run = straight_len_in(rank_mask);
    let has_flush = best_suit >= need_flush;
    let has_straight = best_run >= need_straight;
    let has_straight_flush = suit_ranks
        .iter()
        .any(|&m| straight_len_in(m) >= need_straight);
    let tier = if has_five {
        9.0
    } else if has_straight_flush {
        8.0
    } else if has_four {
        7.0
    } else if has_full_house {
        6.0
    } else if has_flush {
        5.0
    } else if has_straight {
        4.0
    } else if has_three {
        3.0
    } else if has_two_pair {
        2.0
    } else if n_pair >= 1 {
        1.0
    } else {
        0.0
    };
    HandCap {
        n_pair,
        two_pair: has_two_pair,
        three: has_three,
        four: has_four,
        five: has_five,
        full_house: has_full_house,
        straight: has_straight,
        flush: has_flush,
        straight_flush: has_straight_flush,
        tier,
        best_suit,
        best_run,
        need_flush,
        need_straight,
    }
}

fn boss_can_deal_face_down(game: &Game) -> bool {
    if let Some(b) = &game.gs.blind
        && let Some(key) = b.key
    {
        return matches!(key.key(), "bl_wheel" | "bl_house" | "bl_mark" | "bl_fish");
    }
    false
}

fn extra_numeric_summary(card: &Card) -> (f32, f32, f32) {
    match card.ability.extra {
        Extra::Nil | Extra::Str(_) => (0.0, 0.0, 0.0),
        Extra::Num(x) => (symlog(x as f32), 0.0, 0.0),
        Extra::Table(t) => {
            let mut vals = [0.0f32; 3];
            for (k, (_, v)) in t.entries().enumerate() {
                if k >= 3 {
                    break;
                }
                vals[k] = match *v {
                    ExtraVal::Num(x) => symlog(x as f32),
                    ExtraVal::Bool(b) => {
                        if b {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    ExtraVal::Str(_) => 0.0,
                };
            }
            (vals[0], vals[1], vals[2])
        }
    }
}

fn encode_card_token(
    card: &Card,
    area: AreaId,
    kind: i16,
    slot_pos: i16,
    spendable: f64,
    dollars: f64,
    selected_for_target: bool,
    tok_valid: &mut u8,
    tok_kind: &mut i16,
    tok_center: &mut i16,
    tok_slot: &mut i16,
    feats: &mut [f32],
) {
    *tok_valid = 1;
    *tok_kind = kind;
    *tok_slot = slot_pos;
    feats.fill(0.0);

    let face_down = card.facing == Facing::Back;
    // Publicly visible even when face down (matches jackdaw_core::player_view):
    feats[0] = if face_down { 1.0 } else { 0.0 };
    feats[1] = if card.ability.forced_selection {
        1.0
    } else {
        0.0
    };
    feats[2] = if can_sell(card, area) { 1.0 } else { 0.0 };
    feats[3] = if card.juice { 1.0 } else { 0.0 };
    feats[4] = if selected_for_target { 1.0 } else { 0.0 };
    // Four jokers have distinct card shapes visible even face down (Amber Acorn).
    feats[5] = match card.center {
        centers::J_HALF => 0.25,
        centers::J_PHOTOGRAPH => 0.5,
        centers::J_SQUARE => 0.75,
        centers::J_WEE => 1.0,
        _ => 0.0,
    };

    if face_down {
        *tok_center = 0;
        return;
    }

    *tok_center = (card.center.0 as i16) + 1;

    // Playing-card front (Stone cards show no rank/suit in Balatro UI).
    if let Some(base) = &card.base
        && !card.is_stone()
    {
        feats[6] = (f32::from(base.value.id()) - 1.0) / 13.0; // rank 2..14 -> 1/13..1
        feats[7] = match base.suit {
            Suit::Hearts => 0.25,
            Suit::Diamonds => 0.50,
            Suit::Clubs => 0.75,
            Suit::Spades => 1.00,
        };
        feats[8] = (base.value.nominal() as f32) / 11.0;
        feats[9] = if matches!(base.value.id(), 11..=13) {
            1.0
        } else {
            0.0
        };
    }

    // Enhancement / edition / seal / debuff.
    feats[10] = if card.is_stone() { 1.0 } else { 0.0 };
    feats[11] = match card.center {
        centers::M_BONUS => 1.0 / 8.0,
        centers::M_MULT => 2.0 / 8.0,
        centers::M_WILD => 3.0 / 8.0,
        centers::M_GLASS => 4.0 / 8.0,
        centers::M_STEEL => 5.0 / 8.0,
        centers::M_STONE => 6.0 / 8.0,
        centers::M_GOLD => 7.0 / 8.0,
        centers::M_LUCKY => 1.0,
        _ => 0.0,
    };
    if let Some(ed) = card.edition {
        match ed.kind {
            EditionKind::Foil => feats[12] = 1.0,
            EditionKind::Holo => feats[13] = 1.0,
            EditionKind::Polychrome => feats[14] = 1.0,
            EditionKind::Negative => feats[15] = 1.0,
        }
    }
    if let Some(seal) = card.seal {
        feats[16] = match seal {
            Seal::Gold => 0.25,
            Seal::Red => 0.50,
            Seal::Blue => 0.75,
            Seal::Purple => 1.00,
        };
    }
    feats[17] = if card.debuff { 1.0 } else { 0.0 };

    // Stickers (Stakes / Challenges).
    feats[18] = if card.ability.eternal { 1.0 } else { 0.0 };
    feats[19] = if card.ability.perishable {
        card.ability.perish_tally.unwrap_or(5.0) as f32 / 5.0
    } else {
        0.0
    };
    feats[20] = if card.ability.rental { 1.0 } else { 0.0 };
    feats[21] = if card.pinned { 1.0 } else { 0.0 };

    // Economy & affordability.
    feats[22] = (card.cost as f32) / 10.0;
    feats[23] = (card.sell_cost as f32) / 10.0;
    feats[24] = if card.cost <= spendable { 1.0 } else { 0.0 };
    feats[25] = if dollars - card.cost >= 25.0 {
        1.0
    } else {
        0.0
    };

    // Live runtime scaling / ability values (fixes jackdaw v1 stale-joker quirks).
    let a = &card.ability;
    feats[26] = symlog((a.mult + a.t_mult + a.h_mult) as f32);
    feats[27] = symlog((a.t_chips + a.bonus + a.perma_bonus) as f32);
    let xmult = if a.caino_xmult.is_some() {
        a.caino_xmult.unwrap_or(1.0)
    } else if a.h_x_mult > 1.0 {
        a.h_x_mult
    } else {
        a.x_mult
    };
    feats[28] = symlog((xmult - 1.0) as f32);
    let (e0, e1, e2) = extra_numeric_summary(card);
    feats[29] = e0;
    feats[30] = if a.tally.is_some() {
        symlog(a.tally.unwrap_or(0.0) as f32)
    } else if a.invis_rounds.is_some() {
        a.invis_rounds.unwrap_or(0.0) as f32 / 2.0
    } else if a.yorick_discards.is_some() {
        a.yorick_discards.unwrap_or(0.0) as f32 / 23.0
    } else if a.loyalty_remaining.is_some() {
        a.loyalty_remaining.unwrap_or(0.0) as f32 / 6.0
    } else {
        e1
    };
    feats[31] = if a.extra_value != 0.0 {
        symlog(a.extra_value as f32)
    } else {
        e2
    };
}

/// Encode the current player-view state into `out`.
///
/// `preview` = 本步 play preview 表的摘要（最优一手 / 能不能一手清），写进 global_feats[293..296]。
pub fn encode_obs(
    game: &Game,
    target_view: TargetSelectView,
    free_moves_used: u8,
    max_free_moves: u8,
    preview: crate::preview::PlayPreviewSummary,
    growth: GrowthCtx<'_>,
    hist: HistCtx,
    cons: &crate::preview::ConsumablePreview,
    vouchers: &crate::preview::VoucherPreview,
    voucher_known: Option<(CenterId, f32)>,
    order: Option<&crate::preview::OrderPreview>,
    out: &mut ObsOut<'_>,
) {
    debug_assert_eq!(out.global.len(), D_GLOBAL);
    debug_assert_eq!(out.priv_feats.len(), PRIV_DIM);
    debug_assert_eq!(out.tok_valid.len(), MAX_TOKENS);
    debug_assert_eq!(out.tok_kind.len(), MAX_TOKENS);
    debug_assert_eq!(out.tok_center.len(), MAX_TOKENS);
    debug_assert_eq!(out.tok_slot.len(), MAX_TOKENS);
    debug_assert_eq!(out.tok_feats.len(), MAX_TOKENS * D_TOKEN);

    out.global.fill(0.0);
    out.priv_feats.fill(0.0);
    out.tok_valid.fill(0);
    out.tok_kind.fill(KIND_PAD);
    out.tok_center.fill(0);
    out.tok_slot.fill(-1);
    out.tok_feats.fill(0.0);

    let gs = &game.gs;
    let g = &mut out.global;

    // [0..7]: Phase one-hot (6 game phases + TargetSelect override).
    let phase_idx = if target_view.active {
        6
    } else {
        match gs.phase {
            Phase::BlindSelect => 0,
            Phase::SelectingHand => 1,
            Phase::RoundEval => 2,
            Phase::Shop => 3,
            Phase::PackOpening => 4,
            Phase::GameOver => 5,
        }
    };
    g[phase_idx] = 1.0;

    // [7]: is_tactical flag (1.0 in blind play/target-select, 0.0 in macro phases).
    let is_tactical = gs.phase == Phase::SelectingHand;
    g[7] = if is_tactical { 1.0 } else { 0.0 };

    // [8..22]: Run / blind progress & core resources.
    g[8] = (gs.round_resets.ante as f32) / 8.0;
    g[9] = (gs.round as f32) / 24.0;
    g[10] = (gs.skips as f32) / 16.0;
    let slot_idx = gs.blind_on_deck.unwrap_or(BlindSlot::Small).index();
    g[11 + slot_idx] = 1.0; // [11..14]: Small / Big / Boss

    let target_chips = gs.blind.as_ref().map_or(0.0, |b| b.chips.max(0.0));
    let remaining_chips = (target_chips - gs.chips).max(0.0);
    g[14] = (1.0 + target_chips).ln() as f32 / 15.0;
    g[15] = (1.0 + gs.chips.max(0.0)).ln() as f32 / 15.0;
    g[16] = if target_chips > 0.0 {
        (gs.chips / target_chips).clamp(0.0, 2.0) as f32
    } else {
        0.0
    };
    g[17] = (1.0 + remaining_chips).ln() as f32 / 15.0;
    g[18] = (gs.current_round.hands_left as f32) / 6.0;
    g[19] = (gs.current_round.discards_left as f32) / 6.0;
    g[20] = (gs.current_round.hands_played as f32) / 6.0;
    g[21] = (gs.current_round.discards_used as f32) / 6.0;

    // [22..38]: Slots, economy, interest tiers & reroll costs.
    g[22] = (gs.hand_size as f32) / 12.0;
    g[23] = (gs.areas.jokers().len() as f32) / 8.0;
    g[24] = (gs.joker_slots as f32) / 8.0;
    g[25] = (gs.areas.consumables().len() as f32) / 4.0;
    g[26] = (gs.consumable_slots as f32) / 4.0;

    let spendable = gs.dollars - gs.bankrupt_at;
    g[27] = symlog(gs.dollars as f32) / 5.0;
    g[28] = (gs.dollars as f32 / 25.0).clamp(-1.0, 4.0);
    g[29] = (spendable as f32 / 25.0).clamp(-1.0, 4.0);
    g[30] = (gs.interest_cap as f32) / 100.0;
    // Exact normalized distance to key interest thresholds ($5, $10, $15, $20, $25, $50).
    for (ti, &thresh) in [5.0, 10.0, 15.0, 20.0, 25.0, 50.0].iter().enumerate() {
        g[31 + ti] = if gs.dollars >= thresh { 1.0 } else { 0.0 };
    }
    g[37] = (gs.current_round.reroll_cost as f32) / 15.0;

    // [38..48]: Free rerolls, cashout, anti-loop budget, target-select context, Fool & Boss ID.
    g[38] = (gs.current_round.free_rerolls as f32).min(4.0) / 4.0;
    g[39] = (gs.sim.pending_cashout as f32) / 25.0;
    g[40] = if max_free_moves > 0 {
        f32::from(max_free_moves.saturating_sub(free_moves_used)) / f32::from(max_free_moves)
    } else {
        1.0
    };
    g[41] = if target_view.active {
        target_view.min_cards as f32 / 5.0
    } else {
        0.0
    };
    g[42] = if target_view.active {
        target_view.max_cards as f32 / 5.0
    } else {
        0.0
    };
    g[43] = if target_view.active {
        target_view.selected_mask.count_ones() as f32 / 5.0
    } else {
        0.0
    };
    g[44] = target_view
        .source_center
        .map_or(0.0, |c| (f32::from(c.0) + 1.0) / 320.0);
    g[45] = gs
        .last_tarot_planet
        .map_or(0.0, |c| (f32::from(c.0) + 1.0) / 320.0);
    // Current ante's Boss Blind ID (always publicly visible in BlindSelect / Run Info).
    let boss_id = gs
        .blind
        .as_ref()
        .filter(|b| b.boss)
        .and_then(|b| b.key)
        .or_else(|| gs.round_resets.blind_choice(BlindSlot::Boss));
    g[46] = boss_id.map_or(0.0, |b| (f32::from(b.0) + 1.0) / (BLINDS.len() as f32));
    g[47] = if gs.blind.as_ref().is_some_and(|b| b.disabled) {
        1.0
    } else {
        0.0
    };

    // [48..108]: All 12 poker hands × 5 features (level, log_chips, log_mult, played, played_round).
    for (hi, h) in gs.hands.iter().enumerate() {
        let base = 48 + hi * 5;
        g[base] = (h.level as f32) / 15.0;
        g[base + 1] = (1.0 + h.chips.max(0.0)).ln() as f32 / 8.0;
        g[base + 2] = (1.0 + h.mult.max(0.0)).ln() as f32 / 6.0;
        g[base + 3] = (h.played as f32 / 10.0).min(3.0);
        g[base + 4] = if h.played_this_round > 0.0 { 1.0 } else { 0.0 };
    }

    // [108..132]: The Eye played hands (12) + The Mouth locked hand (12).
    if let Some(b) = &gs.blind {
        for &ht in &b.eye_hands {
            g[108 + ht.index()] = 1.0;
        }
        if let Some(ht) = b.mouth_hand {
            g[120 + ht.index()] = 1.0;
        }
    }

    // [132..164]: 32 binary owned Vouchers (in jackdaw_data CenterSet::Voucher order).
    let mut v_slot = 0usize;
    for (cid, center) in jackdaw_data::CENTERS.iter().enumerate() {
        if center.set == jackdaw_data::CenterSet::Voucher && v_slot < 32 {
            if gs.sets.used_vouchers.contains(CenterId(cid as u16)) {
                g[132 + v_slot] = 1.0;
            }
            v_slot += 1;
        }
    }

    // [164..188]: 24 held Tag counts (capped).
    for held in &gs.tags {
        let ti = usize::from(held.id.0);
        if ti < 24 {
            g[164 + ti] = (g[164 + ti] + 0.5).min(2.0);
        }
    }

    // [188..190]: Previewed Small & Big Blind skip tags (visible on BlindSelect).
    if let Some(tags) = gs.round_resets.blind_tags {
        if let Some(t0) = tags[0] {
            g[188] = (f32::from(t0.0) + 1.0) / (TAGS.len() as f32);
        }
        if let Some(t1) = tags[1] {
            g[189] = (f32::from(t1.0) + 1.0) / (TAGS.len() as f32);
        }
    }

    // [190..226]: Zero-leak unseen deck multiset summary (deck U wheel_flipped face-down hand cards;
    // plus discard pile if boss can deal face-down so exchanging unseen cards never leaks).
    let include_discard = boss_can_deal_face_down(game);
    let mut unseen_total = 0.0f32;
    let mut count_card = |c: &Card, g: &mut [f32]| {
        unseen_total += 1.0;
        if let Some(base) = &c.base
            && !c.is_stone()
        {
            let r_i = usize::from(base.value.id().saturating_sub(2)).min(12);
            g[190 + r_i] += 1.0; // [190..203]: 13 ranks
            let s_i = match base.suit {
                Suit::Hearts => 0,
                Suit::Diamonds => 1,
                Suit::Clubs => 2,
                Suit::Spades => 3,
            };
            g[203 + s_i] += 1.0; // [203..207]: 4 suits
        }
        // [207..215]: 8 enhancements
        let enh_i = match c.center {
            centers::M_BONUS => Some(0),
            centers::M_MULT => Some(1),
            centers::M_WILD => Some(2),
            centers::M_GLASS => Some(3),
            centers::M_STEEL => Some(4),
            centers::M_STONE => Some(5),
            centers::M_GOLD => Some(6),
            centers::M_LUCKY => Some(7),
            _ => None,
        };
        if let Some(ei) = enh_i {
            g[207 + ei] += 1.0;
        }
        // [215..219]: 4 editions
        if let Some(ed) = c.edition {
            let ed_i = match ed.kind {
                EditionKind::Foil => 0,
                EditionKind::Holo => 1,
                EditionKind::Polychrome => 2,
                EditionKind::Negative => 3,
            };
            g[215 + ed_i] += 1.0;
        }
        // [219..223]: 4 seals
        if let Some(seal) = c.seal {
            let sl_i = match seal {
                Seal::Gold => 0,
                Seal::Red => 1,
                Seal::Blue => 2,
                Seal::Purple => 3,
            };
            g[219 + sl_i] += 1.0;
        }
    };
    for c in gs.areas.deck().iter() {
        count_card(c, g);
    }
    for c in gs.areas.hand().iter() {
        if c.wheel_flipped || c.facing == Facing::Back {
            count_card(c, g);
        }
    }
    if include_discard {
        for c in gs.areas.discard().iter() {
            count_card(c, g);
        }
    }
    let denom = unseen_total.max(1.0);
    for slot in &mut g[190..223] {
        *slot /= denom;
    }
    g[223] = unseen_total / 52.0;
    g[224] = (gs.areas.hand().len() as f32) / 12.0;
    g[225] = (gs.areas.discard().len() as f32) / 52.0;

    // [226..240]: Dynamic Joker round targets (Idol, Mail-In, Ancient, Castle), pack info, stake.
    let cr = &gs.current_round;
    g[226] = (f32::from(cr.idol_card.1.id()) - 1.0) / 13.0;
    g[227] = match cr.idol_card.0 {
        Suit::Hearts => 0.25,
        Suit::Diamonds => 0.50,
        Suit::Clubs => 0.75,
        Suit::Spades => 1.00,
    };
    g[228] = (f32::from(cr.mail_card.id()) - 1.0) / 13.0;
    g[229] = match cr.ancient_card {
        Some(Suit::Hearts) => 0.25,
        Some(Suit::Diamonds) => 0.50,
        Some(Suit::Clubs) => 0.75,
        Some(Suit::Spades) => 1.00,
        None => 0.0,
    };
    g[230] = match cr.castle_card {
        Suit::Hearts => 0.25,
        Suit::Diamonds => 0.50,
        Suit::Clubs => 0.75,
        Suit::Spades => 1.00,
    };
    g[231] = (cr.most_played_poker_hand.index() as f32 + 1.0) / 12.0;
    g[232] = gs
        .pack
        .as_ref()
        .map_or(0.0, |p| (p.choices_remaining as f32) / 2.0);
    g[233] = (gs.stake as f32) / 8.0;
    g[234] = (gs.probabilities_normal as f32) / 4.0;
    g[235] = if gs.sim.shop_free { 1.0 } else { 0.0 };
    // [236..244]: Quick flags for rule-bending Jokers owned (visible face-up only).
    for j in gs.areas.jokers().iter() {
        if j.debuff || j.facing == Facing::Back {
            continue;
        }
        match j.center {
            centers::J_FOUR_FINGERS => g[236] = 1.0,
            centers::J_SHORTCUT => g[237] = 1.0,
            centers::J_SMEARED => g[238] = 1.0,
            centers::J_SPLASH => g[239] = 1.0,
            centers::J_PAREIDOLIA => g[240] = 1.0,
            centers::J_BLUEPRINT => g[241] = 1.0,
            centers::J_BRAINSTORM => g[242] = 1.0,
            centers::J_CEREMONIAL => g[243] = 1.0,
            _ => {}
        }
    }
    // [244..256]: Boss rule indicators (active non-disabled boss).
    if let Some(b) = &gs.blind
        && !b.disabled
        && let Some(key) = b.key
    {
        match key.key() {
            "bl_psychic" => g[244] = 1.0,
            "bl_eye" => g[245] = 1.0,
            "bl_mouth" => g[246] = 1.0,
            "bl_flint" => g[247] = 1.0,
            "bl_hook" => g[248] = 1.0,
            "bl_water" => g[249] = 1.0,
            "bl_needle" => g[250] = 1.0,
            "bl_arm" => g[251] = 1.0,
            "bl_ox" => g[252] = 1.0,
            "bl_final_bell" => g[253] = 1.0,
            "bl_final_acorn" => g[254] = 1.0,
            "bl_final_leaf" => g[255] = 1.0,
            _ => {}
        }
    }

    // [256..272]: 15-deck one-hot identity + fallback slot for other/challenge backs.
    let back_idx = match gs.back.key() {
        "b_red" => 0,
        "b_blue" => 1,
        "b_yellow" => 2,
        "b_green" => 3,
        "b_black" => 4,
        "b_magic" => 5,
        "b_nebula" => 6,
        "b_ghost" => 7,
        "b_abandoned" => 8,
        "b_checkered" => 9,
        "b_zodiac" => 10,
        "b_painted" => 11,
        "b_anaglyph" => 12,
        "b_plasma" => 13,
        "b_erratic" => 14,
        _ => 15,
    };
    g[256 + back_idx] = 1.0;

    // [272..279]: Upcoming blind targets (planning ahead).
    // The three blinds of the CURRENT ante are shown on BlindSelect, and the amount
    // formula is deterministic, so the NEXT ante's three targets are computed with
    // the same rule. Gives the policy an explicit "ante scaling" expectation.
    {
        use jackdaw_core::rules::get_blind_amount;

        let ante = gs.round_resets.ante;
        let scaling = gs.starting_params.ante_scaling;
        let base_now = get_blind_amount(game, ante);
        let base_next = get_blind_amount(game, ante + 1.0);
        let slots = [BlindSlot::Small, BlindSlot::Big, BlindSlot::Boss];
        for (i, slot) in slots.iter().enumerate() {
            let mult = gs.round_resets.blind_choice(*slot).map_or(
                match slot {
                    BlindSlot::Small => 1.0,
                    BlindSlot::Big => 1.5,
                    BlindSlot::Boss => 2.0,
                },
                |id| BLINDS[id.0 as usize].mult,
            );
            let now = (base_now * mult * scaling).max(0.0);
            let next = (base_next * mult * scaling).max(0.0);
            g[272 + i] = ((1.0 + now) as f32).ln() / 15.0;
            g[275 + i] = ((1.0 + next) as f32).ln() / 15.0;
        }
        let ratio = if base_now > 0.0 { base_next / base_now } else { 1.0 };
        g[278] = (ratio as f32).clamp(0.0, 8.0) / 8.0;
    }

    // [v3 · 金钱规划] 利息 / 闲置现金（把「钱的价值」直接摆到输入上）：
    //   g[279] = 现在 cashout 能拿到的利息（$1 per $5，封顶 interest_cap/5 × interest_amount）
    //   g[280] = 超过利息封顶的那部分「闲置现金」（再多也不生息，= 该花的钱）
    {
        let interest_now = if gs.modifier("no_interest").is_none() {
            gs.interest_amount * (gs.dollars / 5.0).floor().min(gs.interest_cap / 5.0)
        } else {
            0.0
        };
        g[279] = (interest_now as f32 / 5.0).clamp(0.0, 2.0);
        g[280] = ((gs.dollars - gs.interest_cap).max(0.0) as f32 / 25.0).clamp(0.0, 4.0);
    }

    // [v3 · 星球/塔罗/幻灵建模] 手上的消耗品按类别计数（planet / tarot / spectral）：
    //   g[281..284] = 星球 / 塔罗 / 幻灵 各几张（/4）。让模型显式知道「手里有哪些类型的消耗品」
    //   （牌本身只靠中心嵌入；这里是类别层的显式信号）。
    {
        let mut n_planet = 0.0f32;
        let mut n_tarot = 0.0f32;
        let mut n_spectral = 0.0f32;
        for c in gs.areas.consumables().iter() {
            let set = jackdaw_data::CENTERS[c.center.0 as usize].set;
            match set {
                jackdaw_data::CenterSet::Planet => n_planet += 1.0,
                jackdaw_data::CenterSet::Tarot => n_tarot += 1.0,
                jackdaw_data::CenterSet::Spectral => n_spectral += 1.0,
                _ => {}
            }
        }
        g[281] = (n_planet / 4.0).min(1.0);
        g[282] = (n_tarot / 4.0).min(1.0);
        g[283] = (n_spectral / 4.0).min(1.0);
    }

    // [v3 · 出牌类型/倍率建模] 当前手牌**能组出**哪些牌型（公开信息，纯组合计数）：
    //   g[284..293] = 对子 / 双对 / 三条 / 顺子 / 同花 / 葫芦 / 四条 / 同花顺 / 五条
    //   g[296..298] = 同花距离 / 顺子距离（归一化到「需要的张数」，Four Fingers 时是 4）
    // 具体算法在 hand_capability()（和「消耗品效果预览」共用同一套判定）。
    {
        let cap = hand_capability(game);
        g[284] = if cap.n_pair >= 1 { 1.0 } else { 0.0 }; // pair
        g[285] = if cap.two_pair { 1.0 } else { 0.0 }; // two pair
        g[286] = if cap.three { 1.0 } else { 0.0 }; // three of a kind
        g[287] = if cap.straight { 1.0 } else { 0.0 }; // straight
        g[288] = if cap.flush { 1.0 } else { 0.0 }; // flush
        g[289] = if cap.full_house { 1.0 } else { 0.0 }; // full house
        g[290] = if cap.four { 1.0 } else { 0.0 }; // four of a kind
        g[291] = if cap.straight_flush { 1.0 } else { 0.0 }; // straight flush
        g[292] = if cap.five { 1.0 } else { 0.0 }; // five of a kind
        g[296] = (cap.best_suit as f32 / cap.need_flush as f32).min(1.0);
        g[297] = (cap.best_run as f32 / cap.need_straight as f32).min(1.0);
    }

    // [v3 · 斩杀/留手感知] 从本步的 637 个候选里聚合出的「最优一手」摘要：
    //   g[293] = 最优合法候选的 本手得分/剩余需求（clamp 0..4，/4）
    //   g[294] = 是否存在能**保证一手清掉本盲注**的候选（0/1）
    //   g[295] = 「按最优一手打还至少需要几手」/「现在还剩几手」（clamp 0..4，/4）
    // 有了这三个数，「现在收掉」还是「留手先出弱牌养小丑」才成为一个**看得见**的决策；
    // 没有它们，trunk 必须自己从 637 行 preview 里聚合出「我能不能一手清」。
    {
        let hands_left = gs.current_round.hands_left.max(0.0) as f32;
        g[293] = preview.best_ratio.clamp(0.0, 4.0) / 4.0;
        g[294] = if preview.any_clear { 1.0 } else { 0.0 };
        let needed = if preview.any_clear {
            1.0
        } else if preview.best_ratio > 1e-4 {
            (1.0 / preview.best_ratio).ceil().clamp(1.0, 4.0)
        } else {
            4.0
        };
        let ratio_left = if hands_left > 0.5 { needed / hands_left } else { 4.0 };
        g[295] = ratio_left.clamp(0.0, 4.0) / 4.0;
    }

    // [v3 · 小丑成长总览] 手上所有小丑的累计成长量（叠筹码 / 叠倍率）总览：
    //   g[298] = symlog(Σ t_chips+bonus+perma_bonus)
    //   g[299] = symlog(Σ mult+t_mult+h_mult)
    // 「留手叠 buff」的收益侧信号 —— 每个小丑 token 里已经有各自的成长值，这里是全局和，
    // 让 trunk 不必对小丑 token 求和就能比较「现在清掉」与「再养几手」。
    //   g[300] = DNA 可触发（持有 j_dna 且这是本盲注的第一手 ⇒ 出单张会复制该牌进牌堆）
    {
        let mut sum_chips = 0.0f32;
        let mut sum_mult = 0.0f32;
        let mut has_dna = false;
        for c in gs.areas.jokers().iter() {
            let a = &c.ability;
            sum_chips += (a.t_chips + a.bonus + a.perma_bonus) as f32;
            sum_mult += (a.mult + a.t_mult + a.h_mult) as f32;
            if c.center.key() == "j_dna" {
                has_dna = true;
            }
        }
        g[298] = symlog(sum_chips) / 5.0;
        g[299] = symlog(sum_mult) / 5.0;
        g[300] = if has_dna && gs.current_round.hands_played <= 0.0 {
            1.0
        } else {
            0.0
        };
    }

    // [v3 · 小丑成长建模] 势 Φ 的三个数 + 本手最好候选能喂多少成长：
    //   g[301] = Φ_now / 10（叠筹码 + 叠倍率 + 叠X倍率 + 牌堆多出来的牌，全部对数）
    //   g[302] = 上一步的 ΔΦ（clamp −1..1）——「我刚才那一手喂了多少成长」，
    //            和 PBRS 的 shaping 项是同一个数，所以策略能直接把「这手值不值得出」对上
    //   g[303] = 本手**最好的候选**能带来的 ΔΦ / 2（来自 preview；0 = 现在怎么打都不长）
    {
        g[301] = (growth.phi_now / 10.0).clamp(0.0, 1.0);
        g[302] = growth.phi_delta.clamp(-1.0, 1.0);
        g[303] = (preview.best_growth / 2.0).clamp(0.0, 1.0);
    }

    // [v3 · 标签(贴纸) + 毁牌型小丑的组合语义] 金注/紫注以上会刷 Eternal / Perishable / Rental：
    //   g[304] = 永恒小丑数/8      —— Madness 与 Ceremonial Dagger **毁不掉**它们
    //   g[305] = 易腐小丑数/8      —— 5 个回合后会 debuff
    //   g[306] = 租赁小丑数/8      —— 每回合 -$3
    //   g[307] = 易腐里最少的剩余回合/5（没有易腐 = 0）
    //   g[308] = 非永恒小丑数/8    —— 可以被牺牲的「弹药」
    //   g[309] = 持有 Madness（每盲注 X+0.5，并随机毁一张非永恒小丑）
    //   g[310] = 1 若 Madness 在场**且没有**可毁的非永恒小丑 ⇒ 纯赚（用户点名的那个 combo）
    //   g[311] = 1 若 Ceremonial Dagger 在场、且它右边那张是永恒/空位 ⇒ 不会损失
    // 这几维就是为了让「疯狂 + 永恒」这类组合能被估值：单看 token 上的贴纸 flag 是学不出
    // 「有 Madness 时永恒牌值多少钱」的。
    {
        let jokers: Vec<&Card> = gs.areas.jokers().iter().collect();
        let mut n_eternal = 0u32;
        let mut n_perishable = 0u32;
        let mut n_rental = 0u32;
        let mut n_non_eternal = 0u32;
        let mut min_perish_left = 6.0f32;
        let mut has_madness = false;
        let mut madness_sid: Option<u32> = None;
        let mut dagger_safe = false;
        for c in jokers.iter() {
            let ab = &c.ability;
            if ab.eternal {
                n_eternal += 1;
            } else {
                n_non_eternal += 1;
            }
            if ab.perishable {
                n_perishable += 1;
                let left = ab.perish_tally.unwrap_or(5.0) as f32;
                if left < min_perish_left {
                    min_perish_left = left;
                }
            }
            if ab.rental {
                n_rental += 1;
            }
            if c.center.key() == "j_madness" {
                has_madness = true;
                madness_sid = Some(c.sort_id);
            }
        }
        for (i, c) in jokers.iter().enumerate() {
            if c.center.key() == "j_ceremonial" {
                // 右边那张是永恒、或者它就在队尾 ⇒ 不会被切掉
                match jokers.get(i + 1) {
                    Some(n) => dagger_safe = n.ability.eternal,
                    None => dagger_safe = true,
                }
            }
        }
        let madness_fodder = jokers
            .iter()
            .filter(|c| Some(c.sort_id) != madness_sid && !c.ability.eternal)
            .count();
        g[304] = (n_eternal as f32 / 8.0).min(1.0);
        g[305] = (n_perishable as f32 / 8.0).min(1.0);
        g[306] = (n_rental as f32 / 8.0).min(1.0);
        g[307] = if n_perishable > 0 {
            (min_perish_left / 5.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        g[308] = (n_non_eternal as f32 / 8.0).min(1.0);
        g[309] = if has_madness { 1.0 } else { 0.0 };
        g[310] = if has_madness && madness_fodder == 0 {
            1.0
        } else {
            0.0
        };
        g[311] = if dagger_safe { 1.0 } else { 0.0 };
    }

    // [v3 · 消耗品时机建模] 手里每张消耗品「现在用它对当前手牌最好能变成什么」：
    //   g[312..342] = 6 个消耗品槽 × 5 维（usable / needs_target / 用后牌型档位 / 用后同花 / 用后顺子）
    // 目的是让「留着转花色塔罗到 Boss 关」这种时机决策有据可依（=「用了它就能凑同花」）。
    for slot in 0..6usize {
        for j in 0..5usize {
            g[312 + slot * 5 + j] = cons.rows[slot][j];
        }
    }

    // [v3 · 优惠券条件价值] 商店 4 个券槽「买了这张券之后关键状态会怎么变」：
    //   g[342..390] = 4 槽 × 12 维（见 preview.rs::compute_voucher_previews）
    // 它把「这张券买下去到底加什么」直接摆到输入上（手数/弃牌/手牌上限/小丑槽/消耗品槽/利息上限/
    // 重掷费/底注/商店折扣与格子/生成率/能不能重掷 Boss），不用模型自己从 center 嵌入里猜。
    for slot in 0..4usize {
        for j in 0..12usize {
            g[342 + slot * 12 + j] = vouchers.rows[slot][j];
        }
    }

    // [v3 · 优惠券跨盲注规划] 「本底注的券」在商店露过面之后，整个底注都写进观测
    // （券在底注内不换、买到才消失 ⇒ 这次没钱可以攒钱下次商店再买）：
    //   g[390..422] = 该券的 32 维 one-hot（与 g[132..164] 同一套 voucher 顺序；没见过 = 全 0）
    //   g[422] = 价格 /10        g[423] = 还差多少钱 /25（max(0, 价格 − dollars)）
    //   g[424] = 现在买得起（0/1） g[425] = 本底注还剩几家店（未打完的盲注数 /3）
    {
        let mut v_slot = 0usize;
        let mut hit: usize = usize::MAX;
        if let Some((known_id, _)) = voucher_known {
            for (cid, center) in jackdaw_data::CENTERS.iter().enumerate() {
                if center.set == jackdaw_data::CenterSet::Voucher {
                    if v_slot < 32 && CenterId(cid as u16) == known_id {
                        hit = v_slot;
                    }
                    v_slot += 1;
                }
            }
        }
        if hit != usize::MAX {
            g[390 + hit] = 1.0;
        }
        if let Some((_, price)) = voucher_known {
            let dollars = gs.dollars as f32;
            g[422] = (price / 10.0).clamp(0.0, 1.0);
            g[423] = ((price - dollars).max(0.0) / 25.0).clamp(0.0, 1.0);
            g[424] = if dollars >= price { 1.0 } else { 0.0 };
        }
        let mut remaining = 0u32;
        for slot in [BlindSlot::Small, BlindSlot::Big, BlindSlot::Boss] {
            if gs.round_resets.blind_state(slot) != "Defeated" {
                remaining += 1;
            }
        }
        g[425] = (remaining as f32 / 3.0).clamp(0.0, 1.0);
    }

    // [v3.1 · Boss 规则上限（引擎自动算，不写 Boss 表）] g[426..430]
    //   把「这个盲注把我的资源压到本来多少」显式摆出来：起始值取自 `starting_params`（不是 1.0），
    //   所以 The Needle / The Water / The Manacle 这类**规则型** Boss 一眼可辨，而不用管它是谁。
    //   g[426] 手数上限比  g[427] 弃牌上限比  g[428] 手牌上限比  g[429] 手里被 debuff 的比例
    {
        let sp = &gs.starting_params;
        let base_hands = if sp.hands > 0.0 { sp.hands } else { 1.0 };
        let base_discards = if sp.discards > 0.0 { sp.discards } else { 1.0 };
        let base_hsize = if sp.hand_size > 0.0 { sp.hand_size } else { 1.0 };
        g[426] = ((gs.round_resets.hands / base_hands) as f32).clamp(0.0, 2.0);
        g[427] = ((gs.round_resets.discards / base_discards) as f32).clamp(0.0, 2.0);
        g[428] = ((gs.hand_size / base_hsize) as f32).clamp(0.0, 2.0);
        let hand = gs.areas.hand();
        let n_hand = hand.len().max(1);
        let n_debuffed = hand.iter().filter(|c| c.debuff).count();
        g[429] = (n_debuffed as f32 / n_hand as f32).clamp(0.0, 1.0);
    }

    // [v3.1 · 改判定型小丑（Smeared / Four Fingers / Shortcut）显式可见] g[430..441]
    //   这三张「改手牌判定」的小丑能把同花/顺子的构成门槛打下来（同花顺倍率极高），
    //   但策略从来没买过（实测买概率 0.000）。这里做三件：
    //     g[430..433]  我**现在**是否持有 smeared / four_fingers / shortcut（判定规则状态）
    //     g[433..439]  6 个商店卡槽的『这件东西会改手牌判定规则』flag（让模型在买之前就看见）
    //     g[439..441]  牌堆花色集中度：最大单花色张数/13、最大同色（红/黑）张数/26
    //                 （配合 smeared/four_fingers 判断「我的牌组适不适合押同花」）
    {
        let mut have_smeared = false;
        let mut have_ff = false;
        let mut have_shortcut = false;
        for c in gs.areas.jokers().iter() {
            if c.facing == Facing::Back {
                continue;
            }
            match c.center.key() {
                "j_smeared" => have_smeared = true,
                "j_four_fingers" => have_ff = true,
                "j_shortcut" => have_shortcut = true,
                _ => {}
            }
        }
        g[430] = if have_smeared { 1.0 } else { 0.0 };
        g[431] = if have_ff { 1.0 } else { 0.0 };
        g[432] = if have_shortcut { 1.0 } else { 0.0 };
        for (slot, card) in gs.areas.shop_jokers().iter().enumerate().take(6) {
            if card.facing == Facing::Back {
                continue;
            }
            let grants_rule = matches!(
                card.center.key(),
                "j_smeared" | "j_four_fingers" | "j_shortcut"
            );
            if grants_rule {
                g[433 + slot] = 1.0;
            }
        }
        let mut suit_cnt = [0u32; 4];
        let mut total = 0u32;
        for area in [
            gs.areas.deck(),
            gs.areas.hand(),
            gs.areas.discard(),
            gs.areas.play(),
        ] {
            for c in area.iter() {
                if let Some(base) = &c.base {
                    let s = match base.suit {
                        Suit::Hearts => 0usize,
                        Suit::Diamonds => 1,
                        Suit::Clubs => 2,
                        Suit::Spades => 3,
                    };
                    suit_cnt[s] += 1;
                    total += 1;
                }
            }
        }
        let best_suit = suit_cnt.iter().copied().max().unwrap_or(0);
        let red = suit_cnt[0] + suit_cnt[1];
        let black = suit_cnt[2] + suit_cnt[3];
        let total_f = total.max(1) as f32;
        g[439] = ((best_suit as f32 / total_f) - 0.25).max(0.0).clamp(0.0, 1.0);
        g[440] = ((red.max(black) as f32 / total_f) - 0.5).max(0.0).clamp(0.0, 1.0);
    }

    // [v3.1 · 顺序预览] g[441..467]：相邻对调后「最优那一手」的 Δlog2(分数)（引擎差分）。
    // 只在持位置敏感小丑（Blueprint/Brainstorm/Hanging Chad/Photograph）时非零。
    if let Some(o) = order {
        for (i, v) in o.joker.iter().enumerate().take(crate::preview::ORDER_JOKER_SLOTS) {
            g[441 + i] = *v;
        }
        let base = 441 + crate::preview::ORDER_JOKER_SLOTS;
        for (i, v) in o.hand.iter().enumerate().take(crate::preview::ORDER_HAND_SLOTS) {
            g[base + i] = *v;
        }
    }

    // [v3.3 · 历史统计] g[HIST_START..HIST_START+D_HIST]：本局累计行为计数（env 维护，零泄漏）。
    // 全部 clamp 到 [0,1]，分母取「金注一局的大致量级」（实测：出牌 ~30-80、弃牌 ~20、
    // 累计花费 ~120-270、重掷商店 ~5-10，见 V3_PLAN 的 phase-mix / failure_analysis）。
    {
        let s = crate::constants::HIST_START;
        g[s] = (hist.hands as f32 / 32.0).clamp(0.0, 1.0);
        g[s + 1] = (hist.discards as f32 / 16.0).clamp(0.0, 1.0);
        g[s + 2] = (hist.money_spent / 150.0).clamp(0.0, 1.0);
        g[s + 3] = (hist.jokers_bought as f32 / 12.0).clamp(0.0, 1.0);
        g[s + 4] = (hist.jokers_sold as f32 / 8.0).clamp(0.0, 1.0);
        g[s + 5] = (hist.cons_used as f32 / 12.0).clamp(0.0, 1.0);
        g[s + 6] = (hist.shop_rerolls as f32 / 12.0).clamp(0.0, 1.0);
        g[s + 7] = (hist.skipped as f32 / 6.0).clamp(0.0, 1.0);
        g[s + 8] = (hist.packs as f32 / 6.0).clamp(0.0, 1.0);
        g[s + 9] = (hist.ante_cleared as f32 / 3.0).clamp(0.0, 1.0);
        g[s + 10] = (hist.boss_rerolls as f32 / 3.0).clamp(0.0, 1.0);
        g[s + 11] = (hist.steps_since_clear as f32 / 64.0).clamp(0.0, 1.0);
        debug_assert_eq!(s + crate::constants::D_HIST, D_GLOBAL);
    }

    // [v2 · PRIV] Privileged (training-only) features for the asymmetric critic / aux head:
    // the real top-8 of the draw pile (the LAST card of the deck area is drawn first) and the
    // two pile sizes. NEVER part of global_feats — the policy head must not see it.
    {
        let deck = gs.areas.deck();
        let n = deck.len();
        for i in 0..PRIV_TOP_CARDS {
            if i >= n {
                break;
            }
            let card = &deck[n - 1 - i];
            let o = i * PRIV_CARD_FEATS;
            if let Some(base) = &card.base
                && !card.is_stone()
            {
                out.priv_feats[o] = (f32::from(base.value.id()) - 1.0) / 13.0; // rank 2..14
                out.priv_feats[o + 1] = match base.suit {
                    Suit::Hearts => 0.25,
                    Suit::Diamonds => 0.50,
                    Suit::Clubs => 0.75,
                    Suit::Spades => 1.00,
                };
            }
            out.priv_feats[o + 2] = (card.center.0 as f32 + 1.0) / 320.0; // enhancement / center id
            out.priv_feats[o + 3] = match card.edition {
                Some(ed) => match ed.kind {
                    EditionKind::Foil => 0.25,
                    EditionKind::Holo => 0.50,
                    EditionKind::Polychrome => 0.75,
                    EditionKind::Negative => 1.0,
                },
                None => 0.0,
            };
            out.priv_feats[o + 4] = match card.seal {
                Some(Seal::Gold) => 0.25,
                Some(Seal::Red) => 0.50,
                Some(Seal::Blue) => 0.75,
                Some(Seal::Purple) => 1.0,
                None => 0.0,
            };
        }
        out.priv_feats[PRIV_TOP_CARDS * PRIV_CARD_FEATS] = n as f32 / 52.0;
        out.priv_feats[PRIV_TOP_CARDS * PRIV_CARD_FEATS + 1] =
            gs.areas.discard().len() as f32 / 52.0;
        // [v3] 本底注「星球标签（Orbital Tag）」会升级哪一手牌 —— 开局就在 orbital_choices 里
        // 掷好了但玩家看不到，属于真·隐藏信息 ⇒ 只喂 critic/aux（训练特权）。
        let ante_key = gs.round_resets.ante.to_string();
        if let Some(oc) = gs.orbital_choices.get(&ante_key) {
            for slot in BlindSlot::ALL {
                let ht = oc[slot.index()];
                out.priv_feats[PRIV_TOP_CARDS * PRIV_CARD_FEATS + 2 + slot.index()] =
                    (ht.index() as f32 + 1.0) / 12.0;
            }
        }
        // [v3] 塞在牌堆底部的牌数（pending_deck_bottom，来自塔罗/牌包，玩家看不到顺序）
        out.priv_feats[PRIV_TOP_CARDS * PRIV_CARD_FEATS + 5] =
            gs.sim.pending_deck_bottom.len() as f32 / 8.0;
    }

    // ---- Encode fixed-slice Entity Tokens ----
    // 1) Hand cards [0..16] — ORDERED zone (slot_pos = 0..15).
    for (i, card) in gs.areas.hand().iter().take(MAX_HAND_TOKENS).enumerate() {
        let t = TOK_HAND_START + i;
        let sel = target_view.active && ((target_view.selected_mask & (1u32 << i)) != 0);
        encode_card_token(
            card,
            AreaId::Hand,
            KIND_HAND,
            i as i16,
            spendable,
            gs.dollars,
            sel,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }

    // 2) Jokers [16..28] — ORDERED zone (slot_pos = 0..11).
    for (i, card) in gs.areas.jokers().iter().take(MAX_JOKER_TOKENS).enumerate() {
        let t = TOK_JOKER_START + i;
        encode_card_token(
            card,
            AreaId::Jokers,
            KIND_JOKER,
            i as i16,
            spendable,
            gs.dollars,
            false,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
        // [v3 · 小丑成长建模] token feats[32]/[33] = 上一步**这个小丑自己**长了多少
        // （叠筹码 / 叠倍率+X倍率），按 sort_id 对上前一步的快照。
        // 有了它，策略能直接看到「刚才那手让 Square Joker +4 筹码、让 Hologram X+0.25」，
        // 而不是只看到「现在的累计值是多少」。
        let (ch, mu, xm) = card_growth_parts(card);
        let prev = growth
            .prev_jokers
            .iter()
            .find(|(sid, _, _, _)| *sid == card.sort_id);
        let feats = &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN];
        if let Some(&(_, pch, pmu, pxm)) = prev {
            feats[32] = symlog((ch - pch).max(0.0)) / 3.0;
            feats[33] = symlog(((mu - pmu) + 4.0 * (xm - pxm)).max(0.0)) / 3.0;
        }
    }

    // 3) Consumables [28..34] — UNORDERED zone (slot_pos = -1).
    for (i, card) in gs
        .areas
        .consumables()
        .iter()
        .take(MAX_CONSUMABLE_TOKENS)
        .enumerate()
    {
        let t = TOK_CONSUMABLE_START + i;
        encode_card_token(
            card,
            AreaId::Consumables,
            KIND_CONSUMABLE,
            -1,
            spendable,
            gs.dollars,
            false,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }

    // 4) Shop cards [34..40] — UNORDERED zone.
    for (i, card) in gs
        .areas
        .shop_jokers()
        .iter()
        .take(MAX_SHOP_CARD_TOKENS)
        .enumerate()
    {
        let t = TOK_SHOP_CARD_START + i;
        encode_card_token(
            card,
            AreaId::ShopJokers,
            KIND_SHOP_CARD,
            -1,
            spendable,
            gs.dollars,
            false,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }

    // 5) Shop vouchers [40..44] — UNORDERED zone.
    for (i, card) in gs
        .areas
        .shop_vouchers()
        .iter()
        .take(MAX_VOUCHER_TOKENS)
        .enumerate()
    {
        let t = TOK_VOUCHER_START + i;
        encode_card_token(
            card,
            AreaId::ShopVouchers,
            KIND_VOUCHER,
            -1,
            spendable,
            gs.dollars,
            false,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }

    // 6) Shop boosters [44..48] — UNORDERED zone.
    for (i, card) in gs
        .areas
        .shop_booster()
        .iter()
        .take(MAX_BOOSTER_TOKENS)
        .enumerate()
    {
        let t = TOK_BOOSTER_START + i;
        encode_card_token(
            card,
            AreaId::ShopBooster,
            KIND_BOOSTER,
            -1,
            spendable,
            gs.dollars,
            false,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }

    // 7) Pack cards [48..54] — UNORDERED zone.
    for (i, card) in gs
        .areas
        .pack_cards()
        .iter()
        .take(MAX_PACK_TOKENS)
        .enumerate()
    {
        let t = TOK_PACK_START + i;
        encode_card_token(
            card,
            AreaId::PackCards,
            KIND_PACK_CARD,
            -1,
            spendable,
            gs.dollars,
            false,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }
}
