//! Single-environment state machine wrapping `jackdaw_core::game::Game`.
//!
//! Features:
//! - Semantic fixed-slot action space (`ACTION_DIM = 1377`).
//! - 100% pure RL learned Joker & Hand ordering (`SwapJokerRight`, `SwapHandRight`, `SortHand`)
//!   protected by both a per-turn free-move budget and an exact visited-order cycle guard.
//! - Full 1..=3 card targeting sub-phase (`TargetSelect`) for every Tarot & Spectral card
//!   (both owned consumables and Arcana/Spectral booster packs), honoring Cerulean Bell.
//! - Outcome-aligned milestone or win-only rewards (zero myopic build shaping).
//! - Snapshot/restore and `resample_hidden(seed)` for late-ante boss practice & zero-leak tests.

use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::game::Game;
use jackdaw_core::rng::Rng;
use jackdaw_core::run::RunSpec;
use jackdaw_core::state::{BlindSlot, HandSort, Phase};
use jackdaw_data::{CenterId, center_by_key};

use crate::constants::{
    ACT_BUY_AND_USE_START, ACT_BUY_SHOP_START, ACT_CANCEL_TARGET, ACT_CASH_OUT, ACT_CONFIRM_TARGET,
    ACT_DISCARD_START, ACT_META_START, ACT_NEXT_ROUND, ACT_OPEN_BOOSTER_START, ACT_PICK_PACK_START,
    ACT_PLAY_START, ACT_REDEEM_VOUCHER_START, ACT_REROLL_BOSS, ACT_REROLL_SHOP, ACT_SELECT_BLIND,
    ACT_SELL_CONSUMABLE_START, ACT_SELL_JOKER_START, ACT_SKIP_BLIND, ACT_SKIP_PACK,
    ACT_SORT_HAND_RANK, ACT_SORT_HAND_SUIT, ACT_SWAP_HAND_RIGHT_START, ACT_SWAP_JOKER_RIGHT_START,
    ACT_TARGET_CARD_START, ACT_USE_CONSUMABLE_START, ACTION_DIM, HAND_WINDOW, MAX_BOOSTER_TOKENS,
    MAX_CONSUMABLE_TOKENS, MAX_HAND_TOKENS, MAX_JOKER_TOKENS, MAX_PACK_TOKENS,
    MAX_SHOP_CARD_TOKENS, MAX_VOUCHER_TOKENS, SUBSETS,
};
use crate::obs::{
    GrowthCtx, HistCtx, ObsOut, TargetSelectView, card_growth_parts, encode_obs, growth_phi,
    total_playing_cards,
};
use crate::preview::{compute_play_previews, summarize_play_previews};

const BALATRO_SEED_ALPHABET: &[u8] = b"123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RewardMode {
    /// Outcome-only sparse milestones: +0.10 per blind cleared (+0.15 extra on Boss) + 4.0 win.
    Milestone,
    /// [v3] 更细的里程碑：Milestone 再 +0.12「过底注」（Boss 盲被清掉那一刻）。
    MilestoneAnte,
    /// Pure terminal win signal (+1.0 on Ante 8 clear, 0.0 otherwise).
    WinOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingKind {
    UseConsumable(usize),
    BuyAndUse(usize),
    PickPackCard(usize),
}

#[derive(Clone, Copy, Debug)]
struct PendingTarget {
    kind: PendingKind,
    card_sort_id: u32,
    center: CenterId,
    check_use: bool,
    min_cards: usize,
    max_cards: usize,
    selected_mask: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StepResult {
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
    pub ep_won: bool,
    pub ep_ante: f32,
    pub ep_rounds: f32,
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn random_balatro_seed(state: &mut u64) -> String {
    let mut val = splitmix64(state);
    let mut buf = [0u8; 8];
    let n = BALATRO_SEED_ALPHABET.len() as u64;
    for b in &mut buf {
        let rem = (val % n) as usize;
        val /= n;
        *b = BALATRO_SEED_ALPHABET[rem];
    }
    String::from_utf8(buf.to_vec()).expect("ascii seed")
}

/// Hash the current (joker sort_ids, hand sort_ids) order for exact cycle prevention.
fn order_hash(joker_ids: &[u32], hand_ids: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, x: u64| {
        *h ^= x;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, joker_ids.len() as u64);
    for &id in joker_ids {
        mix(&mut h, u64::from(id));
    }
    mix(&mut h, 0xffff_ffff);
    mix(&mut h, hand_ids.len() as u64);
    for &id in hand_ids {
        mix(&mut h, u64::from(id));
    }
    h
}

pub struct SingleEnv {
    pub game: Game,
    scratch: Game,
    back_keys: Vec<CenterId>,
    stakes: Vec<u8>,
    max_steps: u32,
    max_free_moves: u8,
    pub reward_mode: RewardMode,
    pub zero_previews: bool,
    pub auto_reset: bool,
    pub endless: bool,
    /// [v3 · 小丑成长势能整形] PBRS 系数 k：r += k·(Φ(s') − Φ(s))，Φ 见 `obs::growth_phi`。
    /// 终局/截断时把 Φ(s') 记为 0 ⇒ 整局总 shaping = −Φ(s_0) = 0，**策略不变**（Ng et al. 1999）。
    pub growth_shaping: f32,
    /// [v3.1 · 高分指引] 通关余量奖励系数：清掉一个盲注时，按「实际分数 / 目标分数」的
    /// 余量再给一笔 `coef · log2(margin)`（margin=1→0，2×→1，4×→2，封顶 2）。
    /// 只按通关为目标的话「勉强过关」和「碾压过关」拿一样的分 ⇒ 模型没有动机把牌组做强，
    /// The Wall 这种纯血量 Boss 就成了死穴。这一项把「打高分」变成正向指引。
    pub score_margin_coef: f32,
    /// 上一步的 Φ(s)（PBRS 用；终局那步被记成 0）
    growth_phi: f32,
    /// 开局时的扑克牌总张数（算「牌堆多出来几张」的基线）
    deck_base_cards: f32,
    /// 当前真实的 Φ（给观测 g[301] 用；和 PBRS 的 `growth_phi` 只在终局那一步不同）
    phi_now: f32,
    /// 上一步真实的 Φ（算 g[302] 的 ΔΦ 用；不参与 PBRS）
    prev_phi_true: f32,
    /// 上一步真实的 ΔΦ（观测 g[302]；可负）
    phi_delta: f32,
    /// 上一步每个小丑的 `(sort_id, 叠筹码, 叠倍率, 叠X倍率)`，用来给 token 写「它自己长了多少」
    prev_jokers: Vec<(u32, f32, f32, f32)>,
    /// [v3 · 优惠券跨盲注规划] 本底注的券（center id, 价格）——**在商店里见过之后**才记，
    /// 之后整底注都写进观测（券在底注内不换，买到才消失），支持「这次没钱 → 攒钱下次买」。
    known_voucher: Option<(CenterId, f32)>,

    rng_state: u64,
    step_count: u32,
    free_moves_used: u8,
    target_cancels_this_turn: u8,
    visited_orders: Vec<u64>,
    pending_target: Option<PendingTarget>,
    blinds_cleared: u32,
    /// [v3.3 · 历史统计] 本局累计的行为计数（写进 `g[467..479]`，零泄漏）。
    /// 新开一局 / restore 快照时清零 —— 和 `blinds_cleared` 一样属于「env 侧」的状态，
    /// 不在快照里（快照只带 Game）。
    hist: HistCtx,
    /// Previous step's victory flag, used so Endless Mode awards the Ante-8
    /// victory bonus exactly once instead of on every post-win decision.
    prev_won: bool,
}

/// 当前所有小丑的 `(sort_id, 叠筹码, 叠倍率, 叠X倍率)` 快照。
fn joker_parts_snapshot(game: &Game) -> Vec<(u32, f32, f32, f32)> {
    game.gs
        .areas
        .jokers()
        .iter()
        .take(12)
        .map(|c| {
            let (ch, mu, xm) = card_growth_parts(c);
            (c.sort_id, ch, mu, xm)
        })
        .collect()
}

impl SingleEnv {
    pub fn new(
        env_idx: usize,
        base_seed: u64,
        back_keys: Vec<CenterId>,
        stakes: Vec<u8>,
        max_steps: u32,
        max_free_moves: u8,
        reward_mode: RewardMode,
        zero_previews: bool,
        auto_reset: bool,
        endless: bool,
        growth_shaping: f32,
        score_margin_coef: f32,
    ) -> Self {
        let mut rng_state = base_seed
            .wrapping_add((env_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ 0xA076_1D64_78BD_642F;
        let back = back_keys[env_idx % back_keys.len()];
        let stake = stakes[env_idx % stakes.len()];
        let seed = random_balatro_seed(&mut rng_state);
        let game = Game::new_run(&RunSpec {
            back,
            stake,
            seed,
            challenge: None,
        })
        .expect("valid RunSpec");
        let scratch = game.clone();

        let mut env = SingleEnv {
            game,
            scratch,
            back_keys,
            stakes,
            max_steps,
            max_free_moves,
            reward_mode,
            zero_previews,
            auto_reset,
            endless,
            growth_shaping,
            score_margin_coef,
            growth_phi: 0.0,
            deck_base_cards: 0.0,
            phi_now: 0.0,
            prev_phi_true: 0.0,
            phi_delta: 0.0,
            prev_jokers: Vec::new(),
            known_voucher: None,
            rng_state,
            step_count: 0,
            free_moves_used: 0,
            target_cancels_this_turn: 0,
            visited_orders: Vec::with_capacity(16),
            pending_target: None,
            blinds_cleared: 0,
            hist: HistCtx::default(),
            prev_won: false,
        };
        env.deck_base_cards = total_playing_cards(&env.game);
        env.growth_phi = growth_phi(&env.game, env.deck_base_cards);
        env.phi_now = env.growth_phi;
        env.prev_phi_true = env.growth_phi;
        env.prev_jokers = joker_parts_snapshot(&env.game);
        env.clear_free_move_history();
        env
    }

    fn clear_free_move_history(&mut self) {
        self.free_moves_used = 0;
        self.target_cancels_this_turn = 0;
        self.visited_orders.clear();
        let j = self.game.gs.areas.ids(AreaId::Jokers);
        let h = self.game.gs.areas.ids(AreaId::Hand);
        self.visited_orders.push(order_hash(&j, &h));
    }

    fn record_current_order(&mut self) {
        let j = self.game.gs.areas.ids(AreaId::Jokers);
        let h = self.game.gs.areas.ids(AreaId::Hand);
        let hash = order_hash(&j, &h);
        if !self.visited_orders.contains(&hash) {
            self.visited_orders.push(hash);
        }
    }

    /// Reset to a freshly generated random seed (or explicit seed/back/stake).
    pub fn reset(
        &mut self,
        explicit_seed: Option<&str>,
        back_key: Option<&str>,
        stake: Option<u8>,
    ) {
        let back = back_key.and_then(center_by_key).unwrap_or_else(|| {
            let idx = (splitmix64(&mut self.rng_state) as usize) % self.back_keys.len();
            self.back_keys[idx]
        });
        let st = stake.unwrap_or_else(|| {
            let idx = (splitmix64(&mut self.rng_state) as usize) % self.stakes.len();
            self.stakes[idx]
        });
        let seed = explicit_seed
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| random_balatro_seed(&mut self.rng_state));

        self.game = Game::new_run(&RunSpec {
            back,
            stake: st,
            seed,
            challenge: None,
        })
        .expect("valid RunSpec");
        self.step_count = 0;
        self.pending_target = None;
        self.blinds_cleared = 0;
        // [v3.3] 历史统计跟着清零（新开一局 / restore 快照）
        self.hist = HistCtx::default();
        self.prev_won = false;
        self.deck_base_cards = total_playing_cards(&self.game);
        self.growth_phi = growth_phi(&self.game, self.deck_base_cards);
        self.phi_now = self.growth_phi;
        self.prev_phi_true = self.growth_phi;
        self.phi_delta = 0.0;
        self.prev_jokers = joker_parts_snapshot(&self.game);
        self.known_voucher = None;
        self.clear_free_move_history();
    }

    /// Serialize canonical JSON snapshot bytes for saved-state boss practice.
    pub fn snapshot_json(&self) -> String {
        self.game.snapshot().to_string()
    }

    /// Restore from canonical JSON snapshot, optionally resampling all hidden state (deck order + RNG).
    pub fn restore_snapshot(
        &mut self,
        json_str: &str,
        resample_seed: Option<u64>,
    ) -> Result<(), String> {
        let val: serde_json::Value =
            serde_json::from_str(json_str).map_err(|e| format!("invalid snapshot json: {e}"))?;
        let mut restored =
            Game::from_snapshot(&val).map_err(|e| format!("snapshot load error: {e}"))?;
        if let Some(seed_u64) = resample_seed {
            resample_hidden_state(&mut restored, seed_u64);
        }
        self.game = restored;
        self.step_count = 0;
        self.pending_target = None;
        self.blinds_cleared = 0;
        // [v3.3] 历史统计跟着清零（新开一局 / restore 快照）
        self.hist = HistCtx::default();
        self.prev_won = self.game.gs.won;
        self.deck_base_cards = total_playing_cards(&self.game);
        self.growth_phi = growth_phi(&self.game, self.deck_base_cards);
        self.phi_now = self.growth_phi;
        self.prev_phi_true = self.growth_phi;
        self.phi_delta = 0.0;
        self.prev_jokers = joker_parts_snapshot(&self.game);
        self.known_voucher = None;
        self.clear_free_move_history();
        Ok(())
    }

    /// Resample hidden state in place (unseen deck order + RNG streams) without altering public state.
    pub fn resample_hidden(&mut self, seed_u64: u64) {
        resample_hidden_state(&mut self.game, seed_u64);
    }

    fn forced_card_index(&self) -> Option<usize> {
        self.game
            .gs
            .areas
            .hand()
            .iter()
            .position(|c| c.ability.forced_selection)
    }

    /// True if this step belongs to the slow macro (between-blind) SMDP chain.
    pub fn is_macro_step(&self) -> bool {
        self.game.gs.phase != Phase::SelectingHand
    }

    fn target_select_view(&self) -> TargetSelectView {
        match self.pending_target {
            Some(pt) => TargetSelectView {
                active: true,
                selected_mask: pt.selected_mask,
                min_cards: pt.min_cards,
                max_cards: pt.max_cards,
                source_center: Some(pt.center),
            },
            None => TargetSelectView::default(),
        }
    }

    /// Extract selected hand indices from a bitmask in ascending slot order.
    fn mask_to_indices(mask: u32) -> Vec<usize> {
        let mut out = Vec::with_capacity(mask.count_ones() as usize);
        let mut m = mask;
        while m != 0 {
            let bit = m.trailing_zeros() as usize;
            out.push(bit);
            m &= m - 1;
        }
        out
    }

    /// Build the exact legality mask over `ACTION_DIM = 1377` (`0` = illegal, `1` = legal).
    pub fn write_action_mask(&self, mask: &mut [u8]) {
        debug_assert_eq!(mask.len(), ACTION_DIM);
        mask.fill(0);

        let gs = &self.game.gs;
        if gs.phase == Phase::GameOver {
            return;
        }

        // Sub-phase: selecting 1..=max_cards hand targets for a chosen Tarot/Spectral.
        // Monotonic (add-only): once selected, a card is masked out so toggling cannot loop.
        if let Some(pt) = self.pending_target {
            let hand_len = gs.areas.hand().len().min(MAX_HAND_TOKENS);
            let cur_count = pt.selected_mask.count_ones() as usize;
            let mut any_select_legal = false;

            if cur_count < pt.max_cards {
                for i in 0..hand_len {
                    let bit = 1u32 << i;
                    if (pt.selected_mask & bit) != 0 {
                        continue;
                    }
                    // If adding card `i` hits max_cards, ensure the resulting target set is usable
                    // (e.g. prevents Aura from selecting an already-editioned dead-end card).
                    if cur_count + 1 == pt.max_cards {
                        let next_sel = Self::mask_to_indices(pt.selected_mask | bit);
                        if !self
                            .game
                            .usable_with(pt.card_sort_id, &next_sel, pt.check_use)
                        {
                            continue;
                        }
                    }
                    mask[ACT_TARGET_CARD_START + i] = 1;
                    any_select_legal = true;
                }
            }

            if cur_count >= pt.min_cards && cur_count <= pt.max_cards {
                let sel = Self::mask_to_indices(pt.selected_mask);
                if self.game.usable_with(pt.card_sort_id, &sel, pt.check_use) {
                    mask[ACT_CONFIRM_TARGET] = 1;
                }
            }

            // Allow cancel only once per turn, or as an emergency fallback if no select or confirm is legal.
            let can_confirm = mask[ACT_CONFIRM_TARGET] != 0;
            if self.target_cancels_this_turn == 0 || (!can_confirm && !any_select_legal) {
                mask[ACT_CANCEL_TARGET] = 1;
            }
            return;
        }

        let can_free_move = self.free_moves_used < self.max_free_moves;
        let forced = self.forced_card_index();
        let forced_bit: u16 = match forced {
            Some(f) if f < HAND_WINDOW => 1u16 << f,
            _ => 0,
        };
        let forced_outside_window = forced.is_some_and(|f| f >= HAND_WINDOW);

        match gs.phase {
            Phase::BlindSelect => {
                mask[ACT_SELECT_BLIND] = 1;
                if matches!(
                    gs.blind_on_deck.unwrap_or(BlindSlot::Small),
                    BlindSlot::Small | BlindSlot::Big
                ) {
                    mask[ACT_SKIP_BLIND] = 1;
                }
                if self.game.boss_reroll_allowed() {
                    mask[ACT_REROLL_BOSS] = 1;
                }
            }
            Phase::SelectingHand => {
                let n_hand = gs.areas.hand().len();
                let n_win = n_hand.min(HAND_WINDOW);
                let subsets = &*SUBSETS;

                if n_win > 0 && !forced_outside_window {
                    let can_play = gs.current_round.hands_left > 0.0;
                    let can_discard = gs.current_round.discards_left > 0.0;
                    if can_play || can_discard {
                        for (s_idx, entry) in subsets.iter().enumerate() {
                            if usize::from(entry.max_idx) >= n_win {
                                continue;
                            }
                            if forced_bit != 0 && (entry.bitmask & forced_bit) == 0 {
                                continue;
                            }
                            if can_play {
                                mask[ACT_PLAY_START + s_idx] = 1;
                            }
                            if can_discard {
                                mask[ACT_DISCARD_START + s_idx] = 1;
                            }
                        }
                    }
                }

                if can_free_move && n_hand > 1 {
                    if !self.would_revisit_hand_sort(HandSort::Desc) {
                        mask[ACT_SORT_HAND_RANK] = 1;
                    }
                    if !self.would_revisit_hand_sort(HandSort::SuitDesc) {
                        mask[ACT_SORT_HAND_SUIT] = 1;
                    }
                    self.mark_hand_swaps(mask);
                } else if forced_outside_window && n_hand > 1 {
                    // Always allow swapping a forced card > index 9 back into the 10-card window.
                    self.mark_hand_swaps(mask);
                }
            }
            Phase::RoundEval => {
                mask[ACT_CASH_OUT] = 1;
            }
            Phase::Shop => {
                for act in self.game.legal_actions() {
                    match act {
                        Action::BuyCard(i) if i < MAX_SHOP_CARD_TOKENS => {
                            mask[ACT_BUY_SHOP_START + i] = 1;
                        }
                        Action::BuyAndUse { index: i, .. } if i < MAX_SHOP_CARD_TOKENS => {
                            mask[ACT_BUY_AND_USE_START + i] = 1;
                        }
                        Action::RedeemVoucher(i) if i < MAX_VOUCHER_TOKENS => {
                            mask[ACT_REDEEM_VOUCHER_START + i] = 1;
                        }
                        Action::OpenBooster(i) if i < MAX_BOOSTER_TOKENS => {
                            mask[ACT_OPEN_BOOSTER_START + i] = 1;
                        }
                        Action::Reroll => mask[ACT_REROLL_SHOP] = 1,
                        Action::NextRound => mask[ACT_NEXT_ROUND] = 1,
                        _ => {}
                    }
                }
            }
            Phase::PackOpening => {
                for act in self.game.legal_actions() {
                    match act {
                        Action::PickPackCard { index: i, .. } if i < MAX_PACK_TOKENS => {
                            mask[ACT_PICK_PACK_START + i] = 1;
                        }
                        Action::SkipPack => mask[ACT_SKIP_PACK] = 1,
                        _ => {}
                    }
                }
                if can_free_move && gs.areas.hand().len() > 1 {
                    self.mark_hand_swaps(mask);
                }
            }
            Phase::GameOver => {}
        }

        // Anytime actions: Sell Jokers, Sell Consumables, Use Consumables, Swap Jokers.
        for (i, j) in gs.areas.jokers().iter().take(MAX_JOKER_TOKENS).enumerate() {
            if jackdaw_core::legal::can_sell(j, AreaId::Jokers) {
                mask[ACT_SELL_JOKER_START + i] = 1;
            }
        }
        for (i, c) in gs
            .areas
            .consumables()
            .iter()
            .take(MAX_CONSUMABLE_TOKENS)
            .enumerate()
        {
            if jackdaw_core::legal::can_sell(c, AreaId::Consumables) {
                mask[ACT_SELL_CONSUMABLE_START + i] = 1;
            }
            if self.game.consumable_usable(c.sort_id, true) {
                mask[ACT_USE_CONSUMABLE_START + i] = 1;
            }
        }
        if can_free_move {
            self.mark_joker_swaps(mask);
        }
    }

    fn mark_joker_swaps(&self, mask: &mut [u8]) {
        let jokers = self.game.gs.areas.jokers();
        let n = jokers.len().min(MAX_JOKER_TOKENS);
        if n <= 1 {
            return;
        }
        let j_ids = self.game.gs.areas.ids(AreaId::Jokers);
        let h_ids = self.game.gs.areas.ids(AreaId::Hand);
        for i in 0..n - 1 {
            if jokers[i].pinned || jokers[i + 1].pinned {
                continue;
            }
            let mut next_j = j_ids.clone();
            next_j.swap(i, i + 1);
            let h = order_hash(&next_j, &h_ids);
            if !self.visited_orders.contains(&h) {
                mask[ACT_SWAP_JOKER_RIGHT_START + i] = 1;
            }
        }
    }

    fn mark_hand_swaps(&self, mask: &mut [u8]) {
        let hand = self.game.gs.areas.hand();
        let n = hand.len().min(MAX_HAND_TOKENS);
        if n <= 1 {
            return;
        }
        let j_ids = self.game.gs.areas.ids(AreaId::Jokers);
        let h_ids = self.game.gs.areas.ids(AreaId::Hand);
        for i in 0..n - 1 {
            let mut next_h = h_ids.clone();
            next_h.swap(i, i + 1);
            let h = order_hash(&j_ids, &next_h);
            if !self.visited_orders.contains(&h) {
                mask[ACT_SWAP_HAND_RIGHT_START + i] = 1;
            }
        }
    }

    fn would_revisit_hand_sort(&self, mode: HandSort) -> bool {
        let hand = self.game.gs.areas.hand();
        let mut keyed: Vec<(f64, u32)> = hand
            .iter()
            .map(|c| (c.get_nominal(mode == HandSort::SuitDesc), c.sort_id))
            .collect();
        // Descending nominal sort matching CardArea:sort.
        keyed.sort_by(|a, b| b.0.total_cmp(&a.0));
        let sorted_ids: Vec<u32> = keyed.into_iter().map(|(_, id)| id).collect();
        let j_ids = self.game.gs.areas.ids(AreaId::Jokers);
        let h = order_hash(&j_ids, &sorted_ids);
        self.visited_orders.contains(&h)
    }

    /// Encode full observation + play previews + action mask into caller buffers.
    pub fn write_state(
        &mut self,
        obs_out: &mut ObsOut<'_>,
        previews_out: &mut [f32],
        mask_out: &mut [u8],
    ) {
        let tview = self.target_select_view();
        let forced = self.forced_card_index();
        let skip_previews = self.zero_previews || self.pending_target.is_some();
        compute_play_previews(
            &self.game,
            &mut self.scratch,
            forced,
            skip_previews,
            self.deck_base_cards,
            previews_out,
        );
        // [v3] 「能不能一手清 / 这一手最多喂多少成长」的摘要要先算出来才能写进
        // global_feats[293..304]，所以 preview 必须在 encode_obs 之前算
        // （两者都只读 game，顺序无副作用）。
        let summary = summarize_play_previews(previews_out);
        // [v3 · 消耗品时机] 手里每张消耗品「现在用对当前手牌能变成什么」（复用同一个 scratch）
        // 选目标子阶段（pending_target）里「用消耗品」本身不合法，所以 usable 要一起关掉。
        let cons_preview = crate::preview::compute_consumable_previews(
            &self.game,
            &mut self.scratch,
            self.pending_target.is_none(),
        );
        // [v3 · 优惠券条件价值] 商店里 4 个券槽「买了这张券之后关键状态会怎么变」
        let voucher_preview = crate::preview::compute_voucher_previews(&self.game, &mut self.scratch);
        // [v3 · 优惠券跨盲注规划] 「本底注的券」只有**在商店里露过面之后**才写进观测：
        //   券在一个底注内不换（`current_round.voucher` 只在打完 Boss 后重掷），买到才消失。
        //   这样盲注打牌阶段也能看到「本底注是 Observatory、还差 $6、还剩 2 家店」，
        //   才能做「这次不花、攒钱下次商店买」的决定 —— 而不是只在商店那一步看见它。
        if self.game.gs.phase == Phase::Shop {
            let seen = self
                .game
                .gs
                .areas
                .shop_vouchers()
                .first()
                .map(|c| (c.center, c.cost as f32));
            if let Some(v) = seen {
                self.known_voucher = Some(v);
            }
        }
        if let Some((cid, _)) = self.known_voucher
            && self.game.gs.current_round.voucher != Some(cid)
        {
            self.known_voucher = None; // 已买走 / 换底注了
        }
        let growth = GrowthCtx {
            phi_now: self.phi_now,
            phi_delta: self.phi_delta,
            prev_jokers: &self.prev_jokers,
        };
        // [v3.1 · 顺序预览] 只在选牌阶段、且有位置敏感小丑时才算（其余情况全 0）：
        //   ① 从 previews 里找「分数最高的那个子集」；② 逐对相邻对调后真打一遍量 Δlog2(分数)。
        // 代价：11 + 15 次 clone+step（≈26/637 的 preview 成本），而且只在持这 4 张小丑时发生。
        let order_preview = {
            let mut op = crate::preview::OrderPreview::default();
            if !skip_previews
                && self.game.gs.phase == Phase::SelectingHand
                && self.game.gs.current_round.hands_left > 0.0
                && crate::preview::order_preview_relevant(&self.game)
            {
                let mut best_i = usize::MAX;
                let mut best_s = -1.0f32;
                for (i, row) in previews_out
                    .chunks_exact(crate::constants::D_PREVIEW)
                    .enumerate()
                {
                    if row[0] > best_s {
                        best_s = row[0];
                        best_i = i;
                    }
                }
                if best_i != usize::MAX && best_s > 0.0 {
                    let entry = &crate::constants::SUBSETS[best_i];
                    let best_cards: Vec<usize> = entry.cards[..usize::from(entry.len)]
                        .iter()
                        .map(|&c| usize::from(c))
                        .collect();
                    // 从 row[0] 反解回分数：row[0] = ln(1+score)/15
                    let cur_score = ((best_s * 15.0).exp() - 1.0) as f64;
                    crate::preview::compute_order_previews(
                        &self.game,
                        &mut self.scratch,
                        &best_cards,
                        cur_score,
                        &mut op,
                    );
                }
            }
            op
        };
        encode_obs(
            &self.game,
            tview,
            self.free_moves_used,
            self.max_free_moves,
            summary,
            growth,
            self.hist,
            &cons_preview,
            &voucher_preview,
            self.known_voucher,
            Some(&order_preview),
            obs_out,
        );
        // 这份快照给**下一步**算「每个小丑自己长了多少」用（token feats[32]/[33]）
        self.prev_jokers = joker_parts_snapshot(&self.game);
        self.write_action_mask(mask_out);
    }

    /// Enter `TargetSelect` if the consumable requires hand card targets, else return `None`.
    fn maybe_start_target_select(
        &mut self,
        kind: PendingKind,
        card_sort_id: u32,
        center: CenterId,
        check_use: bool,
    ) -> bool {
        let Some(min_cards) = self.game.selection_size(card_sort_id) else {
            return false;
        };
        let max_cards = if center.get().name == "Aura" {
            1
        } else {
            center
                .get()
                .config_num("max_highlighted")
                .map_or(min_cards, |v| v as usize)
        };
        let mut selected_mask = 0u32;
        if let Some(forced) = self.forced_card_index()
            && forced < MAX_HAND_TOKENS
        {
            selected_mask |= 1u32 << forced;
        }
        self.pending_target = Some(PendingTarget {
            kind,
            card_sort_id,
            center,
            check_use,
            min_cards,
            max_cards: max_cards.max(min_cards),
            selected_mask,
        });
        true
    }

    /// Execute one discrete action ID in `0..ACTION_DIM`.
    pub fn step(
        &mut self,
        action_id: usize,
        obs_out: &mut ObsOut<'_>,
        previews_out: &mut [f32],
        mask_out: &mut [u8],
    ) -> StepResult {
        self.step_count = self.step_count.saturating_add(1);
        let phase_before = self.game.gs.phase;
        let was_boss = self.game.gs.blind.as_ref().is_some_and(|b| b.boss);
        // [v3.3 · 历史统计] 本步之前的钱 / 小丑数：用来算「这一步花了多少 / 买卖了几张小丑」
        let dollars_before = self.game.gs.dollars;
        let jokers_before = self.game.gs.areas.jokers().len() as i32;
        let mut is_free_move = false;
        let mut refused = false;

        if let Some(mut pt) = self.pending_target {
            if (ACT_TARGET_CARD_START..ACT_TARGET_CARD_START + MAX_HAND_TOKENS).contains(&action_id)
            {
                let idx = action_id - ACT_TARGET_CARD_START;
                let bit = 1u32 << idx;
                let hand_len = self.game.gs.areas.hand().len().min(MAX_HAND_TOKENS);
                if idx < hand_len
                    && (pt.selected_mask & bit) == 0
                    && (pt.selected_mask.count_ones() as usize) < pt.max_cards
                {
                    pt.selected_mask |= bit;
                    self.pending_target = Some(pt);
                } else {
                    refused = true;
                }
            } else if action_id == ACT_CONFIRM_TARGET {
                let targets = Some(Self::mask_to_indices(pt.selected_mask));
                self.pending_target = None;
                let kind = pt.kind;
                let act = match kind {
                    PendingKind::UseConsumable(index) => Action::UseConsumable { index, targets },
                    PendingKind::BuyAndUse(index) => Action::BuyAndUse { index, targets },
                    PendingKind::PickPackCard(index) => Action::PickPackCard { index, targets },
                };
                if self.game.step(&act).is_err() {
                    refused = true;
                } else if matches!(
                    kind,
                    PendingKind::UseConsumable(_) | PendingKind::BuyAndUse(_)
                ) {
                    // [v3.3 · 历史统计] 需要选目标的消耗品：确认成功才算用掉一次
                    self.hist.cons_used = self.hist.cons_used.saturating_add(1);
                }
            } else if action_id == ACT_CANCEL_TARGET {
                self.pending_target = None;
                self.target_cancels_this_turn = self.target_cancels_this_turn.saturating_add(1);
                is_free_move = true;
            } else {
                refused = true;
            }
        } else {
            let core_action: Option<Action> = if action_id < ACT_DISCARD_START {
                let entry = SUBSETS[action_id - ACT_PLAY_START];
                let cards: Vec<usize> = entry.cards[..usize::from(entry.len)]
                    .iter()
                    .map(|&c| usize::from(c))
                    .collect();
                Some(Action::PlayHand(cards))
            } else if action_id < ACT_META_START {
                let entry = SUBSETS[action_id - ACT_DISCARD_START];
                let cards: Vec<usize> = entry.cards[..usize::from(entry.len)]
                    .iter()
                    .map(|&c| usize::from(c))
                    .collect();
                Some(Action::Discard(cards))
            } else if action_id == ACT_SELECT_BLIND {
                Some(Action::SelectBlind)
            } else if action_id == ACT_SKIP_BLIND {
                Some(Action::SkipBlind)
            } else if action_id == ACT_REROLL_BOSS {
                Some(Action::RerollBoss)
            } else if action_id == ACT_CASH_OUT {
                Some(Action::CashOut)
            } else if action_id == ACT_REROLL_SHOP {
                Some(Action::Reroll)
            } else if action_id == ACT_NEXT_ROUND {
                Some(Action::NextRound)
            } else if action_id == ACT_SKIP_PACK {
                Some(Action::SkipPack)
            } else if action_id == ACT_SORT_HAND_RANK {
                is_free_move = true;
                Some(Action::SortHand(HandSort::Desc))
            } else if action_id == ACT_SORT_HAND_SUIT {
                is_free_move = true;
                Some(Action::SortHand(HandSort::SuitDesc))
            } else if (ACT_BUY_SHOP_START..ACT_BUY_AND_USE_START).contains(&action_id) {
                Some(Action::BuyCard(action_id - ACT_BUY_SHOP_START))
            } else if (ACT_BUY_AND_USE_START..ACT_REDEEM_VOUCHER_START).contains(&action_id) {
                let idx = action_id - ACT_BUY_AND_USE_START;
                if let Some(c) = self.game.gs.areas.shop_jokers().get(idx).copied() {
                    if self.maybe_start_target_select(
                        PendingKind::BuyAndUse(idx),
                        c.sort_id,
                        c.center,
                        false,
                    ) {
                        None
                    } else {
                        Some(Action::BuyAndUse {
                            index: idx,
                            targets: None,
                        })
                    }
                } else {
                    refused = true;
                    None
                }
            } else if (ACT_REDEEM_VOUCHER_START..ACT_OPEN_BOOSTER_START).contains(&action_id) {
                Some(Action::RedeemVoucher(action_id - ACT_REDEEM_VOUCHER_START))
            } else if (ACT_OPEN_BOOSTER_START..ACT_PICK_PACK_START).contains(&action_id) {
                Some(Action::OpenBooster(action_id - ACT_OPEN_BOOSTER_START))
            } else if (ACT_PICK_PACK_START..ACT_SELL_JOKER_START).contains(&action_id) {
                let idx = action_id - ACT_PICK_PACK_START;
                if let Some(c) = self.game.gs.areas.pack_cards().get(idx).copied() {
                    if c.center().consumeable
                        && self.maybe_start_target_select(
                            PendingKind::PickPackCard(idx),
                            c.sort_id,
                            c.center,
                            true,
                        )
                    {
                        None
                    } else {
                        Some(Action::PickPackCard {
                            index: idx,
                            targets: None,
                        })
                    }
                } else {
                    refused = true;
                    None
                }
            } else if (ACT_SELL_JOKER_START..ACT_SELL_CONSUMABLE_START).contains(&action_id) {
                Some(Action::SellCard {
                    area: AreaId::Jokers,
                    index: action_id - ACT_SELL_JOKER_START,
                })
            } else if (ACT_SELL_CONSUMABLE_START..ACT_USE_CONSUMABLE_START).contains(&action_id) {
                Some(Action::SellCard {
                    area: AreaId::Consumables,
                    index: action_id - ACT_SELL_CONSUMABLE_START,
                })
            } else if (ACT_USE_CONSUMABLE_START..ACT_SWAP_JOKER_RIGHT_START).contains(&action_id) {
                let idx = action_id - ACT_USE_CONSUMABLE_START;
                if let Some(c) = self.game.gs.areas.consumables().get(idx).copied() {
                    if self.maybe_start_target_select(
                        PendingKind::UseConsumable(idx),
                        c.sort_id,
                        c.center,
                        true,
                    ) {
                        None
                    } else {
                        Some(Action::UseConsumable {
                            index: idx,
                            targets: None,
                        })
                    }
                } else {
                    refused = true;
                    None
                }
            } else if (ACT_SWAP_JOKER_RIGHT_START..ACT_SWAP_HAND_RIGHT_START).contains(&action_id) {
                is_free_move = true;
                Some(Action::SwapJokersRight(
                    action_id - ACT_SWAP_JOKER_RIGHT_START,
                ))
            } else if (ACT_SWAP_HAND_RIGHT_START..ACT_TARGET_CARD_START).contains(&action_id) {
                is_free_move = true;
                Some(Action::SwapHandRight(action_id - ACT_SWAP_HAND_RIGHT_START))
            } else {
                refused = true;
                None
            };

            if let Some(act) = core_action
                && self.game.step(&act).is_err()
            {
                refused = true;
            }
        }

        if is_free_move {
            self.free_moves_used = self.free_moves_used.saturating_add(1);
            self.record_current_order();
        } else if self.pending_target.is_none() {
            self.clear_free_move_history();
        }

        // Compute outcome-aligned reward.
        let won = self.game.gs.won;
        let won_this_step = won && !self.prev_won;
        let terminated = if self.endless {
            self.game.gs.phase == Phase::GameOver
        } else {
            won || self.game.gs.phase == Phase::GameOver
        };
        // [v3.3 · 历史统计] 本步的行为计数。动作类按 action_id 归类；
        // 「花了多少钱 / 买卖了几张小丑」用**状态差分**（这样塔罗、卡包、商店/重掷、
        // 卖牌、被毁掉的牌都自动算进去，不用逐条枚举）。
        if !refused {
            if action_id < ACT_DISCARD_START {
                self.hist.hands = self.hist.hands.saturating_add(1);
            } else if action_id < ACT_META_START {
                self.hist.discards = self.hist.discards.saturating_add(1);
            } else if action_id == ACT_SKIP_BLIND {
                self.hist.skipped = self.hist.skipped.saturating_add(1);
            } else if action_id == ACT_REROLL_BOSS {
                self.hist.boss_rerolls = self.hist.boss_rerolls.saturating_add(1);
            } else if action_id == ACT_REROLL_SHOP {
                self.hist.shop_rerolls = self.hist.shop_rerolls.saturating_add(1);
            } else if (ACT_OPEN_BOOSTER_START..ACT_PICK_PACK_START).contains(&action_id) {
                self.hist.packs = self.hist.packs.saturating_add(1);
            } else if (ACT_USE_CONSUMABLE_START..ACT_SWAP_JOKER_RIGHT_START).contains(&action_id) {
                // 不需要选目标的消耗品：直接记一次「用掉」
                self.hist.cons_used = self.hist.cons_used.saturating_add(1);
            }
            // 花钱：只在钱真的变少时累计（负数/退款不会拉低历史累计）
            let spent = dollars_before - self.game.gs.dollars;
            if spent > 0.0 {
                self.hist.money_spent += spent as f32;
            }
            let jokers_after = self.game.gs.areas.jokers().len() as i32;
            if jokers_after > jokers_before {
                self.hist.jokers_bought = self
                    .hist
                    .jokers_bought
                    .saturating_add((jokers_after - jokers_before) as u32);
            } else if jokers_after < jokers_before {
                self.hist.jokers_sold = self
                    .hist
                    .jokers_sold
                    .saturating_add((jokers_before - jokers_after) as u32);
            }
        }
        let blind_cleared = phase_before == Phase::SelectingHand
            && (self.game.gs.phase == Phase::RoundEval || (!self.endless && won));
        if blind_cleared {
            self.blinds_cleared = self.blinds_cleared.saturating_add(1);
            // 「本底注已清盲注数」：清一个 +1，清掉 Boss（要换底注了）归零
            self.hist.ante_cleared = self.hist.ante_cleared.saturating_add(1);
            if was_boss {
                self.hist.ante_cleared = 0;
            }
            self.hist.steps_since_clear = 0;
        } else {
            self.hist.steps_since_clear = self.hist.steps_since_clear.saturating_add(1);
        }

        let mut reward = 0.0f32;
        match self.reward_mode {
            RewardMode::Milestone | RewardMode::MilestoneAnte => {
                if is_free_move {
                    reward -= 0.001;
                }
                if blind_cleared {
                    reward += 0.10;
                    if was_boss {
                        reward += 0.15;
                        if self.reward_mode == RewardMode::MilestoneAnte {
                            // [v3] 过底注额外 +0.12（8 个底注 ⇒ 最多 +0.96，最大回报 7.6→8.56）
                            reward += 0.12;
                        }
                    }
                    // [v3.1 · 高分指引] 通关余量：清掉这关时分数打到目标的多少倍。
                    // margin=1（刚好过）→ 0；2× → 0.05；4× → 0.10（coef=0.05 时）。
                    if self.score_margin_coef != 0.0 {
                        let target = self
                            .game
                            .gs
                            .blind
                            .as_ref()
                            .map_or(1.0, |b| b.chips.max(1.0));
                        let margin = (self.game.gs.chips / target).max(1.0);
                        // [v3.1 修订] clamp 2.0 → **1.0**（最多算到 2× 目标）：
                        // HL-Gauss 的值域是 [-0.5, 9.0]，装不下被余量项抬到 12.6 的回报
                        // （`hl_gauss_probs` 会 clamp 目标）。把每关的余量奖励摁到 ≤ coef，
                        // 整局最多 +24·coef（coef 0.02 ⇒ +0.48），总回报回到 9.x 量级。
                        let term = (margin.log2()).clamp(0.0, 1.0) as f32;
                        reward += self.score_margin_coef * term;
                    }
                }
                if won_this_step {
                    reward += 4.0;
                } else if terminated {
                    let target = self
                        .game
                        .gs
                        .blind
                        .as_ref()
                        .map_or(1.0, |b| b.chips.max(1.0));
                    let progress = (self.game.gs.chips / target).clamp(0.0, 0.99) as f32;
                    reward += 0.02 * progress;
                }
            }
            RewardMode::WinOnly => {
                if won_this_step {
                    reward += 1.0;
                }
            }
        }
        self.prev_won = won;

        let truncated = !terminated && (refused || self.step_count >= self.max_steps);

        // [v3 · 小丑成长势能整形] PBRS：r += k·(Φ(s') − Φ(s))。
        // 终局/截断那一步把 Φ(s') 记为 0，于是整局 Σ shaping = −Φ(s_0) = 0 ⇒
        // **策略不变**（Ng, Harada, Russell 1999），只是把「叠小丑」的收益挪到当步，
        // 让「留手先出弱牌养成长型小丑」这件事能拿到即时梯度。
        // Φ 同时写进观测（g[301]/g[302]），所以策略能直接把「刚才那手喂了多少成长」对上。
        {
            let phi_true = growth_phi(&self.game, self.deck_base_cards);
            self.phi_delta = phi_true - self.prev_phi_true;
            self.prev_phi_true = phi_true;
            self.phi_now = phi_true;
            let phi_for_shaping = if terminated || truncated { 0.0 } else { phi_true };
            if self.growth_shaping != 0.0 {
                reward += self.growth_shaping * (phi_for_shaping - self.growth_phi);
            }
            self.growth_phi = phi_for_shaping;
        }

        let ep_ante = self.game.gs.round_resets.ante as f32;
        let ep_rounds = self.blinds_cleared as f32;

        if (terminated || truncated) && self.auto_reset {
            self.reset(None, None, None);
        }

        self.write_state(obs_out, previews_out, mask_out);

        StepResult {
            reward,
            terminated,
            truncated,
            ep_won: won,
            ep_ante,
            ep_rounds,
        }
    }
}

/// Resample all hidden state (unseen draw-pile order + PRNG seed/streams) without changing any public state.
///
/// Guarantees: `encode_obs(before) == encode_obs(after)` byte-for-byte
pub fn resample_hidden_state(game: &mut Game, seed_u64: u64) {
    let mut rng_state = seed_u64 ^ 0xD1B5_4A32_D192_ED03;

    // 1) Shuffle the unseen draw pile via Fisher-Yates permutation on AreaId::Deck.
    let n = game.gs.areas.deck().len();
    if n > 1 {
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (splitmix64(&mut rng_state) as usize) % (i + 1);
            order.swap(i, j);
        }
        game.gs.areas.reorder(AreaId::Deck, &order);
    }

    // 2) Replace the PRNG with a fresh seed (keeping roll_bound untouched).
    let old_bound = game.roll_bound();
    let fresh_seed = random_balatro_seed(&mut rng_state);
    game.gs.rng = Rng::new(&fresh_seed);
    game.set_roll_bound(old_bound);
}
