//! Fixed semantic layout constants, canonical 637-subset tables, and static center content table.

use std::sync::LazyLock;

use jackdaw_data::{CENTERS, CenterSet, Value};

/// Maximum hand cards directly addressable by the single-step subset head.
/// Hands larger than 10 cards can still reorder via SwapHandRight to bring cards into the window.
pub const HAND_WINDOW: usize = 10;

/// C(10,1) + C(10,2) + C(10,3) + C(10,4) + C(10,5) = 10 + 45 + 120 + 210 + 252 = 637.
pub const NUM_SUBSETS: usize = 637;

/// Per-subset play preview feature width.
/// [v3 2026-12] 16 -> 18: 追加 [16] 这一手能喂多少小丑成长（ΔΦ/2）、[17] 喂了几个小丑。
pub const D_PREVIEW: usize = 18;

/// Global observation vector width.
/// [v2 2026-12] 272 -> 279: 末尾追加 7 维「盲注前瞻特征」（当前底注 3 盲注目标分 +
/// 下一底注 3 盲注目标分 + 目标分增长比，见 obs.rs [272..279]）。
/// [v3 2026-12] 279 -> 281: 末尾再追加 2 维「金钱规划特征」（cashout 利息、超过利息封顶的闲置现金）。
/// [v3 2026-12] 281 -> 284: 再追加 3 维「消耗品类别计数」（星球 / 塔罗 / 幻灵 各几张）。
/// [v3 2026-12] 284 -> 293: 再追加 9 维「当前手牌能组出的牌型」（对子/双对/三条/顺子/同花/
/// 葫芦/四条/同花顺/五条）。
/// [v3 2026-12] 293 -> 301: 再追加 8 维「斩杀/留手 + 凑牌距离 + 小丑成长总览」：
///   [293] 最优候选手得分/剩余需求  [294] 能否一手清  [295] 最少还要几手 / 现在剩几手
///   [296] 最多同花色几张/5  [297] 最长连续点数/5
///   [298] Σ小丑叠筹码(对数)  [299] Σ小丑叠倍率(对数)  [300] DNA 首手可触发
/// [v3 2026-12] 301 -> 304: 再追加 3 维「小丑成长势」：
///   [301] Φ_now/10（叠筹码+叠倍率+叠X倍率+牌堆多出来的牌）  [302] 上一步 ΔΦ（= PBRS shaping 项）
///   [303] 本手最好候选能带来的 ΔΦ/2
/// [v3 2026-12] 304 -> 312: 再追加 8 维「贴纸(永恒/易腐/租赁) + 毁牌型小丑的组合」：
///   [304] 永恒小丑数  [305] 易腐数  [306] 租赁数  [307] 易腐最少剩余回合/5
///   [308] 非永恒(可牺牲)小丑数  [309] 持有 Madness  [310] Madness 且无可毁小丑(纯赚)
///   [311] Ceremonial Dagger 安全(右边是永恒/空位)
/// [v3 2026-12] 342 -> 390: 再追加 48 维「优惠券买下去会发生什么」(4槽×12)
/// [v3 2026-12] 390 -> 426: 再追加 36 维「本底注的券：one-hot(32) + 价格 + 差额 + 买得起 + 还剩几家店」
/// [v3 2026-12] 312 -> 342: 再追加 30 维「消耗品效果预览」= 6 个消耗品槽 × 5：
///   [0] 现在能不能用 [1] 要不要选目标 [2] 用后手牌最强牌型档位/9 [3] 用后能否同花 [4] 用后能否顺子
/// [v3.1 2026-12] 426 -> 441: 再追加 15 维「Boss 规则上限 + 改判定小丑可见性」：
///   [426] 手数上限比(round_resets.hands/起始)  [427] 弃牌上限比  [428] 手牌上限比
///   [429] 手里被 debuff 的牌占比
///   [430..433] 持有 smeared / four_fingers / shortcut（判定规则状态）
///   [433..439] 6 个商店卡槽「这件东西会改手牌判定规则」flag
///   [439] 牌组最大单花色占比−0.25  [440] 最大同色(红/黑)占比−0.5（都是「比均匀分配多多少」）
/// [v3.1 2026-12] 441 -> 467: 再追加 26 维「顺序预览」（引擎差分，只在持有位置敏感小丑时非零）：
///   [441..452] 相邻小丑对调 i↔i+1 后「最优那一手」的 Δlog2(分数)，clamp ±1（11 槽）
///   [452..467] 相邻手牌对调 i↔i+1 后（打同一批牌）的 Δlog2(分数)（15 槽）
/// [v3.3 2026-12] 467 -> 479: 再追加 12 维「**本局历史统计**」（快照里推不出来的行为计数）：
///   [467] 出牌总次数/32        [468] 弃牌总次数/16
///   [469] 累计花掉的钱/150     [470] 买过的小丑数/12
///   [471] 卖掉(或失去)的小丑数/8 [472] 用掉消耗品数/12
///   [473] 重掷商店次数/12       [474] 跳盲注次数/6
///   [475] 开卡包次数/6          [476] 本底注已清盲注数/3
///   [477] 重掷 Boss 次数/3      [478] 距上次清盲注的步数/64
/// ⚠️ 改 D_GLOBAL 会让所有旧 checkpoint 的 `global_proj` 输入宽度对不上
///    （`load_state_dict_compat` 会补零列，但**必须重训**才用得上这些新特征）。
pub const HIST_START: usize = 467;
pub const D_HIST: usize = 12;
pub const D_GLOBAL: usize = HIST_START + D_HIST;

/// [v2 2026-12] 特权向量宽度（只给 value / aux 头，训练时用；策略头永远看不到）。
/// [v3] 8 → 16 张牌堆顶牌，并加上真·隐藏信息（本底注星球标签会升级哪三手牌 + 牌堆底张数）：
///   16×5 + 牌堆大小 + 弃牌堆大小 + 3 个 orbital choice + 牌堆底张数 = 86
pub const PRIV_TOP_CARDS: usize = 16;
pub const PRIV_CARD_FEATS: usize = 5;
pub const PRIV_DIM: usize = PRIV_TOP_CARDS * PRIV_CARD_FEATS + 2 + 4;

/// Per-entity dynamic feature width.
/// [v3 2026-12] 32 -> 34: 追加 [32] 上一步这个小丑自己叠了多少筹码（对数）、
/// [33] 上一步这个小丑自己叠了多少倍率+X倍率（对数）。
pub const D_TOKEN: usize = 34;

/// Static content-table descriptor width per center ID (AlphaDefect content table).
pub const D_CONTENT: usize = 32;

/// Number of Balatro center catalog entries (plus 1 for pad/unknown at index 0).
pub const NUM_CENTERS: usize = CENTERS.len();
pub const CONTENT_ROWS: usize = NUM_CENTERS + 1;

// Fixed token zone slices inside MAX_TOKENS = 54.
pub const MAX_HAND_TOKENS: usize = 16;
pub const MAX_JOKER_TOKENS: usize = 12;
pub const MAX_CONSUMABLE_TOKENS: usize = 6;
pub const MAX_SHOP_CARD_TOKENS: usize = 6;
pub const MAX_VOUCHER_TOKENS: usize = 4;
pub const MAX_BOOSTER_TOKENS: usize = 4;
pub const MAX_PACK_TOKENS: usize = 6;

pub const TOK_HAND_START: usize = 0;
pub const TOK_JOKER_START: usize = TOK_HAND_START + MAX_HAND_TOKENS; // 16
pub const TOK_CONSUMABLE_START: usize = TOK_JOKER_START + MAX_JOKER_TOKENS; // 28
pub const TOK_SHOP_CARD_START: usize = TOK_CONSUMABLE_START + MAX_CONSUMABLE_TOKENS; // 34
pub const TOK_VOUCHER_START: usize = TOK_SHOP_CARD_START + MAX_SHOP_CARD_TOKENS; // 40
pub const TOK_BOOSTER_START: usize = TOK_VOUCHER_START + MAX_VOUCHER_TOKENS; // 44
pub const TOK_PACK_START: usize = TOK_BOOSTER_START + MAX_BOOSTER_TOKENS; // 48
pub const MAX_TOKENS: usize = TOK_PACK_START + MAX_PACK_TOKENS; // 54

// Token kind IDs.
pub const KIND_PAD: i16 = 0;
pub const KIND_HAND: i16 = 1;
pub const KIND_JOKER: i16 = 2;
pub const KIND_CONSUMABLE: i16 = 3;
pub const KIND_SHOP_CARD: i16 = 4;
pub const KIND_VOUCHER: i16 = 5;
pub const KIND_BOOSTER: i16 = 6;
pub const KIND_PACK_CARD: i16 = 7;

// Fixed semantic action space offsets (total = 1377).
pub const ACT_PLAY_START: usize = 0;
pub const ACT_DISCARD_START: usize = ACT_PLAY_START + NUM_SUBSETS; // 637

// Global / meta actions (9).
pub const ACT_META_START: usize = ACT_DISCARD_START + NUM_SUBSETS; // 1274
pub const ACT_SELECT_BLIND: usize = ACT_META_START; // 1274
pub const ACT_SKIP_BLIND: usize = ACT_META_START + 1; // 1275
pub const ACT_REROLL_BOSS: usize = ACT_META_START + 2; // 1276
pub const ACT_CASH_OUT: usize = ACT_META_START + 3; // 1277
pub const ACT_REROLL_SHOP: usize = ACT_META_START + 4; // 1278
pub const ACT_NEXT_ROUND: usize = ACT_META_START + 5; // 1279
pub const ACT_SKIP_PACK: usize = ACT_META_START + 6; // 1280
pub const ACT_SORT_HAND_RANK: usize = ACT_META_START + 7; // 1281
pub const ACT_SORT_HAND_SUIT: usize = ACT_META_START + 8; // 1282

// Shop / pack / inventory entity-targeted actions (50).
pub const ACT_BUY_SHOP_START: usize = ACT_META_START + 9; // 1283 (+6)
pub const ACT_BUY_AND_USE_START: usize = ACT_BUY_SHOP_START + MAX_SHOP_CARD_TOKENS; // 1289 (+6)
pub const ACT_REDEEM_VOUCHER_START: usize = ACT_BUY_AND_USE_START + MAX_SHOP_CARD_TOKENS; // 1295 (+4)
pub const ACT_OPEN_BOOSTER_START: usize = ACT_REDEEM_VOUCHER_START + MAX_VOUCHER_TOKENS; // 1299 (+4)
pub const ACT_PICK_PACK_START: usize = ACT_OPEN_BOOSTER_START + MAX_BOOSTER_TOKENS; // 1303 (+6)
pub const ACT_SELL_JOKER_START: usize = ACT_PICK_PACK_START + MAX_PACK_TOKENS; // 1309 (+12)
pub const ACT_SELL_CONSUMABLE_START: usize = ACT_SELL_JOKER_START + MAX_JOKER_TOKENS; // 1321 (+6)
pub const ACT_USE_CONSUMABLE_START: usize = ACT_SELL_CONSUMABLE_START + MAX_CONSUMABLE_TOKENS; // 1327 (+6)

// Pure-RL learned ordering actions (26): adjacent swaps cover all permutations.
pub const ACT_SWAP_JOKER_RIGHT_START: usize = ACT_USE_CONSUMABLE_START + MAX_CONSUMABLE_TOKENS; // 1333 (+11)
pub const ACT_SWAP_HAND_RIGHT_START: usize = ACT_SWAP_JOKER_RIGHT_START + (MAX_JOKER_TOKENS - 1); // 1344 (+15)

// Consumable / pack card-targeting sub-phase (18).
pub const ACT_TARGET_CARD_START: usize = ACT_SWAP_HAND_RIGHT_START + (MAX_HAND_TOKENS - 1); // 1359 (+16)
pub const ACT_CONFIRM_TARGET: usize = ACT_TARGET_CARD_START + MAX_HAND_TOKENS; // 1375
pub const ACT_CANCEL_TARGET: usize = ACT_CONFIRM_TARGET + 1; // 1376

pub const ACTION_DIM: usize = ACT_CANCEL_TARGET + 1; // 1377

const _: () = assert!(MAX_TOKENS == 54);
const _: () = assert!(ACTION_DIM == 1377);

/// One canonical 1..=5 card subset within `0..HAND_WINDOW`.
#[derive(Clone, Copy, Debug)]
pub struct SubsetEntry {
    pub cards: [u8; 5],
    pub len: u8,
    pub bitmask: u16,
    pub max_idx: u8,
}

/// Canonical table of all 637 subsets of `0..10` of size `1..=5`, ordered by size then lexicographically.
pub static SUBSETS: LazyLock<[SubsetEntry; NUM_SUBSETS]> = LazyLock::new(|| {
    let mut out = Vec::with_capacity(NUM_SUBSETS);
    for k in 1..=5usize {
        let mut idx = [0usize; 5];
        for (j, slot) in idx.iter_mut().take(k).enumerate() {
            *slot = j;
        }
        loop {
            let mut cards = [0u8; 5];
            let mut mask = 0u16;
            for j in 0..k {
                let c = idx[j] as u8;
                cards[j] = c;
                mask |= 1u16 << c;
            }
            out.push(SubsetEntry {
                cards,
                len: k as u8,
                bitmask: mask,
                max_idx: idx[k - 1] as u8,
            });
            let mut i = k;
            while i > 0 && idx[i - 1] == i - 1 + HAND_WINDOW - k {
                i -= 1;
            }
            if i == 0 {
                break;
            }
            idx[i - 1] += 1;
            for j in i..k {
                idx[j] = idx[j - 1] + 1;
            }
        }
    }
    assert_eq!(out.len(), NUM_SUBSETS);
    out.try_into().expect("exact 637 subsets")
});

/// Static content table `[CONTENT_ROWS, D_CONTENT]` built once from `jackdaw_data::CENTERS`.
/// Row 0 is all zeros (padding / face-down / unknown). Row `center_id.0 + 1` describes `CENTERS[center_id.0]`.
pub static CONTENT_TABLE: LazyLock<Vec<f32>> = LazyLock::new(|| {
    let mut table = vec![0.0f32; CONTENT_ROWS * D_CONTENT];
    for (idx, c) in CENTERS.iter().enumerate() {
        let row = &mut table[(idx + 1) * D_CONTENT..(idx + 2) * D_CONTENT];
        // [0..10]: CenterSet one-hot (Joker..Default).
        let set_i = match c.set {
            CenterSet::Joker => Some(0),
            CenterSet::Tarot => Some(1),
            CenterSet::Planet => Some(2),
            CenterSet::Spectral => Some(3),
            CenterSet::Voucher => Some(4),
            CenterSet::Booster => Some(5),
            CenterSet::Enhanced => Some(6),
            CenterSet::Edition => Some(7),
            CenterSet::Back => Some(8),
            CenterSet::Default => Some(9),
            CenterSet::None => None,
        };
        if let Some(si) = set_i {
            row[si] = 1.0;
        }
        // [10..18]: Core metadata flags & cost/rarity.
        row[10] = (c.cost.unwrap_or(0.0) as f32) / 10.0;
        row[11] = (c.rarity.unwrap_or(0) as f32) / 4.0;
        row[12] = if c.consumeable { 1.0 } else { 0.0 };
        row[13] = if c.blueprint_compat { 1.0 } else { 0.0 };
        row[14] = if c.eternal_compat { 1.0 } else { 0.0 };
        row[15] = if c.perishable_compat { 1.0 } else { 0.0 };
        row[16] = if c.config("hand_type").is_some() {
            1.0
        } else {
            0.0
        };
        row[17] = if c.config("suit_conv").is_some() || c.config("mod_conv").is_some() {
            1.0
        } else {
            0.0
        };
        // [18..28]: Static numeric config attributes (symlog / scaled).
        let cfg = |k: &str| c.config_num(k).unwrap_or(0.0) as f32;
        row[18] = symlog(cfg("mult"));
        row[19] = symlog(cfg("t_mult"));
        row[20] = symlog(cfg("t_chips"));
        row[21] = symlog(
            cfg("Xmult")
                - if c.config_num("Xmult").is_some() {
                    1.0
                } else {
                    0.0
                },
        );
        row[22] = symlog(cfg("chips") + cfg("bonus"));
        row[23] = cfg("h_size") / 4.0;
        row[24] = cfg("d_size") / 4.0;
        row[25] = cfg("max_highlighted") / 5.0;
        row[26] = cfg("min_highlighted") / 5.0;
        row[27] = match c.config("extra") {
            Some(Value::Num(x)) => symlog(*x as f32),
            Some(Value::Table(entries)) => {
                let sum: f64 = entries.iter().filter_map(|(_, v)| v.as_num()).sum();
                symlog(sum as f32)
            }
            _ => 0.0,
        };
        // [28..32]: Booster kind / effect signature flags.
        row[28] = match c.kind {
            Some("Arcana") => 0.2,
            Some("Celestial") => 0.4,
            Some("Spectral") => 0.6,
            Some("Standard") => 0.8,
            Some("Buffoon") => 1.0,
            _ => 0.0,
        };
        row[29] = cfg("choose") / 2.0;
        row[30] = if c.enhancement_gate.is_some() {
            1.0
        } else {
            0.0
        };
        row[31] = if c.config_num("odds").is_some() {
            1.0
        } else {
            0.0
        };
    }
    table
});

#[inline]
pub fn symlog(x: f32) -> f32 {
    x.signum() * (1.0 + x.abs()).ln()
}
