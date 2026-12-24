//! PyO3 native extension `prnt._fast`:
//! Zero-copy parallel Rust vectorized Balatro environment for AlphaDefect-style RL.

// PyO3 entry points and the per-card encoder take many buffers/fields by design.
#![allow(clippy::too_many_arguments)]

mod constants;
mod env;
mod obs;
mod preview;

use jackdaw_data::center_by_key;
use mimalloc::MiMalloc;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::constants::{
    ACTION_DIM, CONTENT_ROWS, CONTENT_TABLE, D_CONTENT, D_GLOBAL, D_PREVIEW, D_TOKEN, HAND_WINDOW,
    MAX_TOKENS, NUM_SUBSETS, PRIV_DIM, SUBSETS,
};
use crate::env::{RewardMode, SingleEnv};
use crate::obs::ObsOut;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

/// Validate a contiguous 1D/ND writable PyBuffer and return its raw mutable slice.
/// SAFETY: Caller must guarantee no aliasing buffers and that `buf` stays alive across the call.
unsafe fn buf_as_mut_slice<'a, T: pyo3::buffer::Element>(
    buf: &PyBuffer<T>,
    expected_len: usize,
    name: &str,
) -> PyResult<&'a mut [T]> {
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be C-contiguous"
        )));
    }
    if buf.readonly() {
        return Err(PyValueError::new_err(format!("{name} must be writable")));
    }
    if buf.item_count() != expected_len {
        return Err(PyValueError::new_err(format!(
            "{name} expected {expected_len} elements, got {}",
            buf.item_count()
        )));
    }
    let ptr = buf.buf_ptr() as *mut T;
    Ok(unsafe { std::slice::from_raw_parts_mut(ptr, expected_len) })
}

unsafe fn buf_as_slice<'a, T: pyo3::buffer::Element>(
    buf: &PyBuffer<T>,
    expected_len: usize,
    name: &str,
) -> PyResult<&'a [T]> {
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be C-contiguous"
        )));
    }
    if buf.item_count() != expected_len {
        return Err(PyValueError::new_err(format!(
            "{name} expected {expected_len} elements, got {}",
            buf.item_count()
        )));
    }
    let ptr = buf.buf_ptr() as *const T;
    Ok(unsafe { std::slice::from_raw_parts(ptr, expected_len) })
}

/// Raw sendable wrapper for writing disjoint per-env slices across Rayon threads.
#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline]
    unsafe fn add(self, offset: usize) -> *mut T {
        unsafe { self.0.add(offset) }
    }
}

#[derive(Clone, Copy)]
struct SendConstPtr<T>(*const T);
unsafe impl<T> Send for SendConstPtr<T> {}
unsafe impl<T> Sync for SendConstPtr<T> {}
impl<T> SendConstPtr<T> {
    #[inline]
    unsafe fn add(self, offset: usize) -> *const T {
        unsafe { self.0.add(offset) }
    }
}

#[pyclass]
pub struct FastVecEnv {
    envs: Vec<SingleEnv>,
    pool: rayon::ThreadPool,
    num_envs: usize,
    num_threads: usize,
}

#[pymethods]
impl FastVecEnv {
    #[new]
    #[pyo3(signature = (
        num_envs,
        *,
        back_keys = None,
        stakes = None,
        seed = 0,
        num_threads = 4,
        max_steps = 2500,
        max_free_moves = 6,
        reward_mode = "milestone",
        zero_previews = false,
        auto_reset = true,
        endless = false,
        growth_shaping = 0.0,
        score_margin_coef = 0.0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_envs: usize,
        back_keys: Option<Vec<String>>,
        stakes: Option<Vec<u8>>,
        seed: u64,
        num_threads: usize,
        max_steps: u32,
        max_free_moves: u8,
        reward_mode: &str,
        zero_previews: bool,
        auto_reset: bool,
        endless: bool,
        growth_shaping: f32,
        score_margin_coef: f32,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        let backs: Vec<jackdaw_data::CenterId> = match back_keys {
            Some(keys) if !keys.is_empty() => keys
                .iter()
                .map(|k| {
                    center_by_key(k)
                        .ok_or_else(|| PyValueError::new_err(format!("unknown back key {k:?}")))
                })
                .collect::<PyResult<Vec<_>>>()?,
            _ => vec![center_by_key("b_red").expect("b_red")],
        };
        let stakes = match stakes {
            Some(s) if !s.is_empty() => s,
            _ => vec![1],
        };
        let rmode = match reward_mode {
            "milestone" => RewardMode::Milestone,
            "milestone_ante" => RewardMode::MilestoneAnte,
            "win_only" => RewardMode::WinOnly,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown reward_mode {other:?} (expected 'milestone' / 'milestone_ante' / 'win_only')"
                )));
            }
        };
        let threads = num_threads.max(1);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("balatro-fast-{i}"))
            .build()
            .map_err(|e| PyValueError::new_err(format!("thread pool init failed: {e}")))?;

        let envs = pool.install(|| {
            (0..num_envs)
                .into_par_iter()
                .map(|i| {
                    SingleEnv::new(
                        i,
                        seed,
                        backs.clone(),
                        stakes.clone(),
                        max_steps,
                        max_free_moves,
                        rmode,
                        zero_previews,
                        auto_reset,
                        endless,
                        growth_shaping,
                        score_margin_coef,
                    )
                })
                .collect()
        });

        Ok(FastVecEnv {
            envs,
            pool,
            num_envs,
            num_threads: threads,
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.num_envs
    }

    #[getter]
    fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Toggle score previews on/off (for exact A/B ablations on the same model).
    fn set_zero_previews(&mut self, zero: bool) {
        for e in &mut self.envs {
            e.zero_previews = zero;
        }
    }

    /// Switch reward mode live (`"milestone"` or `"win_only"`) for late-stage annealing.
    fn set_reward_mode(&mut self, mode: &str) -> PyResult<()> {
        let rmode = match mode {
            "milestone" => RewardMode::Milestone,
            "milestone_ante" => RewardMode::MilestoneAnte,
            "win_only" => RewardMode::WinOnly,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown reward_mode {other:?}"
                )));
            }
        };
        for e in &mut self.envs {
            e.reward_mode = rmode;
        }
        Ok(())
    }

    /// Reset all envs (optionally with explicit per-env seed strings) and write initial observations
    /// directly into caller-allocated NumPy buffers with the GIL released.
    #[pyo3(signature = (
        global_buf,
        tok_valid_buf,
        tok_kind_buf,
        tok_center_buf,
        tok_slot_buf,
        tok_feats_buf,
        previews_buf,
        mask_buf,
        is_macro_buf,
        priv_buf,
        seeds = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn reset_into(
        &mut self,
        py: Python<'_>,
        global_buf: PyBuffer<f32>,
        tok_valid_buf: PyBuffer<u8>,
        tok_kind_buf: PyBuffer<i16>,
        tok_center_buf: PyBuffer<i16>,
        tok_slot_buf: PyBuffer<i16>,
        tok_feats_buf: PyBuffer<f32>,
        previews_buf: PyBuffer<f32>,
        mask_buf: PyBuffer<u8>,
        is_macro_buf: PyBuffer<u8>,
        priv_buf: PyBuffer<f32>,
        seeds: Option<Vec<String>>,
    ) -> PyResult<()> {
        let n = self.num_envs;
        if let Some(ref s) = seeds
            && s.len() != n
        {
            return Err(PyValueError::new_err(format!(
                "seeds length {} != num_envs {n}",
                s.len()
            )));
        }

        // Validate all buffers while holding the GIL.
        let p_global =
            SendPtr(unsafe { buf_as_mut_slice(&global_buf, n * D_GLOBAL, "global") }?.as_mut_ptr());
        let p_valid = SendPtr(
            unsafe { buf_as_mut_slice(&tok_valid_buf, n * MAX_TOKENS, "tok_valid") }?.as_mut_ptr(),
        );
        let p_kind = SendPtr(
            unsafe { buf_as_mut_slice(&tok_kind_buf, n * MAX_TOKENS, "tok_kind") }?.as_mut_ptr(),
        );
        let p_center = SendPtr(
            unsafe { buf_as_mut_slice(&tok_center_buf, n * MAX_TOKENS, "tok_center") }?
                .as_mut_ptr(),
        );
        let p_slot = SendPtr(
            unsafe { buf_as_mut_slice(&tok_slot_buf, n * MAX_TOKENS, "tok_slot") }?.as_mut_ptr(),
        );
        let p_feats = SendPtr(
            unsafe { buf_as_mut_slice(&tok_feats_buf, n * MAX_TOKENS * D_TOKEN, "tok_feats") }?
                .as_mut_ptr(),
        );
        let p_prev = SendPtr(
            unsafe { buf_as_mut_slice(&previews_buf, n * NUM_SUBSETS * D_PREVIEW, "previews") }?
                .as_mut_ptr(),
        );
        let p_mask = SendPtr(
            unsafe { buf_as_mut_slice(&mask_buf, n * ACTION_DIM, "action_mask") }?.as_mut_ptr(),
        );
        let p_macro =
            SendPtr(unsafe { buf_as_mut_slice(&is_macro_buf, n, "is_macro") }?.as_mut_ptr());
        let p_priv =
            SendPtr(unsafe { buf_as_mut_slice(&priv_buf, n * PRIV_DIM, "priv") }?.as_mut_ptr());

        py.allow_threads(|| {
            let seeds_ref = seeds.as_deref();
            self.pool.install(|| {
                self.envs.par_iter_mut().enumerate().for_each(|(i, env)| {
                    let s = seeds_ref.map(|v| v[i].as_str());
                    env.reset(s, None, None);
                    // SAFETY: each worker i writes strictly to its own disjoint row i.
                    unsafe {
                        let mut obs_out = ObsOut {
                            global: std::slice::from_raw_parts_mut(
                                p_global.add(i * D_GLOBAL),
                                D_GLOBAL,
                            ),
                            tok_valid: std::slice::from_raw_parts_mut(
                                p_valid.add(i * MAX_TOKENS),
                                MAX_TOKENS,
                            ),
                            tok_kind: std::slice::from_raw_parts_mut(
                                p_kind.add(i * MAX_TOKENS),
                                MAX_TOKENS,
                            ),
                            tok_center: std::slice::from_raw_parts_mut(
                                p_center.add(i * MAX_TOKENS),
                                MAX_TOKENS,
                            ),
                            tok_slot: std::slice::from_raw_parts_mut(
                                p_slot.add(i * MAX_TOKENS),
                                MAX_TOKENS,
                            ),
                            tok_feats: std::slice::from_raw_parts_mut(
                                p_feats.add(i * MAX_TOKENS * D_TOKEN),
                                MAX_TOKENS * D_TOKEN,
                            ),
                            priv_feats: std::slice::from_raw_parts_mut(
                                p_priv.add(i * PRIV_DIM),
                                PRIV_DIM,
                            ),
                        };
                        let prev = std::slice::from_raw_parts_mut(
                            p_prev.add(i * NUM_SUBSETS * D_PREVIEW),
                            NUM_SUBSETS * D_PREVIEW,
                        );
                        let mask =
                            std::slice::from_raw_parts_mut(p_mask.add(i * ACTION_DIM), ACTION_DIM);
                        env.write_state(&mut obs_out, prev, mask);
                        *p_macro.add(i) = u8::from(env.is_macro_step());
                    }
                });
            });
        });
        Ok(())
    }

    /// Step all envs in parallel and write next observations, masks, rewards, dones, and episode
    /// metrics straight into caller-allocated NumPy buffers with the GIL released.
    #[allow(clippy::too_many_arguments)]
    fn step_into(
        &mut self,
        py: Python<'_>,
        actions_buf: PyBuffer<i64>,
        global_buf: PyBuffer<f32>,
        tok_valid_buf: PyBuffer<u8>,
        tok_kind_buf: PyBuffer<i16>,
        tok_center_buf: PyBuffer<i16>,
        tok_slot_buf: PyBuffer<i16>,
        tok_feats_buf: PyBuffer<f32>,
        previews_buf: PyBuffer<f32>,
        mask_buf: PyBuffer<u8>,
        is_macro_buf: PyBuffer<u8>,
        priv_buf: PyBuffer<f32>,
        rewards_buf: PyBuffer<f32>,
        terminated_buf: PyBuffer<u8>,
        truncated_buf: PyBuffer<u8>,
        ep_won_buf: PyBuffer<u8>,
        ep_ante_buf: PyBuffer<f32>,
        ep_rounds_buf: PyBuffer<f32>,
    ) -> PyResult<()> {
        let n = self.num_envs;

        let p_acts = SendConstPtr(unsafe { buf_as_slice(&actions_buf, n, "actions") }?.as_ptr());
        let p_global =
            SendPtr(unsafe { buf_as_mut_slice(&global_buf, n * D_GLOBAL, "global") }?.as_mut_ptr());
        let p_valid = SendPtr(
            unsafe { buf_as_mut_slice(&tok_valid_buf, n * MAX_TOKENS, "tok_valid") }?.as_mut_ptr(),
        );
        let p_kind = SendPtr(
            unsafe { buf_as_mut_slice(&tok_kind_buf, n * MAX_TOKENS, "tok_kind") }?.as_mut_ptr(),
        );
        let p_center = SendPtr(
            unsafe { buf_as_mut_slice(&tok_center_buf, n * MAX_TOKENS, "tok_center") }?
                .as_mut_ptr(),
        );
        let p_slot = SendPtr(
            unsafe { buf_as_mut_slice(&tok_slot_buf, n * MAX_TOKENS, "tok_slot") }?.as_mut_ptr(),
        );
        let p_feats = SendPtr(
            unsafe { buf_as_mut_slice(&tok_feats_buf, n * MAX_TOKENS * D_TOKEN, "tok_feats") }?
                .as_mut_ptr(),
        );
        let p_prev = SendPtr(
            unsafe { buf_as_mut_slice(&previews_buf, n * NUM_SUBSETS * D_PREVIEW, "previews") }?
                .as_mut_ptr(),
        );
        let p_mask = SendPtr(
            unsafe { buf_as_mut_slice(&mask_buf, n * ACTION_DIM, "action_mask") }?.as_mut_ptr(),
        );
        let p_macro =
            SendPtr(unsafe { buf_as_mut_slice(&is_macro_buf, n, "is_macro") }?.as_mut_ptr());
        let p_priv =
            SendPtr(unsafe { buf_as_mut_slice(&priv_buf, n * PRIV_DIM, "priv") }?.as_mut_ptr());
        let p_rew = SendPtr(unsafe { buf_as_mut_slice(&rewards_buf, n, "rewards") }?.as_mut_ptr());
        let p_term =
            SendPtr(unsafe { buf_as_mut_slice(&terminated_buf, n, "terminated") }?.as_mut_ptr());
        let p_trunc =
            SendPtr(unsafe { buf_as_mut_slice(&truncated_buf, n, "truncated") }?.as_mut_ptr());
        let p_won = SendPtr(unsafe { buf_as_mut_slice(&ep_won_buf, n, "ep_won") }?.as_mut_ptr());
        let p_ante = SendPtr(unsafe { buf_as_mut_slice(&ep_ante_buf, n, "ep_ante") }?.as_mut_ptr());
        let p_rounds =
            SendPtr(unsafe { buf_as_mut_slice(&ep_rounds_buf, n, "ep_rounds") }?.as_mut_ptr());

        py.allow_threads(|| {
            self.pool.install(|| {
                self.envs
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(i, env)| unsafe {
                        let act = *p_acts.add(i);
                        let act_usize = if act >= 0 { act as usize } else { ACTION_DIM };
                        let mut obs_out = ObsOut {
                            global: std::slice::from_raw_parts_mut(
                                p_global.add(i * D_GLOBAL),
                                D_GLOBAL,
                            ),
                            tok_valid: std::slice::from_raw_parts_mut(
                                p_valid.add(i * MAX_TOKENS),
                                MAX_TOKENS,
                            ),
                            tok_kind: std::slice::from_raw_parts_mut(
                                p_kind.add(i * MAX_TOKENS),
                                MAX_TOKENS,
                            ),
                            tok_center: std::slice::from_raw_parts_mut(
                                p_center.add(i * MAX_TOKENS),
                                MAX_TOKENS,
                            ),
                            tok_slot: std::slice::from_raw_parts_mut(
                                p_slot.add(i * MAX_TOKENS),
                                MAX_TOKENS,
                            ),
                            tok_feats: std::slice::from_raw_parts_mut(
                                p_feats.add(i * MAX_TOKENS * D_TOKEN),
                                MAX_TOKENS * D_TOKEN,
                            ),
                            priv_feats: std::slice::from_raw_parts_mut(
                                p_priv.add(i * PRIV_DIM),
                                PRIV_DIM,
                            ),
                        };
                        let prev = std::slice::from_raw_parts_mut(
                            p_prev.add(i * NUM_SUBSETS * D_PREVIEW),
                            NUM_SUBSETS * D_PREVIEW,
                        );
                        let mask =
                            std::slice::from_raw_parts_mut(p_mask.add(i * ACTION_DIM), ACTION_DIM);

                        let res = env.step(act_usize, &mut obs_out, prev, mask);
                        *p_macro.add(i) = u8::from(env.is_macro_step());
                        *p_rew.add(i) = res.reward;
                        *p_term.add(i) = u8::from(res.terminated);
                        *p_trunc.add(i) = u8::from(res.truncated);
                        *p_won.add(i) = u8::from(res.ep_won);
                        *p_ante.add(i) = res.ep_ante;
                        *p_rounds.add(i) = res.ep_rounds;
                    });
            });
        });
        Ok(())
    }

    /// Snapshot env `idx` to canonical JSON string (for saved-state late-ante boss practice).
    fn snapshot_env(&self, idx: usize) -> PyResult<String> {
        let env = self
            .envs
            .get(idx)
            .ok_or_else(|| PyValueError::new_err("env idx out of range"))?;
        Ok(env.snapshot_json())
    }

    /// Restore env `idx` from canonical JSON snapshot, optionally resampling hidden state (deck + RNG).
    #[pyo3(signature = (idx, snapshot_json, resample_seed = None))]
    fn restore_env(
        &mut self,
        idx: usize,
        snapshot_json: &str,
        resample_seed: Option<u64>,
    ) -> PyResult<()> {
        let env = self
            .envs
            .get_mut(idx)
            .ok_or_else(|| PyValueError::new_err("env idx out of range"))?;
        env.restore_snapshot(snapshot_json, resample_seed)
            .map_err(PyValueError::new_err)
    }

    /// Resample hidden deck order & RNG of env `idx` in place (when a seed is given) and
    /// rewrite its observation row. `seed = None` re-encodes the current state untouched
    /// (used by the same-seed retry: restore a run-start snapshot, then re-read its obs).
    #[allow(clippy::too_many_arguments)]
    fn resample_env_into(
        &mut self,
        idx: usize,
        seed: Option<u64>,
        global_buf: PyBuffer<f32>,
        tok_valid_buf: PyBuffer<u8>,
        tok_kind_buf: PyBuffer<i16>,
        tok_center_buf: PyBuffer<i16>,
        tok_slot_buf: PyBuffer<i16>,
        tok_feats_buf: PyBuffer<f32>,
        previews_buf: PyBuffer<f32>,
        mask_buf: PyBuffer<u8>,
        priv_buf: PyBuffer<f32>,
    ) -> PyResult<()> {
        let env = self
            .envs
            .get_mut(idx)
            .ok_or_else(|| PyValueError::new_err("env idx out of range"))?;
        if let Some(s) = seed {
            env.resample_hidden(s);
        }
        unsafe {
            let mut obs_out = ObsOut {
                global: buf_as_mut_slice(&global_buf, D_GLOBAL, "global")?,
                tok_valid: buf_as_mut_slice(&tok_valid_buf, MAX_TOKENS, "tok_valid")?,
                tok_kind: buf_as_mut_slice(&tok_kind_buf, MAX_TOKENS, "tok_kind")?,
                tok_center: buf_as_mut_slice(&tok_center_buf, MAX_TOKENS, "tok_center")?,
                tok_slot: buf_as_mut_slice(&tok_slot_buf, MAX_TOKENS, "tok_slot")?,
                tok_feats: buf_as_mut_slice(&tok_feats_buf, MAX_TOKENS * D_TOKEN, "tok_feats")?,
                priv_feats: buf_as_mut_slice(&priv_buf, PRIV_DIM, "priv")?,
            };
            let prev = buf_as_mut_slice(&previews_buf, NUM_SUBSETS * D_PREVIEW, "previews")?;
            let mask = buf_as_mut_slice(&mask_buf, ACTION_DIM, "mask")?;
            env.write_state(&mut obs_out, prev, mask);
        }
        Ok(())
    }

    /// Return current state hash of env `idx` (for determinism / parity tests).
    fn state_hash(&self, idx: usize) -> PyResult<String> {
        let env = self
            .envs
            .get(idx)
            .ok_or_else(|| PyValueError::new_err("env idx out of range"))?;
        Ok(jackdaw_core::canon::digest(&env.game.snapshot()))
    }
}

/// Static content table as a flat `Vec<f32>` of shape `[CONTENT_ROWS, D_CONTENT]`.
#[pyfunction]
fn get_content_table() -> (Vec<f32>, usize, usize) {
    (CONTENT_TABLE.clone(), CONTENT_ROWS, D_CONTENT)
}

/// `CENTERS` 的 key 列表（顺序 = center id）。Python 侧用 `tok_center - 1` 反查 key，
/// 给「专家名单行为克隆」这类按 key 指名的功能用。
#[pyfunction]
fn get_center_keys() -> Vec<String> {
    jackdaw_data::CENTERS
        .iter()
        .map(|c| c.key.to_string())
        .collect()
}

/// [v3 · 组合自动发现] 给一组小丑 key，在**真实引擎**里打 `hands` 手牌（每手选当前最优子集），
/// 返回 `(累计分数, Φ 增量, 涨了的小丑个数, 涨了的小丑 key)`。
///
/// 用途：自动挖出来的「候选组合」(A, B) 要**验证** —— 分别测 A、B、A+B 三遍，
/// `score(A+B) − score(A) − score(B) + score(∅)` 就是交互项（>0 = 真协同）。
/// `eternal_others=true` 时把加进去的小丑全设成永恒（验 Madness 那种「毁不掉」的组合）。
#[pyfunction]
#[pyo3(signature = (joker_keys, hands = 40, stake = 1, seed = "SYNERGY1", eternal_others = false))]
#[allow(clippy::too_many_arguments)]
fn combo_probe(
    joker_keys: Vec<String>,
    hands: usize,
    stake: u8,
    seed: &str,
    eternal_others: bool,
) -> PyResult<(f64, f32, u32, Vec<String>, Vec<String>)> {
    let (score, phi, grown, grown_keys, end_jokers, _used) = combo_probe_ext(
        joker_keys,
        None,
        None,
        hands,
        stake,
        seed,
        eternal_others,
        true,
        true,
    )?;
    Ok((score, phi, grown, grown_keys, end_jokers))
}

/// [v3 · 组合自动发现（宽版）] `combo_probe` 的泛化：除了小丑，还能带**消耗品**（放进消耗品槽，
/// 能用的每回合第一时间就用掉）和**优惠券**（开局就当作已拥有），然后在真实引擎里跑 `hands` 手。
///
/// 返回 `(累计分数, Φ 增量, 涨了的小丑数, 涨了的小丑 key, 结束时的小丑 key, 实际用掉的消耗品 key)`。
/// 这样「小丑 × 消耗品」「小丑 × 券」「消耗品 × 券」「券 × 券」的交互项都能靠
/// `f(A+B) − f(A) − f(B) + f(∅)` 在引擎里量出来，不用手写规则表。
#[pyfunction]
#[pyo3(signature = (
    joker_keys,
    consumable_keys = None,
    voucher_keys = None,
    hands = 40,
    stake = 1,
    seed = "SYNERGY1",
    eternal_others = false,
    use_consumables = true,
    low_roll = true,
))]
#[allow(clippy::too_many_arguments)]
fn combo_probe_ext(
    joker_keys: Vec<String>,
    consumable_keys: Option<Vec<String>>,
    voucher_keys: Option<Vec<String>>,
    hands: usize,
    stake: u8,
    seed: &str,
    eternal_others: bool,
    use_consumables: bool,
    low_roll: bool,
) -> PyResult<(f64, f32, u32, Vec<String>, Vec<String>, Vec<String>)> {
    use jackdaw_core::action::Action;
    use jackdaw_core::debug::{AddKey, AddSpec};
    use jackdaw_core::state::Phase;

    let back = jackdaw_data::center_by_key("b_red").ok_or_else(|| PyValueError::new_err("no b_red"))?;
    let mut game = jackdaw_core::game::Game::new_run(&jackdaw_core::run::RunSpec {
        back,
        stake,
        seed: seed.to_string(),
        challenge: None,
    })
    .map_err(|e| PyValueError::new_err(format!("new_run failed: {e}")))?;

    for key in &joker_keys {
        let add = AddKey::parse(key)
            .ok_or_else(|| PyValueError::new_err(format!("unknown card key {key:?}")))?;
        let mut spec = AddSpec::new(add);
        if eternal_others {
            spec.eternal = true;
        }
        game.debug_add(&spec)
            .map_err(|e| PyValueError::new_err(format!("debug_add({key}) failed: {e}")))?;
    }
    // 消耗品：放进消耗品槽（超出槽位数就跳过，不当作错误 —— 探针只要能量出交互项）
    for key in consumable_keys.iter().flatten() {
        let add = AddKey::parse(key)
            .ok_or_else(|| PyValueError::new_err(format!("unknown card key {key:?}")))?;
        let _ = game.debug_add(&AddSpec::new(add));
    }
    // 券：开局就当作已经买过
    for key in voucher_keys.iter().flatten() {
        let add = AddKey::parse(key)
            .ok_or_else(|| PyValueError::new_err(format!("unknown card key {key:?}")))?;
        match add {
            AddKey::Voucher(center) => {
                game.debug_apply_voucher(center)
                    .map_err(|e| PyValueError::new_err(format!("apply_voucher({key}) failed: {e}")))?;
            }
            _ => return Err(PyValueError::new_err(format!("{key:?} is not a voucher"))),
        }
    }
    // 确定性：低滚（不给随机加成，避免噪声）。`low_roll=false` 时按真实 RNG 走 —— 概率型小丑
    // （Bloodstone / 8-Ball / Space Joker 之类）在低滚下永远不触发，会整类测不出来。
    if low_roll {
        game.set_roll_bound(Some(jackdaw_core::rng::RollBound::Low));
    }

    let deck_base = crate::obs::total_playing_cards(&game);
    let mut parts_before: Vec<(u32, f32, f32, f32)> = Vec::with_capacity(12);
    crate::obs::fill_joker_parts(&game, &mut parts_before);
    let phi_before = crate::obs::growth_phi(&game, deck_base);

    let mut scratch = game.clone();
    let mut prev_buf = vec![0.0f32; crate::constants::NUM_SUBSETS * crate::constants::D_PREVIEW];
    let mut total_score = 0.0f64;
    let mut played = 0usize;
    let mut guard = 0usize;
    let mut used_consumables: Vec<String> = Vec::new();
    let mut use_guard = 0usize;

    while played < hands && guard < 4000 {
        guard += 1;
        if game.gs.phase == Phase::GameOver {
            break;
        }
        if game.gs.phase == Phase::SelectingHand && game.gs.current_round.hands_left > 0.0 {
            // 先把能用的消耗品都用掉（每次用之前记下它是谁，方便回报）
            while use_consumables && use_guard < 64 {
                use_guard += 1;
                let acts = game.legal_actions();
                let Some(a) = acts.into_iter().find(|a| matches!(a, Action::UseConsumable { .. })) else {
                    break;
                };
                let Action::UseConsumable { index, .. } = &a else { break };
                let key = game
                    .gs
                    .areas
                    .consumables()
                    .get(*index)
                    .map(|c| c.center().key.to_string())
                    .unwrap_or_default();
                if game.step_in_place(&a).is_err() {
                    break;
                }
                used_consumables.push(key);
            }
            crate::preview::compute_play_previews(&game, &mut scratch, None, false, deck_base, &mut prev_buf);
            // 选「得分最高」的合法子集（row[0] 是 log(1+score)）
            let mut best_i = usize::MAX;
            let mut best_s = -1.0f32;
            for (i, row) in prev_buf.chunks_exact(crate::constants::D_PREVIEW).enumerate() {
                if row[0] > best_s {
                    best_s = row[0];
                    best_i = i;
                }
            }
            if best_i != usize::MAX {
                let entry = &crate::constants::SUBSETS[best_i];
                let sel: Vec<usize> = entry.cards[..usize::from(entry.len)]
                    .iter()
                    .map(|&c| usize::from(c))
                    .collect();
                if game.step_in_place(&Action::PlayHand(sel)).is_ok() {
                    played += 1;
                    if let Some(ls) = game.gs.sim.last_score {
                        total_score += ls.total.max(0.0);
                    }
                    continue;
                }
            }
            // 没有合法出牌 → 退出去推进阶段
        }
        let acts = game.legal_actions();
        let pick = acts.iter().find(|a| {
            matches!(
                a,
                Action::CashOut
                    | Action::NextRound
                    | Action::SelectBlind
                    | Action::SkipBlind
                    | Action::SkipPack
                    | Action::RerollBoss
            )
        });
        match pick {
            Some(a) => {
                if game.step_in_place(a).is_err() {
                    break;
                }
            }
            None => break,
        }
    }

    let mut parts_after: Vec<(u32, f32, f32, f32)> = Vec::with_capacity(12);
    crate::obs::fill_joker_parts(&game, &mut parts_after);
    let phi_after = crate::obs::growth_phi(&game, deck_base);
    let grown = crate::obs::count_grown(&parts_before, &parts_after);
    let grown_keys: Vec<String> = parts_after
        .iter()
        .filter(|(sid, ch, mu, xm)| {
            parts_before
                .iter()
                .find(|(b, _, _, _)| b == sid)
                .is_some_and(|(_, bch, bmu, bxm)| ch > bch || mu > bmu || xm > bxm)
        })
        .filter_map(|(sid, _, _, _)| {
            game.gs
                .areas
                .jokers()
                .iter()
                .find(|c| c.sort_id == *sid)
                .map(|c| c.center.key().to_string())
        })
        .collect();
    let end_jokers: Vec<String> = game
        .gs
        .areas
        .jokers()
        .iter()
        .map(|c| c.center.key().to_string())
        .collect();
    Ok((
        total_score,
        phi_after - phi_before,
        grown,
        grown_keys,
        end_jokers,
        used_consumables,
    ))
}

/// Canonical 637-subset membership matrix `[NUM_SUBSETS, HAND_WINDOW]` (0/1 float32) and sizes `[NUM_SUBSETS]`.
#[pyfunction]
fn get_subset_table() -> (Vec<f32>, Vec<u8>) {
    let mut mat = vec![0.0f32; NUM_SUBSETS * HAND_WINDOW];
    let mut lens = Vec::with_capacity(NUM_SUBSETS);
    for (s_idx, entry) in SUBSETS.iter().enumerate() {
        let row = &mut mat[s_idx * HAND_WINDOW..(s_idx + 1) * HAND_WINDOW];
        for &c in &entry.cards[..usize::from(entry.len)] {
            row[usize::from(c)] = 1.0;
        }
        lens.push(entry.len);
    }
    (mat, lens)
}

#[pymodule]
fn _fast(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FastVecEnv>()?;
    m.add_function(wrap_pyfunction!(get_content_table, m)?)?;
    m.add_function(wrap_pyfunction!(get_center_keys, m)?)?;
    m.add_function(wrap_pyfunction!(combo_probe, m)?)?;
    m.add_function(wrap_pyfunction!(combo_probe_ext, m)?)?;
    m.add_function(wrap_pyfunction!(get_subset_table, m)?)?;
    m.add("HAND_WINDOW", HAND_WINDOW)?;
    m.add("NUM_SUBSETS", NUM_SUBSETS)?;
    m.add("ACTION_DIM", ACTION_DIM)?;
    m.add("MAX_TOKENS", MAX_TOKENS)?;
    m.add("D_GLOBAL", D_GLOBAL)?;
    m.add("D_TOKEN", D_TOKEN)?;
    m.add("D_PREVIEW", D_PREVIEW)?;
    m.add("D_CONTENT", D_CONTENT)?;
    m.add("D_PRIV", PRIV_DIM)?;
    m.add("CONTENT_ROWS", CONTENT_ROWS)?;
    Ok(())
}
