# 升级方案：对照 AlphaDefect 补齐短板

> 用户选定要补的清单：**量（1 模型规模 / 2 训练量）+ 6（outcome 辅助头）+ 前瞻（5 future-readout / 11 盲注前瞻特征）+ 练习/搜索（7 / 8）+ 特化（9）+ 失败复盘**，外加修 LR bug。
> 状态：**计划阶段**。本文档给出每一项的具体改法、是否重训、成本、顺序。

---

## 0. 现实约束（先摆出来）

| 项 | 本机 | AlphaDefect（STS2） |
|---|---|---|
| GPU | RTX 4070 Laptop **8 GB** | （论文未列；多人训练档） |
| 吞吐 | **~4,400 steps/s**（4.43M 模型，d256 / 4 层 / microbatch 1024 / 512 envs） | — |
| 模型 | 4.43M 参数 | **19.4–19.6M**（encoder 4.7M + 大量 embedding 表） |
| 训练量 | 311M 步 / 全部 15 牌组 | **1.3–6.7B 决策 / 角色** × 6 角色 ≈ 8–40B |
| 网络粒度 | 15 牌组 × 8 难度**共用一个** | **每角色一个**（难度靠训练分布） |

**换算**（按 4,400 sps）：
- 311M 步 ≈ 20 小时（已跑完的六阶段）
- 1.3B 步 ≈ **82 小时**（3.4 天）；6.7B ≈ **17.6 天**（单角色）
- 15 个牌组各 1B 步 ≈ **41 天** —— 不现实

→ 所以「量」只能缩小目标：**先把代码改齐，再用 1–2 个牌组跑 300M–1B 步做验证**。

---

## 1. 逐项设计

### Phase 0 · 失败复盘（**不重训**，最便宜）

**现状**：训练/评估只写聚合指标（`metrics.jsonl` 每 update 一行）；`evaluate.py` 返回
`win_ci / mean_ante / max_ante`，**不存逐局**。`replay.py` + `dashboard` 只能"现场看某 checkpoint 打某 seed"；
`save_best_demo_game.py` 只能导出**精选通关局**。

**要加的东西**：

1. `src\record_games.py`（或给 eval 加 `--record-dir`）：
   对每局输出一行 JSONL → `runs\<stage>\games\<seed>.jsonl`
   ```json
   {"seed":"7AMAID6H","back":"b_red","stake":1,"won":false,"final_ante":5,
    "steps":[{"t":0,"action":1274,"state_hash":"…","score":0,"money":4},
             {"t":1,"action":342,"state_hash":"…","score":420,"money":4}]}
   ```
   实现要点：`FastBalatroVecEnv` 已有 `snapshot_env(idx)`（JSON）与 `state_hash(idx)`；
   eval 里额外跑一遍「记录模式」即可（或在训练侧按概率采样记录）。
2. `src\replay_game.py`（复盘器）：
   - `--seed` 重放整局（`env.reset(seeds=[seed])` 逐步 `step(action)`）→ 每步打印动作（用
     `prnt.replay.describe_action` 翻中文）+ 状态（`format_state`）
   - `--branch T --action ID`：**从第 T 步换成另一个动作重走**（同种子重走）
   - `--branches-file`：对一条失败局的若干个决策点批量试替代动作，报「哪一步改一下就能赢」
   - 环境天然支持：`snapshot_env` / `restore_env` / `resample_and_encode`（还能重采样隐藏牌序）
3. （给辅助框用）「下一个盲注目标分 / 下一底注目标分」在人类界面展示

**注意**：PRNT 里 `boss_practice.py`（保存后期 Boss 状态重放，默认关）和 `search.py`（PIMC 搜索，
默认关）都被 README 标成 *"Experiment that didn't help"* —— 说明**方向没错但实现/超参不行**；
STS2 的 failure-driven restart 论文给出 +3.6pp，用的是「按失败位置分配重开」的版本。

---

### Phase 1 · 修 LR bug + 重跑 S5/S6（**重训**，~11 小时）

- `train.py` 的 `[断电可续补丁]` 曾让 `lr_scale`（plateau 缩放）跨阶段继承 → S5/S6 的 LR 低 4 倍
- 已修（跨阶段过渡时 `lr_scale` 重置 1.0），**还没重跑**
- 预计：金注 11.7% → 接近 PRNT 公布的 17.7%

---

### Phase 2 · 盲注前瞻特征（**改 obs，要重训**）

**实测缺口**（在 env 里真跑过）：
```
[盲注选择阶段] ante=1  blind_on_deck=[1,0,0]  target_chips=0  chips=0  boss_id=0.733
```
`target_chips` 来自 `gs.blind`（**选定盲注后才有**）→ **选盲时模型看不到小/大/Boss 三个目标分**，
只能靠 `ante` 去反推那个确定性公式。

**要加的特征**（`crates\balatro-fast\src\obs.rs` 的 `global_feats`，都是公开信息、不违反零泄漏）：

| 新增 | 数量 | 来源 |
|---|---|---|
| 当前底注 small / big / boss 目标分（`log(1+x)/15`） | 3 | `get_blind_amount(game, ante)`（`jackdaw-core\src\rules.rs` 已有） |
| **下一底注** small / big / boss 目标分 | 3 | 同一公式 `ante+1` |
| 目标分增长率（下一 / 当前） | 1 | 派生 |
| （可选）下一底注 Boss ID | — | ⚠️ 游戏里下一底注的 Boss 不可见 → **不能加**（零泄漏） |

→ `D_GLOBAL`：272 → **~279**。模型 `global_proj = Linear(D_GLOBAL, d)` 自动适配。
**观测维度变了 → 必须从头重训**（旧权重不能用）。

---

### Phase 3 · 结果辅助头 + future-readout（**改模型，要重训**）

**3a. outcome 辅助头 + 非对称 critic（对应 AlphaDefect 的 asymmetric actor–critic）**
- AlphaDefect 原文：*"only the value heads and an auxiliary head that predicts the outcome of the
  current fight receive privileged inputs: the actual draw order, the pre-rolled upcoming encounters,
  the next random enemy move and the pre-generated content of the run. They are produced only for
  training: evaluation, play in the released game and search do not request them"*
- 对我们：**训练时给 value heads / aux head 额外喂「特权信息」**（真实抽牌顺序、未来商店货、RNG 状态），
  让价值估计更准；策略头（policy）仍然只看公开信息（零泄漏不破）
- 需要：Rust 侧出一个「训练专用 privileged vector」+ 模型多一个输入分支 + 训练循环拼装
- 收益预期：价值更准 → 优势估计更准 → 策略更好（AlphaDefect 未单列消融数字）

**3b. future-readout head（对应「前瞻」的模型内建）**
- AlphaDefect 原文：*"A future-readout head predicts, for each combat candidate, what follows over
  the next 12 decisions and adds a learned correction, initialized to zero, to its score"*
- 对我们：对**每个候选出牌子集**，预测「接下来 12 个决策的结果」（如:是否过这盲注 / 分数增量 / 价值变化），
  输出一个**零初始化**的修正项加进 logit
- 标签来源：从 rollout 里采集「选了这个动作之后的真实未来」；未选候选可用 critic 自助
- 复杂度：**高**（要定义未来窗口、采集标签、改 head、调零初始化）

---

### Phase 4 · 练习局 + 测试时搜索（7 / 8）

**4a. practice episodes（训练循环改造）**
- PRNT 已有骨架：`boss_practice.py` + `--boss-practice-prob`（默认 0）、`--boss-practice-min-ante 5`、
  `--boss-practice-capacity 4096`、`--boss-practice-warmup 128`、`--boss-practice-max-replays 12`、
  `--boss-practice-capture-prob 0.35`
- 更优版本（照 STS2 zero-search 论文）：**失败驱动重开** —— 保存失败局前若干步的快照，
  **按「整局死在哪」的分布**分配重开比例；重开时用 `resample_seed` 重采样隐藏随机
- 需要：训练循环里记录失败点分布 + 从快照池采样 reset + 重采样

**4b. 测试时搜索（推理侧）**
- PRNT 已有 `search.py`（**受限 PIMC rollout 搜索**，默认关）：取 policy top-K 候选 → 克隆公开局面到
  K×W 个并行环境（**Common Random Numbers**，同一组重采样隐藏世界）→ 走候选后贪心 rollout 到盲注结束
  → 取期望值最高的
- AlphaDefect 的两种搜索：
  - v0.111.0：**rollout search over sampled worlds**（Act-3 Boss 战）——最多 4 候选、32 rollouts、
    两轮 sequential halving；每个 rollout：走候选 → 网络贪心续 12 步 → value head 打分；
    **只有 paired 差超过阈值才偏离贪心**
  - v0.113.1：**information-set tree search**（所有 Boss / 精英战）——32 次模拟、policy 作 prior、
    value head 在叶子，**不做 rollout**
- 报告收益：**+6pp**（68–80%）。PRNT 作者说自己的 `search.py` 没效果，但值得按 AlphaDefect 的
  「阈值触发 + 只在高杠杆决策」重试
- 对**辅助框**来说，搜索更重要——它能把「几种候选的一步/多步后果」摆给人看

---

### Phase 5 · 特化（per-deck 网络，9）

**现状**：15 牌组 × 8 难度**共用一个网络**（牌组靠 one-hot 身份特征区分）。

**AlphaDefect 做法**：每角色一个网络；**难度不是多网络**，靠训练分布（SpireNet：早期混角色低
ascension 训练 → 逐步调分布 → 生产版 specialists 在 **A10** 训练）。

**我们要做的**：`--backs b_red --stakes all` 单牌组一个 run（PRNT 参数已支持）；
- 先做 **1 个牌组**（b_red，all stakes）→ 与共享网络里 b_red 的子成绩对比
- ⚠️ 提醒：Balatro 牌组差异远小于 STS2 角色差异（角色有独立卡池/机制），**收益可能小**
- 成本：15 个网 = 15×（要么步数摊薄，要么时间×15）→ 先实验再决定

---

### Phase 6 · 量（模型规模 + 训练量）

**模型规模**（AlphaDefect 19.4–19.6M：6 层 pre-norm 宽 256 4 头，encoder 4.7M，其余**大量
embedding 表**）：
- 我们先做：**4 → 6 层**（~4.4M → ~6.5M），**d_model 保持 256**；再加 embedding 容量
- ⚠️ 显存：现在 512 envs / microbatch 1024 已用 **5.2/8 GB** → 6 层要降 microbatch（如 512）
- ⚠️ 吞吐会掉（预计 4,400 → ~2,500–3,000 sps）

**训练量**：现实目标 —— 每牌组 300M–1B 步（shared 或 per-deck），要跑**几天**。
AlphaDefect 的 1.3–6.7B/角色 在这台笔记本上做不到（见 §0）。

---

## 2. 推荐顺序（考虑「每次改 obs/模型都要重训 20h+」）

| 序 | 做什么 | 重训？ | 预计 |
|---|---|---|---|
| 1 | **Phase 0 失败复盘 + 重走工具** | ❌ | 0.5–1 天 |
| 2 | **Phase 1 修 LR 重跑 S5/S6**（干净基准） | ✅ | ~11 小时 |
| 3 | **Phase 2 盲注前瞻特征** + **Phase 3a outcome 辅助头** 合并改 | ✅ | 改 1–2 天 + 重训 |
| 4 | **Phase 5 单牌组实验**（b_red per-deck 对照） | ✅ | 改 + 跑 |
| 5 | **Phase 4a 练习局**（失败驱动重开） | ✅ | 改 + 跑 |
| 6 | **Phase 3b future-readout** + **Phase 4b 测试时搜索** | ✅（3b）/❌（4b） | 最难，放最后 |
| 7 | **Phase 6 放大模型 + 更多步数**（长期） | ✅ | 数天–数周 |

> ⚠️ **关键原则**：凡是改 `obs` / 模型结构的（Phase 2/3/5），**合并成一次重训**，别一次改一项跑一遍。
> 单独为 Phase 2 重训 20h 之后再为 Phase 3 重训 20h，是浪费。

---

## 3. 待确认（开工前）

1. 先做 **Phase 0（复盘 + 重走工具）** 吗？（不重训，立刻能做）
2. 「量」的目标档位：每牌组 **300M**（≈1 天）/ **1B**（≈2.6 天）/ 还是先只 **b_red 一个牌组**？
3. Phase 2/3 的改动是**合并一次重训**（推荐）还是逐项验证？
4. 辅助框（ASSISTANT_PLAN.md）和这些升级谁先？

---

## 4. 进度记录

### 已完成 · Phase 0（失败复盘工具，不重训）

| 文件 | 作用 |
|---|---|
| `src\record_games.py` | 记录每局：`seed / back / stake / won / final_ante / n_steps / actions[]` → jsonl（8 局 3 秒） |
| `src\replay_game.py` | ① 逐步回放（`describe_action` 翻中文 + 阶段/ante/money）；② `--branch T --topk K` **同种子重走**（默认过滤 order/cashout/target 这类自由动作，只试真正的决策）；③ `--alt` 指定动作 |

**演示**（stage6 模型，dev/b_red）：8 局赢 7。输的那局 `7OR5GS2L`（ante 4）在第 177 步
（原动作：顺子 A K Q J 10）的 top-5 替代里，**有 2 个直接赢下整局**（won=True, ante=9）。

### 已完成 · Phase 2（obs 盲注前瞻特征）

- `constants.rs`：`D_GLOBAL 272 → 279`
- `obs.rs` 新增 `[272..279]`：**当前底注**三盲注目标分 / **下一底注**三盲注目标分（均 `ln(1+x)/15`）+ 目标分增长比
  - 用 `jackdaw_core::rules::get_blind_amount(game, ante)` + `BLINDS[id].mult`（小=1.0 大=1.5 Boss=2.0）× `ante_scaling`
- 数值验证：ante 1 → `0.3805 / 0.4074 / 0.4266`（300/450/600）；ante 2 → `0.4457 / 0.4727 / 0.4919`；
  比值 `0.3333`（800/300/8）—— 逐位吻合
- `tests\test_env.py`：更新 `D_GLOBAL == 279` + 新增 `test_blind_lookahead_features`；**55 passed**
- 扩展已重编译（`uv pip install -e . --no-deps`，25 秒）

### 已完成 · 兼容层（v1 检查点还能用）

`obs` 维度变了 → 旧 ckpt 的 `global_proj.0.weight` 是 272 列、新模型要 279 列。
新增 `prnt.model.load_state_dict_compat(model, state)`：**前 272 列原样、后 7 列置 0**（等价忽略新特征），
并替换了 7 处加载点（`live_steam` / `replay` / `train` / `eval_matrix` / `eval_endless` / `eval_search` /
`save_best_demo_game`）+ 我们的 2 个脚本。
**验证**：加载 stage6 成功；重跑 8 局，**动作序列与 v1 逐位一致**。

### 已完成 · Phase 3a（特权向量 + 非对称 critic + outcome 辅助头）

**Rust（`constants.rs` / `obs.rs` / `lib.rs`）**
- 新增 `PRIV_DIM = 42`：牌堆顶 8 张 × 5 特征（rank、suit、center id、edition、seal）+ 牌堆/弃牌堆大小
  - 语义确认过：`areas.deck()` 的**最后一张**就是下一张要抽的（`n-1-k`）；实测 priv[0]=2♥ 对应 deck[-1]
- `ObsOut` 加 `priv_feats`；`reset_into / step_into / resample_env_into` 各加一个 `priv_buf`；导出 `_fast.D_PRIV`
- 特权特征**不进 `global_feats`** → 策略头永远看不到（零泄漏不破）

**Python（`env.py` / `model.py` / `train.py`）**
- `StepBatch.priv_feats`、`FastBalatroVecEnv.priv_feats` 缓冲；`resample_and_encode` / `restore_and_encode` 也带上
- 模型：`priv_proj = Linear(42→d)`（**零初始化**，旧 ckpt 行为不变）+ `aux_head`（预测「本局是否赢」）
  - `cls_priv = cls + priv_proj(priv)` → **只有 `v_tac_head` / `v_mac_head` / `aux_head` 用**（策略头仍用 `cls`）
  - forward 现在返回 **6** 个值（新增 `aux_logit`）——9 处调用点已全部更新解包
- `RolloutBuffer` 加 `priv_feats / ep_outcome / aux_target / aux_mask`
- rollout 循环喂 `priv_feats` 给 value/aux；每步记 `ep_outcome`（`done` 时写 ep_won）
- 训练前**反向扫一遍**给每步打标签「本局最终是否赢」（仅当结局在本次 rollout 内可见，否则 mask 掉）
- `ppo_update`：`aux_loss = BCEWithLogits(aux_logit, aux_target)`（mask 平均），`loss += aux_coef * aux_loss`，
  `--aux-coef` 默认 **0.25**，metrics 增加 `aux_loss`
- `load_state_dict_compat` 升级：缺失的 key（priv_proj / aux_head）保留初始化、形状不匹配的 global_proj 补零

**验证**
- 语法 OK；`D_PRIV=42`；priv 数值与牌堆顶一致
- 旧 ckpt（stage6）用 compat 加载成功：补齐 `global_proj.0.weight` + `priv_proj.*` / `aux_head.*` 共 7 个键
- 前向：返回值 6 个；**无 priv 与 priv=零初始化 logits 完全一致**（兼容）；`aux_logit` 形状 (B,) 有限
- `pytest` **55 passed**
- 小规模训练冒烟（16 envs / rollout 32 / 128d 2 层）：16 次更新跑通，`metrics.jsonl` 出现
  `aux_loss=0.0236`、`v_loss=1.2006`

### 已完成 · Phase 3b（future-readout head）

按 AlphaDefect 论文 Table（**Future-readout loss (horizon 12 decisions) = 0.05**）实现：

- `model.py`：新增 `future_play` / `future_disc`（各 `Linear(ds→ds)→GELU→Linear(ds→1)`，**最后一层零初始化**）
  - 在 `play_h` / `disc_h`（637×ds 候选表示）上算修正 → 加到 `play_logits` / `disc_logits`（零初始化 ⇒ 初始修正 = 0，v1 行为不变）
  - 额外返回 **第 7 个值** `future_corr`（(B, 1274) = 出牌+弃牌候选的修正量）；9 处调用点更新解包
- `train.py`：
  - `RolloutBuffer` 加 `fut_target` / `fut_mask`
  - 在 GAE 后计算目标：**`returns[t+12]`**（12 步后的 value 目标），窗口内出现 done 的一律 mask 掉
  - `ppo_update`：`future_loss = mean((corr[act] − returns[t+12])²)`，只对 subset 动作（`act < 1274`）计；`loss += 0.05 * future_loss`
  - `--future-coef`（默认 0.05）、metrics 增加 `future_loss`
- 兼容：旧 ckpt 无 `future_*` 参数 → `load_state_dict_compat` 保留零初始化；前向实测 future_corr max=0.0 ✅

**验证**
- `pytest` **55 passed**
- 冒烟（32 envs / rollout 128 / 128d 2 层，8 次更新）：`future_loss` 从 0.0002 涨到 0.0138、`aux_loss` 0.322→0.001，两个新损失都活了
  （注：短 rollout 下 12 步窗口几乎总含 done → mask 全空 → future_loss=0，属预期）

### 已完成 · Phase 4a（失败驱动重开 + 同种子重打）

| 机制 | 实现 |
|---|---|
| **失败剖面** | 整局输掉时 `bp_buf.note_failure(ante)` → `ante → 累计失败局数` 直方图；metrics 输出 `loss_count / loss_mean_ante / loss_mode_ante`，控制台 `loss@N(n)` |
| **按失败加权采样** | `BossPracticeBuffer(failure_driven=True)`：`sample()` 权重 = `[p(1-p)]³ × boss_boost × failure_prior(ante)`；`failure_prior` = 拉普拉斯平滑后的失败占比 × 底注数（均匀分布时 ≈1.0） |
| **采集下限跟着失败走** | `failure_floor()` = 失败占比 ≥5% 的最低底注（硬下限 2）；`train.py` 采集下限取 `min(--boss-practice-min-ante, failure_floor())`，所以「死在哪就从哪开始练」 |
| **同种子重打** | `--retry-same-seed-prob` / `--retry-same-seed-max`：每局开局留一份 run-start 快照（`snapshot_env`），**输掉时**以 p 回滚到**同一局种子**再打一遍（budget = max 次）；`--retry-same-seed-resample` 可选「同种子但重排隐藏牌序」；metrics 输出 `retry_count / retry_win_rate` |

- **同一个种子 = 连牌序都一样的重开**：为此把 Rust 侧 `resample_env_into(idx, seed: Option<u64>)` 改成可空
  —— `None` 表示「不重采样，只把当前状态重新编码成 obs」。`env.restore_and_encode(idx, snap, None)`
  于是能精确回到快照那一刻（隐藏牌序 + PRNG 流都一致）；只有终局之后的 auto-reset 才会换新种子。
  改完 Rust 要重建扩展：`uv pip install -e . --no-deps --python <venv>\Scripts\python.exe`（约 20s；
  ⚠️ 不要用 `uv sync`，那会把 torch 换成 CPU 版）
- 成本实测：单个 run-start 快照 40 KB / 0.32 ms（512 envs ⇒ 20 MB 常驻）。早期随机策略局短，
  每步约 60 次局末 ⇒ +5 ms/步；训练到 S2 之后局均 150+ 步就基本看不出来了
- 两者都**默认关**（`--boss-practice-prob 0`、`--retry-same-seed-prob 0`），v1 行为完全不变
- 采样/采集逻辑改动点：`boss_practice.py`（`note_failure / failure_prior / failure_floor / failure_mode` + `stats()` 的 `bp_fail_*`）、`train.py`（done 分支 + `bp_capture` 开关 + 快照回滚）

**验证**
- 新增单测 `test_failure_driven_priority_follows_death_profile`（90% 死在 ante 7 ⇒ 采样权重 ante7 压倒 ante5，`failure_floor()==5`）
- 新增单测 `test_same_seed_restart_reproduces_the_run`（run-start 快照 + `resample_seed=None` ⇒ 逐步 `state_hash` 完全一致）
- smoke 阶段测试加上 `boss_practice_failure_driven=True / retry_same_seed_prob=1.0`
- `pytest -q` → **57 passed**
- 真跑冒烟（6 层 128d 小模型，64 envs）：`loss@1(206) retry=66(0%)` —— 失败剖面与重打都活了

### 已完成 · Phase 4b（测试时搜索，推理侧）

- 搜索本来就有（`search.py`：top-K 候选 × W 个**重采样隐藏世界**的 PIMC rollout，Common Random Numbers），这次是把它接进 v2 并**按 AlphaDefect 的阈值触发**调好：
  - `search.py` 3 处模型调用补上 `priv_feats`（第 3a 阶段新增的第 9 个输入）；**策略头只用公开信息**，所以动作分布不受影响，只是让 critic 的叶子估值跟训练输入一致
  - `evaluate_with_search` 主循环同样补 `priv_feats`
  - `scripts/eval_search.py` 暴露阈值参数：`--threshold`（top-1 概率 ≥ 它就跳过搜索，默认 0.92）、`--min-cand-prob`、`--max-rollout-steps`，并写进 JSON 报告
- **实测跑通**（stage6 4 层检查点，4 seeds，W=4，K=3，threshold 0.5）：
  `searches=39 overrides=10`，3.3 秒 —— 搜索路径在 v2 模型签名下正常

### 已完成 · Phase 5（每种牌组一个网络）

`src/train_stages.py` 改造（**v1 行为不变**）：

- `--recipe v1|v2`：v2 写到 `runs\v2\stageN`，状态文件 `logs\stages_v2_state.json`
- `--decks b_red,b_blue`（或 `all`）：共享网络跑完后，**每个牌组各起一条微调链**
  - 起点 = 共享网络 `runs\v2\stage6\best.pt`（`--deck-prev` 可改）
  - 参数 = `--backs <deck> --stakes all` ⇒ **难度不换网络，只有牌组换网络**（按最初定的：难度共享）
  - 预算 `--deck-steps 60`（百万步，**自动加到起点步数上**，因为 global_step 是续着的）
  - `--decks-only` 只跑微调；`--dry-run` 只打印命令
- stage1 也进了配方表（之前只有 S2–S6），所以 v2 可以 `--from-stage 1` 从头跑
- `scripts\train_stages_start.ps1` 增加 `-Recipe / -Decks / -DecksOnly / -DeckSteps`（`-FromStage` 默认 1，已完成的阶段自动跳过）

### 已完成 · Phase 6（模型放大 + 训练量上调）

- v2 配方：`--n-layers 6 --microbatch-size 512`（实测 6L@mb512 = 2.47GB 显存，8GB 卡够用）
- 步数阶梯（累积）：**20M → 34.5M → 64.5M → 120M → 200M → 320M**（v1 是 311M）；6 层吞吐掉 ~30–40%，用更长步数补
- 每牌组微调再各 +60M（可调）
- 估算：v2 共享阶梯 320M 步 @ ~2,800–3,000 sps ≈ **30–32 小时**（v1 是 20 小时）

**验证**：`python src\train_stages.py --recipe v2 --dry-run --decks b_red` 打印出 7 条完整命令（S1–S6 + deck_b_red），起点/步数/参数逐条核对过 ✅

### 已完成 · 第 4 轮审计（对照 AlphaDefect 逐项体检 + 自查 bug，2026-12-17 23:50）

**查出并当场修掉的问题**

| # | 问题 | 修法 |
|---|---|---|
| 1 | **outcome 辅助头只预测「整局是否赢」**（正例仅 4–13%，极稀疏）——AlphaDefect 的辅助头是预测**当前这场战斗的结果** | `aux_head` 改成 **2 个输出**：0 = 整局是否赢（稀疏）＋ 1 = **当前盲注是否通过**（实测正例 92%，判别点在「会不会在这里倒下」）。标签靠 `blind_clear = reward > 0.05`（milestone 里通过盲注 +0.10/Boss +0.25，自由移动只 −0.001）+ `terminated` 反扫；新增 metrics `aux_cover / aux_pos_rate / blind_pos_rate` |
| 2 | **评测态价值头整段偏掉**：训练时 `priv_feats` 总在，评测/搜索不传时 `priv_proj` 的**偏置也一起被跳过** | `model.forward`：`priv is None` 时用 `cls + priv_proj.bias`（实测偏差 0.70 vs 1.25） |
| 3 | **eval 只有 64 局** → 赢率 95% CI ±9pp，S4–S6 的 plateau 判定 / best.pt 选择会被噪声带跑 | `--eval-seeds 200`（单牌组实测 64 局 3.0s、200 局 7.3s，很便宜）→ ±2.6pp |
| 4 | **换 head 宽度后 resume 会炸**：`opt.load_state_dict` 不校验形状，`_multi_tensor_adam` 报 `shape [1,256] vs [2,256]` | 新增 `_fix_optimizer_state_shapes()`：形状不符的动量/方差清零（**跳过 `step`**，清了会让 bias-correction 变 0），保留优化器步数 |

**核对过、确认没问题的**

- **特权信息零泄漏**：同一批真实观测，带 priv / 不带 priv 的 **策略 logits 逐位相同**（policy 只用 `cls`）；critic 确实不同（0.70→1.25）⇒ 非对称 actor-critic 生效且没漏
- **超参对齐**：把 `runs\stage6\config.json`（v1）与 `runs\v2\b_red\stage1\config.json` 逐键 diff，差异**只有**该变的那几项（6 层、mb512、back_keys 单牌组、LR/熵、4a 开关、aux/future 系数）；`gamma 1.0 / lam 0.95 / clip_eps 0.2 / target_kl 0.03 / vf_coef 1.0 / grad_norm 1.0 / ema 0.995 / max_steps 2500 / max_free_moves 6 / reward milestone` 与 v1、与 PRNT 发布配置一致
- **LR 阶梯**与 PRNT README 六阶段一致，跨阶段 `lr_scale` 重置（前面实测过）
- **值域**：milestone 最大回报 ≈ 7.6（`4.0 胜 + 24 盲 ×(0.10/Boss 0.25)` = 7.6），训练用 `[-0.5, 8.2]`，不截断（顺手把 `ModelConfig` 里的默认 7.5 改成 8.2，免得以后直接构造模型时踩坑）
- **future-readout 尺度**：实测 `std(future_corr)=0.54` vs `std(策略 logits)=3.0` ⇒ 只是温和先验，没有把策略带跑
- **pytest 57 passed**（每轮改动后都跑）；`b_red` 单牌组链 + `--eval-seeds 200` + 双输出辅助头已重启生效

**与 AlphaDefect 仍然存在的差距（要不要补，你定）**

| 项 | AlphaDefect | 我们 | 说明 |
|---|---|---|---|
| 参数量 | 19.4–19.6M | **6.10M**（blocks 4.73M + heads ~1.0M + 嵌入 0.16M） | 差在**嵌入表容量**；可把 `center_emb` 加宽/再加卡牌嵌入（要重训） |
| 训练步数 | 1.3–6.7B / 角色 | **320M / 牌组** | 差 4–20×，本机 8GB 笔记本上 1.3B ≈ 5 天/牌组 |
| 特权输入丰富度 | 真实抽牌顺序 + 预抽好的遭遇 + 下一个随机敌人招式 + 预生成的本局内容 | 牌堆顶 8 张 + 牌堆/弃牌堆长度（42 维） | 可加：**下一底注 Boss/跳盲标签（Balatro 开局就 pre-roll 在 `round_resets` 里）**、牌堆顶 16–32 张、RNG 流（要改 obs → 重训） |
| 测试时搜索 | v0.111 rollout search（4 候选 / 32 rollouts / 两轮 sequential halving）+ v0.113 **information-set tree search**（Boss/精英战，32 sims，价值头做叶子）+ 实测 **+6pp** | 只有 rollout PIMC（top-K × W 世界，Common Random Numbers，阈值触发）；**没有 ISMCTS / sequential halving**；v2 的搜索增益**还没测** | 推理侧，不用重训；跑 `eval_search.py` 就能给出配对 McNemar 结论 |
| 消融 | 逐项报数（搜索 +6pp、练习 +3.6pp） | 5 项改动**打包成一次重训**，没有逐项消融 | 只能离线 A/B 推理侧（搜索开/关）；其余要另外跑对照 |

### 下一步（待做）

- `b_red` 六阶段链在跑（S1 → S6，约 31h）；跑完用 `eval_matrix.py` 对 `runs\v2\b_red\stage6\latest.pt` 出成绩单
- 之后：`eval_search.py` 量搜索增益；再决定要不要给 priv 加料 / 上 ISMCTS / 加嵌入容量（这些都要重训）
- 最后：辅助框（`ASSISTANT_PLAN.md`）
