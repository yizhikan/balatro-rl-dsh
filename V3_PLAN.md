# v3 重训方案（工作清单 + 进度）

> 目标：把 v2（b_red，金注 10.5%）的瓶颈逐项补上，跑到 **1.3B 步**、4 层、带回退阶梯 + Boss/重掷建模。
> 依据：[SpireNet v2.2](https://arxiv.org/abs/2612.14299)（A10 91.8%，**无搜索**，4M 小网在固定 GPU 小时下赢过 19M 大网
> +4.9pp；败局 76.5% 死在 Boss 房）+ 我们自己的实测（6 层吞吐 −44% 且金注没比 4 层好；reroll_boss 合法 0/200）。

## 🔴 现在在跑（2026-12-19 15:4x 重启：含贴纸/毁牌组合特征 + 早停阈值修正 + 逐阶段 BC 衰减）

- 命令：`.\scripts\train_stages_start.ps1 -Recipe v3 -Deck b_red -TrainSeeds 3 -FromStage 1 -ToStage 7`
- 链：`b_red_seed42 → seed43 → seed44`，每个种子 S1(20M) → S2(34.5M) → … → **S7(1.3B)**；
  run dir `runs\v3\b_red\seed42\stageN`、分阶段日志 `logs\v3_b_red_seed42_stageN.log`、
  状态 `logs\stages_v3_state.json`
- 配方里的关键开关：`--money-coef 0.1`、`--growth-shaping 0.03`、`--async-rollout`、
  `--expert-keys …（36 张）` + `--expert-bc-coef`（S1/S2 0.05 → S3 0.03 → S4 0.02 → S5/S6 0.01 → S7 0）、
  `--early-stop-kl-mult 3.0`、`--reward-mode milestone_ante`、`--retry-ladder 2,1,1`、
  `--reroll-practice-prob 0.30`、`--voucher-explore-bonus 0.02`；
  观测 `D_GLOBAL=312` / `D_PRIV=86` / `D_TOKEN=34` / `D_PREVIEW=18`
- 观测到的吞吐：4 层 / 异步 rollout，稳态 **4.5–4.6k sps**（GPU 6.5GB）；加了每候选成长两列之后
  先掉到 3.3k，把「每个候选都重新遍历小丑」改成「预取快照 + 复用缓冲」后回到 4.6k
  （`fill_joker_parts` / `count_grown` / `phi_from_totals`）
- 断电自动续训：`.\scripts\autoresume.ps1 -On -Recipe v3 -Deck b_red -TrainSeeds 3` 已配好
- 看状态 `.\scripts\train_status.ps1`；停 `.\scripts\train_stop.ps1`；跑完挑最好：
  `python src\ensemble_pick.py --glob "runs/v3/b_red/seed*/stage7/latest.pt" --seeds 400 --stake 8`

## 「留手叠 buff / 弃牌凑同花 / 触发型小丑」——先实测，再改

**问**：模型会不会「明明能一手过，却故意先出弱牌养小丑」？会不会「没同花但小丑吃同花，就早早弃牌凑」？
会不会用 DNA 那种「首手单张复制」的触发？

**实测**（`src\setup_play_probe.py`，v2 stage6 best，**200 局金注**，`logs\setup_probe_v2.json`）：

| 行为 | 数字 | 结论 |
|---|---:|---|
| SelectingHand 步数 | 13,293 | |
| 其中「有候选能一手清」 | 3,465（26.1%） | 且都还有余手 |
| **能一手清时：直接清** | **2,860（82.5%）** | |
| **能一手清时：留手（叠 buff）** | **0（0.0%）** | ❌ **完全不会**——纯贪心「分数最大化」 |
| 不能清时是否总挑最优一手 | 98.7%（n=4,588） | 就是一个 max-score 策略 |
| 弃牌：能一手清却先弃牌 | 13.1%（511 不含同花 / 36 可成同花） | 会「拖一手」，但基本不是在凑同花 |
| 弃牌：离过关还很远（best<0.35）就弃 | 44.1% | 弃牌主要用在**早期**（67% 发生在还剩 4 手） |
| **持 Square Joker 时 4 张牌出牌占比** | **73.4%**（不持有 6.9%，n=860/6,588） | ✅ **出牌「张数」已经会看小丑** |
| **200 局里持有 DNA 的战术步数** | **0** | ❌ 购物盲点：DNA 这种强牌从来没买过 |

⇒ 用户的直觉是对的：**「能过就先过」这个策略已经锁死**，它只会在「能过」的时候顺手用
Square Joker 喜欢的 4 张牌，**绝不会为了养成长而留手**；而「凑同花」只表现为 13% 的「拖一手」，
不是有意的弃牌规划；DNA 这种「首手单张复制」的触发**根本没机会用**，因为它根本没买。

**为什么**：reward 只给「盲注过关 / 底注 / 通关」，留手养小丑的收益要到几步之后才兑现，
PPO 的熵只有 ~0.6 nats（637 个候选上），几乎不可能靠随机探索发现「先出弱牌」这一手；
而且价值函数里也没有任何「小丑成长 = 未来更强」的显式信号。

**v3 对策（已装进正在跑的这轮）**：

1. **斩杀/留手感知**（`g[293..296]`）：「最优一手 / 剩余需求」、「能不能一手清」、「按最优一手打还至少需要几手 ÷ 现在剩几手」。
   把「现在收掉 vs 先养两手」变成一个**看得见**的决策，而不是要 trunk 从 637 行 preview 里自己聚合。
2. **凑牌距离**（`g[296..298]`）：手牌里最多的花色张数 ÷ 需要的张数、最长顺子链 ÷ 需要的张数。
   并且**按会改写牌型判定的小丑修正**：Four Fingers（同花/顺子只要 4 张）、Smeared（红桃=方块、黑桃=梅花）、
   Shortcut（顺子可跳一个点）——不然「离同花还差几张」会算错。
3. **小丑成长总览**（`g[298..300]`）：Σ叠筹码、Σ叠倍率（对数），以及 **DNA 首手可触发** flag。
4. **小丑成长势能整形（PBRS，`--growth-shaping 0.03`）**：
   `r += k·(Φ(s') − Φ(s))`，`Φ = symlog(Σ叠筹码) + symlog(Σ叠倍率) + symlog(4·Σ(X倍率−1))`；
   **终局/截断那一步把 Φ 记 0** ⇒ 整局 Σ shaping = −Φ(s₀) = 0 ⇒ **最优策略不变**（Ng/Harada/Russell 1999），
   只是把「叠小丑」的收益挪到当步，让留手养成长拿到即时梯度。单测 `test_growth_shaping_is_potential_based_and_return_invariant`
   就是逐局比较 shaping=0 与 shaping=0.2 的总回报差 < 1e-3。
5. 其它照旧：`future_play/disc` 的 12 步价值读数、`fut_meta`/`fut_*` 逐动作价值（会继承「这手弱牌将来值多少」）。

**翻了一遍公开做法**（没有能直接抄的现成方案）：
[Balatron](https://github.com/jarmstrong158/Balatron) 是「PPO 策略 + 前向模拟的**构筑规划器** + 战术启发式」的混合体
（850 维状态、joker 属性指纹，还在冲白注 ante 8），它的「规划」是靠**额外的前向模拟器**而不是靠 RL 自己学；
[RL for Balatro (arXiv 2610.39049)](https://arxiv.org/html/2610.39049v1) 用的是双策略 PPO（mean max ante 3/8）。
我们这边没有模拟器可当规划器用（没有从中间状态打整局的心算能力），所以选择：**把决策所需的事实摆到输入上**
（斩杀/留手、凑牌距离、成长总量）+ **PBRS 势能整形**把延迟收益搬到当步。这条路的依据是
Ng/Harada/Russell 1999 的 policy-invariance 结论（单测里做了逐局归零的验证）。

**还没做但记下来**（留给 v3 训出来之后看要不要加）：

- （**下一步验证**）等 v3 到 S2/S3，用 `src\setup_play_probe.py` 再跑一遍 200 局金注，
  看「能一手清却留手」的比率是否从 **0.0%** 上去了、DNA 是否会被买；这是这轮两个改动（成长建模 + PBRS）
  的**直接判据**。
- DNA 之类「触发型小丑」的**购物**不是战术问题，而是「商店里认不认得强牌」；如果 v3 仍然不买，
  下一步就是给「买牌」加一个「已知强牌先验」（比如按 jackdaw 的 rarity / 已知元数据加权），或者做一个
  「明显该买的牌」的专家标签（先验引导）。
- 「凑同花」的**期望**建模：现在给了距离 + 未见牌花色计数（`g[203..207]`），模型可以自己算抽到的概率，
  但没有显式的「弃 N 张后抽成同花的概率」特征。

## 状态总览

| # | 项 | 状态 | 代码位置 |
|---|---|---|---|
| 1 | 层数回退 4 层 | ✅ 配方已改 | `src/train_stages.py` `V3_MODEL` |
| 2 | 步数 1.3B（S6 500M + S7 stake-8 长尾 1.3B） | ✅ 配方已改 | `stages_v3()` |
| 3 | `--minibatch-size 8192` + `--ema-decay 0.9994` | ✅ | `V3_MODEL` |
| 4 | 三级回退阶梯（盲注→底注→整局） | ✅ 已实现+测过 | `train.py` `--retry-ladder` |
| 5 | 逐 Boss 死亡/通过表进评测 | ✅ 脚本 | `src/boss_report.py` |
| 6 | Boss 建模（boss embedding 替代标量） | ✅ | `model.py` `boss_emb` |
| 7 | 特权输入加料（牌堆顶 8→16、orbital choice、牌堆底张数） | ✅ 已编译安装（`D_PRIV=86`） | `obs.rs` / `constants.rs` |
| 8 | 重掷 Boss 可达性（构造练习局 + 买券探索奖励） | ✅ | `train.py` `construct_reroll_snapshot` / `voucher_explore_bonus` |
| 9 | 修 jackdaw 的 Luchador（卖 = 禁用 Boss） | ✅ 已编译安装 | `jackdaw-core/shop.rs` |
| 10 | 更细的里程碑奖励（过底注 +0.12） | ✅ 已编译安装 | `env.rs` `RewardMode::MilestoneAnte` |
| 11 | 集成 2–3 个种子的网络 | ✅ `--train-seeds N` + `src/ensemble_pick.py`（同协议冻结评测取最好） | `train_stages.py` |
| 12 | 吞吐工程：异步采样/更新重叠 | ✅ `--async-rollout`，实测 **4,246 → 4,681 sps（1.10×）** | `train.py` `_collect` + 双 buffer |
| 13 | 搜索扩到商店/Boss + sequential halving | 🔴 已测、负结果（宏观 1 步前瞻 −8pp）→ 不进 v3 | `macro_search.py` |
| 14 | 动作 token 化 / 逐动作价值 | ✅ 全部 11 个动作族都有逐候选价值（`future_corr` = 1377 维）；meta 9 项仍用 logits（固定 9 选项，无需指针 token） | `model.py` `fut_*` |
| 15 | 观测行优化 + 出牌类型/倍率/星球塔罗幻灵建模 | ✅ `D_GLOBAL 279→293→301`（+2 金钱、+3 消耗品类别、+9 手牌可成牌型、+3 斩杀感知、+2 凑牌距离、+2 小丑成长、+1 DNA 触发） | `obs.rs` |
| 19 | 留手叠 buff / 弃牌凑同花 / 触发型小丑 | ✅ 先实测（留手率 0/3465）→ 加 6 个特征 + PBRS 势能整形 `--growth-shaping 0.03` | `obs.rs` / `env.rs` / `preview.rs` |
| 20 | 小丑成长建模（含 DNA 复制 / Hologram 加牌） | ✅ 统一势 Φ + 每候选 ΔΦ（row16/17）+ 全局 3 维 + 每个小丑自己的成长 token 维；`D_GLOBAL=304` / `D_PREVIEW=18` / `D_TOKEN=34` | `obs.rs` / `preview.rs` / `env.rs` |
| 21 | 模仿学习（攻略「轮椅」行为克隆 + 退火） | ✅ 36 张名单；`--expert-keys/--expert-bc-coef/--expert-bc-steps`；`bc_loss 0.29→0.03` | `train.py` / `lib.rs` `get_center_keys` |
| 22 | 贴纸（永恒/易腐/租赁）+ 毁牌型小丑组合 | ✅ `D_GLOBAL 304→312`；Madness 纯赚 / Dagger 安全标志 | `obs.rs` |
| 23 | 复查修正：KL 早停阈值、BC 逐阶段衰减 | ✅ `--early-stop-kl-mult 3.0`（早停 10%→0）、S1→S7 系数 0.05→0 | `train.py` / `train_stages.py` |
| 24 | **组合自动发现机制**（挖签名→配对→引擎验证→接训练） | ✅ 116 候选 / 21 通过；`_fast.combo_probe` + 凑组合 BC 标签 | `discover_combos.py` / `lib.rs` / `train.py` |
| 16 | 搜索测量（400 局）→ 决定是否进 v3 | ✅ 完成（两次负结果，见下） | `logs/v2_search_b_red_400.json` |
| 17 | 消耗品/卡包/券建模 | ✅ 类别计数 + 逐动作价值头（买/用/开包/选包牌/买券各有 1–2 个价值输出） | `obs.rs` / `model.py` |
| 18 | 金钱规划 | ✅ aux 第 3 输出预测 12 步后的钱（`--money-coef 0.1`）+ obs 利息/闲置现金 2 维 | `train.py` / `obs.rs` |

## 用法

```powershell
# 只跑 b_red 一条链（S1→S7，1.3B 步）
.\scripts\train_stages_start.ps1 -Recipe v3 -Deck b_red
# 3 个种子（顺序跑，跑完按 eval 挑最好）
.\scripts\train_stages_start.ps1 -Recipe v3 -Deck b_red -TrainSeeds 3
# 截短（先验证再放大）
python src\train_stages.py --recipe v3 --deck b_red --cap-steps 120
# 逐 Boss 表
python src\boss_report.py --ckpt runs/v3/b_red/stage6/latest.pt --seeds 400 --stake 8
# 吞吐实测（同步 vs 异步）
python src\bench_async.py --updates 5
```

## 关键实测（写进方案的数字）

- **v1 vs v2 同期**（FINAL-3000，b_red，200 局）：v2@292.9M 金注 **10.5%** ＝ v1@311M 金注 10.5%（**持平，没有提升**）；
  白注 89.5% ＝ 89.5%。⇒ 特征/机制层改动的收益被 0.32B 步的算力上限盖住 → v3 把「量」放到第一位。
- **6 层 vs 4 层**：6 层吞吐 −44%，金注没赚（SpireNet 同结论）→ v3 回 4 层。
- **reroll_boss**：金注 200 局里合法 **0 次**；`Director's Cut` 出现在 58/200 局商店但机器人**一次没买**
  ⇒ 动作存在但不可达 → v3 构造化练习 + 探索奖励。
- **逐 Boss 死亡**（400 局，金注）：Boss 盲 198、非 Boss 159；死在哪一底注 `5:50 6:37 4:30 7:26 …`；
  最致命 `The Wall 28 / The Needle 18 / The Water 15 / The Mouth 12 / The Club 11 / The Eye 10 / The Arm 10 …`。
- **测试时搜索**（v2 stage6 best，100 局，W=32 K=6，ante≥5，阈值 0.92）：
  - 原版：greedy 9.0% vs search 9.0%，**b=0 c=0**（一次没翻盘）—— 因为终局值写死 8.0/-1.0 与 critic 叶子不同单位
  - 修好（终局用 `cum_rew`）：greedy 9.0% vs search **12.0%**，b=5 c=2，p=0.45（+3pp，方向对但不显著）
  - 代价 ~90× 时间（100 局 900s vs 9s）→ 需要 sequential halving / 缩决策面
- **「roll 开局」**（v2 stage5，400 局）：开局估值 AUC 0.48（看不出）、过小盲 0.52、
  **打完第 1 个 Boss 进商店 AUC 0.748**（筛掉最差 75% ⇒ 认真打的那局胜率 8.4%→16.8%，每赢一局 2711→1686 步）。
  ⇒ 这是**推理/辅助层**的东西，不进训练。

## 失败局诊断（`src\failure_analysis.py`，400 局金注，v2 stage6 best）

失败 362 局 / 通关 38 局（9.5%）。每盲注归一化（失败 13.1 盲 / 通关 25.6 盲）：

| 指标（每个清掉的盲注） | 失败局 | 通关局 | 通/失 |
|---|---:|---:|---:|
| **用星球牌** | 0.117 | 0.205 | **1.74** |
| **手里有钢铁牌的步数** | 0.161 | 0.448 | **2.77** |
| 用消耗品（总） | 0.222 | 0.313 | 1.41 |
| 开卡包 | 0.869 | 1.138 | 1.31 |
| 重掷商店 | 0.578 | 0.751 | 1.30 |
| 买优惠券 | 0.041 | 0.053 | 1.30 |
| 花钱 | $11.56 | $14.24 | 1.23 |
| 弃牌 | 1.593 | 0.904 | 0.57 |
| **买小丑** | 0.441 | 0.297 | **0.67（失败局买得更多）** |
| **卖小丑** | 0.391 | 0.297 | **0.76** |

⇒ 「不会换小丑」不成立（它买/卖的密度更高，是**churn**）；真正的差距在：**星球牌/钢铁牌/卡包/重掷/花券这些"把钱变成战力"的动作密度**。

**钱的轨迹**（`src\money_trajectory.py`，300 局）：
```
每个底注开始时的钱（中位）: ante1 $4 → ante2 $11 → ante3 $20 → ante4 $30 → ante5 $34 → ante6 $38 → ante7 $34
存活步里 钱≥$25（吃满利息上限）占 53.4%
商店阶段手上钱：均值 $31.5（中位 $32）
死亡时手上钱：均值 $11.3（中位 $8）｜通关 $16.9（中位 $9）
```
⇒ **囤钱是真的**：利息封顶是 $25（`$1/$5`，cap=$5），它却在 ante 4–7 揣着中位 **$30–38**——**超过上限的钱一分利息都不生**，等于把战力锁在手里。

## 金钱规划建模（v3 已做 + 待做）

**已做**（`--money-coef`，默认 0.1）：
- `aux_head` 从 2 输出扩到 **3 输出**：0=整局赢 / 1=当前盲注通过 / **2=12 步后的钱（dollars/25）**
- 标签取自 rollout 里的 obs 特征 `g[28]`，用与 future-readout 相同的 12 步窗口 mask；MSE loss；`metrics` 增 `money_loss`
- 冒烟：`money_loss` 0.062 → 0.0097
- 目的：让 trunk 显式学「花钱 → 未来现金/利息变少」的动力学，critic 才能把钱的影子价格估对
  （实测：+$2/+$5/+$10 每底注 ⇒ 通关率 10.0% → 16.7% / 24.2% / 37.5%，**每 $1/底注 ≈ +2.8~3.3pp**）

**待做**（依据上面两条实测）：
1. obs 加派生特征：`min(interest_cap, floor(dollars/5))`（当前 cashout 能吃的利息）、`max(0, dollars - 5*interest_cap)`（超过利息上限的闲置现金）
2. 商店/选盲注的**宏观 1 步前瞻搜索**（比较「花掉」vs「攒着」——这正是 §上面的 AUC 分析里信息最足的点）
3. 评测里加「囤钱」监控（`money_trajectory.py` 的 ante 中位钱数、≥$25 占比）

## v2 最终成绩（2026-12-19，FINAL-3000，400 局，b_red）

| 检查点 | 白注 S1 | 金注 S8 |
|---|---:|---:|
| v1 S6 最终（311M，共享网 4 层） | 89.00%（356/400） | 8.25%（33/400） |
| **v2 S6 latest（320M，b_red 6 层）** | **91.00%（364/400）** | **11.50%（46/400）** |
| v2 S6 best（280M） | 92.25% | 10.50% |

配对 McNemar（同一批 400 种子）：**白注 +2.0pp（p=0.32）**、**金注 +3.25pp（p=0.053）** → 方向为正、金注已到“勉强显著”的边上
（想显著得 1000–2000 局）。对照 PRNT 公布：白注 92.9 / 金注 17.7（全 15 牌组均值，b_red 单独约 10–25%）。

## 搜索的两次测量 —— 都是“没用”（结论：v3 不把搜索当依赖项）

| 搜索方式 | 结果 | 结论 |
|---|---|---|
| **战术 PIMC**（只搜出牌，ante≥5，W=32/K=6，400 局） | greedy 10.25% → search 11.00%（**+0.75pp，b=11 c=8，p=0.65**），80× 成本 | ❌ 无效（100 局时看到的 +3pp 是噪声） |
| **宏观 1 步前瞻**（选盲注/商店/开包，`prnt/macro_search.py`，120 局） | greedy 11% → 3%（**−8pp，p=0.02**）；排除免费排序动作 + v_tac/v_mac 刻度对齐（+0.25）后仍只剩 5% | ❌ 有害 |

**宏观前瞻为什么错**：它要跨 phase 比 Q。但 `v_tac` 与 `v_mac` 是两条不同 SMDP 链训出来的两个头，
绝对刻度不一致 —— 实测 `v_mac` 均值 1.70（phase 0/3/4）、`v_tac` 均值 1.32–1.45（phase 1/2/6），
差 ~0.25。于是「下一步落在宏阶段」的候选（如跳过盲注）系统性被看高，导致它老想跳盲注/不进盲注。
⇒ 要用宏观前瞻，得先有一个**统一刻度的价值头**（单一 GAE 链），或者把候选估值改成 rollout 估。

**还值得测的**：`roll` 类（同种子重试）在训练里已开；测试时搜索暂不启用。

## v3 清单核对（对照用户 2026-12-19 清单）

| 项 | 状态 | 备注 |
|---|---|---|
| 吞吐：采样/更新异步重叠 | ✅ 实测 **1.10×** | `--async-rollout`：roll 5.67s + upd 9.76s 串行 → 暴露 roll 0.00s + upd 14.0s；4,246 → 4,681 sps |
| 搜索扩到商店/Boss + sequential halving | 🔴 已试、负结果 | 见上表：宏观前瞻 −8pp；不做 |
| 集成 2–3 个种子（按 eval 挑最好） | ✅ | `--train-seeds 3` + `src/ensemble_pick.py`（同协议冻结评测多 ckpt 取最好） |
| 特权输入加料（牌堆顶 16 + 真隐藏信息） | ✅ | `PRIV_DIM 42→86`：16 张牌堆顶 + 本底注 orbital choice(3) + 牌堆底张数 |
| 更细里程碑奖励（过底注 +0.12） | ✅ | `milestone_ante`，值域 [-0.5, 9.0] |
| stake-8 长尾微调 | ✅ | S7：stakes 8×7+7、lr 6.25e-5、累积 1.3B |
| 动作 token 化 / 组合动作（出 A+弃 B） | ✅（按「逐动作价值」落地） | 11 个动作族的每个候选项都有 12 步后价值读数（`future_corr` = 1377 维）；meta 9 项仍用 logits（固定 9 选项、无指针 token），但同样有 `fut_meta(→9)` 逐项价值 |
| 对出牌类型/倍率建模 | ✅ | 原有 12 种牌型 ×(level, chips, mult, played, played_round) + preview 16 维含 chips/mult/牌型；**新增** `g[284..293]` 当前手牌能组出的 9 种牌型 flag（对子/双对/三条/顺子/同花/葫芦/四条/同花顺/五条） |
| 观测行优化、增多观测项 | ✅ | `D_GLOBAL 279→293`：+2 金钱（cashout 利息 / 超封顶闲置现金）、+3 消耗品类别计数、+9 手牌可成牌型 |
| 三级回退阶梯 | ✅ | `--retry-ladder 2,1,1` |
| 层数回退 4 层 | ✅ | `V3_MODEL` |
| Boss 建模（boss embedding） | ✅ | `boss_emb`（30×d，零初始化） |
| 重掷 Boss 可达性（构造练习局 + 探索奖励 + Luchador 补丁） | ✅ | `construct_reroll_snapshot` / `--reroll-practice-prob` / `--voucher-explore-bonus` / jackdaw `shop.rs` |
| 优惠券奖励建模 | ✅ | 探索奖励（买 DC/Retcon/Luchador，前 50M 步 +0.02 线性退火）+ 4 个券槽的逐券价值读数（`fut_voucher`） |
| `--minibatch-size 8192`、`--ema-decay 0.9994` | ✅ | `V3_MODEL` |
| 逐 Boss 死亡/通过表进评测 | ✅ | `src/boss_report.py` |
| 星球牌/塔罗牌/幻灵卡包建模 | ✅ | 类别计数 `g[281..283]` + 逐动作价值（`fut_consumable`(卖/用)、`fut_booster`、`fut_pack`、`fut_buy_shop`(买/买并用)）；开包后每张卡有 token 与 `center` 嵌入 |
| 步数 1.3B | ✅ | `stages_v3` |
| **金钱规划**（aux 头预测 12 步后的钱） | ✅ | `--money-coef 0.1`（已进 `V3_MODEL`），冒烟 `money_loss 0.062→0.0097` |
| **金钱规划**（obs 派生：cashout 利息 / 超封顶闲置现金） | ✅ | `g[279]`, `g[280]` |
| **金钱规划**（obs 派生：cashout 利息 / 超封顶闲置现金） | ✅ | `g[279]`, `g[280]`，`D_GLOBAL 279→293` |

## 吞吐实测（`src/bench_async.py`，v3 生产配置，`logs/bench_async.json`）

配置 = 4 层 / microbatch 1024 / 512 envs / T=128 / minibatch 8192 / `--compile` / 65,536 步一更新，各 5 次更新（丢前 2 次预热）：

| 模式 | 稳态 sps | roll | upd | 每 65,536 步 |
|---|---:|---:|---:|---:|
| 同步（`roll` 串行 + `upd`） | 4,246 | 5.67s | 9.76s | 15.43s |
| **异步（`--async-rollout`）** | **4,681** | **0.00s（被掩盖）** | 14.00s | 14.00s |
| | **×1.10** | | | |

**为什么只有 1.10× 而不是 1.5×**：采集里的 128 次前向本身要占 GPU（与更新抢同一块 4070），
再加上 Python GIL 争用，所以 `upd` 从 9.76s 涨到 14.0s（+44%）。被掩盖掉的是**纯 CPU 的 env 步进**那部分
（约 4s/更新）。⇒ 1.3B 步的墙钟从 ≈85h 降到 ≈77h。

## 优惠券「条件价值」建模（第八轮，2026-12-19 23:0x）

**思路**：优惠券值不值取决于状态（Crystal Ball 只有在「会囤消耗品」时才值、Observatory 要「消耗区有星球」、
DC/Retcon 要「Boss 危险」、Grabber 要「加手有用」）。之前模型只有券的 center 嵌入 + 一张已买券 one-hot，
「这张券买下去到底会发生什么」全靠从 32 个身份里猜。这一轮把「**买了会怎样**」直接算出来摆到输入上。

**做法（和别的预览一套）**：对商店里 4 个券槽，在 scratch 上**真的买一次**（`Action::RedeemVoucher(i)`），
再把关键状态的差填出来 —— 不写 32 张券的规则表，券怎么实现的就怎么算。`D_GLOBAL 342 → 390`
（4 槽 × 12 维，`g[342..390]`）：

| 维 | 含义 | 覆盖的券 |
|---|---|---|
| 0 | 现在能买（买得起 + 合法，和掩码严格一致） | 全部 |
| 1 | `hands` Δ /4 | Grabber / Nacho Tong |
| 2 | `discards` Δ /4 | Wasteful / Recyclomancy |
| 3 | `hand_size` Δ /4 | Paint Brush / Palette |
| 4 | `joker_slots` Δ /4 | Antimatter |
| 5 | `consumable_slots` Δ /4 | **Crystal Ball** |
| 6 | `interest_cap` Δ /25 | Seed Money / Money Tree |
| 7 | `reroll_cost` Δ /10 | Reroll Surplus / Reroll Glut |
| 8 | `ante` Δ /8 | Hieroglyph / Petroglyph |
| 9 | 商店友好度 Δ（discount/100 + shop_joker_max/4） | Clearance Sale / Liquidation、Overstock / Plus |
| 10 | 生成率 Δ = Σ log2(诱/护/星球/扑克牌速率)/2 | Hone / Glow Up、Tarot/Planet Merchant/Tycoon、Magic Trick/Illusion |
| 11 | **买了之后能不能重掷 Boss**（`boss_reroll_allowed()` 变真） | Director's Cut / Retcon |

「条件」这一半没写死：**Δ 特征 + 已有的全局量**（消耗品数 `g[25]`、星球/塔罗/幻灵持有 `g[281..283]`、
各牌型等级 `g[48..108]`、Boss id `g[46]`、金币/利息上限 `g[30]`、手数/弃牌）拼在一起，
模型只需要学「这组 Δ 在当前状态下值多少」——是价值学习问题，不是「认不认得这张券」的问题。

**没覆盖的**：Observatory（消耗区星球 ×1.5）、Telescope、Omen Globe、Blank —— 它们不改任何标量状态，
只能靠 center 嵌入 + RL 学（Observatory 的收益在未来得分里，值函数能学到）。

**验证**：`pytest` **76 passed**，新单测 `test_voucher_preview_features_consistent` 在真实商店里逐张核对：
Grabber → `hands Δ = +0.25`、Crystal Ball → `consumable_slots Δ = +0.25`、Paint Brush → `hand_size Δ = +0.25`、
Antimatter → `joker_slots Δ = +0.25`、Clearance Sale → 商店友好度 `+0.25`、Hone → 生成率 `> 0`；
且「能买」标志与 `ACT_REDEEM_VOUCHER` 掩码逐槽一致。
租用机重建后 `D_GLOBAL=390` 自检通过；**从 9.0M 步的检查点续训**（342→390 的权重靠
`load_state_dict_compat` 零填新列），没丢进度，**5.5k sps** 继续跑。

## 消耗品时机建模（第七轮，2026-12-19 22:0x）

**用户的问题**：模型会不会「买一张塔罗/幻灵，留着到 Boss 关再用」——比如发现手牌凑不够同花，
手里正好有张转花色的塔罗（Sun/Moon/Star/World），用掉就能凑 5 张同色；或者出牌前把剩下的手牌
用「变钢牌」的塔罗，或者给要出的牌加「再触发一次」的幻灵；等等。并且：这样加消耗品位的优惠券就有用了对吧？

**机制上本来就允许**：`write_action_mask` 里「用消耗品 / 卖消耗品 / 换小丑」是 **anytime** 动作
（盲注内、商店、开包中、选盲注都能用），选牌走「16 张手牌 + 确认/取消」子阶段。所以「买下来留着」是合法的。

**数据上的问题**（之前的 `failure_analysis`）：v2 的 `buy_consumable`（买**进背包**）= **0.07 次/局**，
v1 是 1.55；`use_Tarot` v2 1.30 vs v1 2.91。也就是说 v2 几乎只在「买了能立刻用」的场合买消耗品
（星球 / 审判 / 隐者这类不需要选牌的），**从不囤「需要选牌」的塔罗** —— 因为它的价值要等到用出去
那一刻才兑现，跟「留手叠 buff」是同一类延迟收益。

**这一轮补的**：

1. **每张消耗品的「效果预览」**（`D_GLOBAL 312 → 342`，6 个槽 × 5 维）：
   - `usable_now`：现在能不能用（和动作掩码里的 use-consumable 严格一致，单测卡住）
   - `needs_targets`：要不要选手牌
   - `best_tier_after`：用掉之后**手牌能组的最强牌型档位** /9
   - `can_flush_after` / `can_straight_after`：用掉之后能不能凑同花 / 顺子
   做法不是硬编码规则表：把候选目标（前 k / 后 k / 最多的花色 / 非那个花色 / 最大最小点数）放进
   scratch **真的用一次**该消耗品，再用 `hand_capability()`（和 g[284..292] 同一套判定）看结果手牌。
   **Rust 单测 `consumable_preview_predicts_flush_after_sun`**：4 张红桃 + 其它黑桃 + 手里的 The Sun
   ⇒ 用之前不能同花、预览里 `can_flush_after == 1`（找得出来）。
2. **专家 BC 名单加了 40 张值得囤的消耗品**（转花色 4 张 / 改点数 / 复制牌 / 删牌 / 钢牌 / 幸运 / 玻璃 /
   金卡 / 石牌 / 野生 / 审判 / 女祭司 / 皇帝 / 愚者 / 隐者 / 节制 / 命运之轮 + 幻灵们的 Sigil/Ouija/Aura/
   Familiar/Grim/Incantation/Cryptid/Immolate/Talisman/Trance/Wraith/Deja Vu/Medium/Hex/Ankh/Soul/Black Hole），
   共 **75 个 key**；标签仍是「**买**」= 买进背包留着（不是买并用），退火 50M 步。
3. 优惠券那条对得上：+消耗品位的券（如 Crystal Ball）配合「会囤牌」才有价值；券的 one-hot 在 `g[132..164]`、
   槽位数在 `g[26]`，都已在输入里，价值由 RL 自己估。

**验证/回归**：`cargo test --lib` 3 项全过、`pytest` **75 passed**；租用机重建扩展后
`D_GLOBAL=342 / D_PRIV=86 / D_TOKEN=34 / D_PREVIEW=18` 自检通过；重训已重启（**5.5k sps**）。
由于观测维度变了，旧检查点（312 维）没接着用，从 0 重跑（当时只跑了 0.7M 步，损失可忽略）。

## v3 复查 #3（第六轮，2026-12-19 20:0x）——消融定论：**异步 rollout 是元凶，已关掉**；迁到租用 4090

**A/B 结果**（`src\_ablation_async.py`，40 次更新 = 2.62M 步，其它参数全部相同，本地 4070L）：

| 配置 | 每次更新 | upd40 `mean_ante` | `approx_kl` | 结论 |
|---|---:|---:|---:|---|
| `--async-rollout` 开 | 14.35 s | **2.49** | 高 5–10× | 慢 |
| `--async-rollout` 关（同步） | 16.76 s | **3.86**（= v1/v2 的 3.8 一档） | 正常 | ✅ |

⇒ 1-update 滞后把**样本效率砍掉 55%**，换来的 17% 吞吐完全不值。`V3_MODEL` 里已删掉 `--async-rollout`
（功能保留为可选）。前面改回 `--minibatch-size 4096` 也对（8192 时每个 rollout 只有 8 个优化步）。

**租用机（AutoDL RTX 4090 24G）实测，一个容易踩的坑**：
容器 `nproc` 说 128 核，但 **cgroup CPU 配额只有 16 核**（`/sys/fs/cgroup/cpu.max = 1600000 100000`）。
实测吞吐：

| 跑法 | 每进程 sps | 合计 | 备注 |
|---|---:|---:|---|
| 单进程 × 16 线程 | **5,400** | **5,400** | ✅ 最优（roll 7.8s + upd 4.4s，GPU 只占 47%） |
| 单进程 × 32 线程 | 5,500 | 5,500 | 超卖无收益 |
| 2 进程 × 8 线程 | 2,300 | 4,700 | 比单进程差 |
| 3 进程 × 32 线程 | 600 | 1,800 | 线程互相抢，掉 10 倍 |

⇒ 这台的瓶颈是 **CPU 的 env 步进**（GPUU 只用掉 47%）。单种子 1.3B 步 ≈ **3.9 天**（S2 起
失败驱动让每步更贵 ≈ 3.8k sps），3 种子顺序 ≈ **11–12 天**。想更快只能换 CPU 核数更多的机型。

`src\train_stages.py` 顺带加了 `--seed`（并行单种子用）和 `--env-threads`；Linux 一键脚本
`scripts\{setup_linux.sh, train_stages_start.sh, run_v3_parallel.sh, remote_ctl.sh, train_status.sh, train_stop.sh}`
（pip/rustup/crates.io 都走清华镜像）。

## v3 复查 #2（第五轮，2026-12-19 19:0x）——抓到一个真问题：stage1 学得比 v1/v2 慢 2–3 倍

第一次完整跑完之后（stage1 20M ✅ 75.4 分钟、stage2 跑到 27.3M/34.5M），把 v1/v2/v3 **同一步数**的曲线摆在一起：

| 同一个 20M 步（stage1 结束） | v1（4 层 / mb 4096 / 同步） | v2（6 层 / mb 4096 / 同步） | **v3（4 层 / mb 8192 / 异步 / BC+Φ+aux）** |
|---|---:|---:|---:|
| train_win_rate | **62.1%** | 49.7% | **16.0%** |
| train_mean_ante | 7.36 | 6.77 | **5.28** |
| 白注 EVAL（200 局） | ~62% | 62.00% | **22.00%** |
| approx_kl（均值） | 0.0033 | 0.0093 | **0.0267** |
| clip_frac | 0.075 | 0.075 | 0.107 |

stage2 也一样：v3 在累计 27.4M 时 win 6.9% / ante 4.15，v2 在累计 25.0M 时 win 24.5% / ante 5.38。

**排查过的嫌疑（有用数据否决的，不猜）：**

- ❌ `--growth-shaping 0.03` 太大？→ `src\_probe_shaping_policy.py` 用 v2 stage6 best 逐局对比 k=0.03 与 k=0：
  **每步 |shaping| 只有 0.0026**（过一次盲注 +0.10），整局 shaping **标准差 = 0.0000**（完美逐局归零）⇒ 干净，不是它。
- ❌ 专家/组合 BC 标签太频繁？→ `src\_probe_bc_freq.py`：48,000 步里只有 62 个商店步、6 个标签
  （0.01% 的步）⇒ 太小，不是它。
- ❌ 4 层比 6 层差？→ v1 也是 4 层、同样到 62% ⇒ 不是它。
- ✅ **`--minibatch-size 8192` 把「每轮 rollout 的优化步数」砍半**：65,536/8192 = **8 步**，v1/v2 是 4096 → **16 步**。
  同样的数据只走了不到一半的优化步，学习速度直接砍半；而异步 rollout 的 1-update 滞后还会让
  `approx_kl`（从 epoch 开始就带一个更新量的偏移）看起来比同步大三倍。

**处理**：把 v3 的 `--minibatch-size` 改回 **4096**（零额外算力开销，等于把优化步数翻倍），配方其它项不动，
清空 `runs/v3` 重新起链（当时只跑到 27M/1.3B，损失 ~2.5 小时）。改完先看 stage1 的 EVAL 能不能回到 50–60% 一档。

**顺带修正两处之前算错的账**：

1. **步数是「累计」不是「每阶段各自从 0」**：stage2 的 `--resume` 会接 stage1 的 `global_step`
   （日志里 stage2 第一条是 `upd=281 step=18,415,616`），所以单种子总量 = **1.3B**（不是 2.239B）。
2. **stage2 之后的吞吐约 3.0–3.4k sps**（不是 4.4k）：失败驱动（阶梯快照 + 重练回放）让每步更贵。
   ⇒ 单种子 ≈ **5 天**（20M@4.4k 75min + 14.5M@3.2k 75min + 30M@3k 2.8h + 55.5M 5.1h + 80M 7.4h +
   300M 27.8h + 800M 74h），**3 种子 ≈ 15 天**（之前的 16–18 天偏保守，且理由算错了，纠正过来）。

**另一个要盯的点（没改，先记录）**：stage2 的**回放占比很高** —— 日志里
`阶梯 盲注/底注/整局=147/91/45`、`retry=288(6%)`，每更新约 450–530 局里过半是「同一局的回放」，
而 v2 stage2 是 27%。回放多了会牺牲状态多样性。等 stage1 的修正验证完，如果曲线还是慢，
下一刀就是 `--retry-ladder 2,1,1` → `1,1,1`（或加个概率闸）。

## v3 全面复查（第四轮，2026-12-19 15:4x）

逐项把 v3 清单对着**实际跑起来的命令行**核了一遍（`python src\train_stages.py --recipe v3 --deck b_red --train-seeds 1 --dry-run`）：

| 项 | 7 个阶段是否都带上 | 证据 |
|---|---|---|
| `--n-layers 4` / `--microbatch-size 1024` | ✅ S1–S7 | dry-run |
| `--minibatch-size 8192` / `--ema-decay 0.9994` | ✅ S1–S7 | dry-run |
| `--money-coef 0.1` | ✅ S1–S7 | dry-run + `metrics.jsonl` 有 `money_loss` |
| `--growth-shaping 0.03` | ✅ S1–S7 | dry-run |
| `--async-rollout` | ✅ S1–S7 | 日志 `roll=0.00s`，sps ~4.5k |
| `--expert-keys`（36 张）+ `--expert-bc-*` | ✅ S1–S7（系数逐级衰减，见下） | 日志 `[expert-bc] 名单 36 张…`，`bc_loss 0.29→0.04` |
| `--reward-mode milestone_ante` | ✅ S1–S7 | dry-run；值域 `[-0.5, 9.0]` |
| 三级回退阶梯 / 重掷练习 / 券探索奖励 / Boss 练习 | ✅ S2–S7（S1 故意不开，早期必死没意义） | dry-run + 日志 `阶梯 盲注/底注/整局` 计数 |
| `--eval-seeds 200`（BASE_COMMON）+ S4–S7 `--eval-stake 8` | ✅ | dry-run |
| `--lr-plateau-patience`（S4–S7） | ✅ | dry-run |
| 逐动作价值 / 观测 312 维 / Φ / 每候选 ΔΦ | ✅ | `D_GLOBAL=312`、`D_PREVIEW=18`、`D_TOKEN=34` |

**复查抓到并修掉的两个问题**（都是实测出来的，不是猜的）：

1. **专家 BC 的退火在每阶段重开**：`global_step` 是**每个 run 独立**的，所以 `--expert-bc-steps 50000000`
   在每个阶段开头都会从 0 重新算 ⇒ S6（500M）/S7（1.3B）里 BC 会重新拉满 50M 步。
   已改成**逐阶段衰减**：S1/S2 0.05 → S3 0.03 → S4 0.02 → S5/S6 0.01 → **S7 0**（长尾完全交给 RL）。
2. **KL 早停把更新整轮丢掉**：`metrics.jsonl` 里 `early_stop` 占比
   **5.1–7.6%（无 BC 的历史 run）/ 10.2%（带 BC）**，异步 rollout 的 1-update 滞后把 KL 顶过 1.5×target。
   早停那一步 PPO 一步都不走，等于把异步赚的 10% 吞吐又吐回去（v2 同步跑是 0/323）。
   已加 `--early-stop-kl-mult`（默认 1.5），v3 设 **3.0**（PPO 的 clip 本身已兜住），
   重启后前 10 次更新 **0 次早停**、sps 中位数 4,537。

**仍然是「有意不做」的**（不是漏）：搜索（两次实测都是负结果，见上文）、debug API（用快照 JSON 手术替代，
`construct_reroll_snapshot` 已经在用）。**仍是已知代价**：`--async-rollout` 天然 1-update 滞后。

**「别再有 v1 的问题」逐条对照**：v1 的坑是 ①15 个牌组共享一个网 → v3 单牌组一网 ✅；
②6 层吞吐 −44% → 4 层 ✅；③把无效搜索当依赖 → 搜索不进 v3 ✅；
④v1/v2 失败局特征（囤钱、塔罗用太少、不买卖换小丑）→ 金钱 aux + 逐动作价值 + 三个探针（`setup_play_probe`
/ `joker_pick_probe` / `money_trajectory`）在 S2/S3 复核。

## 组合**自动发现**机制（`src\discover_combos.py`，2026-12-19）

之前「疯狂+永恒」那种 combo 是我手工加的 —— 这次做成**机制**，四个环节：

### 1) 挖签名（读引擎源码，不读攻略）
`src\discover_combos.py` 把 jackdaw 的 `joker/*.rs` 切成 `fn` 块 + 分发表，给 114 个小丑抽出
`reads`（它**依赖什么**）与 `grants`（它**提供什么**）：

- `reads`：`hand_type:Straight`、`hand_size:4`、`cards_added`、`joker:J_X`、`eternal`、`face`、
  `suit:Clubs`、`money`、`discard`、`rule_shortcut` / `rule_smeared` / `rule_flush4`（读别的小丑改的判定）、`held_in_hand`
- `grants`：`grows:chips|mult|xmult|extra`、`adds_cards`、`is_copy`（Blueprint/Brainstorm）、
  `rule_shortcut` / `rule_flush4` / `rule_smeared`、`held_trigger`（Mime）
  ⇒ `logs/joker_signatures.json`

其中「改判定」的 4 张（Shortcut / Four Fingers / Smeared / Mime）根本不在 `joker/*.rs` 的分发表里
（用 `scoring.rs` 的标志位实现），要单独补签名，否则整类边都会缺 —— 这是第一版跑出来 `rule` 类为 0 时发现的。

### 2) 配对（grant 满足 read）
三种边：`rule`（改判定 → 吃这个判定的）、`copy`（Blueprint/Brainstorm → 有料的小丑）、
`sticker`（读了 `ability.eternal` 的小丑 → 会成长的其它小丑）。本次 **116 对候选**。

### 3) 在**引擎里**验证（新增 Rust `_fast.combo_probe`）
`combo_probe(joker_keys, hands=40, stake, seed, eternal_others)`：用 `debug_add` 把小丑塞进真引擎，
每手取当前最优子集打出去，返回 `(累计分, Φ 增量, 涨了几个, 涨的是谁, 打完还剩谁)`。
于是交互项 = `f(A+B) − f(A) − f(B) + f(∅)`，贴纸线再跑一遍 `eternal=True`。
判定标准（踩过坑后定的）：
- 两张都得**活到最后**（Ceremonial Dagger 会切右边那张、Madness 会毁随机一张 —— 那是「牺牲」不是协同）；
- 分数交互 > 2% **或**「只在组合里才成长」；
- 贴纸线只收「永恒贴纸让这对**变强**」（`eternal_gain > 0`）—— Dagger 恰恰要「能被切」的弹药，给它永恒反而变差，不该收。

**结果：116 → 21 对通过**（`logs/combos_verified.json`），例如：

| 组合 | 证据 |
|---|---|
| `j_blueprint` + `j_square` | 分差 +5617（+95.6%） |
| `j_blueprint` + `j_green_joker` | 分差 +24668（+78.9%） |
| `j_smeared` + `j_gluttenous_joker` | 分差 +14986（+78.1%） |
| `j_smeared` + `j_onyx_agate` / `j_arrowhead` / `j_seeing_double` | +77.9% / +46.0% / +35.1% |
| **`j_madness` + `j_green_joker`（永恒贴纸）** | 不加永恒 −6464；**加永恒 +17854** ⇒ 正是你点名的机制，自动挖出来的 |
| `j_madness` + `j_ice_cream` / `j_square` / `j_ride_the_bus` / `j_wee` | 永恒增益 +7248 / +7836 / +2323 / +48 |

### 4) 接进训练（不是硬编码名单）
`--combo-file logs/combos_verified.json`：训练时自动把 21 对组合变成**「凑组合」行为克隆标签** ——
手里已有 A、商店出现 B ⇒ 该买 B（与专家名单同一套 BC 损失、同一套退火）。
日志里会打 `[combo-bc] 已验证组合 21 对 → 凑组合标签已接入`。

**已知局限**（写在这，下一轮改）：① 挖签名靠正则，依赖 jackdaw 的命名；
② 验证只跑 1 个种子 × 40 手 × 白注，「靠开包加牌才成立的组合」（Certificate + Hologram）在这么短的
rollout 里显不出来 → 会漏；③ `copy` 类（Blueprint × 77 张）噪声偏多，可以再收紧到「有成长或倍率」的。

## 标签（贴纸）建模 + 毁牌型小丑组合（同第四轮，`D_GLOBAL 304→312`）

金注/紫注以上会刷 **Eternal（永恒）/ Perishable（易腐）/ Rental（租赁）**。token 上早就有这三个 flag
（`tok_feats[18..21]`），但**没有聚合层**，更学不出「疯狂 + 永恒」这种组合语义：

- `j_madness`（疯狂）：每个非 Boss 盲注选中时 **X+0.5**，并随机**毁一张非永恒小丑**；
  若其它小丑全是永恒的 ⇒ `pool` 为空 ⇒ **只涨不毁 = 纯赚**。
- `j_ceremonial`（仪式匕首）：盲注选中时毁掉**它右边那张**（非永恒的才毁）。

新增 8 维全局特征（都在 joker 区算，公开信息）：

| 维 | 含义 |
|---|---|
| `g[304]` | 永恒小丑数 / 8 |
| `g[305]` | 易腐小丑数 / 8 |
| `g[306]` | 租赁小丑数 / 8（每回合 -$3） |
| `g[307]` | 易腐里最少的剩余回合 / 5（没有 = 0） |
| `g[308]` | 非永恒小丑数 / 8 = **可被牺牲的弹药** |
| `g[309]` | 持有 Madness |
| `g[310]` | **Madness 在场且没有可毁的非永恒小丑 ⇒ 纯赚**（用户点名的组合） |
| `g[311]` | Ceremonial Dagger 在场且右边是永恒/空位 ⇒ 不会损失 |

单测 `test_sticker_combo_features_are_consistent`（范围、易腐 0 ⟺ 无易腐、`g[310] ⇒ g[309]`）；
另外抽查 `src\_probe_sticker_feats.py`：金注随机 rollout 1200 步里永恒 max 0.25、易腐/租赁 0.125，
说明这些特征真的会亮（Madness/Dagger 随机局里很少摸到，靠 BC 名单 + 贴纸特征一起学）。


### 1. 实测：是「一开始估值低」还是「没养成」？

探针 `src\joker_pick_probe.py`（v2 stage6 best，**240 局金注**，`logs\joker_pick_probe_v2.json`）：
对每个商店步的每个在售小丑槽，记录策略给「买它」的概率（合法动作 softmax）与实际买率，
按 key 聚合（成长型名单来自 `logs\growth_jokers.json`，从 jackdaw 实现里扫出来 25 个 + DNA = 26）。

| 组 | 种类 | 买概率（加权） | 买率 | 12 步价值读数 |
|---|---:|---:|---:|---:|
| 成长型 | 23 | **13.5%** | 13.6% | +0.0040 |
| 非成长型 | 149 | 9.8% | 9.8% | +0.0048 |

⇒ **「成长型 = 一开始估值就低」在整体上不成立**（它们平均比非成长型更愿意买），
`future_corr` 读数也几乎拉不开（0.002–0.006，基本持平）。

**但按小丑逐个看，有一整簇是 0.00%**：

| 买概率 | 小丑 |
|---:|---|
| 64% / 55% / 37% / 32% | Constellation / Green Joker / Ice Cream / Spare Trousers（**有当期数值，会买**） |
| 21% / 19% / 18% / 17% / 14% / 7.6% / 6.0% / 4.8% / 2.7% / 1.4% / 1.2% | Egg / Gift / Vampire / Flash Card / Square / Castle / Turtle Bean / Wee / Runner / Ride the Bus / Red Card |
| **0.00%** | **DNA / Hologram / Madness / Invisible Joker / Campfire / Obelisk / Hit the Road** |

⇒ 真正的病因是**「当期零收益 + 要主动养」的那一簇**：买下来当回合不涨分 → 价值评估低 → 不买 →
永远没机会养 → 更不知道它能涨。用户猜的「一开始比不养的小丑低」在**这一簇**上是成立的
（其余成长型其实已经会买）。所以**两头都要做**：
- 「养」的能力 —— 上一轮已加（Φ / 每候选 ΔΦ / PBRS）；
- 「买下来」的起步推力 —— 这一轮加**退火的专家行为克隆**（见下）。

### 2. 攻略调研（B站实况 + 强度榜）与「当前版本能否触发」验证

来源：B站「小丑牌 金注 轮椅」实况与字幕（BV1ihuezaEG2 等）、`balatrowiki` 小丑页、若干英文 tier list。
字幕里反复点名的组合：

| 社区点名 | 我们的 key |
|---|---|
| 跑步选手 + 捷径 | `j_runner` + `j_shortcut` |
| 全息影像 + 证书 | `j_hologram` + `j_certificate` |
| 选票 + 照片 | `j_hanging_chad` + `j_photograph` |
| 哑剧 + 男爵 | `j_mime` + `j_baron` |
| 红牌 / 闪示卡 / 疯狂小丑 / 吸血鬼 | `j_red_card` / `j_flash` / `j_madness` / `j_vampire` |
| 蓝图 / 头脑风暴 / Perkeo / Caino / Triboulet | `j_blueprint` / `j_brainstorm` / `j_perkeo` / `j_caino` / `j_triboulet` |
| 石头小丑、库存过剩、土星、水晶球… | `j_stone`、voucher、`c_saturn`… |

**验证**（`src\_check_joker_keys.py` + 扫 jackdaw 分发表）：
- 我们数据里 **150 张小丑**（与 1.0.1 系一致）；上面 36 个 key **全部存在**；
- **全部有实现**：34 个在 `joker/*.rs` 的分发表里；`j_shortcut` 走 `scoring.rs` 的 `shortcut` 标志，
  `j_duo` 走 `joker/mod.rs` 的被动倍率表 —— 都真的会生效；
- 有趣的是我们上一轮加的「凑牌距离」特征已经按 Shortcut 修正（`max_gap`），所以「跑步选手+捷径」在观测层面是对上的。

### 3. 新机制：退火的专家行为克隆（`--expert-keys` / `--expert-bc-coef` / `--expert-bc-steps`）

- 名单 = 20 张成长型 + 16 张核心倍率/复制/组合件（`V3_EXPERT_KEYS`，写进 `src\train_stages.py`）。
- 采样时在**商店阶段**：若 6 个货架上有名单上的小丑**且买得起（action_mask 合法）** → 给「买它」那个动作
  `ACT_BUY_SHOP_START + slot` 当专家标签，写进 `RolloutBuffer.expert_act`（int16，-1 = 无标签）。
- 更新时：`loss += bc_coef(t) · CE(masked_logits, expert_act)`，`bc_coef(t) = 0.05 · (1 − step/50M)` →
  **先带路、再退火让 RL 自己走**（就是用户说的「加个阈值价值，慢慢减回来」，只是这里施加在策略上而不是回报上，
  这样不会污染价值函数）。
- 新增 Rust getter `get_center_keys()`（`prnt.env.center_keys()` / `center_id_by_key()`），
  Python 侧按 key 查 center id，避免硬编码魔法数字。
- 实测头 15 次更新：`bc_loss 0.29 → 0.03`（策略确实在学「买这些牌」），macro 熵 0.78 → 0.09。
- 已知副作用：`--async-rollout` 下偶发 KL 早停（v3 前几轮就有 3–5/50 次，不是 BC 引起的，v2 是 0/323）；
  早停那一步 PPO 不做更新。

**验证手段（下轮看结果）**：v3 跑到 S2/S3 后再跑
`python src\joker_pick_probe.py --ckpt runs/v3/b_red/seed42/stage2/latest.pt`
看那 7 个 0.00% 的小丑有没有起来；同时 `src\setup_play_probe.py` 看留手率是否 > 0。

## 小丑成长建模（v3 第二轮，2026-12-19 15:0x 装好并重启训练）

**要解决的问题**：小丑的「成长」（Square Joker 叠筹码、Green Joker 叠倍率、Hologram 叠 X 倍率、
**DNA 往牌堆里复制牌**……）是 Balatro 的主要收益来源。第一轮只做到「总数 + DNA 首手 flag」，
逐手判断「这一手会不会喂小丑」还是得靠模型自己猜；而且 **DNA 这种往牌堆加牌的成长根本没进势函数**。

**这轮做的四件事**（都在 Rust 里算，`D_GLOBAL 301→304`、`D_PREVIEW 16→18`、`D_TOKEN 32→34`）：

1. **统一的成长势 Φ**（`obs::growth_phi`）
   `Φ = symlog(Σ叠筹码) + symlog(Σ叠倍率) + symlog(4·Σ(X倍率−1)) + symlog(牌堆多出来的牌)`
   - 第 4 项就是 DNA / Hologram / 卡包**往牌堆加牌**的成长（和开局张数比，`deck+hand+discard+play` 求和）
   - **踩到一个坑**：Balatro 的累加值不全在 `t_chips/t_mult` 上 —— Square Joker 把累计筹码存在
     `ability.extra.chips`（jackdaw 用 `set_extra_num("chips")`）。所以 `card_growth_parts` 还把
     `extra` 表里的**累加器键**（chips / mult / x_mult / value）算进来，常量键（`chip_mod` 那种）不算
     （否则买一张小丑 Φ 会凭空跳一下）。这个坑是 Rust 单测逼出来的。
2. **每个候选出牌的成长两列**（`preview` row[16]/[17]）
   - row[16] = `ΔΦ/2`：**这一手能喂多少成长**
   - row[17] = 涨了的小丑个数 / 4（按 `sort_id` 逐个小丑对齐比）
   - 算法不是在 Rust 里手写规则表，而是**把候选真打在 scratch 上再 diff 小丑计数器** ——
     所以永远是 jackdaw 自己的规则（Four Fingers / Smeared / Shortcut / 各种 `Kind::Before` 钩子全都自动对上）。
3. **全局三个数**（`g[301..304]`）：`Φ_now/10`、**上一步的 ΔΦ**（和 PBRS shaping 项同一个数 ⇒
   策略能把「刚才那手喂了多少」直接对上）、本手最好候选的 `ΔΦ/2`。
4. **每个小丑 token 自己的成长**（`tok_feats[32]/[33]`）：上一步**这个小丑**叠了多少筹码 / 叠了多少倍率，
   按 `sort_id` 对上前一步快照。这样「刚才那手让 Square Joker +4 筹码」就摆在那个小丑旁边。

**PBRS 势也换成同一个 Φ** ⇒ `--growth-shaping 0.03` 现在把「DNA 复制牌 / Hologram 加牌 / 叠筹码 / 叠倍率」
全都按同一步的即时梯度发出去，逐局仍然归零（策略不变，单测逐局没差 < 1e-3）。

**验证**：
- `cargo test --lib`：`growth_column_tracks_square_joker` —— 构造一张 Square Joker，
  断言 **4 张候选 row[16] > 0、5 张候选 row[16] == 0**（确定性正例，避免靠随机买到小丑）；
  `face_down_held_steel_does_not_leak` 依旧通过（零泄漏没破）。
- `pytest`：**70 passed**（新增 `test_preview_growth_columns_match_jokers`、`test_growth_phi_...`）。

**关于「有没有相似的解决方案」**：翻下来没有能直接抄的。公开项目（[Balatron](https://github.com/jarmstrong158/Balatron)、
[RL for Balatro](https://arxiv.org/html/2610.39049v1)、[BalatroAgent](https://huggingface.co/spaces/Agents-MCP-Hackathon/Balatron)）
里「养小丑」要么靠**手写启发式表**（按小丑配出牌形状），要么靠**前向模拟的构筑规划器**。
我们这里等价于「把两件事都做了」：手写的是**评测**（用 jackdaw 自己模拟候选，等于一个局部的前向模拟器），
决策仍然交给 RL，再用 PBRS 把延迟收益搬到当步。

## 动作 token 化 / 每动作价值估算 —— 落地方式

| 动作族 | token | 逐候选价值（12 步后） | 头 |
|---|---|---|---|
| 出牌/弃牌（637×2） | ✅ 每候选 token（子集池化 + preview） | ✅ | `future_play` / `future_disc` |
| 9 个 meta（选/跳盲注、重掷、结算、下一轮、跳过包、整理、两次排序） | ❌（固定 9 选项，无需指针） | ✅ | `fut_meta` (→9) |
| 买商店卡 / 买并用（6×2） | ✅ | ✅ | `fut_buy_shop` |
| 优惠券（4）/ 卡包（4）/ 选包牌（6）/ 卖小丑（12） | ✅ | ✅ | `fut_voucher` / `fut_booster` / `fut_pack` / `fut_sell_joker` |
| 卖消耗品 / 用消耗品（6×2） | ✅ | ✅ | `fut_consumable` |
| 选目标（16）/ 确认取消（2） | ✅ | ✅ | `fut_target_card` / `fut_target_ctrl` |
| 交换小丑（11）/ 交换手牌（15） | ✅ 相邻对 token | ✅ | `fut_swap_joker` / `fut_swap_hand` |

⇒ `future_corr` 现在是 `(B, 1377)`：**每个非法/合法动作位都有价值读数**，训练时只在被选中的动作位上用
12 步 returns 做监督（和出牌/弃牌同一套标签），推理时也不花钱（都从同一份 trunk 输出里算）。
设计取舍：meta 9 项没做 token 化（9 个全局动作没有"对象"可指），但价值读数补齐了；
真正需要"组合动作表达"的场合（出 A + 弃 B）在 Balatro 里一步只能做一件事，所以没有额外做。

## 待做

（v3 清单已全部落地，见上表。剩下的是**实验性**的、不进主链的项：）

1. 语义级搜索（只对「打哪手牌 / 选盲注」两处搜）——有 1 步前瞻负结果的历史包袱，等 v3 训出来再评估
2. 免费重掷 oracle 的蒸馏（重掷有 3.5% 绝对收益，但需要先有能学会它的网络）
3. 券/卡包内容的显式预测头（如果 v3 的金钱规划头证明有效再做）

## v3 已安装/已验证（2026-12-19 收尾）

- Rust 扩展重编译并安装：`D_GLOBAL=293`（+9 手牌可成牌型）、`D_PRIV=86`、`milestone_ante`、Luchador 卖出补丁 ✓
- `pytest`：**65 passed**（含新增 `tests/test_async_rollout.py` 3 项、`test_hand_type_capability_features_are_consistent`）
- v3 全参数冒烟（async + compile + money-coef + ladder + reroll-practice + explore bonus + milestone_ante）4 次更新跑通 ✓
- `V3_MODEL` 已含 `--money-coef 0.1` 与 `--async-rollout`

## v1 vs v2 失败局深挖（400 局金注，同种子，`logs\failure_analysis_v{1,2}.json`）

平均量（失败局 / 通关局）：

| 指标 | v1 失败 | v2 失败 | v1 通关 | v2 通关 |
|---|---:|---:|---:|---:|
| 步数 | 191.5 | 195.0 | 437.7 | 434.2 |
| 清掉的盲注 | 12.86 | 12.92 | 25.27 | 25.50 |
| 死在哪一底注 | 4.57 | 4.58 | — | — |
| 买小丑 | 5.45 | 5.66 | 7.45 | 8.02 |
| 卖小丑 | 4.83 | 5.18 | 7.70 | 7.26 |
| 买券 | 0.57 | 0.59 | 1.39 | 1.35 |
| 重掷商店 | 6.68 | 7.40 | 17.06 | 19.02 |
| 开卡包 / 挑卡 | 11.46 / 13.35 | 11.31 / 11.36 | 29.15 / 32.73 | 27.98 / 27.59 |
| 跳过卡包 | 0.49 | 0.69 | 2.09 | 2.54 |
| 用星球牌 | 1.75 | 1.36 | 4.88 | 4.80 |
| 用塔罗牌 | 2.91 | 1.30 | 7.76 | 2.91 |
| 用消耗品（总） | 4.66 | 2.65 | 12.64 | 7.72 |
| **买并用（buy&use）** | 1.56 | **2.81** | 6.21 | **10.17** |
| 手里有钢铁牌的步数 | 1.94 | 2.26 | 7.33 | 7.26 |
| 累计花掉的钱 | 145.3 | 150.5 | 352.3 | 358.0 |
| **结束时手上的钱** | **7.23** | **10.17** | **12.12** | **22.78** |
| 手上钱的最高值 | 40.5 | 45.0 | 73.2 | 74.8 |

**v1 → v2 的行为差异**：
1. **v2 更爱「买完就用」**（buy&use 1.56 → 2.81，通关局 6.21 → 10.17），**直接买进背包再用的变少**（buy_consumable 1.55 → 0.07，是同一件事的另一种走法，合计 3.11 → 2.88 差不多）；
2. **塔罗牌使用大幅减少**：失败局 2.91 → 1.30、通关局 **7.76 → 2.91**（这是最大的行为差）；星球牌基本持平（1.75→1.36，通关 4.88→4.80）；
3. **死时/通关时手上的钱更多**：失败 7.2 → 10.2、通关 12.1 → **22.8**（v2 明显更囤钱，尽管胜率更高）；
4. 挑卡比例降（13.35 → 11.36；通关 32.7 → 27.6），跳过卡包略增（0.49 → 0.69）；
5. 买/卖小丑次数略增（0.42→0.44 / 0.38→0.40 每盲），钢铁牌达标差不多，重掷商店略增（+10%）。

**v2 死于哪一底注**（`logs\boss_report_v{1,2}.json`）：v1 = 1:13 2:14 3:27 4:39 **5:59** 6:30 7:17；v2 = 1:22 2:8 3:21 4:36 **5:48** 6:40 7:20（v2 少死在 ante5，多死在 ante1/6）。
**Boss 致死率**：v2 The Wall 35.0%（v1 28.9%）、The Eye 27.6%（32.1）、The Mouth 21.1%（21.1）、The Needle 20.0%（26.6）、The Water 14.9%（7.6）。

⇒ **下一步值得盯**：① v2 的「塔罗牌使用锐减」是不是 2 输出 aux 头/新特征带来的副作用（值得下轮消融）；② 囤钱在 v2 里更严重（通关局平均留 $22.8）。

## 待装 / 待做

- ✅ **Rust 扩展已安装**（`D_GLOBAL=293` / `D_PRIV=86` / `milestone_ante` / Luchador 卖出补丁）：
  2026-12-19 重编译（`tools\cargo-target`）+ `uv pip install -e . --no-deps` + 冒烟验证通过。
- 剩下的大项（12/14/15/16）**全部做完**，见上面的「v3 清单核对」与「吞吐实测」。
- 下一步就是**跑 v3**：`.\scripts\train_stages_start.ps1 -Recipe v3 -Deck b_red`
  （run dir `runs\v3\b_red\seed42\stageN`，日志 `logs\v3_b_red_seed42_stageN.log`，状态 `logs\stages_v3_state.json`）**

## 第 9 轮 · 组合自动发现的宽版（消耗品 / 券），以及续训瞬态复核

### 1. 宽版组合发现：`src/discover_combos_wide.py`（引擎暴力扫，不写规则表）

上一轮 `discover_combos.py` 只覆盖「小丑 × 小丑」，还是靠挖签名筛候选（116 对 → 21 对通过）。
这轮补上消耗品 / 优惠券：**不做任何筛选，直接全量暴力扫**，全部在真实引擎里量交互项。

新增 Rust 能力（`crates/balatro-fast/src/lib.rs` + `jackdaw-core/src/debug.rs`）：

- `Game::debug_apply_voucher(center)`：让这张券「开局就当作已经买过」（写 `used_vouchers` + 跑
  `apply_to_run`，不经过商店、不扣钱）。没有它就没法测「券 × 小丑」。
- `_fast.combo_probe_ext(joker_keys, consumable_keys, voucher_keys, hands, stake, seed,
  eternal_others, use_consumables, low_roll)` → `(分数, Φ 增量, 涨了几个, 涨了谁, 结尾小丑, 用掉的消耗品)`：
  一次对局里可以同时带小丑 + 消耗品（放进槽、有合法动作就用掉）+ 券（当作已拥有）。
  `use_consumables=False` 是「留在槽里」语义 —— Observatory 那种「在手里才生效」的券只有这个语义测得出。
  `low_roll=False` 走真实 RNG（低滚下 Bloodstone / 8-Ball 这类**概率型小丑永远不触发**，整类测不出来）。

判据：对每一对 (A,B) 跑 4 局（∅ / A / B / A+B），交互项 `f(A+B) − f(A) − f(B) + f(∅)`；
**5 个种子（SYN1..SYN5）全部同号为正** 且中位相对提升 ≥ 2% 才算通过。单种子很容易骗人
（实测同一对在不同种子下能差 ±50%）。16,086 对 / 14 进程 / **73 秒**跑完。

结果（`logs/combos_wide.json` 全量，`logs/combos_verified.json` 里按类别限量进训练标签）：

| 类别 | 对数 | 通过（5/5 同号 + ≥2%） | 进标签 |
|---|---:|---:|---:|
| 消耗品 × 小丑 | 7,800 | **299** | 前 40 |
| 券 × 小丑 | 4,800 | **55** | 前 40 |
| 消耗品 × 消耗品 | 1,326 | **23** | 全部 23 |
| 消耗品 × 券 | 1,664 | **7** | 全部 7 |
| 券 × 券 | 496 | 0 | — |
| 小丑 × 小丑（上一轮签名法） | 116 | 21 | 全部 21 |

机器自己挖出来、人眼一看确实成立的例子（都是引擎量出来的，不是写的表）：

- `c_immolate × j_erosion`（+95%）：Immolate 烧掉 5 张牌 → Erosion 是「牌堆每少一张 +4 倍率」。
- `c_hanged_man × j_erosion`（+92%）：同一机制，烧 2 张。
- `c_ouija × j_onyx_agate`（整手变黑桃 → 黑桃给 X 倍率；单种子验证时也是 5/5 正）。
- `c_mercury × v_observatory`（+9.9%，**只有 held 语义测得出来**）：星球留在槽里，Observatory 给 1.5 倍率。
- `c_fool × c_mercury` / `c_fool × c_pluto`：Fool 复制上一张星球牌 → 同牌型再升一级。
- `c_judgement × c_hex` / `c_wraith × c_hex`：先造小丑再给 Hex 上多彩。
- `v_hieroglyph / v_petroglyph × j_bootstraps`（+70~85%）：降/升底注 → 回合数与钱变动的复利。

**这份名单是保守的（漏得多、错得少）**，局限写在 `logs/combos_wide.json` 的 `note` 里：

1. 探针里只有一条「每手挑剩分最高子集」的贪心策略，一局通常几手就死 →
   「要打很久才显出来」的成长型协同测不到（含 `j_ceremonial` 那种牺牲型也被判成 0）；
2. 塔罗的选牌目标用引擎给的默认合法选择，默认目标恰好没打在关键牌上时会测成 0
   （`c_sun` 这类改花色的最容易漏）；
3. 「两个都强 → 一起活得更久」会被记成正交互（`v_grabber × j_bootstraps` 就是），
   属于「值得凑」但不一定是严格意义的机制协同。

### 2. 训练侧：组合标签扩到消耗品 / 券

`expert_shop_labels`（`prnt/train.py`）：

- 「已持有」侧从只有小丑（`TOK_JOKER_START..12`）扩到 **小丑 + 消耗品**（`TOK_CONSUMABLE_START..6`）；
- 搭档落在**商店卡槽** → 照旧标 `buy`；搭档是**优惠券** → 新增标 `redeem_voucher`
  （券不是商店卡槽，以前整类漏掉）。
- 单测：`test_expert_shop_labels_covers_voucher_and_consumable_partners`、
  `test_wide_combo_probe_measures_known_synergy`（Ouija × Onyx Agate 必须正交互、
  `held` 语义不许把星球用掉）。**全套 79 passed**。

### 3. 续训瞬态复核（结论：不是崩了，已自愈并创新高）

`upd=185`（重启后第一个 update）看着像崩了：`ante=1.90 win=0.0% n=91 roll=26s upd=38s kl=0.0000`。
挖出来是**新环境池的统计假象**：512 个 env 全新开局，第一个 rollout 里「先结束」的
绝大多数是底注 1–2 就死的短局，所以 `mean_ante/win` 难看得离谱。证据：`upd=139` 是上一次重启的
第一个 update，指纹一模一样（`win=0.000 kl=0.0000 roll=26.65 upd=36.76`）。

真正的代价只有中间 3 个 update 的 KL 抖动（`kl 0.029/0.043/0.027`，触发了 early-stop：
`es=1`，优化器因为 `global_proj` 变宽清零后动量从头攒），随后完全恢复：

| update | 181–184（重启前） | 189–194（掉下去） | 258–260（现在） |
|---|---|---|---|
| ante | 6.26–6.36 | 4.80–5.37 | **6.70–6.95** |
| win | 35.5–40.0% | 13.9–20.3% | **49.4–51.8%** |

⇒ 一次重启 ≈ 15 个 update（≈3 分钟）的性能回吐，不值一提；以后可以放心为了改特征重启。

### 4. 自动关机守护（AutoDL 省钱）

`scripts/autoshutdown_when_done.sh`：后台等「最后一个阶段在 state 里 done」才 `/usr/bin/shutdown`；
训练进程不在了但没跑完 → 记一行日志就退出，**绝不误关机**（我会为了改代码随时停训练）。

### 5. 工具链踩坑（下次别再踩）

- 本地 `cargo build` 要 `$env:PYO3_PYTHON=<venv python>`，否则 `pyo3-build-config` 报
  `no Python 3.x interpreter found`。
- 本地 venv 里**没有 pip**，扩展是「`cargo build --release -p balatro-fast` 后把
  `target\release\_fast.dll` 拷成 `src\prnt\_fast.pyd`」。
- 本机 rustc 1.94.1 下 `jackdaw-core/src/rng.rs:75` 的 `v.isolate_lowest_one()` 是 unstable →
  改成等价的 `v & v.wrapping_neg()`（const 可用，输出一致）。

### 6. ETA 实测更正（S2 起比 S1 慢将近一半）

S1（白注、无 fail-driven）：`roll≈7.0s upd≈4.3s` → **5.8–5.9k sps**，20M 步 / ~63 分钟（实测 4.3 分钟是因为中途重启续跑 + `best.pt` 那个起点）。
S2 起（`--stakes all` + `V3_FAIL_DRIVEN`：boss-practice 0.20 / retry ladder / reroll practice）：
`roll≈14.8s upd≈4.2s` → **3.4–3.6k sps**。慢的原因主要是**状态更大**（金注/高底注下小丑+消耗品更多、
商店步骤更多 ⇒ 每步的预览计算更重）和练习局本身（`bp=4096, n=133, p_win=27.1%`）；
快照本身不贵（注释里的 0.5ms/个 × 0.35 采样率 ≈ 0.4s/更新）。

⇒ 从 S2 起点 16.8M 到 S7 的 1.3B，还剩约 **1.28B 步**：@3.5k sps ≈ **10.3 万秒 ≈ 1.19 天/10 亿步 ⇒ 约 4.2–4.3 天**。
（不是之前按 5.4k sps 算的 3.8 天；也因为 `--resume` 是**按累计 global_step** 走，S2 从 `stage1/best.pt`
恢复时 step=16.8M，不是 20M。）

## 第 10 轮 · v3 stage1 vs v1/v2 的对比，以及决定重跑 S1

### 1. 对比（`src/_compare_s1_v123.py`，v3 已剔除 3 次重启各污染的 15 个 update）

| 到达里程碑所需 update | v1 | v2 | v3 |
|---|---:|---:|---:|
| ante ≥ 3 / 4 / 5 / 6 | 29 / 44 / 68 / 102 | 27 / 45 / 69 / 109 | **29 / 46 / 72 / 116** |
| ante ≥ 7 | 192 | 178 | 没到 |
| train win ≥ 30% / 40% / 50% | 100 / 126 / 174 | 109 / 125 / 164 | **158 / 209 / 224** |
| eval 峰（dev500） | 76.6%（n=64，±6.1pp） | 70.5%（n=200，±3.5pp） | **55.5%（n=200，±3.5pp）** |
| train 峰 | 67.8% | 65.9% | 57.7% |
| 吞吐 | 4.2k sps | 3.3k sps | 5.7k sps |

**结论**：底注进度三版几乎同步，v3 慢在「把 ante≈6 变成赢」这一段（win≥40% 晚了 ~84 个 update ≈ 1.5–1.7× 样本效率）。
S2（stakes all）也同步落后：阶段内 +2.5M 步时 v2 ante 5.36/win 23.4% vs v3 5.20/19.3%。

### 2. 配置 diff 排除掉的项

`n_layers/d_model/minibatch/lr/aux_coef` 都一样（v2 是 6 层，v1/v3 是 4 层，而 **v1 同样 4 层且最快** ⇒ 结构不是主因）。
v3 独有的目标改动只有 4 个：`expert_bc_coef 0.05`（+组合标签，现在标签从 21 对扩到 131 对）、
`growth_shaping 0.03`、`money_coef 0.1`（辅助头）、`reward_mode milestone_ante`（+0.12/底注）。
另外 v3 期间重启过 3 次（upd 138/184/285），每次 ~15 个 update 污染，S2 起点 `stage1/best.pt` 是 upd 241
（= S1 最后 4.2M 步被丢掉了）。

### 3. 归因消融（本地 4070，`src/_ablation_s1_gap.py`，4 臂 × 8M 步 ≈ 40 分钟/臂）

`base` 全开 / `nobc` 只关 BC / `noshape` 关 shaping+money+退回 milestone / `obj_clean` 三项全关。
不占租用卡。判读点：+78 分钟时 `obj_clean` 出结果即可判定「目标函数改动是不是主因」。

### 4. 决定：删掉重跑 S1（租用机）

第一跑的前 20M 步带着 3 次重启污染、且 `best.pt` 停在 upd 241，**在租用机重跑一遍只要 ~61 分钟**（5.7k sps），
所以：
- 归档第一跑的日志与 metrics → `logs/archive_run1/`（`v3_b_red_stage1.log`、`metrics_stage1.jsonl`、`metrics_stage2.jsonl`、`state.json`）；
- `bash scripts/remote_ctl.sh stop` + `clean`（删 `runs/v3` + `stages_v3_state*.json` + 阶段日志）；
- `bash scripts/train_stages_start.sh --recipe v3 --deck b_red --train-seeds 1 --from-stage 1 --to-stage 7` 重新起链
  （配方一字未改，seed 42，便于和第一跑逐 update 对照）；
- 自动关机守护没停（它按「进程在不在 + stage7 是否 done」判定，重跑不会误触发）。

⏳ 待办：等 `obj_clean` 的归因结果。若指向 BC/shaping，趁 S1 刚跑完（或正在跑）立刻用改后的配方再重跑一次
（仍是 1 小时），并把 S3+ 的配方改掉；若指向 `milestone_ante`，改 `--reward-mode milestone` 后同样需要重跑。

## 第 11 轮 · S1 干净重跑的结果：之前那个「v3 慢 1.5–1.7×」主要是重启伤害

S1 重跑（租用机，无重启）**65.4 分钟**跑完 20,054,016 步（5.96k sps），S2 已自动接上
（`--start-from stage1/best.pt`，起点 step=20.05M ⇒ 这次没有丢掉 S1 尾段）。

| 每 40 update | v1 | v2 | v3 第一跑 | **v3 干净重跑** |
|---|---:|---:|---:|---:|
| 81–120 win / ante | 30.4% / 5.93 | 24.8% / 5.63 | 20.2% / 5.58 | **24.1% / 5.80** |
| 121–160 | 44.5% / 6.59 | 43.1% / 6.55 | 29.1% / 5.97 | **37.4% / 6.33** |
| 161–200 | 49.5% / 6.76 | 51.1% / 6.86 | 32.7% / 6.09 | **46.3% / 6.66** |
| 201–240 | 51.2% / 6.88 | 53.6% / 6.96 | 42.8% / 6.57 | **45.2% / 6.67** |
| eval 峰（n=200） | — | 70.5% | 55.5% | **61.5% @upd200** |

里程碑（update）：ante≥6 → v1 102 / v2 109 / v3r1 116 / **v3r2 102**；
win≥0.3 → 100 / 109 / 158 / **102**；win≥0.4 → 126 / 125 / 209 / **141**。

**结论（重要，之前判断错了）**：把 3 次重启去掉以后，v3 的 S1 基本回到 v1/v2 的水平（早期 ante/win 甚至更快）。
之前「v3 目标函数改动拖慢学习」的怀疑不成立 —— 我早先估计「一次重启只值 15 个 update」太乐观了：
从 v3r1 和 v3r2 的差异看，重启的伤害要 **~60–100 个 update** 才消化完（121–200 段差 8–14pp，241 之后才抹平）。
⇒ 操作纪律：**不要为了改一个特征频繁重启链路**，配置改动要攒着一起来；真要改就在阶段边界改。

残留的小差距：eval 峰 61.5% vs v2 70.5%（两者 n=200，差 9pp ± 4.8pp，边缘显著），
且 `ante≥7` 这一档 v1/v2 在 upd 178–192 就到了、v3 两跑都没到（但 train ante 均值差不到 0.2）。

本地 4 臂归因消融已按用户要求停掉（`base` 臂跑到 upd 31）；既然根因是重启，**这轮消融不再需要**。

## 第 12 轮 · v3 的加强项「有没有生效」——实测体检（不动租用机训练）

做法：把远端 `stage5/latest.pt`（139M 步）和 `stage1/latest.pt`（20M）拷到 `/tmp` 再下载到本地，
在本地 4070 上跑真 ckpt 驱动的行为探针（**不碰租用机**），加上训练日志里的指标聚合。

### ✅ 确认生效（有硬证据）

| 机制 | 证据 |
|---|---|
| **三级回退阶梯** | 训练指标 `ladder_blind/ante/run` 每次更新都有命中（S5 均值 116 / 60 / 43） |
| **Boss 练习局** | 日志 `bp=4096 p_win=19–32%`，`loss@5` 拉高练习难度 |
| **金钱 aux 头** | `money_loss` 全程非零（0.061–0.086） |
| **future 逐动作价值头** | `future_loss` 0.34–0.60 |
| **留手叠 buff**（消耗品时机/钢铁牌那套） | `setup_play_probe`：留手率 **0/3465=0% (v2) → 36/2788=1.3% (v3 S5)**；400 局金注「手里有钢铁牌的步数」2.26→**3.27**（+45%） |
| **消耗品使用** | 失败局「用消耗品」v2 2.65 → v3 **3.41**；「用塔罗牌」1.30 → **1.97**（+52%）；「买消耗品」0.07 → 1.59 |
| **成长型小丑偏好** | 商店买概率：成长型 0.069 vs 非成长 0.053（成长/非成长 = 1.30） |
| **特征块本身（单测 + 探针）** | 券预览/消耗品预览/券 one-hot/贴纸/成长 preview 都有单测；探针里 one-hot 恰 1 个 1 占 99%（其余全 0，无异常），出现过 13 种不同券 |

### ❌ 没生效 / 有坑（这轮抓到的）

1. **`reroll_practice`（重掷 Boss 可达性）从来没触发过一次** —— S2–S5 全部 `reroll_practice=0`。
   原因：它取的 `ante_snap` 是在「底注刚涨」那一刻抓的，那时代码在 `round_eval`（结算），
   而 `construct_reroll_snapshot` 校验 `phase == "blind_select"` 直接返回 None。
   实测复刻它的记账（`_probe_reroll_practice_block.py`，176 局）：`ante_snap` 的 phase **619/619 全是
   `round_eval`** → construct 返回 None **167/174** → **真正 0 次**。
   行为侧印证：400 局金注里 `reroll_boss` 动作 **0 次**（v1/v2 也是 0）。
   → 已修：新增 `bs_snap`（进入 **选盲注 phase 0** 时每底注抓一次）并优先用它。
   短测（`--reroll-practice-prob 1.0`）：`reroll_practice` 32 个 update 累计 **635 次**（修前恒 0）。
   已传远端；**S5 进程已加载旧代码，S6 起自动生效**（每个 stage 都是新进程，不用重启）。
2. **专家 BC 在 50M 步后彻底关闭**：`--expert-bc-steps 50M` 是硬闸（`global_step < 50M` 才收标签），
   所以 S4/S5 的 `--expert-bc-coef 0.02/0.01` 是**死配置**（`bc_loss` 在 S4/S5 全是 0）。
   这符合「退火到 0」的设计，但「逐阶段 BC 衰减」实际只在 S1–S3 前半段有效。
3. **BC 没有在行为上留下痕迹**：专家名单小丑的加权买概率 v2 0.134 → v3 S5 **0.083**（更低）；
   `j_dna / j_madness / j_castle / j_red_card / j_campfire / j_invisible` 仍是 **0.0000**；
   只有 `j_hologram`（0→0.530）和 `j_square`（0.139→0.374）明显改善。
   配上早先实测「BC 标签只覆盖 0.03% 的步」，结论：**0.05 的系数 × 50M 步 × 极稀疏标签
   ⇒ 梯度太小，被 PPO 直接淹没**。要真想起作用，得把系数提到 0.2–0.5 或把标签改成「商店里
   出现专家小丑时整段动作都算」这类更密的监督。

### ⚠️ 行为上「变了但不知好坏」的

v3 S5（139M）vs v2（320M），400 局金注失败局：**弃牌 20.1→12.7（−37%）**、**重掷商店 7.4→3.5（−53%）**、
**买小丑 5.7→3.7（−35%）**、结束时的钱 10.2→4.2、手上钱最高值 45→27。
方向上和「留手养小丑」的奖励一致（少弃牌、多留牌），但重掷商店/买小丑掉这么多值得盯着——
如果是 money aux + 成长 shaping 的副作用，S6/S7 低 LR 阶段应该会自己纠回来（v3 S5 还没跑完）。

## 第 13 轮 · v3.1（全部加强项落地）—— 从 S1 重新开始

用户点名要的 5 项 + 「改判定小丑要学出价值」+ 「要有高分指引」全部做完，新版本号 = **v3.1**，
**在租用机上从 S1 重跑**（run dir `runs/v31/...`、日志 `v31_b_red_stageN.log`、状态 `stages_v31_state.json`；
v3 的 S1–S5 成果留在 `runs/v3/` 不动）。

### 新增/改动一览

| # | 用户要求 | 实现 | 开关 |
|---|---|---|---|
| 1 | **高分指引**（每关尽力打最高分，别只求过线） | `env.rs`：清盲注时按 `log2(实际分数/目标分数)` 的余量再给 reward（1×→0，2×→0.05，4×→0.10） | `--score-margin-coef 0.05` |
| 2 | **改判定小丑要学出价值**（Smeared/Four Fingers/Shortcut） | ①`obs.rs` +11 维：持有/在售的规则小丑 flag、牌组花色集中度；②高分余量奖励让「更容易出同花/同花顺」直接变成可优化目标；③新颖度奖励保证它们会被买到（以前买概率 0.000） | 观测 `g[430..441]` |
| 3 | **Boss 规则建模**（不写 Boss 表，让引擎算） | `obs.rs` +4 维：手数上限比 / 弃牌上限比 / 手牌上限比（对 `starting_params`）、手里被 debuff 的牌占比 | `g[426..430]` |
| 4 | **Boss 课程**（自己学，不教打法） | ①**同状态换 Boss 反事实**：用选盲注快照换 Boss 重开，变体进练习池按自身胜负率打分；②**PLR² 打分**（`log(w)+staleness·陈旧度` 的 softmax + 10% 均匀混合）；③**ADR 难度带**（胜率出 [0.25,0.75] 降权到 0.15）；④**商店/盲注练习配比** 0.5 | `--boss-swap-prob 0.35` `--plr-temperature 1.0` `--plr-staleness 0.25` `--bp-band-low/high 0.25/0.75` `--bp-shop-mix 0.5` |
| 5 | **joker 买概率**（66 种从没买过） | ①**数据驱动的新颖度奖励**：按「该中心历史被买次数」给 `coef·退火/(1+count)`，替掉手写名单；②**自模仿 SIL**：赢局里的动作做加权回放、稀有购买额外加权；③**长视野 aux 头**：aux 头第 4 个输出预测「本局最终底注/8」（12 步未来头看不远） | `--purchase-novelty-bonus 0.02` `--sil-coef 0.02` `--ante-aux-coef 0.05` |

配套：`D_GLOBAL 426 → 441`、`aux_head` 3→4 输出、`RolloutBuffer` 新增 `ep_won_step / ante_target / ante_mask`、
`BossPracticeBuffer` 新增 staleness/temperature/band/shop_mix、`PurchaseCounts`。

### 这轮又抓到 2 个「静默失效」，都修了

1. **换 Boss 反事实恒 0** —— 一开始它拿的是 `bp_buf` 的快照，而那些是「盲注已选 / 商店」状态，
   `swap_boss_snapshot` 要求 `blind_select` ⇒ 永远返回 None（**跟 v3 的 reroll-practice 一模一样的坑**）。
   改成用 `bs_snap`（选盲注 phase 0 快照）后：本地烟雾 128 个 update 里 **boss_swap 命中 976 次**（修前 0）。
2. **SIL 会吃到「假赢」** —— 快照恢复出来的练习局偶尔带 `won=True`（烟雾里 1/17，ante 才 4）。
   加了硬闸：只有 `won 且 ep_ante ≥ 7.5`（真的过了 ante 8 的 Boss）才记进 `ep_won_step`。

### 验证

- 本地全套测试 **88 passed, 1 skipped**（新增 `tests/test_v31_features.py` 10 条：余量奖励单调非负、
  441 维不变量、新颖度按次数衰减、换 Boss 只动 blind_select、PLR 带内优先/陈旧度优先、商店配比、
  **手工造赢局调 ppo_update 验证 sil_loss>0**、ante_loss>0、aux 头 4 输出）。
- 本地 v3.1 全配置烟雾（128 updates）：`boss_swap 976 / reroll_practice 119 / ladder 340+3853+3444 /
  novelty_events 65 万 / sil_loss 22 个 update 非零 / ante_loss 128 个 update 非零`。
- 租用机重建扩展（`D_GLOBAL=441` 自检通过）+ `tests/test_v31_features.py` 9 passed。
- v3.1 S1 已在租用机跑起来（`upd=15 step=983,040 sps=5,441`），新指标里 `novelty_events / ante_loss /
  bc_loss / money_loss` 非零；`boss_swap / reroll_practice / ladder` 在 S1 为 0 是**设计如此**
  （S1 的 args 没有 `V3_FAIL_DRIVEN`，这些机制从 S2 起才开）。
- 自动关机守护已改成盯 `stages_v31_state.json` 的 `b_red/stage7`。

### 顺带清理

本地发现一条 **10:31 启动的旧 v3 本地链**（`runs/v3/b_red/seed42/stage1`，在 4070 上跑到 upd 237），
它占着扩展文件导致装不上新 `_fast.pyd` ⇒ 已停掉（主训练在租用机，本来就该只有一条）。

## 第 14 轮 · 顺序预览（g[441..467]）—— 不重启，S4 起自动生效

用户点出的真问题：小丑/手牌**顺序**的价值（`j_hanging_chad`/`j_photograph` 看「最先打出的那张」、
`j_blueprint`/`j_brainstorm` 复制邻居、`j_ceremonial` 吃右边那张）在 `play_previews` 里是**隐式**的 ——
只对当前顺序算分，模型看不出「换个顺序能多打多少」。而实测它确实乱换：只剩 0.10 的余量。

### 做法（引擎差分，不写策略表）

`preview.rs::compute_order_previews`：从 previews 里取**当前最优那个子集**（`row[0]` 最大），
然后对每一对相邻小丑（i↔i+1，11 槽）和每一对相邻手牌（15 槽，打同一批牌、按新顺序排）在 scratch 上
真打一遍，量 `Δlog2(新分数/当前分数)`，clamp ±1 写进 `g[441..467]`。

- **只在「场上存在位置敏感小丑」时才算**：`j_blueprint / j_brainstorm / j_hanging_chad /
  j_photograph / j_ceremonial`（引擎事实，`order_preview_relevant()` 判）。其余情况整块写 0，
  所以几乎不摊吞吐（代价 = 26 次 clone+step ≈ preview 的 4%，且只在持有这 5 张之一时）。
- 有背面朝上的手牌时**跳过**（下标映射会变，宁可不给信号）。
- `D_GLOBAL 441 → 467`。

### 顺带把「换位空转」的量摆出来了（没动，先记录）

100 局金注 greedy 的决策分布（`src/_probe_swap_order.py`）：

| | v3 S5 | v2 |
|---|---:|---:|
| `SwapJokerRight` | **9,199 / 25,170 = 36.6%** | 7,187 |
| `SwapHandRight` | 1,477 = 5.9% | 351 |

且**有没有位置敏感小丑几乎不影响换位率**（v3 S5：50.1% vs 41.8% 的步在换位）⇒ 现在基本是
无差别空转（每步 −0.001）。要么把 `max_free_moves` 6→4，要么把自由动作惩罚调大，留给下一轮。

### 不重启就把新特征接上了（用户要求）

- 远端**原子替换** `.so`（先写 `.tmp` 再 `mv`）：正在跑的 S3 进程 mmap 着旧 inode，没被打断
  （`cp -f` 原地覆盖会让运行中的进程读到半新半旧的页 → 段错误，这个坑这次换成 `mv` 了）。
- S4 会从 `stage3/latest.pt`（441 维）续训、加载 467 维模型 —— 用
  `src/_check_v31_resume.py` 在远端提前验过：`(256, 441) → 467` 零填成功、forward 正常。
- 单测：Rust `order_preview_sees_hanging_chad_position`（Chad + 同花 → 换位分数必须变，4 passed）；
  Python `test_order_preview_block_is_bounded_and_zero_without_positional_jokers`（不越界、无脏值）
  + `test_order_preview_fires_with_hanging_chad`（**真 ckpt 跑 900 步，必须出现非零** —— 防
  「又一个恒 0 没人发现」）。本地 90 passed / 1 skipped；租用机 `test_v31_features` 11 passed / 1 skipped。

## 第 15 轮 · v3.1 第一次修订：关掉 SIL + 新颖度奖励，S4 重跑

### 为什么改

S3/S4 的同窗口对比（相同累计步数）显示 v3.1 落后 v3：

| 窗口 | v3 ante / win / 熵 | v3.1 ante / win / 熵 |
|---|---|---|
| S3 60–65M | 4.93 / 8.3% / 1.86 | 4.68 / 4.8% / **1.44** |
| S4 66–74M | 5.06 / 11.0% / 1.95 | 4.76 / 5.9% / **1.42** |

两个嫌疑：
- **`--purchase-novelty-bonus 0.02`**：逼模型买冷门道具。白注（S1/S2）没影响，但**紫注/金注钱紧**时等于持续烧钱
  —— 与「只在 stake 6+ 变差」的形态吻合；
- **`--sil-coef 0.02`**：自模仿 = 二值加权的「对赢局动作做 BC」。对 on-policy 数据，BC 的期望梯度本身就是 0，
  起作用的是**选择偏差**（只在赢局上加权）⇒ 只压低熵、不含 advantage 正负信息（熵 1.86→1.40，S2 就开始了）。

### 改了什么

`src/train_stages.py::V31_EXTRA`：`--purchase-novelty-bonus 0.0`、`--sil-coef 0.0`（**保留开关不删**，方便以后单独 ablation）。
其余全留：`--score-margin-coef 0.05`、`--ante-aux-coef 0.05`、`--boss-swap-prob 0.35`、PLR/ADR/shop-mix、顺序预览（467 维）。

### 怎么改的（`scripts/restart_v31_from_s4.sh`）

1. 停链 + 停守护（`pkill` 后**复查**，还有就 `-9`）；
2. 归档旧 S4 证据 → `logs/archive_v31_s4_run1/`（日志 + metrics + state）；
3. **删掉 `runs/v31/b_red/stage4`** —— `train_auto.py` 只要看到 run-dir 里有 `latest.pt` 就会续，不删就白改；
4. 状态文件里摘掉 `b_red/stage4`（S1–S3 保持 done，链会自动跳过）；
5. 重启链 + 重启自动关机守护（盯 `stages_v31_state.json`）。

⚠️ 踩的坑：第一次跑这脚本时非交互 shell 里 **没有 `python`**（PATH 里没 conda）⇒ 状态文件没被改；而且
`pkill` 没打掉老进程 ⇒ 链启动被「已经有训练在跑」拦住。已在脚本里修（顶部导出 PATH + `pkill -9` 兜底 + 复查）。

### 结果（18:20:29 重启）

- S4 从 `stage3/latest.pt`（step 64,552,960 / upd 985）**重新开始**，参数 5,311,780（467 维，顺序预览全程在场）；
- 指标核对：`sil_loss = 0`、`novelty_events = 0`、`ante_loss ≈ 0.026`（长视野 aux 仍在）、
  `boss_swap ≈ 72/update`、`reroll_practice ≈ 37/update`、`ladder` 正常；
- **吞吐顺手恢复了**：`t_upd` 6.4s → **3.5–4.1s**、`t_roll` 15.5s → **13.0s**、sps 3.11k → **3.85–3.97k**
  （= v3 的 S4 3.87k）。之前我本地 A/B 判「SIL 开销 ≈ 0」是错的 —— 那两个项不但伤行为，还让每次更新多花 2.3s。
  ⇒ ETA 回到 ~4 天（12/24 傍晚）。

## 第 16 轮 · v3.1 第二次修订：值域 bug + 余量项封顶 + boss-swap 降频（S4 再重跑）

### 找出一个真 bug：余量奖励把整局回报顶出 HL-Gauss 值域

`--score-margin-coef 0.05` 时：整局总回报 **均值 2.22 → 3.40、最大 9.59 → 12.59**
（`src/_probe_margin_scale.py`，v3 S5 ckpt 金注 240 局）。而 `hl_gauss_probs` 会把目标
**clamp 到 `[value_min, value_max]` = `[-0.5, 9.0]`** ⇒ 值目标被截断，critic 分不出
「碾压局」和「刚好过」，advantage 跟着歪。

**第一版修法（错的）**：把 `v_max` 按系数放宽到 13.0。结果 `train.py` 的续训体检直接拒收：
`检查点 ... 的 model_config 与当前参数不一致: {'value_max': (9.0, 13.0)}` ——
**value 头的 bin 边界是模型 cfg 的一部分**，改它就用不了旧 checkpoint（train_auto 于是
5 秒一轮疯狂重启，白烧了 10 分钟）。教训：值域**不能**在续训中途改。

**第二版（落地）**：
- `env.rs`：余量项 `term = log2(margin)` 的 clamp 由 2.0 → **1.0**（只算到 2× 目标）
  ⇒ 每关余量 ≤ coef、整局 ≤ 24·coef；
- `train_stages.py`：`--score-margin-coef 0.05 → **0.02**` ⇒ 整局最多 +0.48，
  实测最大回报 9.59 → **10.2 量级**（和 v3 自己的 9.59 同一档，值域仍是 9.0）；
- `train.py::_value_range()` 保留原来的 9.0（并写清楚「为什么不能放宽」）。

### 另一个发现：boss-swap 把练习配比打乱了

S4 65–73M 同窗口（每 update 平均）：

| | 完整局 | 练习局 | p_win | retry | ladder | boss_swap |
|---|---:|---:|---:|---:|---:|---:|
| v3 | 436.9 | 107.7 | 0.26 | 305 | 305 | — |
| v3.1（boss_swap 0.35） | 349–384 | **202–222** | **0.12** | 258–284 | **122–134** | 93–102 |
| v3.1（boss_swap 0.15，现在） | — | — | 0.16–0.20 | 311–321 | 113+57+25=195 | — |

boss_swap 抢在 ladder 之前吃掉了「整局结束」的时机 ⇒ 练习占比翻倍、整局样本变少、
ladder 命中砍半。已把 `--boss-swap-prob 0.35 → 0.15`。

### 现在的 v3.1 S4 配方（19:11:50 重启，从 stage3/latest.pt 起）

`score_margin_coef 0.02`、`sil_coef 0`、`purchase_novelty_bonus 0`、`boss_swap_prob 0.15`、
`ante_aux_coef 0.05`、PLR/ADR/shop-mix 0.5、顺序预览（467 维，全程）。
续训体检通过（v_max 未变），`upd=993`、`sps 3.65k`、`t_upd 3.9s`（= v3 水平）。

### 别忘了的旧账

- S3 结束时 stake-6 eval 8.5%（v3 13.0%）、S4 头三个金注 eval 3.5/3.0/3.5%（v3 4.5/7.0/6.5%）
  —— 这两个差距**不是** SIL/novelty 造成的（关掉后同窗口 ante/win/熵几乎没动），
  现在的候选只剩：`score_margin`（已封顶 + 降系数）、`ante-aux`、`boss-swap 配比`（已降频）。
- 本地全套测试 **91 passed / 1 skipped**；租用机 `test_v31_features` 12 passed / 1 skipped。

---

## 第 17 轮 · 专职 reroll 练习 env（把「重掷 Boss」从 0.05% 拉到几个 %）

**用户要求**：「专门分配一部分 env 一直跑 reroll 练习局（让它在 batch 里占比从 0.05%
到几个 %）」。

### 为什么必须这么做（数字）

修好 `bs_snap` 之后（`ante_snap` 是 round_eval 不是 blind_select，见第 16 轮），
`reroll_practice` 每 update 命中 ~31 次 —— 但整批是 65,536 步 ⇒ **占 0.05%**。
而策略给 `ACT_REROLL_BOSS` 的概率只有 **1.2%**（133 个手工构造的 DC 局面里只有 1 个
选它，0.8%）⇒ 每 update 只采到 **~0.4 个**该动作。梯度信号约等于 0，**死锁**：
学不会 → 不选 → 采不到 → 学不会。

### 两次静默失效（都是「训练器真喂给它的数据」没测到）

1. `bs_snap` 采集块被包在 `if ladder_enabled:` 里 ⇒ 没有 retry-ladder 的配置里
   永远抓不到选盲注快照。已把采集块移到闸门外（闸门改成
   `reroll_practice_prob > 0 or reroll_practice_envs > 0`）。
2. 触发条件用了 `last_ante[i] >= min_ante`，而 `last_ante` **只在 `ladder_enabled`
   分支里维护** ⇒ 没有 ladder 时恒为 0、条件永不成立、练习一次都不造。
   改用 `batch.ep_ante[i]`（本局结束时的底注，与 ladder 无关）。
   —— 这条是 `test_dedicated_reroll_envs_and_forced_exploration_fire` 抓出来的。

### 落地的机制（train.py）

- `--reroll-practice-envs K`：**前 K 个 env 是专职**，每局结束都无条件构造
  「高致死 Boss + Director's Cut + ≥$10」的选盲注局面（不看 `--reroll-practice-prob`）。
- `--reroll-practice-force-prob p`：这些 env 在「能重掷 Boss」的决策点上，
  以概率 p 把动作强制成 `ACT_REROLL_BOSS`（logp 仍按最终采到的动作算 ⇒ PPO 比值
  仍是 on-policy，不会有 off-policy 偏差）。
- **循环练习**（本轮新增的关键一步）：专职 env 的重掷决策点刚走完，立刻从当前
  （重掷后的）选盲注快照再造一份「新致死 Boss + DC + $10」局面 ⇒ 这批 env 一直泡在
  reroll 练习里，**约每 2 步一个决策点**，不再依赖「整局打完」这个稀有事件，
  也不再和 ladder / boss 课程抢时机。
- 新指标 `reroll_force`（强制命中次数）与 `reroll_practice`（构造次数）一起写进
  metrics.jsonl —— 恒 0 就是坏了。

### 实测占比（以及为什么第 5 版只到 0.15%）

第一版（只认 `reroll_decision`）：专职 env 造出练习局面 → 下一步是决策点 →
**策略有 50% 概率不选 RerollBoss 而是挑个盲注开打** ⇒ 那一轮 env 就离开练习、
要等整局打完才回来。生产实测占比卡在 **~100/upd = 0.15%** 上不去。

第二版（armed，现在的实现）：构造过一次的专职 env 一旦**回到选盲注（phase 0）**
就立刻再造一份练习局面（`bs_snap[i]` 在构造时清空、只在决策点那步重新抓 ⇒
天然保证「每次构造之后先采一个决策点」，不会空转）。

用**真 checkpoint**（`stage4/latest.bak.pt`，金注 6,7,8,8，`min_ante 4`）在租用机上
跑探针（64 env 里 8 个专职 = 12.5%，每 update 4096 步）量到的稳态：

| force | `reroll_practice` | `reroll_force` |
|---:|---:|---:|
| 0.5 | 0.73%（30/upd，还在爬） | 0.37% |
| 0.9 | **2.37%**（97/upd） | **2.22%**（91/upd） |

（第一版 force 0.5 在同条件探针里是 0.30% 合计 ⇒ armed 版快了 2.5×。）

生产配方定为 **`--reroll-practice-envs 48`（9.4%）+ `--reroll-practice-force-prob 0.85`**
⇒ 预计 **2–3%** 的 batch 是 reroll 决策点、其中 ~2.3% 是强制采到的 `RerollBoss`。
对照：修好 `bs_snap` 后是 0.05% / 每 update 只有 **0.4 个**该动作。

**生产实测（重启后 12 分钟，已到稳态）**：`reroll_practice` 573 → 1218/upd、
`reroll_force` 486 → 1011/upd ⇒ **1.86% / 1.54%** 的 batch（每 update 约 1000 个
`RerollBoss` 样本，是原来的 **~2500×**）。同时 `ante=5.09–5.13`、`ent=1.36–1.41`、
`sps≈2.5–2.9k`、`t_upd≈4.3s` 都没被拖坏。（想再往上调就加 `--reroll-practice-envs`
或 force，但每加一次都要重启链 = 60–100 个 update 的过渡，所以先按 1.9% 观察。）

探针：`python src/_probe_reroll_share.py --envs 64 --dedicated 8 --force 0.9 --steps 16384
--stakes 6,7,8,8 --min-ante 4 --start-from runs/v31/b_red/stage4/latest.pt`
（会从 checkpoint 里抄 `model_config`，并把 `total_steps` 设成 `step + 想量的步数`）。

### 顺手修的运维坑

`scripts/start_v31.sh` 原来是 `pkill` + `sleep 3`。但 `train.py` 装了 SIGTERM 处理器
（**先把当前 update 跑完、保存 latest.pt 再退**，实测 4–10s）⇒ 3 秒后进程还活着，
`train_stages_start.sh` 就报「已经有训练在跑」直接放弃，**等于什么都没重启**
（这次重启第一次执行就撞上了：守护被重启了、训练进程没换）。
已改成：轮询等优雅退出（最多 40s）→ 超时 `pkill -9` 兜底 → `pgrep` 复查并打印结论。

### 本轮的手册条目

- 全套测试 **92 passed / 1 skipped**（新增 `test_dedicated_reroll_envs_and_forced_exploration_fire`：
  必须同时断言 `reroll_practice > 0` 和 `reroll_force > 0`）。
- 21:1x 重启 v3.1 S4（`--reroll-practice-envs 48 --reroll-practice-force-prob 0.85` 写进
  `V31_EXTRA`），从 `stage4/latest.pt` 续（无 obs 维度变化、无值域变化 ⇒ 体检通过，
  step 72.2M 处无缝接上）。

---

## 第 18 轮 · 引擎 panic 把 S4 卡进「崩溃→重启→重放到同一步又崩」的死循环

**症状**：S4 的 step 一直停在 74.8M，`[auto] 第 11 次启动` 越数越大；日志里同一批 update
（1141→1146）被一模一样的重放，然后每次都崩在同一处：

```
thread 'balatro-fast-6' panicked at jackdaw-core/src/rng.rs:784:5:
pseudorandom_element over an empty table
pyo3_runtime.PanicException: pseudorandom_element over an empty table
```

**为什么致命**：这是 Rust panic → pyo3 `PanicException`（`BaseException` 子类）⇒
整个训练进程直接死。因为 RNG 状态存在 checkpoint 里，`train_auto` 5 秒后自动重启、
从同一检查点重放 ⇒ 同一步又崩。每轮白烧 ~3 分钟，`latest.pt` 永远停在 1140 之后。

**定位**（先给 Rust 补 backtrace，再加诊断）：

1. `scripts/train_stages_start.sh` 导出 `RUST_BACKTRACE=1` ⇒ 拿到
   `element_index ← get_new_boss ← reroll_boss_body`（就是「重掷 Boss」那条路径）。
2. 在 `get_new_boss` 的 m==0 分支打日志 + 兜底（改 vendored `jackdaw-core/select.rs`，
   两端都重编译）⇒ 立刻拿到真相：

   ```
   [jackdaw-patch] get_new_boss 没有可选 Boss: ante=8 win=8 n=5 banned={}
   ```

   **候选有 5 个（showdown Boss），却仍然 m == 0** —— 这否定了「没候选」的猜想。

**根因**：`get_new_boss` 里 `let mut min_use: f64 = 100.0;` 是个**哨兵初值**：
候选逐个比较 `if used <= min_use { min_use = used; }`，最后再筛 `used <= min_use`。
如果**所有**候选 Boss 的使用次数都 > 100，`min_use` 就永远停在 100.0 ⇒ 一个都不通过
⇒ `m == 0` ⇒ `element_index(0)` assert。

**为什么会 > 100**：「reroll 练习循环」（第 17 轮）会在**同一个 run 里**把 Boss 重掷几百次，
每次 `get_new_boss` 都给被选中的 Boss `bosses_used += 1`。到 ante 8 时只剩 5 个 showdown
Boss 可选（`modulo(ante, win_ante) == 0`），只要这 5 个计数都过百，就必崩。
vanilla 里不可能出现（真人不会在一个底注重掷几百次 Boss），所以上游没人踩到。

**修法（两处）**：

- `select.rs`：哨兵 `100.0 → f64::INFINITY`（用次数 < 100 时行为完全不变；
  新单测 `get_new_boss_survives_counts_past_the_old_min_use_sentinel` 钉住这一点，
  另一个已有单测 `get_new_boss_matches_the_sorted_pick` 仍然验证它与「排序版」等价）。
- 兜底保留（万一还有别的空表情况）：打日志 + 挑「用得最少」的 Boss，不再 panic。
- Python 侧再加一道保险：`env.step` 捕获 `PanicException` → 打一行 `[env] ⚠️ Rust panic #n`
  并把这批 env 重开（丢掉这一步），训练不至于整条命没了；新指标 `env_panics`
  写进 metrics.jsonl + 日志行（`⚠️ Rust panic×N`）。测试断言它存在且健康跑完时为 0。

**验证**：修后从 upd 1161 续训，19 个 update（到 1180）里
`jackdaw-patch` 兜底 **0 次**、`panicked` **0 次**、`Traceback` **0 次**，`env_panics=0` ——
说明是**根因修掉了**，不是靠兜底硬撑过去的。step 77.3M / 120M，`reroll_practice≈1.23k`、
`reroll_force≈1.04k`（1.9%/1.6%）、`ante≈4.84`、`ent≈1.36`。

**手册条目**：
- 「引擎 panic = 进程死 + 确定性重放 = 死循环」：以后先开 `RUST_BACKTRACE=1`，
  再在 panic 点加日志兜底，别只盯着 Python 侧的 traceback。
- 任何"哨兵初值"（`100.0`）在 RL 里都可能被训练自己顶穿：循环练习会把正常玩家
  永远达不到的状态凑出来，这类假设要按"训练能到多远"重新审一遍。

---

## 第 19 轮 · 练习局采了 1.9% 的样本，但 advantage ≈ 0（「重掷完立刻再造」的坑）

**发现**（84M ckpt 上跑两个探针）：

`src\_probe_reroll_effect.py`（金注 232 局 + 133 个手工构造的「DC + $10 + The Wall」局面）：

| | S3 ckpt | S4 84M ckpt（练习已开到 1.9%） |
|---|---:|---:|
| 建构造局面里「选 RerollBoss」的比例 | 0.8% | **1.5%** |
| 给 RerollBoss 的概率质量（合法动作归一） | 1.23% | **1.26%** |
| 232 局里买过 Director's Cut / Retcon | 0 / 0 | **0 / 0** |

⇒ 塞进 batch 1.9% 的练习样本，**策略一动不动**。既有 `voucher_explore_bonus`（0.02，
50M 步退火）也早退完了，所以连带 DC 都不买。

新写了 `src\_probe_boss_value.py`（同一个局面 × 8 个 Boss 变体，看 critic 的 v_mac）：

| Boss | V(mean) | 是否杀手 |
|---|---:|---|
| bl_wall | 0.271 | ← |
| bl_needle | 0.274 | ← |
| bl_water | 0.336 | ← |
| bl_eye | 0.358 | ← |
| bl_club | 0.361 | |
| bl_window | 0.383 | |
| bl_head | 0.389 | |
| bl_hook | 0.401 | |

**critic 其实分得清**（V(普通) − V(杀手) = **+0.074**），所以问题不在 critic 也不在
「没样本」—— **是 advantage 被我们自己抹平了**。

**根因**：第 6 版的循环练习是「重掷完（仍在 phase 0 选盲注）立刻再构造一份」，
于是那一步的转移是

```
S(杀手 Boss, DC, $10) --RerollBoss, r≈0--> S'(另一个杀手 Boss, DC, $10)
```

`V(S') ≈ V(S)` ⇒ `A = r + γV(S') − V(S) ≈ 0` ⇒ PPO 什么也学不到。
（探针里 critic 看得出差别，但**采集时**的 bootstrap 落在了一个几乎等价的状态上。）

**修法（第 7 版，`train.py`）**：

- 只在「**刚进入**选盲注」时再造 —— 用新的 `reroll_prev_phase`（每步的相位快照）判断
  `cur_phase == 0 and reroll_prev_phase != 0`。强制重掷之后 env 不会立刻被改写，而是
  老老实实从新 Boss **打一轮**：`S'` 的价值由真实对局支撑 ⇒ `A ≈ V(S')−V(S) ≈ +0.07`。
- 顺手修掉一个隐藏问题：循环这一路原来是复用的**缓存 `bs_snap`**，那可能是上一次
  选盲注的旧局面（会把刚打完的一轮/刚买的道具抹掉、把 env 倒回上一轮）。
  现在改成现抓 `env.snapshot_env(i)`。
- 代价：占比掉下来（重掷之后要真打一轮），实测（64 env / 8 专职 / force 0.85 /
  金注）**练习 0.5% + 强制 0.42%**。所以专职 env 从 48（9.4%）加到 **96（18.75%）**
  ⇒ 生产约 **0.9% / 0.75%**（≈ 500 个强制 `RerollBoss` 样本/update，原来是 0.4 个）。
  这些 env 其余时间在打**真实回合**，不是空转，代价主要是「它们的一局会被反复重开」。

**手册条目**（本轮最贵的一课）：
- 塞样本 ≠ 有梯度。做「课程/练习态」这类注入时，一定要检查**注入后的转移是否还携带
  信号**：`V(next)` 与 `V(cur)` 差不多，advantage 就归零，采样再多也没用。
- 「指标非零」也不够。`reroll_practice`/`reroll_force` 都漂亮（1.9%/1.6%），
  但要用**行为探针**（策略在构造局面上的概率质量 / argmax 选择）验证行为真的变了。
- 探针先行：先量 critic（V 差 +0.074）再量策略（1.26%），一步就能把锅定位到
  「采集时 bootstrap 落点」上。

---

## 第 20 轮 · S4 收尾 3.0%（v3 8.0%）+ macro 熵塌陷 → 第 8 次修订（专职 env 96→32、ent-mac 加倍）

**S4 跑完**（2026-12-21 01:55，120,061,952 步，135 分钟）。整段对照 v3 同 step：

| step | v3 `ent_tac/ent_mac` | v3.1 `ent_tac/ent_mac` | v3 ante | v3.1 ante |
|---|---|---|---|---|
| ~86M | 1.91 / 0.49 | 1.35 / 0.44 | 5.10 | 4.93 |
| ~94M | 1.85 / 0.53 | 1.37 / 0.32 | 4.96 | 4.77 |
| ~98M | 1.76 / 0.54 | 1.40 / 0.24 | 5.18 | 4.55 |
| 收尾 eval | **8.0%** | **3.0%**（中途 4.5% 后掉到 2.0%） | | |

在**干净对局**（200 局金注、无练习 env）上量的策略熵证实不是分布假象：
v3.1 S4@99M `ent_tac=1.365 / ent_mac=0.203`，v3 S4@120M `ent_tac=1.941 / ent_mac=0.536`。
`ent_tac` 偏低是 S2/S3 就有的老账；**macro 熵是 85.2M 之后那 12M 步里新塌的** ——
时间点正好对应「96 个专职 env 开始真的打回合」：注入态的 macro 决策几乎确定性，
又把 macro 批次占掉很大一块 ⇒ 连带把 macro 头压尖。

**第 8 次修订（99.6M 处重启）**：

- `--reroll-practice-envs 96 → 32`（占比 → 练习 0.38% / 强制 0.31% ≈ 205 个/update，
  仍是原始 0.4 个的 ~500×）
- `--ent-mac 0.0015 → 0.003`（v3 一直是 0.0015，这是 macro 熵的保险）

**结果（S5 跑到 184.6M 时回看，985 个 update）**：

| | S5 起 (120M) | 133M | 146M | 159M | 172M | 184.6M |
|---|---:|---:|---:|---:|---:|---:|
| `ent_tac` | 1.43 | 1.51 | 1.47 | 1.49 | 1.55 | **1.61** |
| `ent_mac` | 0.26 | 0.34 | 0.35 | 0.36 | 0.37 | **0.39** |
| 金注 eval | — | 2.0 | 1.0 | 2.0 | 3.5 | **4.5%** |

⇒ 熵确实在回升（0.23→0.39 / 1.35→1.61），eval 也从 1.0% 爬回 4.5%。
但**仍落后 v3 S5 的 7.5%（8 次 eval 7.5/9.0/9.0/8.5/6.0/8.0/6.5/7.5）**，
`ent_mac` 也还比 v3 的 0.50 低一档。
985 个 update 里 `panicked 0 / 兜底 0 / env_panics=0`（引擎补丁稳）。
S5 目标 200M，剩 15.4M 步 ≈ 78 分钟；之后 S6（到 300M，混合注）会自动接上，
配置就是现在的 `V31_EXTRA`（不用重启）。

---

## 第 21 轮 · 「学会重掷了没」——买了 DC、critic 也认，但策略还是不重掷（第 9 次修订：反事实 BC）

在 S5 185M ckpt 上量了四件事（四个探针）：

| 环节 | 结果 | 结论 |
|---|---|---|
| ① 会不会买 Director's Cut | 232 局金注买 **15 次**（Retcon 1 次） | ✅ **学会了**（原来是 0 次） |
| ② critic 分不分得清 Boss | V(杀手) 0.805 vs V(普通) 0.918 = **+0.113**（84M 时是 +0.074） | ✅ 比之前更清楚 |
| ③ 重掷那一步的 advantage | ΔV = **+0.064 / +0.071 / +0.042 / +0.072**（钱 $10/20/30/40） | ✅ 正的，且**跟钱无关** |
| ④ 策略给 `RerollBoss` 的概率 | 构造 125 个「DC+$10+The Wall」局面：**0.8%** 选它、概率质量 **0.80%** | ❌ **没学会** |

④的历史：S3 0.8%/1.23% → 84M 1.5%/1.26% → 99M 1.6%/1.63% → 185M 0.8%/0.80%。
挂了 ~20 万个强制样本（每 update ~205 个），adv 是正的 +0.06，**就是不动**。

**为什么**：这些强制样本只占 batch 的 **0.3%** —— 一个 4096 的 minibatch 里 ~12 个。
Adam 会归一化梯度方向，于是它们只贡献 0.3% 的更新方向；要推动一个概率 ~1e-4 的动作，
光靠被稀释的 PPO 梯度根本不够。（中途以为瓶颈是「构造时只给 $10，重掷完就破产」，
专门写了 `_probe_reroll_money.py` / `_probe_reroll_advantage.py` 否掉了：钱 10/20/30/40
下 ΔV 都是 +0.04~+0.07。）

**第 9 次修订：反事实 BC（`--cf-bc-coef 0.3`）**

- rollout buffer 新增 `forced[t, i]`（这一步的动作是不是「强制探索」注入的）；
- `ppo_update` 新增一项损失：对 `forced & (adv > 0)` 的样本做 **adv 加权的行为回归**
  `-log π(注入动作)`（归一化用权重和，和 SIL 一个写法）；
- 新指标 `cf_bc_loss`（>0 表示确实有 adv>0 的强制样本在被拉起来）+ 新单测
  `test_counterfactual_bc_raises_the_injected_action`（断言加完之后该动作概率真的变大）；
- 只对 `adv>0` 的强制样本生效 ⇒ critic 不认可的注入动作不会被硬拉起来。

**上线方式**：`scripts/restart_when_stage_done.sh` 在远端轮询 `stages_v31_state.json`，
等 `b_red/stage5` 变 done 就立刻重启链 ⇒ **S6 从第 1 个 update 就用上**
（在阶段边界重启几乎不丢东西；`train_stages.py` 的参数只在链启动时读一次）。

**下一轮要看的**：S6 跑到 ~230M 时再跑一次 `_probe_reroll_effect.py`，
看「选 RerollBoss 的比例」有没有从 0.8% 抬起来，以及 `cf_bc_loss` 是否维持 >0。
若抬起来了但 eval 不涨 ⇒ 说明重掷这条线对**总分**的贡献本来就不大（那也是个答案）。

---

## 第 22 轮 · 换轨：**v3.2 = v3 基线 + 只有三样**（高分指引 / 顺序预览 / Boss 课程），从 S1 重新开训

用户 2026-12-21 08:3x 决定：**别管 v3.1 后面那些改动**，回到 v3 基线，只保留三样，从 S1 重跑。

**新配方 `--recipe v3.2`**（`stages_v32` = `stages_v3` + `V32_EXTRA`，run dir `runs/v32/…`，
日志 `v32_b_red_…`，state `logs/stages_v32_state.json`）：

| 加的 | 怎么加的 |
|---|---|
| 高分指引 | `--score-margin-coef 0.02`（余量项在 env 里 clamp ≤1.0 ⇒ 整局最多 +0.48，值域仍 [-0.5,9.0]） |
| 顺序预览 | **不用开关**：环境默认就算（obs 26 维「相邻小丑/手牌对调 Δlog2」，D_GLOBAL 441→467 编译期固定） |
| Boss 课程 | `--boss-swap-prob 0.15` `--plr-temperature 1.0` `--plr-staleness 0.25` `--bp-band-low 0.25` `--bp-band-high 0.75` `--bp-shop-mix 0.5` |

**明确不带**（v3.1 逐条试错加的那些，已实测有害或没效果）：
SIL、购买新颖度奖励、长视野 aux 头（ante-aux）、专职 reroll 练习 env / 强制探索、
反事实 BC、macro 熵系数加倍。已核验实际进程参数里这些项**都是默认 0**
（`--ent-mac` 回到 v3 自己的 0.005，`reroll_practice=0`）。

**顺手补的一个静默失效**（不补则 Boss 课程在白注阶段完全不起作用）：
`bs_snap`（选盲注快照）原先只在 `reroll_practice_prob>0 or reroll_practice_envs>0` 时采集；
v3.2 这两项都是 0 ⇒ `--boss-swap-prob 0.15` 会**无声无息地不触发**。
现在闸门加了 `or cfg.boss_swap_prob > 0.0`；实测 S1 里 `boss_swap` 已命中
**120–171 次/update** ✓。

**切换动作**：新写了 `scripts/start_v32.sh`（停 v3.1 链 / 守护 / 之前那个「等 S5 就跑完重启链」
的监听 → 起 v3.2 从 S1 → 重挂自动关机守护到 `stages_v32_state.json`）。
**没删任何 runs/ 与 logs/**：v3.1 的 S1–S4（120M）与 S5 的 186.6M 检查点都留着备查。

**起步实测**（08:38 起，5 分钟后）：`upd=21 step=1,376,256`、`sps≈4.9k`、`ante=2.56`、
`ent=(4.69/0.82)`、`kl=0.0033`、`vf=1.85`、`env_panics=0`。计划 305 个 update
（20M 步 / S1 ≈ 1.1 小时）。

---

## 第 23 轮 · `--bp-shop-mix` 的 A/B：**0.0 没有更好 → 保持 0.5，S5 续跑不重来**

v3.2 S5 跑到 112M 时用户要求「不要等 S5，现在就比 `--bp-shop-mix` 0.25／0（甚至 0）」。
先试了 3 路并行 → **踩坑**：这台机器 cgroup 配额只有 **16 核**（`cpu.max=1600000/100000`，
`nproc` 报 128 是宿主机），3 路 × 384 env 把 load 顶到 45、每路只剩 800 sps（合计 2.4k，
比单开 3.5k 还慢）；改**串行**（每路 512 env / 16 线程 = 生产同款）。

**A/B 设计**：同一个起点（`stage5/latest.bak.pt` @112.07M）、其它参数逐字相同（含随机种子
⇒ 共同随机数）、各 +8M 步、`--eval-every 20` ⇒ 6 次 DEV-200 金注 eval / 路。

| | **A：shop-mix 0.0** | **B：shop-mix 0.5（现状）** |
|---|---|---|
| 逐次 eval | 7.0 / 5.0 / 5.0 / 6.0 / 6.5 / 6.0 | 8.5 / 4.5 / 5.5 / 6.5 / 7.5 / 7.0 |
| **eval 均值** | **5.92% ± 0.33** | **6.58% ± 0.58** |
| eval 的 mean_ante | 4.77 | **4.87** |
| 训练侧（123 upd 均值） | ante 5.11 / rounds 7.36 / win 13.6% / ent 1.82-0.52 / kl 0.0044 | ante 5.12 / rounds 7.35 / win 12.8% / ent 1.77-0.53 / kl 0.0044 |

⇒ **A − B = −0.67pp ± 0.67pp**（1σ，不显著），底注也低 0.10；训练侧逐项相同。
**结论：0.0 没有收益**（C 路 0.25 只跑了 4 次 eval 就被砍，不参与比较）。
按用户规则「最好的不是 0.0 就按最好的」⇒ **保持 0.5**，因此也**不需要重跑 S5**，
直接把 S5 从自己的检查点续上（省 17.6M 步 / 1.5 小时）：
`[resume] stage5/latest.pt step=112,525,312 update=1717 best_wr=0.085`。

**副产物（两条有用的认知）**：

1. **商店决策占比**（`src\_probe_phase_mix.py`，64 局金注贪心）：出牌 39.0%、**商店 35.8%**、
   选盲注 7.7%、结分 7.3%、开卡包 7.5%；ante≥4 里 **商店步数 / 出牌步数 = 1.15**，
   每局 ante≥4 有 13.86 次商店开门。⇒ 「从盲注开局练，后面自然遇到商店」是对的，
   商店开局练习是**冗余**（它的唯一附加值：必得一次花钱决策 / 带真实经济状态 / 单位步数便宜）。
2. **池子自然占比**（新指标 `bp_shop_share`）：**≈0.60** ⇒ `--bp-shop-mix 0.5` 其实
   轻微往盲注开局偏（0.6→0.5），0.0 是极端；这和 A/B 结论一致（小幅偏没坏处，砍到 0 过头）。

**其它顺手记的**：
- 两条诊断脚本留着：`_probe_shop_vs_blind_start.py`（ante-4 两类快照的后续通关率：
  商店开局 2.5% vs 盲注开局 5.8%，换牌序）、`_probe_phase_mix.py`。
- 用户问「通关是不是该给最终小丑/券加价值」的结论：终局 **+4.0** 会沿宏观 SMDP 链
  （λ_mac 0.95、γ 1.0）回传，但**一局有 ~120 个宏观步** ⇒ 只有最后 1–2 个底注吃到
  （λ⁸≈0.66 / λ⁵⁵≈0.06 / λ¹¹⁰≈0.003）；早期购买靠稠密里程碑 + critic 的 V 泛化。
  目前**没有**显式的「终局阵容加分」；可选：λ_mac 0.95→0.98、重开 SIL、显式终局阵容奖励。
  **用户决定：先不搞，让 v3.2 跑完。**
