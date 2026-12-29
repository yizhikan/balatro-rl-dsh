# Balatro-RL（v1 → v3.2）+ **v4 / v6 策略** + Balatro 助手

用强化学习让 AI 打 Balatro（红牌组 / 金注 = stake 8）。纯 RL、**不用搜索**、**不写死规则表** ——
网络就是 PRNT 的 Entity Transformer（4 层、d_model 256；v3.2 约 4.4M 参数，
**v4 的 81 值分箱版 5,324,875 参数**），训练是双时间尺度 SMDP PPO（Muon + AdamW）+ EMA + HL-Gauss 双值头。

> **本仓库现在最好的成绩是 v6**：在 v4 链 stage F 的权重上**冻结主干**、只训一个小的宏观决策头，
> 红牌组 · 金注 **40.5%（81/200）**；只算主干（v4 stage F）是 **38.5%（77/200，95%CI 32.0–45.4%）**
> （stage D 31.5%，E 最好 37.5%）。
> 口径 = **打赢第 8 面（底注 8）Boss 才算通关、赢了就停不进无尽**（`DEV-500` 固定种子面板前 200 局、
> 贪心、无搜索、隐藏牌 mask、EMA 权重），而且是**修好 `won` 判定之后**量的（见「⚠️ 口径问题」）。
> v6 这份权重就是「Balatro 助手」v3 的默认权重。
>
> 本仓库含 v1 → v3.2 的代码、文档与诊断脚本，以及 **Balatro 助手**（`copilot/`，用 v6 权重，
> 见下面「附：Balatro 助手」）。
> **不含**：权重（`.pt`，见 `models/README.md`）、训练产物（`runs/`、`logs/`，6.4 GB）、
> v3.3 / v3.3d 的文档与结果、训练链（`scratch_v4/`、`scratch_v6/`）的代码、
> 以及任何本地私有/凭据文件（`.gitignore` 里逐条写着）。

---

## 附：Balatro 助手（置顶小窗，v6 权重 · 一键包）

> **下载**：[`BalatroAssistant.zip`](https://github.com/yizhikan/balatro-rl-dsh/releases/latest)（84MB，解压 181MB）
> **说明**：[Release v0.3.0](https://github.com/yizhikan/balatro-rl-dsh/releases/tag/v0.3.0) ｜ [`RELEASE_v0.3.0.md`](RELEASE_v0.3.0.md) ｜ **源码/原理**：[`copilot/README.md`](copilot/README.md)

一个置顶小窗，在你打 Balatro 时实时给「下一步最佳行动」（也能点「一键接管」让它自己打）。
用的是 **v6**（红牌组 · 金注 **40.5%（81/200）**）：主干是 v4 链 stage F 那 5,324,875 参数，
外面加一个 2,961,606 参数的宏观决策头（选盲注 / 商店 / 开卡包时由它定）；
模型走 **ONNX + onnxruntime（不带 torch）**，所以整个包解压 181MB / zip 84MB；
mod 三件套（Lovely + Steamodded + BalatroBot）启动时自动装，双击 `run.bat` 即可。

[![Balatro 助手演示](docs/assistant_demo.gif)](https://github.com/yizhikan/balatro-rl-dsh/releases/download/v0.1.0/assistant_demo.mp4)

<sub>↑ 点开看**完整录屏**（1:39 / 1440p）：[`assistant_demo.mp4`](https://github.com/yizhikan/balatro-rl-dsh/releases/download/v0.1.0/assistant_demo.mp4)（27MB，在 Release 附件里）</sub>

---

## 结果一览

评测协议固定（与 PRNT README 同一套，和 barlo 也一样）：`DEV-500` / `FINAL-3000` 固定种子面板，
**贪心 argmax**、**无搜索**、**隐藏牌 mask**（只看玩家看得见的）、EMA 权重。
金注 = stake 8，红牌组 = `b_red`。

**这里的「胜率」= 通关率 = 打赢第 8 面（底注 8）Boss 的比例**：打赢就停、不进无尽模式
（英文口径就是 *stop at the ante-8 win* / *endless_ante=8*）；**不是**「打到第 8 面之前」的进度。

| 版本 | 训练量 | 白注 | 金注（全 15 牌组 FINAL-3000） | `b_red` 金注 |
|---|---|---:|---:|---:|
| **v1** | 311M 步（15 牌组共享网，4 层） | 89.3% | **11.7%**（3000 局） | 8.25%（400 局） |
| **v2** | 320M 步（`b_red` 单牌组，6 层） | 91.0% | — | 11.5%（400 局） |
| **v3** | 1.3B 配方（跑了大半） | — | — | 11.0%（S6，DEV-200） |
| **v3.2** | 780M / 1.3B（S7 停在 60%） | — | **16.5%**（3000 局，306.7M 步的 ckpt） | **25.0%**（S6 best）→ **28.5%**（S7 best） |
| **v4** | 1.30B 步（**全解冻低 LR 链 A→F**，6 段里的第 6 段收尾） | — | — | **38.5%**（F best / DEV-500 **200 局**，最近 4 发均值 35.6%；D best 是 31.5%、E best 37.5%） |
| **v6**（当前最好） | 在 v4 链 **stage F** 上**冻结主干**、只训一个宏观决策头（子策略网络，2,961,606 参数） | — | — | **40.5%**（DEV-500 前 **200 局**，贪心 / 无搜索 / EMA，`b_red` 单牌组口径） |

对照公开基线：
- [PRNT](https://github.com/njiedev/PRNT)：金注 17.7% ± 1.4%（3000 局）、白注 92.9% ± 1.3%；`b_red` 单牌组金注 14.0%。
  我们 v3.2 的 `b_red` 是 **18.5%**（200 局）对 PRNT 的 14.0% ——单牌组超过，全牌组平均还差 ~1pp。
- [barlo v2](https://github.com/nickzltk/barlo)（同口径：贪心 / 无搜索 / 隐藏牌 mask / **停在 ante-8 通关**）：
  红牌组 · 金注 **37.4%（187/500）与 35.0%（350/1000）**，15 牌组平均 37.4%（2808/7500）。
  ⇒ 我们 v4 stage F 的 **38.5%**（红牌组）已经略高于 barlo 的红牌组（37.4% / 35.0%）；
  但 barlo 那个是**全 15 牌组平均 37.4%**，我们这条链只训了 `b_red`，**全 15 牌组还没对齐**
  （38.5% 那份权重在全 15 牌组 × 14 seed = 210 局的基线是 **15.24%**，见 v6 联合训练那条线）。

另外：v3.2 在 `DEV-200` 上的金注曲线是
`… 6.5 → 7.5 → 8.5 → 10.5 → 13 → 16 → 20 → 24 → 25 → 28.5%`（S4→S7，S4 收尾才 7.0%）。
S7 共 140 发 eval：**最好 28.5%**、最近 20 发均值 **24.7%**。

**v4（v6 的主干）**

- 配方：`runs/v4/v40_unfrozen_lowlr_chain_new1p3b` —— A→F 六段串联、**全网络解冻**、
  LR `3.125e-5 / 3.125e-5 → 7.8125e-6`、每段 `--resume` 取上段 `best.pt`；`b_red` 单牌组，
  `--stakes` 从 1 一路爬到全金注，**81 个价值分箱**（值域 [-0.5, 11.5]）、5,324,875 参数
- 各段进展（每段 `DEV-500` 200 局，贪心）：A 15.3%（最好 18.0%）→ B 18.2%（22.0%）→
  C 22.3%（26.0%）→ D 25.3%（最好 31.5%，63/200，mean ante 6.18，max ante 9）→
  E 最好 **37.5%**（75/200，mean ante 6.42）→ **F best 38.5%（77/200，95%CI 32.0–45.4%，mean ante 6.46，max ante 9）**；
  F 段还在跑（长尾，LR plateau 地板放到 1/32）
- **口径**：**只有真打赢第 8 面 Boss 才置 `won`** —— 修复（`round.rs`）12-24 18:42、`_fast.so` 重编 12-24 18:44，
  而 v4 链 12-26 23:34 才起跑 ⇒ **v4 的 eval 全是修好之后的口径，不含下面那笔虚高**
- 训练里还会给「通关后继续打到 ante 10」的奖励（`--endless-train --post-win-ante-cap 10`），
  但**胜率统计只看到 ante-8 通关**这一步（= 上表口径）

**v6（当前最好，也是「Balatro 助手」v3 的默认权重）**

- 做了什么：把 v4 链 **stage F**（上表 38.5% 那份）的权重**整份冻结**，在它上面**只训一个宏观决策头**
  —— 一个小的子策略网络，只在这局「选盲注 / 商店 / 开卡包」这几类宏观决策点上接手，
  出牌/弃牌仍然由主干定。**纯模型、无搜索、单次前向**，训练分布是红牌组 · 金注。
- 成绩：红牌组 · 金注 **40.5%（81/200）**，口径同上表（`DEV-500` 固定种子面板前 200 局、贪心、无搜索、
  隐藏牌 mask、EMA 权重、赢了就停不进无尽）。
- 边界：这条线只训了 **`b_red` 单牌组**，上表「全 15 牌组 FINAL-3000」那列不适用（没跑那一列），
  别把 40.5% 和 15 牌组平均的数字混着比。

### 各代助手携带的权重 / 胜率

| 助手 | 发布 | 携带的权重 | 那份权重报的胜率（红牌组 · 金注，`DEV-500` 前 200 局，贪心 / 无搜索 / EMA） |
|---|---|---|---|
| **v1** | v0.1.0（2026-12-27） | v4 全解冻链 **stage D** best EMA | **31.5%**（63/200，95%CI 25.5–38.2%）——见 [`RELEASE_v0.1.0.md`](RELEASE_v0.1.0.md) |
| **v2** | v0.2.0（2026-12-28） | v4 全解冻链 **stage F** best EMA | **38.5%**（77/200，95%CI 32.0–45.4%）——见 [`RELEASE_v0.3.0.md`](RELEASE_v0.3.0.md) / 本 README 上表 |
| **v3** | v0.3.0（2026-12-29） | **v6**（stage F 主干 + 宏观决策头） | **40.5%**（81/200）——见 [`RELEASE_v0.3.0.md`](RELEASE_v0.3.0.md) |

> 三代用的都是同一套评测口径（表头那几项），数字直接抄各版当时的记录，没有重新量过。

### ⚠️ `won` 口径（只影响 v1–v3.2）

**上面 v1–v3.2 的金注胜率都偏高了一点**（**v4 不受影响**，见上）：`jackdaw-core` 照搬了原版 Balatro Lua 的语义
（`G.GAME.won` 在 `game_over` 判定**之前**就置 true ⇒ **输给 Ante-8 Boss 时 `won` 也是 true**），
而 PRNT 的 `balatro-fast` 直接读 `self.game.gs.won`、没用上游 `jackdaw-env::reward::run_won()`
那句守卫 ⇒ **「打到第 8 面 Boss 那一轮结束」就被算成通关**（ep_won=true、+4.0 通关奖励照发）。

- 这个 bug 在 PRNT 初版（`fafca58c`, 2026-11-29）里就有；上游 12-10（`38ed6157` / PR #2，12-16 合并）才修好
  ——所以 GitHub 上那个 **17.7% 也是修之前的读数**，同样含这笔虚高。
- 我们 vendored 的是 11-29 初版 ⇒ v1–v3.2 的数字都是旧口径。
- 修法：把 `gs.won = true` 挪到 `if game_over { … return; }` **之后**，并且只在
  `round_resets.ante == win_ante && boss` 时置位（`external/jackdaw-v0.3.2/crates/jackdaw-core/src/round.rs`），
  重新编译 `_fast.pyd`。**本仓库里这份 `round.rs` 已经带修复**；v1–v3.2 的数字是在修之前量出来的
  （真值 ≈ 表里的数 −「进终局 Boss 又输掉」那部分；要量差额：同一个 ckpt 在修好/未修好的 env 各评一次）。

---

## 方法要点（相对 PRNT 官方配方改了哪些）

**v1**：直接跑 PRNT 的六阶段配方（20M → 34.5M → 64.5M → 150M → 250M → 311M 步，
难度从白注一路爬到金注），15 个牌组共用一个网络。

**v2**（`--recipe v2`）：一个牌组一个网络（15 牌组 × 8 难度仍共享难度）、6 层、盲注前瞻特征、
outcome 辅助头（额外预测「当前盲注会不会过」）、future-readout、
失败驱动重开（保存失败局前若干步的快照，按失败位置分配复位）。

**v3**（`--recipe v3`，本仓库的 `src/train_stages.py`）：
- 层数回退 **4 层**（实测 6 层吞吐 −44% 且金注没赚 —— 与 SpireNet 的结论一致）；
- **1.3B 配方**（S1 20M / S2 34.5M / S3 64.5M / S4 120M / S5 200M / S6 500M / S7 1.3B）；
- **三级回退阶梯**（盲注开始 / 底注开始 / 整局开始 重打 2,1,1 次）+ 同种子重打（失败驱动）；
- **重掷 Boss 的可达性**：构造化「高致死 Boss + Director's Cut」练习 + 探索奖励
  （实测金注 200 局里 `reroll_boss` 合法 0 次、`Director's Cut` 出现 58 局却一次没买 ⇒ 动作存在但采不到）；
- **更细里程碑奖励**（`milestone_ante`，+4.0 通关 + 近 24 个盲注 + 8 个底注）+ **金钱规划**
  （aux 头第 3 输出 = 12 步后的钱；实测「每 $1/底注 ≈ +2.8~3.3pp」，而模型在 ante 4–7 揣着中位 $30–38 超过利息上限）；
- **成长势能整形**（PBRS，`--growth-shaping 0.03`，策略不变）；
- **早停阈值 1.5→3.0**（异步 rollout 下 1.5 会把 6–10% 的更新整轮丢掉）；
- **异步 rollout**（采集与更新重叠）+ **`--minibatch-size 4096`** 等吞吐调优；
- `--bp-shop-mix` / PLR² 练习池（Boss 课程）。

**v3.2**（`--recipe v3.2`）= v3 基线 + **只保留三样**：**高分指引**（盲注按 `log2(实际/目标)` 给余量奖励）、
**顺序预览**（把「出牌顺序造成的得分」预览特征塞进 obs）、**Boss 课程**，然后**继续堆步数**。
（v3.1 加过的 SIL / novelty / 反事实 BC / 专职 reroll env 等一圈探针结论写在 `V3_PLAN.md`，
最终被判定「加多了反而乱」，v3.2 只留三样后 S6/S7 才抬到 24–28%。）

**吞吐**：
- 单牌组训练 **~2.5–3.7k sps**（`roll ~11–14s + upd ~4–15s`）：一段 20M 步约 1 小时，
  1.3B 步约 3.5–4 天（4090 级显卡）；v3.2 实际跑到 780M（S7 60%）停。
- **瓶颈在 CPU 不在显卡**：实测 `env.step` 占 67.6%（53ms）、`forward` 15.5ms、GPU 利用率只有 **6–7%**
  ⇒ 想提速先把 CPU 核数/并行拉起来，而不是换更好的显卡。

---

## 仓库结构

```
src/                     链式训练与诊断（都是 python）
  train_stages.py          配方/阶段定义（--recipe v1/v2/v3/v3.1/v3.2）→ 起 train_auto.py
  train_auto.py            每个阶段：崩溃自动重试 + 断电续训（--resume latest.pt）
  _eval_heldout.py         固定种子面板评测（DEV-500 / FINAL-3000）
  _eval_all_decks.py       全 15 牌组 × 200 局金注评测
  _remote*.py              远端训练监控小工具（ssh；凭据放本地，不进仓库）
  *_probe_*.py             探针（钱轨迹 / 阶段配比 / 重掷效果 / Boss 价值 / 贪心 vs 采样 …）
scripts/                 Windows / Linux 启动器、停止器、自动关机、评测脚本
external/PRNT/           PRNT 的代码（MIT，njiedev/PRNT）—— 训练器、网络、env 的 python 壳
external/jackdaw-v0.3.2/ jackdaw 引擎源码（MIT，TylerFlar/jackdaw-balatro）+ 我们的补丁
  crates/jackdaw-core/src/round.rs  ← 含 won 判定修复（见上文）
  crates/jackdaw-core/src/select.rs ← [v3.1 patch] get_new_boss 哨兵 INFINITY + 无候选不再 panic
V3_PLAN.md               v3/v3.1/v3.2 的完整工作日志（1450+ 行：每轮改动、实测、结论、失败的路）
UPGRADE_PLAN.md          v2→v3 的逐项升级方案（对照 AlphaDefect/STS2）
V2_TRAINING.md           v2 重训手册（命令、参数、时间估算）
PLAN.md                  v1 训练方案
PHASE0_REPORT.md         失败复盘工具与结果
TRAINING_REPORT.md       v1 六阶段训练报告（含逐牌组白注/金注）
ASSISTANT_PLAN.md        交接用的现状摘要
V3_用户要求清单.md       用户提的每一项要求 → 落地位置
models/README.md         权重不在仓库里（说明 + 用法）
```

## 怎么跑

```powershell
# Windows（v3.2 单牌组，一块 8GB 显卡就够）
.\scripts\train_stages_start.ps1 -Recipe v3.2 -Deck b_red -FromStage 1 -ToStage 7
.\scripts\train_status.ps1          # 看进度/各阶段状态
.\scripts\train_stop.ps1            # 停（检查点原子写，随时可续）

# 只看某个 ckpt 的金注 DEV-200
python src\_eval_heldout.py <ckpt> --stake 8 --split DEV-500 --limit 200
```

```bash
# Linux
bash scripts/setup_linux.sh            # Rust 工具链 + `_fast` 扩展 + 依赖自检
bash scripts/train_stages_start.sh --recipe v3.2 --deck b_red
```

`_fast.pyd`（Rust 扩展 `prnt._fast`）要从 `external/PRNT/crates/balatro-fast` 编译：
`CARGO_TARGET_DIR=tools/cargo-target PYO3_PYTHON=... cargo build --release`，
产物改名 `_fast.dll → _fast.pyd` 放进 `external/PRNT/src/prnt/`。

## 环境

- Python 3.12（venv：`external/PRNT/.venv`）；torch（CUDA）、rayon/pyo3 走 Rust 扩展
- 关键依赖：`jackdaw-v0.3.2`（引擎）+ `PRNT`（算法与网络）
- 观测：`D_GLOBAL 467`（v3.2）/ `479`（v3.3+，多了 12 维历史统计）；`D_PRIV 86`、`D_TOKEN 34`、
  `D_PREVIEW 18`、`MAX_TOKENS 54`、`NUM_SUBSETS 637`、`ACTION_DIM 1377`、`HANDLE_WINDOW 10`

## 许可 / 致谢

- [PRNT](https://github.com/njiedev/PRNT)（MIT）—— 训练器、网络、观测/动作空间、种子面板；
  v1 的数字就是 PRNT 六阶段配方跑出来的，v2/v3/v3.2 都在它上面改。
- [jackdaw](https://github.com/TylerFlar/jackdaw-balatro)（MIT）—— Balatro 1.0.1o 引擎的 Rust 移植
  （`crates/jackdaw-v0.3.2/` 是 vendored 副本，带两处补丁：Boss 候选哨兵、`won` 判定见上文）。
- 模型设计参考 [AlphaDefect](https://arxiv.org/abs/2611.31076)（STS2）与
  [SpireNet](https://arxiv.org/abs/2612.14299)（固定预算下小网赢过大网）。
- 本仓库自己的代码/文档：MIT（见 `LICENSE`）。
- **打包版**（`BalatroAssistant.zip`）里还带了第三方组件（Steamodded / Lovely / BalatroBot /
  PySide6-Qt / onnxruntime / NumPy / Python），各自的许可见 `THIRD_PARTY_NOTICES.md`。

⚠️ 本仓库不含 Balatro 游戏本体或任何美术资源；引擎是 jackdaw（社区的开源重实现）。
