# Balatro 强化学习训练方案 v1

> 目标：在 RTX 4070 Laptop (8GB) + 24C/32T 上训练出可稳定通关 White Stake 的
> Balatro agent，并保留向 Gold Stake / 全牌组扩展的路径。
> 约束：不使用 LLM；只用小模型 RL；不做无尽模式。

> 📄 相关文档：`TRAINING_REPORT.md`（v1 S1–S6 成绩）·
> `UPGRADE_PLAN.md`（对照 AlphaDefect 的升级逐项规范 + 进度）·
> **`V2_TRAINING.md`（v2 重训手册：命令、参数、时间估算）** ·
> `ASSISTANT_PLAN.md`（辅助/副驾驶设计，未实现）

---

## 0. 结论摘要（TL;DR）

| 项 | 决定 |
|---|---|
| 训练主线 | **fork [PRNT](https://github.com/njiedev/PRNT)**（唯一已知能在笔记本 GPU 上 20h 训出 White Stake 92.9% 的端到端配方，MIT） |
| 环境层 | **jackdaw**（Rust 位精确模拟器）——⚠️ 见 §13 修正：**PRNT 的 sim 本身就是 jackdaw v0.3.2**，独立版 1.3.0 只作跨版本对照 |
| 真游戏仲裁 | **[balatrobot](https://github.com/coder/balatrobot)**（TCP JSON API，需 Lovely + Steamodded） |
| 算法 | PPO + action mask，4.4M transformer（或 2×512 MLP + GRU(256)） |
| 动作空间 | **阶段因子化多头 + 每张牌独立打分**，不枚举子集 |
| 目标顺序 | White Stake 90%+ → 5 牌组 White → 全牌组 8 stake |
| 预算 | GPU 时间 ~20–40h，墙钟 2–3 周（4 阶段） |
| 关键杠杆排序 | 精确计分特征 > BC 冷启动 > 卡片 attention/小丑 embedding > 加宽网络 |

**决策门**：Phase 0 实测吞吐与差分测试通过，才进入正式训练；不通过则整体切 PRNT 自带 sim。

---

## 1. 目标与指标

**主指标**（held-out 固定种子集，1000 局，red deck, White Stake）：

- 通关率（Wilson 95% CI）
- 平均到达 ante
- 各盲注（小/大/boss）通过率
- 失败分布：被哪个 boss / 哪个 ante 卡死

**次指标**：Gold Stake 通关率（500 局）、平均每 run 决策数、平均分数/目标比。

**明确不做**：无尽模式（避免分数指数膨胀 rewards hacking）、LLM 方案（已有对照数据：
GPT-5.2 19%、Claude Opus 4.5 13%，而 4.4M 小 transformer 92.9%）。

---

## 2. 基线参照（调研结果）

| 项目 | 方法 | 成绩（held-out 种子） | 权重 |
|---|---|---|---|
| PRNT | 纯 RL，4.4M transformer，PPO，311M 步，**RTX 4060 笔记本 ~20h**，4200 steps/s，512 envs/16 threads | White 92.9% ±1.3%（1500 局）、Gold 17.7% ±1.4%（3000 局），全 15 牌组 | ❌ 未公开 |
| AnteZero | 纯 RL，Rust sim + 观战 mod | Gold 12.0%，但 **8.7B 步** | ❌ 仅 embedding |
| Balatron | hybrid：PPO + 前瞻规划器 + 启发式，850 维状态 | 815k 步时 ante 3.1、WR 0%，**仍在冲向 Ante 8** | ❌ 只有视频 |
| jackdaw | 位精确 sim（不训模型） | 单 env 18 万 steps/s；8 线程 >100 万 steps/s | ⚠️ 仅 demo 模型 2.4MB |

**要点**：
1. 权重基本不公开，且与 obs 编码 / 动作 mask 强绑定 → **复用权重不现实，自己训 20h 才是最短路径**
2. 硬件够：PRNT 要求 `NVIDIA GPU with 8 GB or more`，4070L 正好 8GB
3. 吞吐已解决（jackdaw 1M steps/s），**瓶颈是样本效率与梯度更新，不是环境速度**

---

## 3. 架构总览

```
                    ┌──────────────────────────────────────┐
                    │  PPO 训练主循环 (4.4M transformer)     │
                    └───────┬──────────────────────▲───────┘
     factorized heads       │ action + mask         │ obs
                            ▼                       │
   ┌──────────────────────────────────────────────┴──────────┐
   │  环境层  jackdaw (Rust, 位精确, >1M steps/s)               │
   │  ├─ exact score previews  ──► 精确计分特征                 │
   │  ├─ read-only views / snapshots                           │
   │  └─ BalatroVectorEnv (8 线程)                             │
   └───────────────────────────┬─────────────────────────────┘
                               │ 抽样差分（同 seed + 同动作 tape）
   ┌───────────────────────────▼─────────────────────────────┐
   │  仲裁  balatrobot ──► 真实游戏 Balatro 1.0.1o             │
   └──────────────────────────────────────────────────────────┘
   评估：held-out seeds（本地） + Jackdaw Arena（第三方，种子保密可复算）
```

---

## 4. Phase 0：环境与保真（1 天，硬门槛）

### 4.1 环境搭建

```powershell
# 工作目录
D:\DSH Desktop\workplace\balatro-rl\{env,src,runs,logs}

# Python 3.12+（jackdaw 轮子是 cp312-abi3；uv 管理）
# jackdaw：预编译轮子，免 Rust 工具链
#   jackdaw-1.3.0-cp312-abi3-win_amd64.whl
uv sync --group train

# PRNT：uv sync 会编译 Rust sim
git clone https://github.com/njiedev/PRNT
uv sync
```

存档先备份：`%APPDATA%\Balatro\1\{save,meta,profile}.jkr`

### 4.2 吞吐实测（决定主线）

| 测量 | 目标 |
|---|---|
| jackdaw 单 env steps/s | 记录实际值（官方 18 万/s） |
| jackdaw VectorEnv(8 线程) steps/s | 记录实际值（官方 >100 万/s） |
| PRNT end-to-end steps/s | 记录实际值（官方 4200/s） |
| PPO 梯度更新耗时占比 | 判断瓶颈在 env 还是训练 |

**判据**：
- jackdaw `BalatroVectorEnv` ≥ 30 万 steps/s，且与 PRNT sim 无差异 → 用 jackdaw 做训练 env
- 否则 → 用 PRNT 自带 sim（proven path），jackdaw 只做参照

### 4.3 三方差分测试（保真硬门槛）

同 seed + 同动作 tape，三端各跑 200 局：

| 端 | 来源 |
|---|---|
| A | jackdaw Rust sim |
| B | PRNT Rust sim |
| C | balatrobot → 真实游戏（Balatro 1.0.1o） |

逐决策比对：手牌、小丑列表、money、blind、每步 score、商店内容、booster 内容。

**通过标准：A/B/C 在 200 局内 0 差异。** 任何差异 → 记录 seed + tape，
找出规则分歧点（重点怀疑：LuaJIT PRNG 复刻、浮点取整、小丑结算顺序、boss 效果时序）。

> 版本锁：Balatro `1.0.1o`（本机 `globals.lua` 已确认）。Steam 关闭自动更新。

---

## 5. 状态 / 动作 / 奖励规格

### 5.1 状态表示

**卡片 token（每张牌一个 token）**
| 字段 | 编码 |
|---|---|
| rank | one-hot 13 |
| suit | one-hot 4 |
| 强化 | one-hot（none/bonus/mult/wild/glass/steel/stone/gold/lucky） |
| 版本 | one-hot（base/foil/holo/polychrome/negative） |
| 蜡封 | one-hot（none/red/blue/gold/purple） |
| 是否可用 | binary（被 debuff 的牌） |
→ 拼接后线性投影到 d=64

**小丑 token**
- `joker_id` embedding：150 × 32（`game.lua` 里的 `P_CENTERS` 顺序即字典）
- 版本 one-hot、状态计数器（0–3 个标量）、触发顺序位置（0–4）
→ d=64，与卡片 token 同构

**全局向量（→128）**
- ante / blind 类型（小/大/boss）、目标分、当前分、分数比
- hands_left、discards_left、money、利息档（money//5）
- 牌库剩余直方图 13×4=52 维（或 rank13 + suit4 + deck_size）
- 牌组 / stake / 挑战编码（多牌组时 one-hot）
- boss 效果位图（被 debuff 的花色、牌型等）
- 商店：槽位内容 + 价格 + 买不买得起
- 已用/持有塔罗、优惠券位图

**★ 精确计分特征（关键杠杆，→64）**
用 sim 的 `exact score previews` 对当前手牌全部合法组合（8 张 → 218 个）精确求解：

- 全局最高分、次高分、最高分牌型
- `best_score / target`（这手能不能过，差多少）
- **每张牌的边际贡献**：含该牌的可行最优分 − 全局最优分（网络据此知道"这张牌该不该出"）
- 各牌型的最高分（同花/顺子/三条/对子/高牌）——让网络看到"另一条路"

> 这一项把"学算术"变成"学选择"。网络不需要自己推 150 个小丑的交互，
> 只需要在算好的答案里做取舍。**这是整个方案里收益最大的一项**。

**历史（→256）**
- GRU(256) 或 2 层 attention over 最近 K=8 个决策摘要
- 输入：阶段类型、动作摘要、得分、money 变化
- 用途：记住"我在走同花流""我攒钱是为了买下一张小丑"

**总维度**：卡片池化 128 + 小丑池化 128 + 全局 128 + 计分 64 + 历史 256 ≈ **700–900**

### 5.2 动作空间（阶段因子化，不枚举子集）

| 阶段 | head | 类型 | mask 规则 |
|---|---|---|---|
| 手牌 | `action_type` | {play, discard} | `hands_left>0` / `discards_left>0` |
| 手牌 | `card_select` | 每张牌 Bernoulli × n | 无（每张都可选） |
| 手牌 | 联合约束 | `sum ≤ 5` | **两阶段采样**（先 `k~Categorical(1..min(5,n))`，再采 k 张） |
| 商店 | `slot_buy` | {buy, skip} × 槽位数 | 有货 且 `money ≥ cost` |
| 商店 | `reroll` | Bernoulli | `money ≥ reroll_cost` |
| 商店 | `leave` | Bernoulli | 恒真 |
| 补充包 | `pack_pick` | 每张 Bernoulli × N | 剩余可挑数 ≤ 2 |
| 盲注 | `blind` | {play, skip} | 可跳过（非 big/boss）且存在 tag |
| 小丑顺序 | — | **不学**，固定启发式 | Blueprint 右邻、Brainstorm 最左 |

**为什么因子化（不枚举子集）**：手牌 13 张时子集枚举 2379 个候选，因子化只要 13 个 logit，
且随张数**线性**增长。

**两个实现细节**：
1. `sum ≤ 5` 用**两阶段采样**（先采张数 k，再无放回采 k 张）——概率语义干净，PPO ratio 无偏
2. 非法动作全部走 **mask**，不做惩罚（惩罚会引入无效梯度）

**接口**：`gymnasium` 的 `MultiDiscrete` + `action_masks()`（SB3 `MaskablePPO` 原生支持）

### 5.3 奖励设计

```
每个盲注通过            +1.00
跳过盲注并拿到 tag      +0.50
Ante 8 通关（终局）     +5.00
灭团（终局）            -1.00
超额分数                +0.05 × min(1, excess/target)     # 封顶，防刷分
money 增量              +0.01 × clamp(Δmoney, -5, +5)
```

- 逐盲注 +1 是**必需的中间信号**：一条 run 有 50–100 个决策，只有终局 1 bit 的话信号传不下去
- 超额分封顶 `min(1, ...)`：无限加分会被 hack 成"堆缩放小丑刷分"
- **γ=0.999、λ=0.95**：run 很长，需要长视野
- 可选 potential-based shaping `Φ(s)`（保证最优策略不变），仅当收敛明显慢时启用
- 记录监控：`平均 best_score/target`、`平均 money`、`跳过率`——用来抓 reward hacking

---

## 6. 训练配方

| 超参 | 值 | 依据 |
|---|---|---|
| 算法 | PPO + action mask | — |
| lr | 3e-4，线性 decay 到 10% | 常规 |
| clip | 0.2 | — |
| rollout | 4096–16384 步/batch | — |
| epochs | 4–8 | — |
| γ / λ | 0.999 / 0.95 | run 长 |
| entropy_coef | 0.01 起 → 卡住升 0.025 → 0.04 | Balatron 实测路径 |
| envs / 线程 | 512 / 16 | PRNT 配置 |
| 网络 | 4.4M transformer（PRNT 复现）或 2×512 MLP + GRU(256)（后备） | — |
| 显存预算 | <2GB（8GB 有大量余量） | — |

### 6.1 Curriculum（3 阶段）

| 阶段 | 内容 | 步数 | 通过判据 |
|---|---|---|---|
| S1 | red deck + White Stake | 20M | 平均 ante ≥ 6 |
| S2 | 5–6 个牌组 × White Stake | 100M | White Stake 胜率 ≥ 70% |
| S3 | 全 15 牌组 × 8 stake | 300M+ | 追平 PRNT（White 92.9% / Gold 17.7%） |

每 10M 步跑一次固定种子评估；连续 3 次无提升则触发调参分支（升 entropy / 查 reward hacking / 查 value loss）。

### 6.2 BC 冷启动（推荐，不是必须）

1. 用启发式 bot（最高分 + 利息/跳过规则）跑 30–50 万条轨迹
2. 监督预训练 1–2 epoch（交叉熵 + 动作 mask，只对 mask 内动作归一化）
3. 切 PPO 微调

**用途**：把"该不该吃利息""该不该跳过"这类先验塞进去，省 50–100M 步。
**红线**：只做**初始化**，不做硬约束——启发式会锁死反直觉打法（前期故意低分 / 纯化牌组 / 留塔罗）。

### 6.3 启发式怎么用（hybrid 正确用法）

| 用法 | 判定 |
|---|---|
| 精确计分 → 作为**特征** | ✅ 必做 |
| 启发式评分 → 作为**可学 logit 偏置**（`logits += w·h`，w 可学） | ✅ 推荐 |
| 启发式**硬锁**动作（"永远出最高分"） | ❌ 禁止 |

---

## 7. 评估协议

- **本地**：固定 held-out 种子集，1000 局 White Stake + 500 局 Gold Stake；种子列表写死进仓库
- **指标报法**：胜率 ± Wilson CI；**不要拿单次 100 局的胜率下结论**
- **第三方**：Jackdaw Arena（500 局 red-1，种子服务端保密，结果按 replay 复算）
- **真游戏验收**：`prnt.live_steam --checkpoint ...` 或 balatrobot 跑 20 局人工看
- **禁止**：拿训练种子评估；只报最好一次 run

---

## 8. 消融矩阵（按投入产出排序）

| 编号 | 变更 | 预期 |
|---|---|---|
| E0 | baseline（纯网络，无精确计分特征） | 卡在 ante 4–5 |
| E1 | **+ 精确计分特征** | 最大提升 |
| E2 | + 启发式 logit 偏置（可学） | 冷启动加速 |
| E3 | + 卡片 attention 池化（替代 mean/max） | 小幅 |
| E4 | + BC 冷启动 | 省步数 |
| E5 | + GRU 历史 | 长线决策提升 |
| E6 | 奖励 shaping 开关（超额分/金钱项） | 验证不刷分 |

每项单独开 run，固定 seed，同预算比较；一次只改一项。

---

## 9. 风险与退出条件

| 风险 | 迹象 | 应对 |
|---|---|---|
| 模拟器不保真 | 差分测试出现差异 | 切 PRNT sim / 降级到真游戏；**不通过不进训练** |
| 奖励 hacking | score/target 均值暴涨但胜率不涨 | 提前封顶、监控跳过率/金钱 |
| entropy 塌缩 | entropy → 0、KL 突变 | 升 entropy_coef，降 lr |
| 探索不足 | 胜率平台、entropy 长期高位 | 升 entropy_coef / 加 BC |
| 8GB 显存 | OOM | 降 envs、降 batch、换 MLP |
| 时间超支 | 20h 内 White < 50% | 停 S2/S3，回查 S1 特征与奖励 |

---

## 10. 时间表与预算

| 阶段 | 内容 | 墙钟 | GPU 时 |
|---|---|---|---|
| P0 | 环境 + 吞吐实测 + 三方差分 | 1 天 | ~1h |
| P1 | 20M 步 baseline（S1） | 1–2 天 | ~2–4h |
| P2 | 复现 PRNT 水平（White 90%+） | 3–5 天 | ~10–15h |
| P3 | 全牌组 + 更高 stake + Arena | 1–2 周 | ~10–20h |
| 合计 | | **2–3 周** | **~20–40h** |

> 注：PRNT 用 4060 笔记本 20h 跑完 311M 步；4070L 持平或更快。
> jackdaw env 吞吐高出两个数量级，**实际瓶颈会变成梯度更新**，需 Phase 0 实测确认。

---

## 11. 命令速查（PRNT 侧）

```bash
uv sync
uv run pytest                                  # ~15s
# 训练（S1 配置）
uv run python -m prnt.train --run-dir runs/stage1 --backs b_red --stakes 1 \
  --total-steps 20000000 --num-envs 512 --num-threads 16 --rollout-steps 128
# 续训
uv run python -m prnt.train --resume runs/stage1/latest.pt
# 评估
uv run python scripts/eval_matrix.py runs/stage1/latest.pt --no-ema
# 看着它打
uv run python -m prnt.dashboard                # http://127.0.0.1:8770
uv run python -m prnt.live_steam --checkpoint runs/stage1/latest.pt
```

---

## 12. 需要你拍板的三件事

1. **主线**：fork PRNT（稳、proven）还是自写 PPO + jackdaw（快、但要自己搭训练管线）？
   → 默认：**PRNT 主线 + jackdaw 加速与精确计分来源**，Phase 0 数据说话。
2. **GPU 预算**：接受 20–40 小时（分 2–3 周）吗？
3. **优先目标**：先 White Stake 90%+（低风险），还是直接冲 Gold Stake 15%+（PRNT 水平，难度大）？
   → 默认：**先 White Stake 90%+**，因为它是 Sanity Check，也是后续一切的地基。

---

## 13. Phase 0 实测结果与方案修正（已执行）

> 完整报告见 `PHASE0_REPORT.md`。所有环境、脚本、日志都在 `balatro-rl\` 内。

### 13.1 三道门结果

| 门 | 结果 |
|---|---|
| 环境可搭 | ✅ Python 3.12.10 + uv 0.13.15 + Rust 1.98.1-msvc，全部在项目目录内（`. .\env.ps1` 复现） |
| 测试全绿 | ✅ `pytest -q` → **54 passed in 33.84s** |
| 差分通过 | ✅ 20 种子 × 2 帧 = **40 个状态，0 差异（bit-exact）** |
| 吞吐实测 | ✅ 512envs/16threads：**27,992 steps/s**（带精确计分）；109,853 steps/s（关闭） |

### 13.2 吞吐数字（本机 4070L / 24C32T）

| 配置 | 带精确计分 | 无精确计分 | 倍率 |
|---|---|---|---|
| 32 envs / 4 threads | 11,398 steps/s | 137,767 steps/s | 12.1× |
| 512 envs / 16 threads | **27,992 steps/s** | 109,853 steps/s | 3.9× |

- PRNT README 端到端训练 ~4,200 steps/s → **env 有 6.7× 余量，训练是模型/梯度受限**
- **精确计分特征不是免费的**：512/16 下代价 3.9×（短测里可能高估）

### 13.3 方案修正（实测推翻的假设）

| 项 | 原方案 | 实际（PRNT 源码 + 实测） |
|---|---|---|
| 模拟器 | "PRNT sim vs jackdaw vs 真游戏" 三套 | **PRNT 的 sim 就是 jackdaw v0.3.2**（`crates/balatro-fast` 直接包 `jackdaw-core`）；独立版 1.3.0 只作跨版本对照。**真游戏仍是唯一第三方仲裁** |
| 动作空间 | 阶段因子化多头（每张牌独立 sigmoid） | **扁平 1377 维 masked discrete**：0–636 出牌子集 / 637–1273 弃牌子集 / 1274+ 元动作（选盲、买、卖、开包、交换、排序…） |
| 子集枚举 | "不枚举，因子化更省" | PRNT **枚举 637 个子集**（手牌窗口 10 张）——但作为**特征** `play_previews (637,16)` 喂网络，不是动作列表爆炸。**教训：因子化不是必须，枚举+mask 反而更简单** |
| 精确计分特征 | "建议新增（E1 最大杠杆）" | **PRNT 已内置**，`--zero-previews` 就是现成消融开关 |
| 小丑顺序 | "不学，固定启发式" | PRNT **让策略学**（`SwapJokersRight` / `SwapHandRight` 动作 + 有序区 attention bias） |
| 网络 | "2×512 MLP + GRU(256)" | **Entity Transformer**：`d_model=256 / n_heads=8 / d_ff=1024`，默认 6 层（release 用 4 层），HL-Gauss value head（64 bins，[-0.5, 7.5]），约 4.4M 参数 |
| 训练算法 | "PPO + GAE" | **双时间尺度 PPO（Muon + AdamW）**，tactical / macro 分离 value head 与 GAE 流，6 阶段课程表（超参在 README） |
| 观测 token | — | 54 token = 手牌 16 / 小丑 12 / 消耗品 6 / 商店 6 / 券 4 / 补充包 4 / 包内 6；`D_TOKEN=32`，`D_GLOBAL=272`，`MAX_TOKENS=54` |
| 种子面板 | "固定 held-out 种子" | PRNT 已有 **DEV-500 / TEST-1000 / FINAL-3000** + SHA256 校验（`prnt.seeds`） |
| 搜索/规划 | "可选加 MCTS" | PRNT 的 `search.py` / `boss_practice.py` 是**"实验无效、默认关闭"** |

### 13.4 进入 Phase 1 前必须处理的遗留项

1. ~~**装 CUDA 版 torch**~~ **✅ 已完成**（详见 `PHASE0_REPORT.md` §9）：
   `torch 2.15.0+cu132`（2,011 MB）+ `triton-windows 3.9.0.post30`。
   `cuda.is_available()=True`，RTX 4070 Laptop 8188 MiB，算力 (8,9)。
   训练实测：无 compile ~3,000 steps/s；**`--compile` 稳态 4,525 steps/s**
   → 311M 步 ≈ **19.2 小时**，与 PRNT 的 4060 笔记本 ~20h 一致。
   ⚠️ **注意**：CUDA torch 是手动 `uv pip install` 装的，不在 `uv.lock` 里——
   **重跑 `uv sync` 会把 torch 换回 CPU 版**，需要补装（命令见报告 §9.4）。
2. ~~**真游戏仲裁**~~ **✅ 已完成**（详见 `PHASE0_REPORT.md` §10）：
   已装 Lovely v0.10.0（`winmm.dll`）+ Steamodded 26.1002.0 + BalatroBot v1.5.2；
   用环境变量启动游戏（`BALATROBOT_HEADLESS=1 BALATROBOT_FAST=1`），API 在 `127.0.0.1:12346`；
   `src\arbitrate_live.py` 用同种子同动作逐字段比对，**5 种子 × 3 状态全部一致**——
   真实游戏 ↔ jackdaw 1.3.0 完全对上（round_chips 例：60 = 对子 30×2）。
   存档已备份在 `backups\balatro-save-*`；卸载见报告 §10.1。
3. **rollout 级差分**：当前只比了 3 个状态；Phase 1 拿到策略后可跑 200 局逐决策对齐。
4. **训练冒烟已通过**：CPU 与 GPU 各跑通一次（`runs\smoke_cpu` / `smoke_gpu` / `smoke_gpu_compile`），
   流水线（采集→更新→指标→checkpoint）完整可用，可直接进 Phase 1 正式训练。
5. ~~**断电可续**~~ **✅ 已改造并验证**（详见 `PHASE0_REPORT.md` §11）：
   `train.py` 加了 `[断电可续补丁]` —— 原子写（`.tmp` + fsync + `os.replace`）、
   `latest.bak.pt` 备份、resume 四级回退、guard 防误覆盖、RNG/plateau 状态持久化；
   配套启动器 `src\train_auto.py` 自动 `--resume` 并崩溃自动重试。
   4 项真测（强杀 / 自动续训 / guard / 损坏回退）全部通过。

### 13.5 复现命令

```powershell
. D:\DSH Desktop\workplace\balatro-rl\env.ps1
cd D:\DSH Desktop\workplace\balatro-rl\external\PRNT
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\bench_env.py --envs 512 --threads 16 --steps 200
# 差分
cd D:\DSH Desktop\workplace\balatro-rl
& .\external\PRNT\.venv\Scripts\python.exe src\dump_prnt.py 20 logs\phase0_prnt_states.json
& .\external\jackdaw\.venv\Scripts\python.exe src\dump_jackdaw.py logs\phase0_prnt_states.json logs\phase0_jackdaw_states.json
& .\tools\python312\python.exe src\compare_states.py logs\phase0_prnt_states.json logs\phase0_jackdaw_states.json

# 真游戏仲裁（需先装 Lovely+Steamodded+BalatroBot 并启动游戏，见 PHASE0_REPORT §10）
& .\external\jackdaw\.venv\Scripts\python.exe src\arbitrate_live.py 7AMAID6H,SW959NY3 12346

# 训练（脱离 DSH，自动续训；详见 PHASE0_REPORT §12）
& .\scripts\train_start.ps1  -RunDir runs\stage1 -TrainArgs "--backs b_red --stakes 1 --total-steps 20000000 --num-envs 512 --num-threads 16 --rollout-steps 128 --ppo-epochs 1 --minibatch-size 4096 --microbatch-size 1024 --d-model 256 --n-layers 4 --lr-muon 1e-3 --lr-adam 5e-4 --ent-tac 0.003 --ent-mac 0.005 --compile --save-every 10 --eval-every 20"
& .\scripts\train_status.ps1 -RunDir runs\stage1
& .\scripts\train_stop.ps1   -RunDir runs\stage1
```

> ⚠️ 训练不要用 DSH 的后台任务跑 —— 用 `scripts\train_start.ps1`（WMI 拉起，
> 不在 DSH 进程树里，隐藏窗口 + 日志落文件 + BelowNormal 优先级）。
