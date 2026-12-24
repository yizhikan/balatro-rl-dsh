# Balatro RL 训练结果报告（S1–S6 完成）

机器：RTX 4070 Laptop 8GB + 24C32T · 2026-12-15 20:10 → 2026-12-17 14:28
配置：PRNT 六阶段配方（512 envs / 16 threads / rollout 128 / minibatch 4096 / microbatch 1024 /
d_model 256 / 4 层 Entity Transformer / `--compile` / save-every 10 / eval-every 20）

---

## 一、六阶段完成情况

| 阶段 | 牌组 | 难度 | 目标步数 | 最终 step | 用时 |
|---|---|---|---|---|---|
| S1 | `b_red` | 1 | 20M | 20,054,016 | 68 分钟 |
| S2 | `all` | all | 34.5M | 34,537,472 | 61.6 分钟 |
| S3 | `all` | 6,7,8,8 | 64.5M | 64,552,960 | 101.7 分钟 |
| S4 | `all` | 6,7,8,8 | 150M | 150,011,904 | 342.5 分钟 |
| S5 | `all` | 6,7,8,8 | 250M | 250,019,840 | 64.7 分钟（从中途续跑） |
| S6 | `all` | 1,1,2,3,4,5,6,7,8×9 | 311M | 311,033,856 | 325.7 分钟 |

**总计 311,033,856 步**，全部 `[auto] 训练正常结束 ✅`。

---

## 二、官方评估（FINAL-3000，与 PRNT README 完全相同的协议）

命令：`eval_matrix.py runs/stage6/latest.pt --no-ema --split final \
  --stake-seeds 0 --deck-seeds 100 --gold-deck-seeds 200`

| 指标 | 本模型 | PRNT 公布 | 差距 |
|---|---|---|---|
| **白注**（15 牌组 × 100 局 = 1500） | **89.33%**（80%–96%） | 92.9% ± 1.3% | −3.6 pp |
| **金注**（15 牌组 × 200 局 = 3000） | **11.70%**（2.5%–25%） | 17.7% ± 1.4% | −6.0 pp |

EMA 版本（金注 n=100/牌组 = 1500 局）：**12.27%**，略高于 `--no-ema`。

### 白注逐牌组（n=100）

| 牌组 | 胜率 | 牌组 | 胜率 |
|---|---|---|---|
| Zodiac | 96% | Nebula | 91% |
| Blue / Green / Magic | 94% | Red / Erratic | 92% / 91% |
| Yellow / Ghost | 93% | Anaglyph | 86% |
| Abandoned / Checkered | 88% | Black / Painted / Plasma | 80% |

### 金注逐牌组（n=200）

| 牌组 | 胜率 | 牌组 | 胜率 |
|---|---|---|---|
| Blue | 25.0% | Yellow | 19.0% |
| Magic | 16.0% | Ghost | 14.5% |
| Green | 13.5% | Nebula / Abandoned | 12.5% |
| Zodiac | 11.5% | Checkered | 11.0% |
| Red / Erratic | 10.5% / 10.0% | Painted | 6.5% |
| Anaglyph | 5.5% | Plasma | 5.0% |
| Black | 2.5% | | |

---

## 三、⚠️ 发现并修复的一个偏差（导致成绩低于 PRNT）

**现象**：S5/S6 的 LR 比 README 配方低 **4 倍**。

```
stage4 首条 lr_muon=2.500e-04 → 末条 6.250e-05   （plateau 两次减半，正常）
stage5 首条 lr_muon=6.250e-05   ← 应该是 2.5e-4
stage6 首条 lr_muon=3.125e-05   ← 应该是 1.25e-4
```

**原因**：我加的「断电可续补丁」把 `lr_scale`（plateau 的 LR 缩放）**跨阶段继承**了；
而 PRNT 原始代码在每次 `--resume` 时都无条件使用命令行给的 lr（注释写着
"Always honor the configured learning rates on resume"）。于是 S5/S6 一开局就带着
上一阶段 plateau 压到 0.25 的 scale。

**修复**（`external\PRNT\src\prnt\train.py`，已改并跑过 `pytest` 54 passed）：

```python
lr_scale = float(ckpt.get("lr_scale", 1.0))
# 跨阶段过渡（检查点来自别的 run_dir）→ 重置为 1.0，按命令行 lr 重新开始
if resume_used.parent.resolve() != run_dir.resolve():
    lr_scale = 1.0
```

即：**同一 run_dir 内续训保留 plateau 缩放；跨阶段过渡按命令行 lr 重新开始**。

**影响评估**：S5（100M 步）+ S6（61M 步）= 最后 161M 步是在 1/4 LR 下训练的。
白注仍达 89.3%（因为 S1–S4 正常），金注 11.7% vs PRNT 17.7% 的差距很可能主要来自这里。

---

## 四、下一步选项

| 选项 | 内容 | 预计时间 |
|---|---|---|
| A | 接受当前成绩（白 89.3% / 金 11.7%） | — |
| B | 修好后**从 S4 的 150M 检查点重跑 S5+S6** | ~11 小时 |
| C | 只重跑 S6（从 S5 的检查点，正确 LR 1.25e-4） | ~5.4 小时 |
| D | 只重跑 S5（从 S4 的检查点） | ~6 小时 |

> 重跑前会先把现有 `runs\stage5` / `runs\stage6` 备份重命名（例如 `stage5_lowlr`），
> 以保留本次结果做对照。

---

## 五、产物位置

```
runs\stage1 ... stage6\       各阶段检查点（latest.pt / latest.bak.pt / best.pt）与 metrics.jsonl
logs\stage2.log ... stage6.log  每阶段完整训练日志
logs\eval_final.log / eval_final.json  官方评估（FINAL-3000）
logs\stages_state.json        阶段链状态
```
