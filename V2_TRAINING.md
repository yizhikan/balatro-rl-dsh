# v2 训练手册（重训一次，把所有升级合进去）

> 状态：**代码全部就绪，训练未启动**（按你的要求「训练先别训」）。
> 想开的时候就照下面的命令跑，一个字母都不用改。

v1（4 层，311M 步，已跑完）的成绩在 `TRAINING_REPORT.md`：白注 89.33% / 金注 11.70%。
v2 = 把 Phase 2 / 3a / 3b / 4a / 4b / 5 / 6 的改动**合并成一次重训**。

---

## 1. v2 和 v1 差在哪

| # | 改动 | 位置 | 是否要重训 |
|---|---|---|---|
| Phase 2 | **盲注前瞻特征**（当前/下一底注的小盲·大盲·Boss 目标分 + 增长比，`D_GLOBAL 272→279`） | `crates/balatro-fast/src/obs.rs` | 是 |
| Phase 3a | **特权向量 `priv_feats`(42) + 非对称 critic + outcome 辅助头**（策略头仍只看公开信息） | `obs.rs` / `model.py` / `train.py` | 是 |
| Phase 3b | **future-readout head**（12 步前瞻，系数 0.05） | `model.py` / `train.py` | 是 |
| Phase 4a | **失败驱动重开 + 同种子重打**（`--boss-practice-failure-driven`、`--retry-same-seed-*`） | `boss_practice.py` / `train.py` | 是（配方里打开） |
| Phase 4b | **测试时搜索**（阈值触发 PIMC，推理侧） | `search.py` / `scripts/eval_search.py` | 否 |
| Phase 5 | **每种牌组一个网络**（`--decks`，难度仍是共享的） | `src/train_stages.py` | 是 |
| Phase 6 | **4 → 6 层**（`--n-layers 6 --microbatch-size 512`）+ 步数 311M → 320M | `src/train_stages.py` | 是 |

v1 的检查点仍然能用：`load_state_dict_compat` 会缺键保初始化、`global_proj` 272→279 补零。
（所以 stage1 那种「已经做完的旧阶段」还能当起点，但 **v2 建议从零重训**，因为 obs/模型都变了。）

---

## 2. 先看命令（不烧 GPU）

```powershell
cd 'D:\DSH Desktop\workplace\balatro-rl'
. 'D:\DSH Desktop\workplace\balatro-rl\env.ps1'
python src\train_stages.py --recipe v2 --dry-run                    # 只看 S1–S6 的命令
python src\train_stages.py --recipe v2 --dry-run --decks b_red      # 加上每牌组微调
```

`--dry-run` 会打印出每个阶段要跑的确切命令行（起点检查点 / 目标步数 / 全部参数）。

> `train_stages.py` 发现当前解释器不是 PRNT 的 venv python 时，会自动换用 venv python 重新执行自己
> （torch / jackdaw 只装在那里）。所以用哪个 python 启动都不影响。

---

## 3. 启动 v2 共享网络（脱离 DSH、断电可续）

```powershell
cd 'D:\DSH Desktop\workplace\balatro-rl'
.\scripts\train_stages_start.ps1 -Recipe v2            # S1 → S6
.\scripts\train_status.ps1                             # 看进度
.\scripts\train_stop.ps1                               # 停（随时能停，下次自动续）
```

- **run dir**：`runs\v2\stage1 … runs\v2\stage6`
- **日志**：`logs\v2_stage1.log … logs\v2_stage6.log`（`logs\stages.out.log` 是编排器总日志）
- **状态**：`logs\stages_v2_state.json`
- 每个阶段内是 `train_auto.py` 在管：崩溃自动重试 30 次、`--resume` 自动续、检查点是原子写
  （`.tmp` + fsync + `os.replace` + `.bak`），**断电最多丢 10 次更新 = 655,360 步（约 3.5 分钟）**

### 断电续训（三层保险）

| 层 | 机制 |
|---|---|
| 1. 落盘原子性 | 检查点写 `.tmp` → `fsync` → `os.replace` → 留一份 `latest.bak.pt`；读的时候 `_load_ckpt_with_fallback` 先 `latest.pt` 再 `latest.bak.pt`，坏一个不致命 |
| 2. 进程级 | `train_auto.py`：子进程被杀/崩溃 → 自动带 `--resume` 重试（最多 30 次）；正常退出 → 进下一阶段 |
| 3. 开机自启 | `.\scripts\autoresume.ps1 -On`：在「启动」文件夹放登录自启项，**开机登录后自动**接着跑 v2 链（只有 `logs\autoresume.on` 在的时候才生效，`-Off` 关掉） |

**实测（2026-12-17 23:12 真训练里做的断电模拟）**：`latest.pt` 停在 update 10 / step 655,360 →
`taskkill /F /T` 把整棵树（cmd 启动器 + 编排器 + train_auto + 训练，共 7 个进程）全杀 →
GPU 回到空载 1,765 MiB → 重跑 `train_stages_start.ps1 -Recipe v2`：
`[chain] 起点: 自己的检查点 runs\v2\stage1\latest.pt` → 直接从 `upd=11 step=720,896` 接着跑 ✅
（丢了 update 11–12 的 ~1.5 分钟，符合 save-every 10 的预期）

- ⚠️ 断电重启后 PID 会被别的进程复用，所以启动器现在**按命令行确认**「是不是我们的训练在跑」，
  不再只看 PID 存活（否则重启后会误判成「已经在跑」而拒绝启动）
- 手动操作：看 `.\scripts\train_status.ps1`、停 `.\scripts\train_stop.ps1`（停完随时能再启动续上）
- 阶段之间靠 `--start-from` 接手；已经跑完的阶段会被自动跳过，所以脚本随时可重跑

### 步数阶梯（累积）

| 阶段 | 牌组 | 难度 | 目标步数 | lr (muon/adam) | 4a |
|---|---|---|---:|---|---|
| S1 | `b_red` | `1` | 20M | 1e-3 / 5e-4 | — |
| S2 | all | all | 34.5M | 5e-4 / 2.5e-4 | ✅ |
| S3 | all | 6,7,8,8 | 64.5M | 3e-4 / 1.5e-4 | ✅ |
| S4 | all | 6,7,8,8 | 120M | 2.5e-4 / 1.25e-4 | ✅（+ plateau LR，patience 10） |
| S5 | all | 6,7,8,8 | 200M | 2.5e-4 / 1.25e-4 | ✅ |
| S6 | all | 1,1,2,3,4,5,6,7,8×9 | 320M | 1.25e-4 / 6.25e-5 | ✅（patience 12） |

- 公共参数：512 envs / 16 threads / rollout 128 / minibatch 4096 / d_model 256 / **6 层** /
  microbatch 512 / `--compile` / save-every 10 / eval-every 20 / `--aux-coef 0.25` / `--future-coef 0.05`
- 4a 参数：`--boss-practice-prob 0.20 --boss-practice-min-ante 4 --boss-practice-capture-prob 0.35
  --boss-practice-warmup 128 --boss-practice-failure-driven --retry-same-seed-prob 0.20 --retry-same-seed-max 2`
  （「同种子重打」= 连**隐藏牌序和 PRNG 流都一样**的重开，只是策略随机性让动作序列不同；
  加 `--retry-same-seed-resample` 才只保留盲注顺序、重排牌序）
- **显存（真跑实测，2026-12-17）**：整卡占用峰值 **4,582 MiB**（空载基线 1,795 MiB ⇒
  **训练自己 ≈ 2.8 GB**），8GB 卡还剩 **~3.6 GB** 余量。
  - 编译阶段 ~2.56 GB（整卡）→ 稳态 4.4–4.58 GB（整卡，含 minibatch 4096 的更新阶段）
  - 6 层 6,095,371 参数；microbatch 512；rollout 缓冲在 CPU（pinned）
- **吞吐（真跑实测）**：稳态 **2,315–2,415 steps/s**（4 层 v1 是 4,200–4,300 ⇒ **−44%**），
  每次更新（65,536 步）= 采样 13.4s + 更新 14.0s ≈ 27.4s
- **时间估算**：320M 步 @ ~2,350 sps ≈ **38 小时**（分阶段：S1 2.4h / S2 1.7h / S3 3.6h /
  S4 6.6h / S5 9.5h / S6 14.2h）。早期局短、环境更慢，实际大概 36–40 小时。
  ⚠️ 嫌久可把 S6 砍到 240M（≈31 小时）或只给要用的牌组做 Phase 5 微调

---

## 4. 每种牌组一个网络（v2 的默认做法）

`--recipe v2` **本身就是每牌组一条完整六阶段链**：一条链里的六个阶段 `--backs` 都是同一个牌组，
**难度才是共享的**（`--stakes 1` → `all` → `6,7,8,8` → …）。一个牌组 320M 步 ≈ 30 小时。

```powershell
.\scripts\train_stages_start.ps1 -Deck b_red                 # b_red 一个网络，S1→S6（正在跑）
.\scripts\train_stages_start.ps1 -Deck b_blue                # 再给 b_blue 一个网络
.\scripts\train_stages_start.ps1 -Deck b_blue -DeckSteps 120 # 截短到累积 120M 步
.\scripts\train_stages_start.ps1 -Recipe v2-shared           # 旧的 15 牌组共享网络（对照）
```

- run dir：`runs\v2\<牌组>\stageN`；日志 `logs\v2_<牌组>_stageN.log`；状态键 `<牌组>/stageN`
- `-DeckSteps N` = 累积步数上限，超过它的阶段直接跳过（`--cap-steps`）
- 15 个牌组全跑 = 15 × 30h，不划算；先看 `b_red` 的结果再决定铺开哪些

---

## 5. 测试时搜索（Phase 4b，推理侧，不用重训）

```powershell
cd 'D:\DSH Desktop\workplace\balatro-rl\external\PRNT'
.\.venv\Scripts\python.exe scripts\eval_search.py ..\..\runs\v2\b_red\stage6\best.pt `
    --split FINAL-3000 --seeds 200 --back b_red --stake 8 `
    --worlds 32 --top-k 6 --min-ante 5 --threshold 0.92 --num-threads 16 `
    --out ..\..\logs\v2_search.json
```

- 输出 **配对 McNemar**：同一个种子下 greedy vs search 的胜负差异（`b/c` 和 p 值），所以增益是真的
- `--threshold`：策略 top-1 概率 ≥ 它就**跳过搜索**（AlphaDefect 的阈值触发），越小搜得越多越慢
- 已实测跑通（v1 stage6 检查点，4 seeds、W=4、K=3、threshold 0.5 → `searches=39 overrides=10`，3.3s）

---

## 6. 评估 + 同期对比

```powershell
# 单牌组：白注 100 局 + 金注 200 局（FINAL-3000 种子，贪心，非 EMA）
python src\compare_runs.py --split FINAL-3000 --seeds 200 --stakes 1,8 --back b_red `
    --ckpt "v2-S6=runs/v2/b_red/stage6/latest.pt" --out logs\v2_b_red_final.json

# 全 15 牌组（与 v1 报告同一协议）
cd external\PRNT; .\.venv\Scripts\python.exe scripts\eval_matrix.py ..\..\runs\v2\b_red\stage6\latest.pt `
    --no-ema --split final --stake-seeds 0 --deck-seeds 100 --gold-deck-seeds 200
```

对照 v1（共享网络，4 层）：白注 89.33%（全牌组均值）/ b_red 金注 10.5%。PRNT 公布：白注 92.9 / 金注 17.7。

### v1 vs v2 同期（2026-12-19 00:40 更新，`logs\compare_v1_v2*.json`）

协议：`FINAL-3000`、`b_red`、贪心无搜索、原 model 权重、每格 200 局（95% CI 约 ±4pp）。

| 累积步数 | v1 白注 | v2 白注 | v1 金注 | v2 金注 |
|---|---:|---:|---:|---:|
| 20.05M（S1） | 71.0% | 64.0% | 0.5% | 0.5% |
| 34.54M（S2） | 71.5% | **74.0%** | 1.5% | 0.5% |
| 64.55M（S3） | 68.0% | **78.0%** | 2.5% | 2.5% |
| 75.37M（v2 S4 中途） | — | 69.0% | — | 3.5% |
| 120.06M（v2 S4 末） | — | 86.5% | — | 5.0% |
| 150.01M（v1 S4 末） | 80.5% | — | 7.0% | — |
| 200.02M（v2 S5 末） | — | 84.0% | — | 9.0% |
| **218.23M（v2 S6 中途）** | — | **88.0%** | — | **10.0%** |
| 250.02M（v1 S5 末） | 85.0% | — | 11.5% | — |
| 311.03M（v1 S6 末，最终） | 89.5% | — | 10.5% | — |

- **v2 用 218M 步（70% 的步数）就追平了 v1 跑完 311M 的最终成绩**（白注 88.0 vs 89.5、金注 10.0 vs 10.5，
  都在 ±4pp 噪声内）；v2 还剩 102M 步
- 同**步数**比：v1 在 218M 附近（150M→250M 之间插值）大约 白注 83% / 金注 ~9.3% ⇒ v2 白注领先 ~5pp、金注持平偏上
- 曲线形状不同：v1 是 「150M 7.0% → 250M 11.5% → 311M 10.5%」（末尾回落）；
  v2 是 「120M 5.0% → 200M 9.0% → 218M 10.0%」还在涨
- **S1 落后**（6 层在 20M 步下欠训练）；**S2/S3 反超**（+2.5pp / +10pp 白注）
- 白注回落是**故意的**：S3/S4 起训练分布切到 `6,7,8,8`（金注为主），v1 也一样回落

---

## 7. 训练时能看的指标（新增）

`runs\v2\stageN\metrics.jsonl` 每行新增：

| 字段 | 意思 |
|---|---|
| `aux_loss` / `future_loss` | outcome 辅助头 / 12 步 future-readout 的损失（Phase 3a/3b） |
| `aux_cover` `aux_pos_rate` `blind_pos_rate` | 辅助头标签覆盖率 / **整局赢**的正例率（稀疏 ~0.1）/ **当前盲注通过**的正例率（~0.9）|
| `bp_size` `bp_mean_p` `bp_mean_ante` | 练习池现状 |
| `bp_fail_total` `bp_fail_mode_ante` `bp_fail_recent_mode` | **失败剖面**：整局死在哪（Phase 4a） |
| `bp_floor` | 当前练习采集下限（跟着失败走） |
| `loss_count` `loss_mean_ante` `loss_mode_ante` | 本轮整局失败的位置分布 |
| `retry_count` `retry_win_rate` | 同种子重打的次数与胜率 |

控制台每行也带：`bp=… loss@N(n) retry=…(%)`。

---

## 8. 开始前的检查清单

- [ ] `pytest -q`（在 `external\PRNT`）→ 目前 **57 passed**
- [ ] 如果动过 `crates\balatro-fast\src\*.rs`：重建扩展
      `uv pip install -e . --no-deps --python .\.venv\Scripts\python.exe`（⚠️ 别用 `uv sync`，会把 torch 换回 CPU）
- [ ] `python src\train_stages.py --recipe v2 --dry-run` 命令核对过
- [ ] 磁盘：每个 run dir 约 120–200 MB（latest.pt + .bak + best.pt），v2 六个阶段 ≈ 1 GB
- [ ] GPU 空闲（`nvidia-smi`）；训练会自动以 BelowNormal 优先级跑，不抢前台
- [ ] 存档已备份：`backups\balatro-save-*`；游戏 `winmm.dll.off`（原版状态），训练不碰真游戏
