# Phase 0 执行报告

日期：2026 年 · 机器：RTX 4070 Laptop 8GB / 24C32T / Windows
项目根目录：`D:\DSH Desktop\workplace\balatro-rl\`

---

## 0. 一句话结论

**Phase 0 三道门全部通过**：环境已搭好（全部在项目目录内）、54 个测试全绿、
env 吞吐实测 **27,992 steps/s**（带精确计分特征）、跨版本差分 **40 个状态 0 差异**。
方案有一处重要修正：**PRNT 的模拟器就是 jackdaw**，不是两套独立引擎。

---

## 1. 环境清单（全部在项目目录内）

| 组件 | 位置 | 版本 |
|---|---|---|
| Python | `tools\python312\` | 3.12.10 |
| uv | `tools\python312\Scripts\uv.exe` | 0.13.15 |
| Rust 工具链 | `tools\rustup\` + 代理在 `tools\cargo\bin\` | **1.98.1-x86_64-pc-windows-msvc** |
| cargo 缓存 | `tools\cargo\` | — |
| cargo 编译产物 | `tools\cargo-target\` | 348 MB |
| uv 缓存 | `tools\uv-cache\` | 945 MB |
| PRNT 源码 + venv | `external\PRNT\` | `prnt 0.1.0` + `jackdaw 0.3.2` |
| jackdaw v0.3.2 源码 | `external\jackdaw-v0.3.2\` | 供 PRNT 本地依赖 |
| jackdaw 1.3.0 源码 + venv | `external\jackdaw\` | 独立对照用（预编译 wheel） |
| 差分脚本 | `src\dump_prnt.py` `src\dump_jackdaw.py` `src\compare_states.py` | — |
| 总占用 | — | **2,921 MB** |

`env.ps1` 里封装了全部环境变量（`UV_*` / `CARGO_*` / `RUSTUP_*` / `PATH`），
任何新 shell 只需 `. .\env.ps1` 即可复现环境。

### 环境变量约定

```powershell
. D:\DSH Desktop\workplace\balatro-rl\env.ps1
# 之后 uv / cargo / rustc / python 都指向项目目录内的版本
```

---

## 2. 本次踩的坑与解法（国内网络环境）

| 问题 | 现象 | 解法 |
|---|---|---|
| **github.com 不可达** | `git clone` 超时（api.github.com 和 codeload 可用） | 用 `codeload.github.com` 下 tarball 代替 clone；release 附件用 GitHub API `releases/assets/{id}` + `Accept: application/octet-stream` 下载 |
| **PRNT 依赖 jackdaw 的 git 源** | `pyproject.toml` 和 `Cargo.toml` 都是 `git = ... tag v0.3.2` | 下 `v0.3.2` tarball 解包到 `external\jackdaw-v0.3.2`，改为本地 `path` 依赖 |
| **PyPI 下载极慢** | torch 121MB 十几分钟下不完 | `UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple` |
| **Rust 1.98.1 缺失** | jackdaw 的 `rust-toolchain.toml` 钉 1.98.1；本机只有 1.94.1；清华 rustup 源没有 1.98.1（404） | 用 **SJTU 镜像** `https://mirror.sjtu.edu.cn/rust-static` 装 1.98.1（878KB 清单 2.1s） |
| **rustup 代理报错** | `CARGO_HOME` 指向项目后报 `rustup is not installed at ...` | 把 `rustup.exe` 及代理 shim 复制到 `tools\cargo\bin\` |
| **crates.io 镜像** | rsproxy / 清华 / USTC 的 crates 镜像都不通 | 保持官方 crates.io（实测 176KB 586ms，够快） |

> 结论：**国内环境可行**，关键镜像 = 清华 PyPI + SJTU rustup，其余走官方。

---

## 3. 冒烟测试

```
pytest -q  →  54 passed in 33.84s
```

覆盖：env、jackdaw 引擎契约、`exact_play_preview` 与 jackdaw 逐值比对、
模型/训练、seed 面板、live_steam 桥接、dashboard。

---

## 4. 吞吐实测（本机，4070L / 24C32T）

| 配置 | 带精确计分特征 | 无精确计分特征 | 倍率 |
|---|---|---|---|
| 32 envs / 4 threads | **11,398 steps/s** | 137,767 steps/s | 12.1× |
| 512 envs / 16 threads | **27,992 steps/s** | 109,853 steps/s | 3.9× |

**解读**：

1. **env 不是瓶颈**。PRNT README 说端到端训练 ~4,200 steps/s，我们 env-only 27,992 →
   训练循环的模型前向/反向才是主瓶颈（约 6.7× 余量）。
2. **精确计分特征很贵**：512/16 下代价 3.9×，32/4 下代价 12×。
   这是 `--zero-previews` 消融（E1）的真实成本，训练时值得对比。
3. 512/16 比 32/4 的单线程效率反而低（1750 vs 2850 steps/s/thread）——
   200 步的短测里有 reset 与内存带宽开销，长跑数字会更稳。

---

## 5. 差分测试结果（Phase 0 硬门槛）

**测试设计**：20 个 `DEV_500` 种子，每个种子取两帧状态（盲注选择前 / 选择后），
A 侧 = PRNT env（jackdaw 0.3.2 + balatro-fast），B 侧 = 独立 jackdaw 1.3.0。

```
比对状态数: 40   差异项总数: 0
rng.hashed_seed : A=0.638302466401683  B=0.638302466401683   ✅
选盲后手牌      : 完全一致（8 张逐张比对）                    ✅
```

**结论：两个版本在这些种子上 bit-exact。**

> 注意：这不是"两个独立引擎互证"——PRNT 的引擎就是 jackdaw（v0.3.2），
> B 侧是同一引擎的 1.3.0 版本。真正的第三方仲裁仍是**真游戏**（BalatroBot 桥接，
> PRNT 的 `live_steam` 已内置 lockstep 与分歧检测）。

---

## 6. 方案修正（重要）

实测把方案里几处**假设**变成了**事实**，需要修正 PLAN.md：

| 项 | 方案原假设 | 实际（PRNT 源码确认） |
|---|---|---|
| 模拟器 | "PRNT sim vs jackdaw vs 真游戏"三套 | **PRNT 的 sim 就是 jackdaw 0.3.2**，独立版是 1.3.0 |
| 动作空间 | 阶段因子化多头（每张牌独立 sigmoid） | **扁平 1377 维 masked discrete**：0–636 出牌子集、637–1273 弃牌子集、1274+ 元动作；`ACTION_DIM=1377` |
| 子集枚举 | 我建议"不枚举、因子化" | PRNT **枚举 637 个子集**（手牌窗口 10 张 `C(10,1..5)=637`），但作为**特征** `play_previews (637,16)`，不是动作槽之外的东西 |
| 精确计分 | "建议加这个特征" | **PRNT 已内置**（`zero_previews` 开关即消融 E1） |
| 小丑顺序 | "不学，启发式" | PRNT **让策略学**（`SwapJokersRight` / `SwapHandRight` 动作 + 有序区 attention bias） |
| 网络 | "512×512 MLP + GRU" | **Entity Transformer**：`d_model=256`、`n_heads=8`、`d_ff=1024`、默认 6 层（release 用 4 层）、HL-Gauss value head（64 bin，范围 [-0.5, 7.5]） |
| 训练 | "PPO + GAE" | **双时间尺度 PPO（Muon + AdamW）**，tactical / macro 分离 value head 与 GAE 流，6 阶段课程表（超参见 README） |
| 观测 token | — | 54 token：手牌 16 / 小丑 12 / 消耗品 6 / 商店卡 6 / 券 4 / 补充包 4 / 包内卡 6；`D_TOKEN=32`，`D_GLOBAL=272` |
| 种子面板 | "固定 held-out 种子" | PRNT 已有 **DEV-500 / TEST-1000 / FINAL-3000**，附 SHA256 校验（`src/prnt/seeds.py`） |
| 算法探索 | "MCTS/搜索" | PRNT 的 `search.py` 和 `boss_practice.py` 是**"实验无效、默认关闭"** —— 说明纯 RL 路线下搜索不是必需品 |

---

## 7. Phase 0 遗留项（进入 Phase 1 前处理）

1. **装 CUDA 版 torch**：当前是 `torch 2.15.0+cpu`（`cuda.is_available() == False`）。
   需要 `https://download.pytorch.org/whl/cu128`（或 `cu129`）的 `torch==2.15.0+cu128`。
   本机驱动 621.47 → CUDA 12.8/12.9 都支持；`download.pytorch.org` 实测可达。
2. **真游戏仲裁**（可选/后置）：`live_steam` 需要 Balatro 装 Lovely + Steamodded + BalatroBot，
   并把 Balatro 跑起来（当前游戏是纯净版）。
3. 更深的差分（rollout 级）：当前只比了初始两帧。等 Phase 1 有策略模型后，
   可以用同一模型的决策跑 200 局做逐决策对齐（README 说 3,000 + 1,500 局评估）。

---

## 8. 可复现命令

```powershell
# 环境
. D:\DSH Desktop\workplace\balatro-rl\env.ps1

# 测试
cd D:\DSH Desktop\workplace\balatro-rl\external\PRNT
.\.venv\Scripts\python.exe -m pytest -q

# 吞吐基准
.\.venv\Scripts\python.exe scripts\bench_env.py --envs 512 --threads 16 --steps 200

# 差分（跨版本）
cd D:\DSH Desktop\workplace\balatro-rl
. .\env.ps1
& .\external\PRNT\.venv\Scripts\python.exe src\dump_prnt.py 20 logs\phase0_prnt_states.json
& .\external\jackdaw\.venv\Scripts\python.exe src\dump_jackdaw.py logs\phase0_prnt_states.json logs\phase0_jackdaw_states.json
& .\tools\python312\python.exe src\compare_states.py logs\phase0_prnt_states.json logs\phase0_jackdaw_states.json
```

---

## 9. 遗留项 1 完成：CUDA 版 torch（2026-12-14 完成）

### 9.1 装了什么

| 项 | 值 |
|---|---|
| 轮子 | `torch-2.15.0+cu132-cp312-cp312-win_amd64.whl`（**2,011 MB**） |
| 来源 | `https://download.pytorch.org/whl/cu132`（其他 8 个镜像更慢或无此文件） |
| 下载 | 14 分钟（1.4→4.0 MB/s 波动），`curl -C -` 断点续传 |
| 本地留存 | `tools\wheels\`（2GB；**装好后可删**） |
| 额外装的 | `triton-windows 3.9.0.post30`（`--compile` 必需，否则 `TritonMissing`） |
| 驱动 | NVIDIA-SMI 621.47 / **CUDA UMD 13.5**，支持 cu132 ✅ |
| 验证 | `cuda.is_available()=True`，RTX 4070 Laptop **8,188 MiB**，算力 (8,9) |

### 9.2 GPU 能力基准

| 测试 | 结果 |
|---|---|
| bf16 4096×4096 矩阵乘 | **29.7 ms/次** |
| 6 层 bf16 Transformer `[512, 54, 256]` | **31.31 ms/前向 = 16,351 states/s** |

### 9.3 训练链路实测（CPU 与 GPU 各跑一次冒烟）

| 配置 | 模型 | 吞吐 | 备注 |
|---|---|---|---|
| CPU（16 envs/4 threads/T=32，`d_model=128` 2 层） | 1.05M 参数 | ~280 steps/s | 8192 步 / 16 次更新，退出码 0 |
| **GPU 无 compile**（512/16/T=128/B=65,536，`d_model=256` 4 层） | 4,430,600 参数 | **2,830–3,065 steps/s** | 采集 7.3–7.9s + 更新 14.0–15.5s；200k 步≈90s |
| **GPU + `--compile`** | 同上 | **4,525 steps/s**（稳态） | 第 1 次更新是编译预热（roll 37.7s + upd 79.3s，560 sps），第 2 次起 4,525 |

**对照 PRNT README 的 ~4,200 steps/s：`--compile` 开了之后基本吻合。** 换算：

```
311M 步 ÷ 4,525 steps/s ≈ 19.2 小时
```

> 与 PRNT 的 RTX 4060 笔记本 ~20 小时基本一致 —— **你的 4070 Laptop 达到发布配置的吞吐了。**

### 9.4 ⚠️ 重要提醒：不要随便再跑 `uv sync`

CUDA torch 是用 `uv pip install <本地轮子>` 手动装进去的，**不在 `uv.lock` 里**。
重新 `uv sync` 会把 torch 换回 PyPI 的 `2.15.0+cpu`（121MB 那个）。

正确做法（二选一）：

```powershell
# 方案 A：同步后补装
uv sync  # 之后再
& .\tools\python312\Scripts\uv.exe pip install --python .\external\PRNT\.venv\Scripts\python.exe `
    ".\tools\wheels\torch-2.15.0+cu132-cp312-cp312-win_amd64.whl"

# 方案 B：把 cu132 索引写进 pyproject（长期方案，需要改 PRNT 的 [tool.uv.sources]）
```

### 9.5 训练冒烟产物

```
runs\smoke_cpu\           config.json  latest.pt      metrics.jsonl
runs\smoke_gpu\           config.json  latest.pt      metrics.jsonl
runs\smoke_gpu_compile\   config.json  latest.pt      metrics.jsonl
```

### 9.6 磁盘

| 目录 | 占用 |
|---|---|
| `tools\wheels\` | 2,011 MB（可删） |
| `external\PRNT\.venv\` | 3,354 MB |
| **总计** | **10,957 MB** |

---

## 10. 遗留项 2 完成：真游戏仲裁（2026-12-15）

### 10.1 安装的三个 mod

| 组件 | 版本 | 安装位置 |
|---|---|---|
| **Lovely Injector** | v0.10.0（Windows 版是 `winmm.dll`，不是 `version.dll`） | `D:\SteamLibrary\steamapps\common\Balatro\winmm.dll`（4.67 MB） |
| **Steamodded (smods)** | 26.1002.0 | `%AppData%\Balatro\Mods\smods\`（198 个文件） |
| **BalatroBot** | v1.5.2 | `%AppData%\Balatro\Mods\balatrobot\`（`balatrobot.json` / `balatrobot.lua` / `src\lua\` 37 个文件） |

> ⚠️ 这些文件**在 balatro-rl 文件夹之外**（mod 必须放在游戏认的位置）。
> 存档已备份到 `backups\balatro-save-20261215-0800\`（5 个文件）。
> **卸载方法**：删游戏目录的 `winmm.dll`，删 `%AppData%\Balatro\Mods\smods` 和 `...\Mods\balatrobot`。

### 10.2 启动方式（踩坑）

BalatroBot 官方 CLI (`uvx balatrobot serve`) 要求 **Python ≥3.13**，而本项目是 3.12。
不必再装 Python：mod 本身经 Lovely 注入，**直接启动游戏 + 环境变量**即可：

```powershell
$env:BALATROBOT_HEADLESS = "1"   # 无头：不渲染、窗口 1x1 移到屏幕外
$env:BALATROBOT_FAST = "1"       # 10 倍速
$env:BALATROBOT_NO_SHADERS = "1"
Start-Process "D:\SteamLibrary\steamapps\common\Balatro\Balatro.exe"
# 健康检查 POST http://127.0.0.1:12346 {"jsonrpc":"2.0","method":"health","id":1}
# -> {"result":{"status":"ok"},"jsonrpc":"2.0","id":1}
```

### 10.3 仲裁结果

脚本：`src\arbitrate_live.py`（用 jackdaw 1.3.0 的 venv 跑）
流程：`menu` → `start(deck=RED, stake=WHITE, seed=<种子>)` → `select` → `play(cards=[0,1,2])`，
每一步把真实游戏 gamestate 与 `Game.new(back='b_red', stake=1, seed=<同种子>)` 逐字段比对。

**5 个种子（DEV-500 前 5 个）× 3 个状态，全部一致：**

| 状态 | 比对字段 |
|---|---|
| 盲注选择前 | money / ante / hands_left / discards_left / round_chips / hand / deck(52 张多重集) |
| 选盲后 | 同上 + hand(8 张逐张) + deck(44 张) |
| 出牌后 | 同上 + round_chips（例：`7AMAID6H` 打出 0,1,2 张 → **对子 30×2 = 60**，两侧一致） |

唯一差异是 `state` 字符串大小写（真实游戏 `BLIND_SELECT` vs jackdaw `blind_select`），归一化后一致。

```
结论: ✅ 真实游戏与 jackdaw 1.3.0 完全一致
```

日志存档：`logs\arbitrate_live.log`

> **意义**：Phase 0 的「差分」现在有了完整的第三方仲裁 ——
> jackdaw 0.3.2 (PRNT) ↔ jackdaw 1.3.0 ↔ **真实游戏** 三方对齐。

---

## 11. 断电可续改造（训练安全）

### 11.1 审计发现的问题（改动前）

| 问题 | 风险 |
|---|---|
| `_save_ckpt` 直接 `torch.save(..., path)`：`open("wb")` **先截断**，非原子、无 fsync | **高**（断电落在写盘窗口 → 唯一个 `latest.pt` 被毁） |
| 只有 `latest.pt` 单副本，无 `.bak`、无编号轮转 | **高** |
| `--resume` 的 `torch.load` 无 try/except、无回退 | 中 |
| 不带 `--resume` 复用同一 `--run-dir` → 静默覆盖 | 中 |
| RNG 状态、`lr_scale`、`evals_since_improve`、`best_eval_ante` 均未持久化 | 中（续训后 LR 跳回满值、平局误判） |
| `--save-every` 单位是**优化器更新次数**（默认 20），设太大等于关闭周期保存 | 中 |

### 11.2 补丁（`external\PRNT\src\prnt\train.py`，标记 `[断电可续补丁]`）

1. **`_atomic_torch_save`**：写 `latest.pt.tmp` → `flush` + `os.fsync` → 旧文件转存 `latest.bak.pt` → `os.replace(tmp, latest.pt)`。**断电只会留个 `.tmp`**
2. **`_load_ckpt_with_fallback`**：`latest.pt → latest.bak.pt → best.pt → best.bak.pt`，损坏的跳过并告警；校验 `model_config` 一致性
3. **guard**：目录里已有检查点却没传 `--resume` → 直接 `SystemExit` 并提示续训命令（配置文件也不写）
4. **`_ckpt_extra` / `_restore_rng`**：持久化 `rng_torch` / `rng_cuda` / `rng_numpy`、`best_eval_ante`、`evals_since_improve`、`lr_scale`
   - 修正：`map_location=device` 会把 RNG 的 ByteTensor 也搬到 CUDA，`set_rng_state` 只收 CPU 张量 → 显式 `.cpu()`
5. **`_metrics_line`**：上次断电留下半行时先补 `\n`，避免新行粘在半行后
6. **保存间隔体检**：启动时打印「每 N 次更新保存一次 / 计划多少更新」，`save_every` 超过总更新数会告警

### 11.3 启动器：`src\train_auto.py`

```powershell
cd D:\DSH Desktop\workplace\balatro-rl\external\PRNT
.venv\Scripts\python.exe ..\..\src\train_auto.py --run-dir D:\...\balatro-rl\runs\stage1 -- `
  --backs b_red --stakes 1 --total-steps 20000000 ...
```

- 自动检测检查点 → 自动 `--resume`
- 子进程异常退出（崩溃/被杀）→ 自动带 `--resume` 重试（默认最多 50 次）
- **断电恢复后只要重跑这条命令，就能从最近检查点继续**

### 11.4 验证结果（4 项真测）

| 测试 | 结果 |
|---|---|
| **强杀**（训练到 update=15 时 `Stop-Process -Force`） | `latest.pt`(step=30,720/update=15) 与 `latest.bak.pt`(step=28,672/update=14) **均完好可加载**，RNG 在里面 ✅ |
| **自动续训** | `[resume] 从 latest.pt 恢复: step=30,720 update=15` → 一路跑到 step=301,056（update=147）**正常结束** ✅ |
| **guard** | 不带 `--resume` 复用目录 → 退出码 1，提示续训命令，**文件一个字节没动**（时间戳未变）✅ |
| **损坏回退** | 把 `latest.pt` 截断成 10KB → `[resume] 已跳过不可用的检查点` → **回退到 `latest.bak.pt`**（step=301,056）→ 跑到 320,000 正常结束 ✅ |

```
[resume] 已跳过不可用的检查点: latest.pt: OSError: [Errno 22] Invalid argument
[resume] 主检查点不可用，回退到 .../latest.bak.pt
[resume] 从 .../latest.bak.pt 恢复: step=301,056 update=147 lr_scale=1.000
[auto] 训练正常结束 ✅
```

### 11.5 仍存在的限制（诚实说明）

- **环境种子计数器**在 Rust 侧（`rng_state: u64`），Python 无读写接口 → 续训后会从第 0 局种子序列重放（**重复训练已见局面**，数据多样性略打折）。要彻底解决需改 Rust 侧暴露接口。
- **rollout buffer 不存**（on-policy 合理）：断电最多丢 1 个未消费 rollout。
- Ctrl+C 仍需跑完当前 rollout + update + 可能的 eval 才停（数分钟内）。

---

## 12. 训练与 DSH 解耦（不把 DSH 拖下水）

### 12.1 要求

训练**不能**挂在 DSH 的会话 / 后台任务 / 进程树上；跑训练不能把 DSH 搞崩或拖慢。

### 12.2 做法

| 脚本 | 作用 |
|---|---|
| `scripts\train_start.ps1` | 用 **WMI `Win32_Process.Create`** 拉起 `cmd /c logs\train.launch.cmd` → 进程**不在 DSH 的进程树/作业对象里**；隐藏窗口；stdout/stderr 写文件；启动前把旧日志轮转成 `train.out.<时间>.log` |
| `scripts\train_status.ps1` | 只读查看：进程/优先级/CPU/内存、检查点 step+update+进度%、日志尾部、GPU 占用 |
| `scripts\train_stop.ps1` | `taskkill /T /F` 杀进程树（安全：原子写 + `.bak` 备份） |

配套改动（`src\train_auto.py`）：

- `--pid-file` 写自己的 PID（供 status/stop 用），退出时清理
- **所有相关进程降到 BelowNormal 优先级**（自己 + 子进程 `creationflags`）
  - 修的坑：`GetCurrentProcess()` 的伪句柄在 64 位下会被 ctypes 默认 `c_int` 截断，
    `SetPriorityClass` 静默失败 → 显式声明 `argtypes/restype` 后才生效
- `--no-nice` 可关闭降优先级（想满速跑时用）

### 12.3 验证

| 检查 | 结果 |
|---|---|
| 跨 shell 存活 | 在**一次** pwsh 调用里启动 → **另一次全新** pwsh 调用里仍在跑 ✅ |
| 进程树 | `cmd(launcher) → train_auto → venv 蹦床 → 真训练进程`，**全部 BelowNormal** ✅ |
| 自动续训 | 停掉再 `train_start` → `[resume] 从 latest.pt 恢复: step=63,488 update=31` → 继续到 96,256 ✅ |
| 无残留 | stop 后 `prnt.train` / `train_auto` / `Balatro` 进程均为 0 ✅ |

> 小知识：uv 的 `.venv\Scripts\python.exe` 是**蹦床**（trampoline），会再拉起
> `tools\python312\python.exe` 真正干活，所以每个角色显示成两个 PID。
> `train_status.ps1` 里已标注哪个是"真实训练进程"。

### 12.4 与 DSH 的耦合点（已知、可控）

- **不依赖 DSH 环境变量**：训练只用 venv python 的绝对路径 + torch 自带 CUDA
- **不占用 DSH 后台任务通道**：输出走文件，不经 DSH 的管道
- **资源**：GPU 约 1–2 GB / 8 GB、CPU 16 / 32 线程 —— 但优先级 BelowNormal；
  若嫌吵把 `--num-threads` 降到 12
- DSH 关闭 / 重启 → 训练继续；训练崩溃 → 不影响 DSH（由 `train_auto` 自动续）
- ⚠️ `train_stop.ps1` 只匹配 pid 文件 + 命令行含 `prnt.train` 的进程，
  **不会误杀 DSH 或你其它 python 服务**（例如那个 `uvicorn` 股票服务）

### 12.5 用法

```powershell
$root = "D:\DSH Desktop\workplace\balatro-rl"

# 启动（自动续训；不加 -TrainArgs 就不带额外参数）
& "$root\scripts\train_start.ps1" -RunDir runs\stage1 -TrainArgs "--backs b_red --stakes 1 --total-steps 20000000 --num-envs 512 --num-threads 16 --rollout-steps 128 --ppo-epochs 1 --minibatch-size 4096 --microbatch-size 1024 --d-model 256 --n-layers 4 --lr-muon 1e-3 --lr-adam 5e-4 --ent-tac 0.003 --ent-mac 0.005 --compile --save-every 10 --eval-every 20"

# 看状态（只读）
& "$root\scripts\train_status.ps1" -RunDir runs\stage1

# 停止（安全强杀；下次 train_start 自动续训）
& "$root\scripts\train_stop.ps1" -RunDir runs\stage1
```
