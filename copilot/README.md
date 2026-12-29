# Balatro 助手

用训练好的模型，在**你自己打牌**时实时给出「下一步最佳行动」建议。**只读**——它不会替你出牌、不会改存档。

**打开就是一个置顶小窗**（Qt 原生窗口，不是浏览器、不是终端），随你的游戏实时刷新。

[![Balatro 助手演示](../docs/assistant_demo.gif)](https://github.com/yizhikan/balatro-rl-dsh/releases/download/v0.1.0/assistant_demo.mp4)

> ↑ 点开看完整录屏（1:39 / 1440p，Release 附件 `assistant_demo.mp4`）。
> 下载 / 更新日志见 [Release](https://github.com/yizhikan/balatro-rl-dsh/releases)（**v0.3.0 是最新**）。
> 当前默认权重是 **v6**（红牌组金注 **40.5%**，81/200）：v4 链 stage F 的主干 + 一个宏观决策头。
> 想要静帧截图：`python scripts\make_screenshot.py`（用真权重在假对局上跑，不用开游戏）。

```
你点鼠标  ──►  BalatroBot mod（本地 JSON-RPC 127.0.0.1:12346）
                 │  读 gamestate（只读）
                 ▼
        copilot/live_view.py  —— 把 gamestate 翻成 jackdaw 的 player_view
                 ▼
        Game.from_player_view()  —— 按「玩家看得见的信息」重建一局（隐藏部分用替身）
                 ▼
        copilot/advisor.py
          ① FastBalatroVecEnv 编码观测（与训练逐位一致）
          ② BalatroEntityNet 前向 → 合法动作 mask 内 top-k + 概率
          ③ 翻成中文建议
                 │
                 ▼
        copilot/ui_qt.py —— 置顶小窗（200ms 刷新）
```

> **为什么是「重建」而不是「影子锁步」**：模型吃的不是 JSON，而是引擎算出来的
> 479 维观测（含 637 种出牌子组合的筹码×倍率预览）和 1377 维合法动作掩码。
> 以前是靠「同 seed 跑一局影子、每步猜你点了什么追上去」——商店一 reroll / 开卡包就 RNG 分叉，
> 永远追不上。现在改成**每个 tick 直接从实时 gamestate 重建当前局面**：看得见的字段全部来自实时数据，
> 看不见的（抽牌堆顺序、RNG、还没翻的牌）用替身。所以**任何阶段**（选盲注/出牌/结算/商店/卡包）
> 都能算，也不怕 RNG 分叉。

## 怎么用

前提（**一键包**：启动时自动装好，不用你手拷任何文件夹）：
1. **mod 三件套自动装**（`copilot/boot.py` 的 `install_mods()`，缺什么补什么，源文件在仓库的 `tools\mods\`）：
   - Lovely 注入器 → 游戏目录 `winmm.dll`（从 `tools\mods\lovely-windows.zip` 解出来）
   - Steamodded → `%APPDATA%\Balatro\Mods\smods`（从 `tools\mods\smods-26.1002.0`）
   - BalatroBot → `%APPDATA%\Balatro\Mods\balatrobot`（从 `tools\mods\balatrobot-1.5.2`，拷 `src/` + `balatrobot.lua/json`）
   已经装过就什么都不做；`winmm.dll.off`（你之前关过 mod）会自动改回 `winmm.dll`。
2. **游戏装在哪儿不用你填**：读 Steam 注册表（`HKCU\Software\Valve\Steam\SteamPath`）→ 扫
   `libraryfolders.vdf` 里**所有库** → 按 `appmanifest_2379780.acf` 的 `installdir` 定位 →
   再退到几个常见路径（`D:\SteamLibrary\…`、`C:\Program Files (x86)\Steam\…`、`E:\`、`F:\`）。
   装在冷门盘设环境变量 `BALATRO_DIR=<Balatro 目录>` 即可。
   **启动游戏本身只认 AppID**（`steam://rungameid/2379780`），跟装在哪无关。
3. 进游戏就行——**退出到主菜单也可以**：
   - 主菜单上**没有**进行中的存档 → 点「开始新局」/「一键接管」会自己开一局（BalatroBot `menu` + `start`）；
   - 主菜单上**有**进行中的存档 → 点「一键接管」会**接着打那一局**（`load` 读游戏自己的 `save.jkr`，跟游戏里点「继续」一样），
     **不会**把在打的局冲掉（`copilot/advisor.py` 的 `resume_saved()`）。
   你要是**已经打到一半**（任何阶段：出牌中、商店、卡包、结算都行），它直接挂上你这一局（只读，不干扰）。
4. 保持游戏在运行（退出到主菜单后 BalatroBot 读不到 `gamestate`，面板会显示等你）。
5. Balatro 设成「窗口化」或「无边框窗口」——全屏独占时系统可能压住浮窗。

启动：

```powershell
scripts\run_copilot.bat        # 无黑框：只弹小窗（内部用 pythonw；日志写 logs\copilot_gui.txt）
scripts\run_copilot.vbs        # 更彻底：连 .bat 那一下黑框闪都没有（推荐双击这个）
scripts\run_copilot_debug.bat  # 带终端看日志（排查用）
```

它会：
- 连上 BalatroBot（`http://127.0.0.1:12346`）；
- 判定局面：**主菜单 → 自己新开一局**（默认 RED / WHITE，可用 `--deck/--stake` 换）；
  **在局里（任何阶段）→ 直接挂上，从当前局面算建议**（只读，绝不擅自重开你在打的局）；
- **弹出一个置顶小窗**（默认停屏幕右侧，可自己拖、可勾掉「置顶」）；
- 之后你正常打：你每走一步，它重建当前局面并重算建议，窗口自动刷新。

常用参数（直接加在 `.bat` 后面）：

```powershell
scripts\run_copilot.bat --checkpoint models\v32_stages\stage6_best_ema.pt   # 换权重
scripts\run_copilot.bat --demo                                             # 不连游戏，看界面效果
scripts\run_copilot.bat --deck BLUE --stake GOLD                           # 自动开新局时用哪个牌组/注级
scripts\run_copilot.bat --start                                            # 强制重开一局（当前这局会作废）
scripts\run_copilot.bat --no-topmost                                       # 窗口不置顶
scripts\run_copilot.bat --console                                          # 不要窗口，只在终端刷
scripts\run_copilot.bat --top-k 5                                          # 建议条数
scripts\run_copilot.bat --device cuda                                      # GPU 推理（刷新更快）
scripts\run_copilot.bat --web-port 8771                                    # 额外再开个网页面板（可选）
```

依赖：窗口用 **PySide6-Essentials**（装进 `external\PRNT\.venv` 即可；没装也能跑——会自动退回终端模式）。

## 小窗显示什么

- **主建议（绿色大字 + 进度条）**：例如 `弃掉 Q♥ 6♥ 5♠ 5♣`、`买商店第 2 张「隐者」`、`打出 K♣ K♦ Q♣ 3♠ 3♣`
- **备选 2–3 条 + 概率**（mask 内 softmax，按概率归一化）
- 6 格局面：阶段 / 底注·回目 / 盲注（目标分）/ 本回合分数 / 手数·弃牌 / 钱
- 手牌 · 小丑 · 消耗牌（**全中文名字**：`色欲小丑`、`微笑表情`、`支柱`、`玻璃牌 A♥`……）
- 状态灯（右上）：`已同步` / `等你操作` / `重建失败` / `出错`
- 页脚：模型名、EMA、step、已操作步数、更新时间

> 「整理手牌 / 调换位置」这类自由动作在显示时会被过滤掉（它们不是真正的决策）。
> **一键接管里也不允许它们空转**：换位/整理手牌不改变可玩内容，模型有时会一直点它（换过去再换回来）= 死循环。
> 现在自动接管只允许换到**没见过的「手牌顺序 + 小丑顺序」**，连续换位最多 2 次，
> 连着 4 步都在换位就直接停下并提示（`_MAX_FREE_STREAK`，见 `copilot/advisor.py`）。
> 正常需要换位的场合（比如让蓝图小丑吃到右边那个）仍然可以换。
> 目标选择（需要先选牌再确认的塔罗/卡包）期间，小窗会提示「正在选目标」，此时只能看到目标类动作。
> 发暗牌的回合（The House）里看不见的牌显示为「暗牌」。
> 中文名字表 `copilot/names_zh.json` 是从游戏本体 `Balatro.exe` 里的 `localization/zh_CN.lua` 抠的
> （`scripts/gen_zh_names.py`），所以和游戏里显示的中文名一致。

## 模型要求（结构无关）

- 权重直接传 `--checkpoint <任意 .pt>`；加载走 `prnt.live_steam.load_policy()`：
  - 从 checkpoint 里的 `model_config` 建网络（**结构可以变**）；
  - `load_state_dict_compat` 负责旧 ckpt 补零（例如 v3.2 的 467 维 global 输入 → 现在 479 维环境）；
  - 有 `ema` 就用 EMA（eval 用的那套）。
- 所以 `models\v32_stages\*.pt`（v3.2）、`runs\v33d\...`（v3.3d）、v4 全解冻链的权重都能直接喂进来；
  只有「输入/动作空间语义本身变了」才需要动 `prnt.live_steam`。
- **默认权重按优先级取**（`copilot.DEFAULT_WEIGHTS`）：
  1. `models\v6_onnx\model.onnx` —— **v6**（红牌组金注 **40.5%**，81/200）：主干是 v4 链 stage F
     （5,324,875 参数 / 4 层 / 81 个价值分箱 / 值域 [-0.5, 11.5]），外加一个宏观决策头
     （`v6_onnx\macro_head.onnx`，2,961,606 参数 / d192）。**小打包版用这个**（见下面「打包」）
  2. `models\v6\best_v6_ema.pt` —— 同一份 v6 的 torch 版权重（33.4 MB 精简 EMA，step 1,310,720,000 / upd 20,000）
  3. `models\v4_stages\stageF_best_ema.pt` —— v4 全解冻低 LR 链 **stage F**（金注 38.5%，77/200，95%CI 32.0–45.4%），
     step 1,300,889,600，5,324,875 参数（`--checkpoint` 可换）
  4. `models\v4_stages\stageF_onnx\model.onnx` —— 同一个 stage F 的 ONNX 版
  5. `models\v4_stages\stageD_best_ema.pt` —— stage D（金注 31.5%，63/200，95%CI 25.5–38.2%）
  6. `models\v4_stages\stageD_onnx\model.onnx` —— stage D 的 ONNX 版
  7. `models\v4_stages\stageC_best_ema.pt` —— stage C（金注 26.0%）
  8. `models\v32_stages\stage7_best_ema.pt` —— v3.2 S7（金注 19.5%）
- **两个推理后端，数值等价**：
  - `torch`：`prnt.live_steam.load_policy` + `select_action`（和训练评测同一套代码）；
  - `onnx`：`copilot/onnx_policy.py`，onnxruntime 跑 `model.onnx`（+ 有就挂上 `macro_head.onnx`）。
    什么时候用它：环境里**没有 torch**（小打包版），或者 `--checkpoint` 直接给 `.onnx` / 那目录，
    或者 `COPILOT_POLICY=onnx`（`=torch` 反过来强制）。
    一致性自检：`python scripts\verify_onnx_parity.py --states 60`（实测 60/60 argmax、top-3 全同，
    主干 max|Δlogit| ≈ 6.5e-5、宏观行候选内 ≈ 1e-5）。
- **v6 的宏观决策头**（`copilot/macro.py`）：v6 的 ONNX 目录里除了 `model.onnx` 还有一个
  `macro_head.onnx`。助手会自己发现它并挂上：在「选盲注 / 商店 / 开卡包」这类**宏观决策行**上，
  候选集（合法 × 宏观段动作 × 排除排序类，按主干 logit 取前 32）内的分布由宏观头来定；
  其它局面（出牌/弃牌）原样走主干。两条后端都走同一份 numpy 实现
  （torch 路只是用 torch 拿主干那一行 logits），所以「建议」和「接管」永远一致。
  没有 `macro_head.onnx` 的权重（v4 及更早）就什么都不做 —— 行为和以前逐位一致。
  `verify_onnx_parity.py` / `verify_v6_play.py` 会拿它和训练器那份
  （`scratch_v6/macro_hook.py` + `scratch_v5/macro_model.py`，都不进仓库）逐步对拍。
- v4/v6 的**完整检查点**（73 / 90 MB，含优化器）不能直接给 `load_policy`（里面有 numpy 对象，
  `weights_only=True` 会拒绝），要先瘦身：`python scripts\slim_ema.py <完整.pt> <输出_ema.pt>`。

## 游戏 OOPS 了怎么办（崩溃 / 恢复）

游戏弹 OOPS 窗口时，**先别关助手也别自己乱点**：崩溃原因在
`%APPDATA%\Balatro\Mods\lovely\log\lovely-<时间>.log` 的最后 `ERROR :: StackTrace` 那段，助手日志在
`logs\copilot_gui.txt`。恢复流程：

1. 关掉崩溃的 Balatro，重新打开（助手也会在启动时自动帮你开），进主菜单；
2. 在助手里点「**一键接管**」→ 它会自动**接着打刚才那局**（存档是游戏自己 13:41:41 那种
   `save.jkr`，输了才会被删；想手动备份就拷 `%APPDATA%\Balatro\<档案>\save.jkr`）；
3. 接着出牌 → 商店 → 卡包 → 结算，照常。

已经堵掉的 OOPS（都在 `tools\mods\balatrobot-1.5.2\src\lua\endpoints\` 里打了 `[copilot patch]`，
启动时 `copilot/boot.py` 的 `patch_mod_endpoints()` 会自动把补丁刷到已装好的 mod 上，原文件留 `.bak-copilot`）：

| 症状 | 原因 | 怎么修的 |
| --- | --- | --- |
| `functions/common_events.lua: attempt to index field 'round_eval' (a nil value)` | 结算画面还在逐行播动画时 mod 就点了「兑现」→ `G.round_eval` 被立刻置 nil，可 `add_round_eval_row` 排进事件队列的那些动画事件还在等；**你要是这时开着「比赛信息」/选项等浮层**，`G.SETTINGS.paused = true` 会把这些事件 `pause_skip` 冻住，等你关掉浮层它们才继续执行 → 索引 nil 崩掉 | `cash_out.lua` 改成跟 `play.lua` 一样，先等「`dollar_blind1` 有了 + `cash_out_button` 出现了」再兑现；等待用 `created_on_pause = true` 条件事件，你暂停多久都等得到。助手侧的 `_send()` 还把动作请求的超时放宽到 90s，不会把这种「等动画/等你关浮层」的请求掐断 |
| `src/lua/endpoints/pack.lua: attempt to index field 'cards' (a nil value)` | 给已经关掉的卡包发 `pack` | 助手侧发之前再读一次 gamestate（变了就不发）、卡包空牌绝不发 `pack` |
| 主菜单一键开新局失败 | 主菜单时 `G.GAME.viewed_back` 是 nil，`start.lua` 原版直接索引会抛错 | `start.lua` 加了 nil 判断 |
| 通关后立刻兑现崩 | 同第一条（`won` 时结算动画还在播） | 同第一条 + 助手 `_win_hold`：看到通关就停手，等你点一次「一键接管」 |

## 已知限制

1. **隐藏信息用替身**：抽牌堆顺序、RNG 内部状态、还没翻开的牌都读不到（mod 的 gamestate 里也没有），
   重建时按「新开局/上一次的替你猜」补。这只影响玩家本来也看不见的东西；**合法动作和观测是逐位一致的**。
2. **少数几个「只有玩家知道」的记账**（弃牌堆里有什么、用了哪些塔罗、这一底注打过哪些牌）靠对比两次
   gamestate 的变化推出来（`copilot/live_view.py` 的 `ViewBook`）。真实玩家一次点一下、轮询 0.35s，
   都能看见；只有「买 + 立刻用」在同一条 RPC 里完成时会看不到（自动接管时已拆成 `buy` + `use` 两条）。
   另外，**一手牌直接结束回合**时，「打出去的是哪几张」和「剩下一起进弃牌堆的那几张」分不出来，
   这时宁可不标（只影响 The Pillar 那个 Boss 的削弱预览）。
3. **`last_score` 记不下来**（上一手的具体筹码/倍率），但它不进观测、不进掩码，不影响建议。
4. **建议质量的边界**：模型是纯 RL + 贪心，不带搜索；白注/低注建议可信度高，金注（尤其 v4 之前的老权重）别太当真。
   当前这代权重还没到「带你稳过金注」的水平（正式最佳 39/200 = 19.5% 真通关）。

## 自测（不需要开游戏）

```powershell
# 1) 转换器：每步比较「真 player_view」和「bot_view 转出来的 player_view」，并测重建后的 mask/观测
external\PRNT\.venv\Scripts\python.exe copilot\_probe_convert.py --steps 45
# 2) 助手离线自检（FakeBalatroBot 只回答 gamestate；用的是助手自己的默认权重）
external\PRNT\.venv\Scripts\python.exe copilot\test_copilot_offline.py --steps 12 --mode advice
# 3) 自动接管：对模拟器 RPC 服务连续自动打（真 JSON-RPC，含商店/卡包）
external\PRNT\.venv\Scripts\jackdaw.exe serve --port 12399
external\PRNT\.venv\Scripts\python.exe copilot\_selftest_auto.py --port 12399 --steps 30 --try-multi
# 4) 「买并立刻用」拆两条 RPC
external\PRNT\.venv\Scripts\python.exe copilot\_selftest_buyanduse_offline.py
# 5) ONNX 和 torch 两条推理路径一致性（60 个真局面；v6 会连宏观头一起比）
external\PRNT\.venv\Scripts\python.exe scripts\verify_onnx_parity.py --states 60
# 6) v6 整局 smoke：ONNX+宏观头 和 torch+宏观头 逐步对拍（跑 3 局红牌组金注）
external\PRNT\.venv\Scripts\python.exe scripts\verify_v6_play.py --games 3
```

实测：转换器 45 步里合法动作 100% 一致、观测只有隐藏替身维度不同；
自动接管 30/30 步、`sync_failures=0`；`BuyAndUse` 正确拆成 `buy` → `use`；
v6 权重默认加载（`models\v6_onnx\model.onnx`，`weight_source=ema+macro`）12/12 步重建成功；
`verify_onnx_parity` 60/60 argmax + top-3 全同；
`verify_v6_play` 3 局 / 1012 步 / 宏观决策行 367 个 / 动作不一致 0（2 步是 1.9e-6 的数值近并列）。

## 打包（小包，不带 torch）

```powershell
# 首次装两个打包期依赖（只有打包机需要）
external\PRNT\.venv\Scripts\python.exe -m pip install pyinstaller onnxruntime

# 权重先导成 ONNX（约 20 秒；只在换权重时做一次）
# v6 = 主干 + 宏观头，两个 ONNX（脚本自己会验数值）
external\PRNT\.venv\Scripts\python.exe scripts\slim_ema.py `
    models\v6\best_v6.pt models\v6\best_v6_ema.pt
external\PRNT\.venv\Scripts\python.exe scripts\export_onnx_policy.py `
    --checkpoint models\v6\best_v6_ema.pt --out models\v6_onnx\model.onnx
external\PRNT\.venv\Scripts\python.exe scripts\export_onnx_macro.py `
    --checkpoint models\v6\best_v6_ema.pt --out models\v6_onnx\macro_head.onnx

# 打包（onedir，无黑框；默认用 models\v6_onnx）
powershell -File scripts\build_copilot.ps1
# 产物：dist\BalatroAssistant\（BalatroAssistant.exe + run.bat + 权重 + mods + 使用说明.txt）
#       压成 zip 就是 dist\BalatroAssistant.zip
# 换老权重：powershell -File scripts\build_copilot.ps1 -OnnxDir models\v4_stages\stageF_onnx
```

**为什么这样打能小一个数量级**：PyInstaller 打 torch 时光 `torch_cpu.dll` 就 295 MB
（CUDA 版 3.0 GB）；而助手每一步只需要**一次前向**。所以模型走 ONNX + onnxruntime：

| 组成 | 体积（解压后） |
| --- | --- |
| onnxruntime（`onnxruntime.dll` + pybind 状态） | 44 MB |
| PySide6 精简到 QtCore/QtGui/QtWidgets（去掉 `opengl32sw.dll`、翻译、图片插件…） | 36 MB |
| numpy（含 openblas） | 24 MB |
| Python 运行时 | 19 MB |
| **ONNX 权重 v6**（主干 17.7 + 宏观决策头 11.8） | 29.5 MB |
| `jackdaw/_core.pyd` + `prnt/_fast.pyd` | 7 MB |
| 游戏侧 mod 三件套（Lovely 注入器 + smods + balatrobot） | 9 MB |
| **合计** | **≈ 181 MB（zip 后 ≈ 84 MB）** |

（v0.2.0 那份只有主干 16.8 MB ⇒ 解压 170 MB / zip 74 MB；v6 多一个 11.8 MB 的宏观头。）

对照：带 torch 的版本 600 MB（CPU torch）～2.5 GB（CUDA），**压完 4 倍以上**；
而 `barlo` 的桌面客户端是 4.3 MB 安装包 + 首次从 HuggingFace 下 65.7 MB 权重 ≈ 70 MB ——
我们 zip 后 84 MB（连 Python 运行时 + Qt + 推理引擎 + mod 全在里面），基本同一档。
（他们能把安装包做到 4 MB 是因为客户端用 **Rust + Tauri + candle** 重写了推理和界面，
 完全不需要 Python/Qt/PyTorch；我们要做到那个量级得把前向和 UI 都换成 Rust。）

`boot.py` 里 `install_mods()` 会从 `tools\mods\` 自动装 mod（缺什么补什么），
下载解压后**双击 run.bat 就行**，不用手拷任何文件夹。
