# Balatro 助手 v0.1.0 —— **v4** 策略 / ONNX 小包（74MB）

用强化学习训练出来的策略，在你自己打 Balatro 时**实时给出下一步最佳行动**；
也可以点「一键接管」让它自己打。原生置顶小窗、全中文、自带 mod 安装。

**这个版本用的是 v4 模型**：`v4 全解冻低 LR 链（v40_unfrozen_lowlr_chain_new1p3b）` 的
**stage D best EMA**（红牌组 · 金注）。

| | |
|---|---|
| 模型 | BalatroEntityNet：**5,324,875 参数**、4 层、d_model 256、d_ff 1024、81 个价值分箱、值域 [-0.5, 11.5] |
| v4 链进度 | A → B → C → **D（这版）** → E → F 六段；A 15.3% → B 18.2% → C 22.3%（最好 26.0%）→ **D 25.3%（最好 31.5%）** |
| 本版权重 | `stageD_best_ema.pt`，step 1,094,451,200 / update 16,700（ONNX 版 16.8MB） |
| 成绩 | 红牌组 · 金注（stake 8）· DEV-500 固定种子 200 局：**31.5%（63/200，95%CI 25.5–38.2%）**，mean ante 6.18 |
| 评测口径 | **胜率 = 打赢第 8 面（底注 8）Boss 的比例**：贪心（无搜索）、隐藏牌 mask、赢了就停不进无尽；和公开基线同一套。`won` 只有真打赢第 8 面 Boss 才置位（修好之后的口径） |
| 对照 | barlo v2 红牌组·金注 35.0–37.4%（1000/500 局）；PRNT `b_red` 金注 14.0% |
| 体积 | 解压 170MB / **zip 74MB**（onnxruntime 44 + PySide6 精简 36 + numpy 24 + Python 19 + ONNX 权重 17 + `.pyd` 7 + mod 9） |
| 推理 | ONNX + onnxruntime（CPU），单次前向约 20–30ms；与 torch 版数值一致（60 个真局面 argmax / top-3 全同，max│Δlogit│≈8e-5） |

## 演示 + 小窗长什么样

[![Balatro 助手演示](docs/assistant_demo.gif)](https://github.com/yizhikan/balatro-rl-dsh/releases/download/v0.1.0/assistant_demo.mp4)

↑ 真实对局录屏（1:39 / 1440p，Release 附件 [`assistant_demo.mp4`](https://github.com/yizhikan/balatro-rl-dsh/releases/download/v0.1.0/assistant_demo.mp4)，点开看完整的）。
上面这段是 36–46 秒那 10 秒（大盲注，右边就是助手小窗）。

- **顶栏**：置顶开关 + 状态灯（`等你操作` / `已同步` / `重建失败` / `出错` / `连接中`）
- **按钮行**：**一键接管**（模型自己打，再点暂停）/ **开始新局**（牌组 + 注级在下面选）/ **循环测试**（自动打完 → 自动开新局 → 循环，专抓自动接管的 bug）
- **绿色大字 = 主建议**，下面是 2 条备选 + 概率；**牌面 ♥♦ 标红、♠♣ 标黑**
- **6 格局面**：阶段 / 底注·回目 / 盲注(目标分) / 本回合分数 / 手数·弃牌 / 钱
- **手牌 · 小丑 · 消耗牌**：全中文名（`微笑表情`、`未断选票`、`玻璃牌 A♥` …）
- **页脚**：模型名、EMA、step、已操作步数、重建失败次数、更新时间
- 底色是冷灰（`#c1c7d0`），不刺眼；需要选目标的塔罗/卡包会显示「正在选目标」

## 怎么用（Windows + Steam 版 Balatro）

1. 下载 **`BalatroAssistant.zip`** 解压（解压后 170MB）
2. 双击 **`run.bat`**（等同于 `BalatroAssistant.exe`）
   - 首次启动会**自动装 mod 三件套**（缺什么补什么，不用你手动拷文件夹）：
     - Lovely 注入器 → 游戏目录 `winmm.dll`
     - Steamodded → `%APPDATA%\Balatro\Mods\smods`
     - BalatroBot → `%APPDATA%\Balatro\Mods\balatrobot`
   - 游戏装在哪不用填：读 Steam 注册表 + `libraryfolders.vdf` 自己找；装在冷门盘就设环境变量 `BALATRO_DIR=<Balatro 目录>`
   - 自动用 `steam://rungameid/2379780` 启动游戏、等 BalatroBot 就绪（127.0.0.1:12346），再弹出置顶小窗
3. **正常打就行**：你每走一步，小窗重算并刷新「下一步最佳行动」
4. 想让它自己打：点 **一键接管**（再点一下暂停）
   - 在**主菜单**：有进行中的存档 → **先接着打那一局**（等同游戏里点「继续」，不会把在打的局冲掉）；没存档才开新局
   - **任何阶段**都能中途挂上（选盲注 / 出牌 / 商店 / 卡包 / 结算）
   - 通关（赢下第 8 底注）后会停手，等你点一下「一键接管」再继续（无尽模式）
5. 日志：`logs\copilot_gui.txt`（小窗无黑框，日志由程序自己写）；循环测试另写 `logs\copilot_loop.txt`
6. 游戏请用**窗口化 / 无边框窗口**（全屏独占时系统会压住浮窗）

> 想彻底回原版：把游戏目录里的 `winmm.dll` 改名成 `winmm.dll.off`，并删掉
> `%APPDATA%\Balatro\Mods\{smods,balatrobot}`。**注意这些 mod 属于改动游戏客户端**，
> 在意 Steam 成就 / 排行榜 / 存档兼容性请自己权衡。

## 这版都修了什么

- **三个游戏 OOPS 崩溃**（结算动画没播完就被兑现 → `G.round_eval` 过早置空 → 事件队列索引 nil）：
  `cash_out` 现在等「blind1 行 + 当前这一局的兑现按钮」出现再兑现；`play` 判断「结算播完了」
  也只认挂在当前 `G.round_eval` 上的按钮；玩家开着「比赛信息」等浮层暂停时也不会再炸。
- **一键接管不再冲掉在打的局**：主菜单有存档先接着打（`load` 读游戏自己的 `save.jkr`）；
  在局里只是没挂上时也不再乱开新局。
- **防空转**：换位/整理这种「不改变可玩内容」的动作会一次性全剔掉再挑，连做 2 次就停，硬上限 4 次；
  通关后会停手等你确认。
- **卡包**：发 `pack` 之前再读一次局面（变了就不发）、空包绝不发 —— 修掉 `pack.lua: cards nil` 那个 OOPS。
- **需要选目标的塔罗/卡包**（皇后、塔、魔术师、秘术/星象包里的有目标的牌）能自动选目标 + 确认。
- **小打包**：模型走 ONNX（不带 torch），整包从 600MB～2.5GB 压到 170MB（zip 74MB）。
- 中文名字表（从游戏本体 `zh_CN.lua` 抠的）、牌面红黑配色、冷灰底色、自动装 mod、无黑框启动。

## 已知限制

- 抽牌堆顺序、RNG、未翻开的牌这些**玩家看不见的信息**读不到，重建时用替身补 —— 只影响看不见的部分
- 建议是**贪心**（无搜索）；**31.5% 是当前水平**，别指望稳过金注
- 只评测过 **红牌组 · 金注**；其它牌组能算但不保证水准
- 上一手的具体得分（`last_score`）记不下来；「一手直接结束回合」时弃牌堆归属不标（只影响 The Pillar 预览）

## 许可

- 本项目代码 **MIT**（见 `LICENSE`）
- 打包版内置第三方组件及许可见 **`THIRD_PARTY_NOTICES.md`**（Steamodded **GPL-3.0**、PySide6/Qt **LGPL-3.0**、
  BalatroBot **MIT**、Lovely **MIT**、onnxruntime **MIT**、NumPy **BSD-3**、Python **PSF**）
- 助手源码在本仓库 `copilot/`（`copilot/README.md` 有完整原理与自测方法），
  权重导出脚本 `scripts\export_onnx_policy.py`、一致性校验 `scripts\verify_onnx_parity.py`、
  打包 `scripts\build_copilot.ps1`、密钥审计 `scripts\audit_bundle.py`
