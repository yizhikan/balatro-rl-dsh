# 第三方组件与许可（Balatro 助手 打包版内置）

本仓库**自己的代码**（`src/`、`copilot/`、`scripts/`、`external/jackdaw-v0.3.2`、`external/PRNT` 的改动部分）见 `LICENSE`（MIT）。
打包出来的 `BalatroAssistant.zip` 里还带了下面这些第三方组件，各自按它们的许可分发：

| 组件 | 用途 | 许可 | 版权 / 来源 |
| --- | --- | --- | --- |
| **Steamodded (smods) 26.1002.0** | 游戏侧 mod 加载器（`mods/` 里以 **未修改** 的原始文件分发；Lua 源码即其源码） | **GPL-3.0**（全文见 `tools/mods/smods-26.1002.0/LICENSE`） | © Steamodded contributors — <https://github.com/Steamodded/smods> |
| **BalatroBot 1.5.2** | 游戏侧本地 JSON-RPC（127.0.0.1:12346）读局面/发动作 | **MIT**（见 `tools/mods/balatrobot-1.5.2/LICENSE`） | © 2025 Coder — <https://github.com/coder/balatrobot> ｜ 我们对 `cash_out.lua` / `play.lua` / `start.lua` 打了小补丁（把原文件留在旁边的 `.bak-copilot`，并在代码里标注 `[copilot patch]`） |
| **Lovely Injector** | 给 Balatro（LÖVE）打 mod 的注入器 `winmm.dll` | **MIT** | © ethangreen-dev — <https://github.com/ethangreen-dev/lovely-injector> |
| **PySide6 / Qt 6** | 原生置顶小窗（以独立 DLL 形式放在 `_internal/PySide6/`，可按 LGPL 要求替换） | **LGPL-3.0** | © The Qt Company Ltd. / Qt Project — <https://www.qt.io/> ｜ <https://pypi.org/project/PySide6-Essentials/> |
| **onnxruntime** | ONNX 模型推理（CPU） | **MIT** | © Microsoft Corporation — <https://github.com/microsoft/onnxruntime> |
| **NumPy** | 观测张量运算 | **BSD-3-Clause** | © NumPy Developers — <https://numpy.org/> |
| **Python 3.12**（运行时） | 打包自带的解释器 | **PSF License** | © Python Software Foundation — <https://www.python.org/> |
| **PyInstaller**（仅打包工具，不随包分发） | 生成 onedir 可执行包 | GPL-2.0 with bootloader exception | © PyInstaller Development Team |

## 我们改动过的第三方文件

只有 BalatroBot 的三个端点（都在 `tools/mods/balatrobot-1.5.2/src/lua/endpoints/`，原版留在同目录 `.bak-copilot`）：

1. `cash_out.lua` — 等「结算画面的 blind1 行 + 当前这一局的兑现按钮」出现再兑现，
   避免 `G.round_eval` 被提前置空、而事件队列里还排着结算行动画事件 → 游戏 OOPS。
2. `play.lua` — 同上：判断「结算播完了」时只认挂在当前 `G.round_eval` 上的那个兑现按钮。
3. `start.lua` — 主菜单时 `G.GAME.viewed_back` 可能是 `nil`，加了个 nil 判断（否则一键开新局会抛错）。

Steamodded、Lovely 都是**原样未修改**。Qt/PySide6 以动态库形式随包提供（未静态链接），
按 LGPL-3.0 你可以用同版本官方 DLL 直接替换 `_internal/PySide6/` 下的文件。

## 与本项目无关但需要玩家知道的事

为了让助手读到游戏局面，打包版会（在你第一次启动时自动）给 Balatro 装上
**Lovely 注入器 + Steamodded + BalatroBot**。这属于**修改游戏客户端**：
如果你在意 Steam 成就 / 排行榜 / 存档兼容性，请自己决定是否使用；
想恢复原版只要把游戏目录里的 `winmm.dll` 改回 `winmm.dll.off`（并删掉 `%APPDATA%\Balatro\Mods` 下那两个文件夹）。
