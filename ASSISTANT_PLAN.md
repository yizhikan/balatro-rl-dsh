# Balatro 辅助框（Copilot）设计方案

> 目标：用训练好的模型 + BalatroBot，**在你自己打牌时给出下一步建议**（不是让 AI 替你打）。
> 状态：**M1 + M2 已实现**（2026-12-25）：`copilot/`（`python -m copilot`）+ `scripts/run_copilot.bat`；
> 显示层选的是**原生置顶小窗**（`copilot/ui_qt.py`，PySide6；`--web-port` 才额外开网页）。
> 剩下 M3（游戏内叠加框）与打包分发（`scripts/build_copilot.ps1` 已写好、未跑过）。
>
> **2026-12-26 大改（v2）：废掉「影子锁步」，改成「每 tick 按玩家视野重建对局」**
> 旧做法（同 seed 跑一局影子、每步反推用户点了什么）在商店 reroll / 开卡包 / 买券时必然 RNG 分叉，
> 永远追不上。现在走 `copilot/live_view.py`（bot_view → `jackdaw.player_view/1`）+
> `Game.from_player_view()`：看得见的字段全部来自实时 gamestate，看不见的（牌堆顺序 / RNG / 暗牌）用替身。
> 于是**任何阶段**都能算建议（选盲注 / 出牌 / 结算 / 商店 / 卡包），不用从新开局 attach。
> 中文名字（小丑/塔罗/星球/优惠券/盲注/牌型）取自游戏本体 `localization/zh_CN.lua`
> （`scripts/gen_zh_names.py` → `copilot/names_zh.json`）。

---

## 1. 现状：可直接复用的资产

| 组件 | 位置 | 说明 |
|---|---|---|
| 训练好的模型 | `runs\stage6\latest.pt` | 4,430,600 参数；白注 89.3% / 金注 11.7%（15 牌组，FINAL-3000） |
| 实时读游戏状态 | BalatroBot mod（v1.5.2，已装） | JSON-RPC over HTTP `POST http://127.0.0.1:12346`；`gamestate` 返回 16 个顶层键，与 jackdaw `bot_view` 同构（进入牌局后有 `cards/hand/jokers/consumables/shop` 等） |
| 观测编码器 | `FastBalatroVecEnv`（Rust，`prnt._fast`） | 与训练时**逐位一致**：`D_GLOBAL=272`、`MAX_TOKENS=54`、`D_TOKEN=32`、`NUM_SUBSETS=637`、`D_PREVIEW=16`、`ACTION_DIM=1377` |
| 状态注入 env | `live_steam.sync_shadow_env(shadow_env, game)` | 用 `restore_env` + `resample_and_encode` 得到零泄漏观测（保证与训练同分布） |
| 实时对局桥 | `jackdaw.bridge.LiveAdapter`（+ `UrllibLiveBackend`） | 维护一份 `jackdaw.core.Game` **影子对局**与真实游戏锁步；`attach()` / `step()` / `get_legal_actions()` / `check()` |
| 动作 → 人话 | `live_steam.format_action_label()`、`replay.py`（`decode action ID 0..1377`） | 把 1377 个动作 ID 翻成「打出 3,5,7 张（同花）」这类描述 |
| 动作编码 | `live_steam.action_id_to_jackdaw_action()` | 语义 ID → `jackdaw.engine.actions` 对象 |
| 策略推理 | `live_steam.load_policy()` / `select_action()` | 载入 checkpoint（EMA），对 mask 后 logits 做 argmax / sample |
| 开关 mod 的脚本 | `scripts\game_mods.ps1 -On/-Off` | 切换游戏原版 / 带 mod |
| 存档备份/还原 | `scripts\restore_save.ps1` | 用前务必备份 |

**结论：从「读状态 → 编码观测 → 模型前向 → 解码建议」这条链，除了「跟随你的操作」这一步之外，全部有现成代码。**

---

## 2. 总体架构

```
        你打游戏（鼠标键盘）
             │
             │  BalatroBot: 读 gamestate（只读，绝不代打）
             ▼
    ┌──────────────────────────────────────────┐
    │  src\advise_live.py                      │
    │  ① 让 shadow Game 跟随你的上一步操作       │
    │  ② sync_shadow_env → 观测                  │
    │  ③ 模型前向 → 合法动作上的 top-k + 概率     │
    │  ④ 翻译成中文建议                           │
    └───────────────┬──────────────────────────┘
                    │ 写 logs\advice.txt / 本地 HTTP
                    ▼
    ┌──────────────────────────────────────────┐
    │  显示层（三选一，见 §5）                    │
    └──────────────────────────────────────────┘
```

---

## 3. ⚠ 核心难点：让 shadow 跟随「人」的操作

`live_steam.py` 现在是 **AI 自己打**：`LiveAdapter.step(action)` 会把动作**发给真实游戏**（`_backend.handle(...)`），所以不能直接用它来「只听不指挥」。
而 `LiveAdapter.attach()` 只接受**全新开局**（`BLIND_SELECT` / `ante=1` / `round_num=0`）。

### 3.1 推荐做法（B：反推人类动作 + 在 shadow 上重放）

```
轮询（每 0.2–0.4s）：
  live = RPC("gamestate")
  if live == shadow.bot_view():        # 你还没动
      仍显示上次建议 → continue
  else:                                 # 你动了
      候选 = shadow 的合法动作集合（可由 action_mask 的 1377 个里筛）
      for a in 候选:
          t = shadow.clone(); t.step(a)
          if t.bot_view() == live:      # 找到你刚才那步
              shadow = t; break
      若全不匹配 → 多步动作（例如“选牌→确认”/多选目标）：
              再试两步组合，或报「同步失败」并提示重新 attach
  obs  = sync_shadow_env(shadow_env, shadow)
  logits = model(obs)  →  mask 内 softmax  →  top-3 + 概率
```

- 同 `seed` + 同动作序列 ⇒ 抽牌/RNG 也一致，shadow 会重新锁步。
- 开销：`clone()+step()` 一次在毫秒级；1377 个候选最坏 ~1s，可先按「当前阶段」过滤候选（只试 play/discard/shop 等该阶段合法动作）。
- **只从开局 attach**：要辅助就必须在「新开一局、还在盲注选择前」时启动 `advise_live.py`。
  已经从中间打了一半的局，无法 attach（除非有完整动作历史可重放）。

### 3.2 备选（A：从实时 gamestate 重建 `Game`）—— 验证后不推荐

- 现成入口是 `Game.from_player_view(view)`，但它要的是 `player_view` 格式（`format: "jackdaw.player_view/1"`，卡 id 经过 key 混淆）；
  BalatroBot 的 `gamestate` 是 `bot_view` 格式（16 键）。
- 实测：`Game.from_player_view(bot_view)` → 直接抛 `ValueError: player view: $: missing "format"`。
- 可选：写一个 bot_view → player_view 的转换层（字段基本对得上，但 id 混淆规则有坑），或给 `from_player_view` 补 `format` 试。**成本高于 B，风险也高，暂不采纳。**

### 3.3 备选（C：离线）—— 最省事但不实时

把当前 `gamestate` 存成 JSON，离线脚本照着算一次建议；或直接用 `replay.py`/dashboard 回放。不适合「打牌时实时看」。

---

## 4. 建议的输出内容

每次给出：

- **主要建议**：「打出 3,5,7 张（同花，预计 420 分）」/「弃掉 1,2」/「跳过盲注」/「买第 2 张」（用 `format_action_label` 翻译）
- **备选 top-3 + 概率**（mask 内 softmax）：让你自己判断
- **可加**：当前阶段 / 目标分 / 手牌评价等（来自 gamestate，纯文本）

> 观察：模型每步都会输出动作，但 `sort hand / swap hand / swap joker` 这种「排序类自由动作」没有实际意义，
> 建议在显示时**过滤掉**，只在真正的决策点（出牌/弃牌/选盲/商店/买/用/卖/开包）给建议。

---

## 5. 显示层（三选一）

| 方案 | 做法 | 工作量 | 特点 |
|---|---|---|---|
| **A. 终端 / 日志** | 直接打印到控制台、写 `logs\advice.txt` | 最小 | 最快验证链路 |
| **B. 外部小窗 / 本地网页** | PowerShell WPF 置顶小窗，或 `http://127.0.0.1:8771` 网页自动刷新 | 0.5–1 小时 | 推荐先做；不改游戏 |
| **C. 游戏内叠加框** | 写一个 Steamodded 小 mod（~100 行 Lua）：每 N 帧 `love.filesystem.read("advice.txt")` 并在屏幕角 `love.graphics.print` | 1–2 小时 | 真·「框」；要动 mod 目录 |

> C 的 IPC 用文件最简单：Python 写 `%APPDATA%\Balatro\advice.txt`，Lua 每 10 帧读一次。
> 不要用 Lua 发 HTTP（LÖVE 没有内置 HTTP 客户端）。

---

## 6. 前提与副作用（必须接受）

1. **必须开 mod**：`game_mods.ps1 -On`（BalatroBot 加载后才能读状态）
2. **BalatroBot 默认会改游戏设置**（`src/lua/settings.lua` 的 `configure_settings`）：
   - 静音音量 0、`F_MUTE=true`
   - `G.SETTINGS.GAMESPEED = 4`（4 倍速）、`ANIMATION_FPS=10`、FPS 上限 60
   - 关阴影/泛光/CRT、开 reduced motion、跳开场、`F_SKIP_TUTORIAL=true`
   - 用环境变量可救回一部分：`BALATROBOT_AUDIO=1`、`BALATROBOT_GAMESPEED=1`；
     **硬编码的那几项**（阴影/泛光/CRT/跳开场/reduced motion）只能改 `Mods\balatrobot\src\lua\settings.lua`
3. **会写存档/设置**：启动前先 `scripts\restore_save.ps1` 留备份（已有机制）
4. 单机游戏，**无作弊/反作弊风险**
5. 训练/评估进程与游戏可同时运行（训练已停；GPU 8GB 够）

---

## 7. 模型能力边界（诚实说明）

- **白注 89.3%**（15 牌组 × 100 局）→ 白注/低难度建议可信
- **金注 11.7%**（15 牌组 × 200 局）→ 高难度的建议**别太当真**
- 纯 RL、无搜索/规划器 → 给的是「当前策略的贪心最优」，不保证全局最优
- 建议是「该动作在训练分布里常见的选择」，不是解释性的（不讲理由）

---

## 8. 里程碑与工作量

| 步 | 内容 | 预计 |
|---|---|---|
| M1 | `src\advise_live.py` 骨架：连接 BalatroBot → attach（新开局）→ 跟随+编码+模型 → 终端打印建议 | 1–2 小时 |
| M2 | 显示层 B：置顶小窗或本地网页 | 0.5–1 小时 |
| M3 | 显示层 C：Steamodded 叠加框（读 `advice.txt` 绘制） | 1–2 小时 |
| M4 | 打磨：过滤自由动作、top-3 概率、难度/牌组自适应提示、日志 | 可选 |

---

## 9. 风险与回退

| 风险 | 应对 |
|---|---|
| 反推动作频繁失败（多步动作/目标选择） | 记录失败局面（`logs\advise_sync_fail.log`）→ 人工看是哪种动作，补映射；仍不行就退到「每次刷新时重新 attach（新开局）」 |
| 方向/编码不匹配导致建议离谱 | 先用「已知固定对局」回归测试：用一个训练时的老对局（同 seed）验证 shadow 同步后观测一致 |
| mod 副作用影响你玩 | `game_mods.ps1 -Off` 一键回原版；存档可从 `backups\` 还原 |
| 模型建议质量差 | 金注低难度别用；可只显示 top-3 让你自己判断 |

---

## 10. 待确认的问题（开工前）

1. 显示层先做哪个：**终端输出** / **置顶小窗** / **游戏内叠加框**？
2. 辅助时是否接受 BalatroBot 对游戏设置的改动（静音/倍速/画面）？要的话我先改 `settings.lua` 把副作用降到最低。
3. 是否要求「必须从新开局 attach」（即：先开新局、在我这边启动 `advise_live.py`，再开始打）？
4. 建议里要不要带概率/top-3？要不要带「为什么」（当前模型没有解释能力，只能给概率）
