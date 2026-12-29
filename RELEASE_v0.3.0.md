# Balatro 助手 v0.3.0 —— **v6** 权重（红牌组金注 40.5%）/ ONNX 小包

用强化学习训练出来的策略，在你自己打 Balatro 时**实时给出下一步最佳行动**；
也可以点「一键接管」让它自己打。原生置顶小窗、全中文、自带 mod 安装。

**这个版本换了权重**：上一版（v0.2.0）带的是 v4 全解冻链 stage F（金注 38.5%），
这一版带 **v6** —— 同一份 stage F 主干，外面加一个**宏观决策头**（红牌组 · 金注 **40.5%**）。

| | |
|---|---|
| 权重 | v6 = v4 链 **stage F** 的主干（**5,324,875 参数**、4 层、d_model 256、81 个价值分箱、值域 [-0.5, 11.5]）+ **宏观决策头**（**2,961,606 参数**、d192） |
| 训练 | 主干（stage F best EMA）**整份冻结**，只在它上面训宏观决策头；训练分布 = 红牌组 · 金注 |
| 本版权重 | `models/v6/best_v6.pt`，step 1,310,720,000 / update 20,000，`best_win_rate 0.405`（89.6 MB 完整检查点；精简 EMA 33.4 MB） |
| ONNX | `models/v6_onnx/model.onnx`（主干，17.7 MB）+ `models/v6_onnx/macro_head.onnx`（宏观头，11.7 MB）+ `policy.json` / `macro.json` |
| 成绩 | 红牌组 · 金注（stake 8）· DEV-500 固定种子前 200 局：**40.5%（81/200）** |
| 评测口径 | 与 v0.1.0 / v0.2.0 同一套：**胜率 = 打赢第 8 面（底注 8）Boss 的比例**，贪心（无搜索）、隐藏牌 mask、赢了就停不进无尽、EMA 权重；`won` 只有真打赢第 8 面 Boss 才置位 |
| 对照 | 本助手 v0.2.0 带的 v4 stage F = **38.5%**（77/200，95%CI 32.0–45.4%）；v0.1.0 带的 stage D = **31.5%**（63/200）；barlo v2 红牌组 · 金注 35.0–37.4%；PRNT `b_red` 金注 14.0% |
| 体积 | 解压 181MB / **zip 84MB**（onnxruntime 44 + PySide6 精简 36 + numpy 24 + Python 19 + ONNX 权重 29.5 + `.pyd` 7 + mod 9） |
| 推理 | ONNX + onnxruntime（CPU），主干单次前向约 20–30ms；**宏观决策行**（选盲注 / 商店 / 开卡包）会多跑一次宏观头（小网络，约 +10ms） |

## 这版变了什么

- **默认权重 → v6（40.5%）**：`copilot.DEFAULT_WEIGHTS` 第一顺位是 `models/v6_onnx/model.onnx`，
  其次 `models/v6/best_v6_ema.pt`，老权重（stage F / stage D / stage C / v3.2）继续往后排当后备。
- **助手新增 `copilot/macro.py`**：宏观决策头挂在助手的推理路径上 ——
  在「选盲注 / 商店 / 开卡包」这类**宏观决策点**上，动作不再按 1377 个里挑，而是先用一个小的
  子策略网络在这几个点上重新排序候选；出牌/弃牌（以及一切非宏观决策）原样走主干。
  它的候选重排规则是训练侧那份的逐字移植（`scratch_v6/macro_hook.py`），只是换成 numpy + ONNX。
- **宏观头单独一个 ONNX**（`macro_head.onnx`，11.7 MB）+ `macro.json`（结构/元信息）：
  主干那个 `model.onnx` 一行没改，老权重照旧能用（旁边没有 `macro_head.onnx` 就什么都不做）。
- **两条推理后端都挂宏观头**：ONNX 路自己算；torch 路（有 torch 的开发机）用 torch 拿主干 logits，
  再走同一份 numpy 候选重排 —— 同一个局面两条路必须给出同一个建议。
  只给 `.pt` 却找不到 `macro_head.onnx` 时会在 stderr 明说「这份权重会只跑主干（低于它报的胜率）」，不会闷着。
- **新增两个导出/校验脚本**：
  - `scripts/export_onnx_macro.py` —— 导宏观头 ONNX（自带 torch↔onnxruntime 数值校验，max|Δ| 9.5e-7；
    顺手把 `target_token_indices` 改成可导出的分段线性版并和原版对拍 1377 个动作，
    再把「输出是 bool 的 Where」改写成 `Cast→Where(f32)→Cast`，因为 onnxruntime 没这个 kernel）。
  - `scripts/verify_v6_play.py` —— 真打几局（红牌组金注），**每一步**拿
    「ONNX 主干 + ONNX 宏观头」和「PyTorch 主干 + 训练器那份宏观头」对拍。
- `scripts/build_copilot.ps1`：默认 `-OnnxDir models\v6_onnx`，权重落点跟着目录走
  （`_internal\models\v6_onnx\...`），并把 `macro_head.onnx` + `macro.json` 一起打进包。
- `scripts/verify_onnx_parity.py`：v6 会连宏观头一起比（顺手说明 v4 那些权重只比主干）。

## 一致性 / 自测（怎么知道包里带的是同一套策略）

| 命令 | 实测 |
|---|---|
| `python scripts\export_onnx_policy.py --checkpoint models\v6\best_v6_ema.pt --out models\v6_onnx\model.onnx` | 导出自己验 8 个真观测：max\|Δlogit\| **1.9e-5**，argmax 全同 |
| `python scripts\export_onnx_macro.py --checkpoint models\v6\best_v6_ema.pt --out models\v6_onnx\macro_head.onnx` | 宏观头参数 **2,961,606**（和训练侧对得上）；max\|Δpolicy_logit\| **9.5e-7**；`target_token_indices` 1377/1377 一致 |
| `python scripts\verify_onnx_parity.py --checkpoint models\v6\best_v6_ema.pt --states 60` | 60 个真局面里 **21 个是宏观决策行**：argmax **60/60** 一致、top-3 **60/60** 全同；主干 max\|Δlogit\| **6.5e-5**、宏观行候选内 max\|Δlogit\| **1.1e-5** |
| `python scripts\verify_v6_play.py --games 3` | 3 局（`DEV-500` 前 3 个种子，红牌组金注）/ **1012 步** / 宏观决策行 **367** 个：动作不一致 **0**；有 2 步是「两个候选 logit 只差 1.9e-6」的数值近并列（argmax 翻边属正常浮点误差） |
| `python copilot\test_copilot_offline.py --steps 12 --mode advice` | 默认权重加载成功（`weight_source=ema+macro`，step 1,310,720,000），12/12 步重建 + 出建议（含商店步的宏观建议） |
| `python copilot\_probe_convert.py --steps 45` | 合法动作 100% 一致、`rebuild_fail` 0、`mask_bad` 0；观测差异仍是那几个已知的隐藏替身字段 |

> 说明：`verify_onnx_parity.py` / `verify_v6_play.py` 在 v6 上要拿训练侧那份宏观头当参考，
> 所以需要本地有 `scratch_v5/`、`scratch_v6/`（**这两个目录不进仓库**）；
> 没有它们时 `verify_onnx_parity.py` 会退回只比主干并打一行提示。

## 怎么用

完全同 v0.1.0 / v0.2.0（解压 → 双击 `run.bat` → 自动装 mod 三件套 → 自动开游戏 → 弹置顶小窗），
步骤、已知注意事项见 [`RELEASE_v0.1.0.md`](RELEASE_v0.1.0.md) 和 [`copilot/README.md`](copilot/README.md)。

## 已知限制

- 抽牌堆顺序、RNG、未翻开的牌这些**玩家看不见的信息**读不到，重建时用替身补 —— 只影响看不见的部分
- 建议是**贪心**（无搜索）；**40.5% 是当前水平**，别指望稳过金注
- **只训了红牌组 · 金注**（`b_red`）这条线：红牌组以外能算但不保证水准；
  这个 40.5% 也**不是**「全 15 牌组平均」口径（那列数是给 v1 / v3.2 量的）
- 宏观决策头的候选集 / 宏观行成员是按主干 logit 取出来的**硬函数** ——
  极端情况下两个候选的主干分数几乎并列时，换一台机器（浮点顺序不同）可能翻边（实测整局 1012 步里 2 步，分差 1.9e-6）
- 上一手的具体得分（`last_score`）记不下来；「一手直接结束回合」时弃牌堆归属不标（只影响 The Pillar 预览）

## 许可

- 本项目代码 **MIT**（见 `LICENSE`）
- 打包版内置第三方组件及许可见 **`THIRD_PARTY_NOTICES.md`**（Steamodded **GPL-3.0**、PySide6/Qt **LGPL-3.0**、
  BalatroBot **MIT**、Lovely **MIT**、onnxruntime **MIT**、NumPy **BSD-3**、Python **PSF**）
- 助手源码在本仓库 `copilot/`（`copilot/README.md` 有完整原理与自测方法），
  权重导出脚本 `scripts\export_onnx_policy.py` / `scripts\export_onnx_macro.py`、
  一致性校验 `scripts\verify_onnx_parity.py` / `scripts\verify_v6_play.py`、
  打包 `scripts\build_copilot.ps1`、密钥审计 `scripts\audit_bundle.py`
