# models/ —— 权重不随本仓库发布

本目录**只留这个说明**。所有训练出来的权重（`.pt`）都没有进仓库 —— 单个 21–73 MB，
加起来 ~300 MB（14 个 EMA 精简权重）+ 6.4 GB 的 `runs/` 完整检查点。

## 权重都是什么

`.pt` 有两大类：

| 类型 | 大小 | 内容 | 用途 |
|---|---|---|---|
| 完整检查点 `runs/**/{best,latest}.pt` | 73 MB / 个 | `model` + `ema` + Muon/AdamW 优化器状态 + RNG + model_config + 逐阶段簿记 | 续训（`--resume`）、评测 |
| 精简 EMA `models/**/*_ema.pt` | 21.4 MB / 个 | 只有 `model_config` + `ema` 权重 | 离线评测 / 当蒸馏老师（`--teacher-ckpt`）/ **副驾驶** |

### `models/` 里现在有什么

| 文件 | 说明 |
|---|---|
| `v6/best_v6.pt` | **v6 的完整检查点（89.6 MB，`model`+`ema`+优化器）**，红牌组金注 **40.5%**（81/200），step 1,310,720,000 / update 20,000，`best_win_rate 0.405`。里面比 v4 多一截 `macro_head.*`（133 个张量 / 2,961,606 参数 = 宏观决策头），主干仍是 stage F 的 5,324,875 参数。**副驾驶 v3 默认用它** |
| `v6/best_v6_ema.pt` | 同一个 v6 的**精简 EMA**（33.4 MB，`scripts\slim_ema.py` 出）：`model_config` + `ema` + step/update/best_win_rate，`ema` 里保留 `macro_head.*`。torch 路加载它；`load_state_dict_compat` 会忽略多出来的 `macro_head.*` 键（宏观头单独加载） |
| `v6_onnx/{model.onnx,policy.json,macro_head.onnx,macro.json}` | v6 的 **ONNX 版**：主干 `model.onnx`（17.7 MB）+ 宏观头 `macro_head.onnx`（11.7 MB）+ 两个元数据文件。**小打包就用这个目录**。导出：`scripts\export_onnx_policy.py`（主干）+ `scripts\export_onnx_macro.py`（宏观头） |
| `v32_stages/stage{1..7}_{best,latest}_ema.pt` | v3.2 七段阶梯的 EMA 精简权重（20.4 MB / 个）；`stage7_best_ema` = 金注 19.5% |
| `v4_stages/stageF_best_ema.pt` | **v4 全解冻低 LR 链 stage F 的 EMA 精简权重（20.5 MB）**，红牌组金注 **38.5%（77/200，95%CI 32.0–45.4%）**，step 1,300,889,600 / upd 19850，5,324,875 参数 / 4 层 / 81 值分箱 / 值域 [-0.5, 11.5]。**副驾驶默认用它** |
| `v4_stages/stageF_best_full.pt` | 同一个 stage F 的**完整**检查点（69.7 MB，含优化器状态），同上，要用先 `scripts\slim_ema.py` |
| `v4_stages/stageF_onnx/{model.onnx,policy.json}` | 同一个 stage F 的 **ONNX** 版（16.8 MB）+ 元数据（`policy.json` 里 `best_win_rate 0.385`）。小打包用它；和 `.pt` 数值一致（`verify_onnx_parity.py`：60/60 argmax、top-3 全同，max\|Δlogit\| 6.5e-5） |
| `v4_stages/stageD_best_ema.pt` | **v4 全解冻低 LR 链 stage D 的 EMA 精简权重（20.5 MB）**，金注 **31.5%（63/200，95%CI 25.5–38.2%）**，step 1,094,451,200 / upd 16700，5,324,875 参数 / 4 层 / 81 值分箱 / 值域 [-0.5, 11.5] |
| `v4_stages/stageD_best_full.pt` | 同一个 stage D 的**完整**检查点（69.7 MB，含优化器状态），从训练输出的 `best.pt` 原样拷过来的；`load_policy` 吃不了它（里面有 numpy 对象，`weights_only=True` 会拒绝），要用就先 `python scripts\slim_ema.py <它> <输出_ema.pt>` |
| `v4_stages/stageD_onnx/{model.onnx,policy.json}` | 同一个 stage D 的 **ONNX** 版（16.8 MB）+ 元数据。「不带 torch 的小打包」用它（onnxruntime 推理）——和 `.pt` 数值一致（`scripts\verify_onnx_parity.py`：60 个真局面 argmax/top-3 全同，max\|Δlogit\| ≈ 8e-5）。导出：`python scripts\export_onnx_policy.py --checkpoint models\v4_stages\stageD_best_ema.pt --out models\v4_stages\stageD_onnx\model.onnx` |
| `v4_stages/stageC_best_ema.pt` | v4 链 stage C 的 EMA 精简权重（20.5 MB），金注 26.0%（52/200），step 983,040,000 |
| `v4_stages/stageC_best_full.pt` | stage C 的完整检查点（73 MB） |

> **v6 怎么校验**（都是本地跑的，不需要训练机）：
> - `python scripts\verify_onnx_parity.py --checkpoint models\v6\best_v6_ema.pt --states 60`
>   —— ONNX（主干 + 宏观头）和 PyTorch（主干 + 训练器那份宏观头）逐局面比：
>   实测 **60/60 argmax 一致、top-3 全同**，主干 max\|Δlogit\| **6.5e-5**、宏观行候选内最大 **1.1e-5**
>   （需要本地有 `scratch_v5/`、`scratch_v6/`，那两个目录不进仓库；没有就只比主干）。
> - `python scripts\verify_v6_play.py --checkpoint models\v6\best_v6_ema.pt --games 3`
>   —— 真打 3 局（红牌组金注，`DEV-500` 前 3 个种子），**每一步**两条路对拍：
>   实测 1012 步 / 宏观决策行 367 个 / 动作不一致 **0** / 数值近并列翻 1 个的 2 步（分差 1.9e-6）。
> - 想让证书工整点：主干 ONNX 导出脚本自己会验 8 个真观测（max\|Δlogit\| 1.9e-5），
>   宏观头导出脚本自己也验（max\|Δpolicy_logit\| 9.5e-7）。

> v4 链（六段 A–F）各段的 eval 进展
> （红牌组 · 金注 · 贪心 · 隐藏牌 mask · **胜率 = 打赢第 8 面（底注 8）Boss 的比例**，每段 200 局）：
> A 15.3%（最高 18.0%）→ B 18.2%（22.0%）→ C 22.3%（26.0%）→ D 25.3%（最高 31.5%，63/200）→
> E 最高 37.5%（75/200）→ **F best 38.5%（77/200，mean ante 6.46）**；F 段还在跑（长尾）。
> v4 的 `won` 判定用的是**修好之后**的口径（只有真打赢第 8 面 Boss 才置位）。
> 对照 `barlo v2` 红牌组金注 35.0–37.4%：我们 **38.5%** 已略高（但 barlo 那个是 15 牌组平均，我们只训了 `b_red`）。

## 想要权重怎么办

1. 自己按文档重训（v3.2 的配方：`python src/train_stages.py --recipe v3.2 --deck b_red`，
   ~300–800M 步；见 `V3_PLAN.md` / `V2_TRAINING.md` 里的命令与时间估算）；
2. 或者直接找 `yizhikan` 要。

## 权重怎么被用（代码侧）

- 评评测：`python src/eval_matrix.py <ckpt> ...` / `prnt.evaluate.evaluate_model(<model>)`
- 当老师（v3.3d 的蒸馏路线，本次未发布）：`--teacher-ckpt <some _ema.pt>`，载荷向量的 `ema` 那个 dict
- 都需要 `model_config` 与当前代码一致（`d_model 256 / n_layers 4 / n_heads 8 / d_ff 1024 /
  d_subset 64 / value[-0.5, 9.0]`；v3.3 起多了 `pool_max` / `sub_attn` 两个开关）
