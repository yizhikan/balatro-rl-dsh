# models/ —— 权重不随本仓库发布

本目录**只留这个说明**。所有训练出来的权重（`.pt`）都没有进仓库 —— 单个 21–73 MB，
加起来 ~300 MB（14 个 EMA 精简权重）+ 6.4 GB 的 `runs/` 完整检查点。

## 权重都是什么

`.pt` 有两大类：

| 类型 | 大小 | 内容 | 用途 |
|---|---|---|---|
| 完整检查点 `runs/**/{best,latest}.pt` | 73 MB / 个 | `model` + `ema` + Muon/AdamW 优化器状态 + RNG + model_config + 逐阶段簿记 | 续训（`--resume`）、评测 |
| 精简 EMA `models/**/*_ema.pt` | 21.4 MB / 个 | 只有 `model_config` + `ema` 权重 | 离线评测 / 当蒸馏老师（`--teacher-ckpt`）/ **副驾驶** |

### 本机 `models/` 里现在有什么

| 文件 | 说明 |
|---|---|
| `v32_stages/stage{1..7}_{best,latest}_ema.pt` | v3.2 七段阶梯的 EMA 精简权重（20.4 MB / 个）；`stage7_best_ema` = 金注 19.5% |
| `v4_stages/stageD_best_ema.pt` | **v4 全解冻低 LR 链 stage D 的 EMA 精简权重（20.5 MB）**，金注 **31.5%（63/200，95%CI 25.5–38.2%）**，step 1,094,451,200 / upd 16700，5,324,875 参数 / 4 层 / 81 值分箱 / 值域 [-0.5, 11.5]。**副驾驶默认用它** |
| `v4_stages/stageD_best_full.pt` | 同一个 stage D 的**完整**检查点（69.7 MB，含优化器状态），从租用机 `best.pt` 原样拉下来的；`load_policy` 吃不了它（里面有 numpy 对象，`weights_only=True` 会拒绝），要用就先 `python scripts\slim_ema.py <它> <输出_ema.pt>` |
| `v4_stages/stageD_onnx/{model.onnx,policy.json}` | 同一个 stage D 的 **ONNX** 版（16.8 MB）+ 元数据。「不带 torch 的小打包」用它（onnxruntime 推理）——和 `.pt` 数值一致（`scripts\verify_onnx_parity.py`：60 个真局面 argmax/top-3 全同，max\|Δlogit\| ≈ 8e-5）。导出：`python scripts\export_onnx_policy.py --checkpoint models\v4_stages\stageD_best_ema.pt --out models\v4_stages\stageD_onnx\model.onnx` |
| `v4_stages/stageC_best_ema.pt` | v4 链 stage C 的 EMA 精简权重（20.5 MB），金注 26.0%（52/200），step 983,040,000 |
| `v4_stages/stageC_best_full.pt` | stage C 的完整检查点（73 MB） |

> v4 链（租用机上还在跑，六段 A–F）各段的 eval 进展
> （红牌组 · 金注 · 贪心 · 隐藏牌 mask · **胜率 = 打赢第 8 面（底注 8）Boss 的比例**，每段 200 局）：
> A 15.3%（最高 18.0%）→ B 18.2%（22.0%）→ C 22.3%（26.0%）→ **D 25.3%（最高 31.5%，63/200）** → E/F 还在跑
> （整链 ETA 大约 1 月 1 日早上）。v4 的 `won` 判定用的是**修好之后**的口径（只有真打赢第 8 面 Boss 才置位）。
> 对照 `barlo v2` 红牌组金注 35.0–37.4%，我们这一档还差 4–6 个点。

## 想要权重怎么办

1. 自己按文档重训（v3.2 的配方：`python src/train_stages.py --recipe v3.2 --deck b_red`，
   ~300–800M 步；见 `V3_PLAN.md` / `V2_TRAINING.md` 里的命令与时间估算）；
2. 或者直接找作者要（`yizhikan`）。

## 权重怎么被用（代码侧）

- 评评测：`python src/eval_matrix.py <ckpt> ...` / `prnt.evaluate.evaluate_model(<model>)`
- 当老师（v3.3d 的蒸馏路线，本次未发布）：`--teacher-ckpt <some _ema.pt>`，载荷向量的 `ema` 那个 dict
- 都需要 `model_config` 与当前代码一致（`d_model 256 / n_layers 4 / n_heads 8 / d_ff 1024 /
  d_subset 64 / value[-0.5, 9.0]`；v3.3 起多了 `pool_max` / `sub_attn` 两个开关）
