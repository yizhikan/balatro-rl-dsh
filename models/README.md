# models/ —— 权重不随本仓库发布

本目录**只留这个说明**。所有训练出来的权重（`.pt`）都没有进仓库 —— 单个 21–73 MB，
加起来 ~300 MB（14 个 EMA 精简权重）+ 6.4 GB 的 `runs/` 完整检查点。

## 权重都是什么

`.pt` 有两大类：

| 类型 | 大小 | 内容 | 用途 |
|---|---|---|---|
| 完整检查点 `runs/**/{best,latest}.pt` | 73 MB / 个 | `model` + `ema` + Muon/AdamW 优化器状态 + RNG + model_config + 逐阶段簿记 | 续训（`--resume`）、评测 |
| 精简 EMA `models/**/*_ema.pt` | 21.4 MB / 个 | 只有 `model_config` + `ema` 权重 | 离线评测 / 当蒸馏老师（`--teacher-ckpt`） |

## 想要权重怎么办

1. 自己按文档重训（v3.2 的配方：`python src/train_stages.py --recipe v3.2 --deck b_red`，
   ~300–800M 步；见 `V3_PLAN.md` / `V2_TRAINING.md` 里的命令与时间估算）；
2. 或者直接找作者要（`yizhikan`）。

## 权重怎么被用（代码侧）

- 评评测：`python src/eval_matrix.py <ckpt> ...` / `prnt.evaluate.evaluate_model(<model>)`
- 当老师（v3.3d 的蒸馏路线，本次未发布）：`--teacher-ckpt <some _ema.pt>`，载荷向量的 `ema` 那个 dict
- 都需要 `model_config` 与当前代码一致（`d_model 256 / n_layers 4 / n_heads 8 / d_ff 1024 /
  d_subset 64 / value[-0.5, 9.0]`；v3.3 起多了 `pool_max` / `sub_attn` 两个开关）
