# Round 4：跨演员分组复验

目标：比较均匀硬选帧、L_ALIGN 硬选帧、同结构的软读出模型，检查结果是否依赖原来的 9 位验证演员。所有模型在各自的新分组内重新训练，原模型不能直接拿来当新划分的父模型。

## 1. 固定的数据与模型方案

- 只使用原 train + val 的 73 位演员、5967 条录音；原 test 的 18 位演员完全排除。
- 按演员 ID 的固定哈希顺序分为 3 个外层组，分别留出 25、24、24 位演员。每位演员恰好在一个外层组中被预测。
- 每组再从其余演员中固定选 8 位做内部验证，因此训练演员分别为 40、41、41 位。完整演员名单已写入 `FOLD_PLAN.json`，不根据实验分数调整。
- TRAIN：拟合 PCA、更新模型参数。INNER：选 checkpoint。OUTER：训练和选择结束后评估。
- 每组独立用 TRAIN 演员的原始 768 维 WavLM 特征拟合 256 维 PCA；INNER 和 OUTER 只做变换。
- 每个外层组跑 seed 7、11、23。

**重要：必须保留 `cache/full/raw/*.npz`。** 这是原始冻结 WavLM 特征。旧的 `cache/full/frames` 已经经过旧训练集拟合的 PCA，不能用于这轮新划分；从旧 PCA 特征再做一次 PCA 也不能消除泄漏。

代码会校验原 manifest、提取配置、音频哈希、raw 维度和文件哈希。正常的原 `pipeline.sh prepare` 会留下 raw 缓存，存在时无需再次抽取 WavLM，也不需要下载模型。如果 preflight 报 raw 缺失，先检查是否换了目录或删过缓存，不要用 frames 代替。

## 2. 三种方法如何公平比较

每个 fold/seed 先从随机初始化训练一个 R0 式递归软读出模型，40 epoch，CE，学习率 0.001 + cosine，dropout 0.2；只用 INNER 的 Macro-F1 选共同父模型。

从这个共同父模型分出三条分支，三者都新建 AdamW、学习率 0.0001、dropout 0，追加 30 epoch，训练数据顺序按 seed/epoch 配对：

| 分支 | 追加 30 轮的行为 |
|---|---|
| SOFT | 继续软注意力读出，作为相同追加预算的对照 |
| UNIFORM | 四个均匀位置的硬读出，CE 适配 |
| L_ALIGN | 前 10 轮按原 Gumbel 硬适配，tau 从 2 到 0.5；第 11–20 轮将噪声幅度从 1 降到 0；第 21–30 轮保持 0 |

三者同样使用 CE，没有 KD、证据损失或 RL。SOFT 是和硬模型同结构的递归软读出基线，不是 M1 均值池化部署模型。

**主要结果**：每条分支用 INNER 选择的 checkpoint 在 OUTER 上的表现；允许保留分支初始化 epoch 0。**次要结果**：固定第 30 个追加 epoch 的 OUTER 表现。两者都报告，不看完 OUTER 再挑更漂亮的版本。

正式共 9 个共享 warmup + 27 个分支模型，合计 36 个训练任务；每个分支在 best/final 两个端点评估，54 组 OUTER 预测。脚本会等全部训练结束后才打开 OUTER 评估，训练日志只显示 INNER 分数。

## 3. 上传并运行

上传 `hw4-round4-cross-actor-code.zip` 到原 GPU 项目目录，沿用当前 Python 环境。

```bash
cd /sfs/weka/scratch/wsn4bd/deep_learning_hws/hw4-speech-lab
unzip -o hw4-round4-cross-actor-code.zip
sha256sum -c experiments/cross_actor_round4/release_sha256.txt

export HW4_R4_PYTHON="$(command -v python)"
export HW4_R4_CACHE=cache/full
export HW4_R4_RUNS=runs/round4_cross_actor_v1
export HW4_R4_DEVICE=cuda
export HW4_R4_MINUTES=120

bash scripts/run_round4_cross_actor.sh preflight
bash scripts/run_round4_cross_actor.sh smoke
```

preflight 应显示 `PASS`，3 folds、seeds 7/11/23、expected_warmups 9、expected_branches 27。

GPU smoke 使用 18 位演员，每人每类一条录音，总计 108 条；3 folds、seed 23、16 维折内 PCA、warmup 2 轮、分支各 3 轮。期望：

```text
complete: true
warmup_completed: 3
branches_completed: 9
outer_evaluations_completed: 18
smoke: true
```

它在单独的 `runs/round4_cross_actor_smoke` 下运行。smoke 的分数不作为性能结论。

通过后正式运行：

```bash
bash scripts/run_round4_cross_actor.sh run
```

脚本自动进行折内 PCA、训练和最后的外层评估。不需要手工跑 36 条命令。

## 4. GPU 时间与恢复

本轮需要实际训练，比 round3 的纯推理更重。本机不能保证你的 GPU 实测耗时，默认每次 run 的工作预算为 120 分钟（不含最开始的 raw 审核和最后汇总）。PCA 拟合或当前训练 epoch 结束后才检查预算，所以这不是硬终止闹钟。把它设在 allocation 到期之前，留出打包时间。

训练每个 epoch 原子保存参数、AdamW、scheduler、RNG、最佳状态和历史；PCA 投影逐文件保存。预算用完或重新连接后，恢复同一 Python 环境和上述变量，再运行原命令。已完成模型会跳过，未完成模型从 epoch 断点恢复。

可以只查看进度：

```bash
bash scripts/run_round4_cross_actor.sh summarize
cat runs/round4_cross_actor_v1/summary/status.json
```

GPU 快到期时先保存当前结果：

```bash
bash scripts/run_round4_cross_actor.sh package --allow-partial
```

不完整包用于检查和诊断，OUTER 汇总只在全部完成后生成。`last.pt` 保留在 GPU 共享目录，下载包不包含优化器断点；续跑依赖原目录。

如果需要分阶段执行，支持 `prepare`、`train`、`evaluate`；常规使用 `run` 即可。`evaluate` 会拒绝在训练未全部完成时运行。不要同时对同一输出目录启动两份任务。

## 5. 完成后看什么

```bash
cat runs/round4_cross_actor_v1/summary/status.json
cat runs/round4_cross_actor_v1/summary/RUN_REPORT.md
bash scripts/run_round4_cross_actor.sh package
```

完整正式结果应为：`warmup_completed: 9`、`branches_completed: 27`、`outer_evaluations_completed: 54`、`complete: true`、`smoke: false`、`old_test_evaluated: false`。

下载终端 `DOWNLOAD` 后面的 `hw4-round4-cross-actor-results-……UTC.zip`。包括模型 best/final、折内 PCA、选择记录、所有预测与汇总、代码和日志；不包含原始音频、raw/features 大缓存或 last.pt。

主要结果文件：

- `summary/aggregate.csv`：三种方法的主要/次要结果、演员等权 Accuracy、最低演员与第 10 百分位表现。
- `summary/oof_per_seed.csv`：每个 seed 把三个外层组的预测拼接后计算整体 F1，再对 seed 求均值。不能用简单平均各组 F1 代替。
- `summary/paired_fold_seed.csv`：L_ALIGN−UNIFORM、L_ALIGN−SOFT 等比较在每个 fold/seed 是否方向一致。
- `summary/per_actor.csv`、`actor_aggregate.csv`：73 位演员分别得到什么结果。
- `summary/paired_actor.csv`：改善/下降演员数与条件于现有模型的演员 Accuracy 区间，不是 F1 区间。
- `fold_cache/fold*/pca.npz`：含该组拟合 PCA 的 train_names/train_actors，供审计是否泄漏。
- `outer_gate.json`：打开 OUTER 评估前冻结的全部分支权重哈希。

先判断 L_ALIGN 相对 UNIFORM 的收益能否在不同外层演员组重现，再看它与 SOFT 的差距，以及较弱演员是否获益。不要只挑最好的 fold 或 seed。这个实验验证的是说话人分组后的分类泛化，不直接证明情绪 ROI、因果证据或 RL 有效。

这一轮每组只有 40/41 位训练演员，留出演员也不同，因此绝对 F1 不能直接与之前原验证集的 61.60% 比较。主要比较同一新划分下三种方法的差值。

## 6. 结论边界

这 73 位演员来自已经研究过的数据，方法也依据此前实验确定，因此这是**探索性的跨演员复验**。每个 OUTER 演员对该折模型而言未参与训练和选择，但整个研究过程并没有获得一套全新的独立语料。真正的确认性结论仍需要未用于方法开发的数据。

三折训练集相互重叠；3 folds × 3 seeds 不是 9 个独立人群。演员 bootstrap 区间条件于这批已训练模型，不包含重新训练与重新分组的全部不确定性。

## 7. 本地验证范围

本地没有原始 768 维语音缓存或 CUDA，因此没有伪造正式跨演员性能。工程检查使用明确标注的合成特征，验证：演员不重叠与旧 test 排除、扰动 INNER/OUTER 不改变 PCA、训练器拒绝 OUTER 数据、完整与断点训练逐参数一致、评估门禁、3 折全流程及 OOF 唯一性。GPU smoke 才会使用你的真实原始语音特征。
