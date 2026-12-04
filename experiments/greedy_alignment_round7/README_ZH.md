# Round 7：固定候选轨迹的 greedy 对齐实验

## 是否值得尝试，以及我们知道了什么

作为研究，值得再做这一轮有明确边界的机制实验；HW4 本身不需要靠它才能成立。Round 6 支持的是：已有 RL-final 在固定 INNER 数据上小幅改善采样，却没有改善 greedy。它没有证明采样/greedy 差异是主要瓶颈，也没有排除冻结分类器、query 容量、候选质量和演员泛化的限制。

本轮检验链条：**有没有正确候选 → 能否让它成为 greedy 路径 → 能否在外层演员上形成净收益**。只看奖励上升、loss 下降或单个最好 seed 不足以回答。

## 四个对照

所有组从 **Round 5 的 RL/final.pt** 出发。BASE 在本轮是原 RL-final，不再是 Round 4 L_ALIGN 起点。

| 组 | 操作 | 用途 |
|---|---|---|
| BASE | 不更新 | 同一起点参照 |
| CONT_RL | 原 REINFORCE + leave-one-out，再训练 10 轮 | 检查单纯多训练原 RL 是否有效 |
| IMITATE | 对固定正确目标轨迹做逐步动作交叉熵 | 控制候选筛选和监督学习本身的效果 |
| RANK | 对同一目标轨迹做目标帧与最大竞争帧的 margin 损失 | 检验更直接的 top-1 排名监督 |

主要对比是 **RANK−IMITATE**；同时必须看 RANK−CONT_RL 和 RANK−BASE。后三组仍只训练 4×256 个 query 参数，编码投影、GRU、分类头、位置编码和归一化参数都冻结，dropout 关闭。

IMITATE 是“选帧动作交叉熵”，不是前几轮的情绪分类交叉熵或软教师类别蒸馏。IMITATE/RANK 是监督动作学习，不是两种新的 RL reward。

## 候选轨迹如何生成

只在每折 **TRAIN** 上，由冻结的 RL-final 为每条录音生成：greedy 1 条、温度 0.1 的独立采样 8 条，共 9 条轨迹。每条轨迹 4 次选帧，允许重复帧；分类答案始终取 argmax。

标签仅用于训练目标筛选：

1. 原 greedy 分类正确：保留原 greedy 轨迹作为目标，不追逐更高置信度样本。
2. 原 greedy 错，但 8 条采样里有正确路径：在正确路径中选择真实类别概率最高的一条，平局取先出现者。
3. 原 greedy 和全部候选都错：不施加动作监督，仅保留 KL 约束。

这份 bank 在训练前固定，IMITATE/RANK 使用同一文件、同一录音顺序。训练候选的标签辅助成功比例只是这个有限搜索预算下的 TRAIN 诊断；不是部署准确率，不是 OUTER 上界，也不表示存在任意选帧时的理论性能上界。

**INNER 和 OUTER 不参与目标轨迹生成，部署时也不看真实标签选轨迹。**

## RANK 为什么更接近 greedy，但仍没有保证

令 `l_t(j)` 为固定目标前缀下第 t 步的选帧 score 除以温度 0.1。对目标帧 `a*_t`：

```text
IMITATE = mean_t [ -log softmax(l_t)[a*_t] ]
RANK    = mean_t max(0, 0.1 + max_{j != a*_t} l_t(j) - l_t(a*_t))
```

RANK 直接要求目标帧比最强竞争者高出 margin。这里的 margin=0.1 定义在温度缩放后的 logits 上，相当于原始 score 的 0.01。没有根据本轮结果调参。

两组都按有目标的录音归一化监督损失，加权 0.02 的 KL。KL 比较当前策略与本轮冻结初始策略，在相同目标前缀上计算；无正确候选样本使用原 greedy 前缀计算 KL。CONT_RL 则使用原先的 on-policy 采样前缀 KL，因此它是继续原 RL 的程序对照，不能把它与 RANK 的全部差异归因于单一因素。

固定目标前缀和冻结 GRU/特征后，query 只决定各帧排名。如果某条轨迹的四个前缀都满足严格正 margin，递归 greedy 会依次选中这条目标轨迹。但优化并不保证所有约束能同时满足：query 在录音间共享，目标可能冲突，真实 greedy 也可能在早期偏离。即使训练样本完全实现目标，也不保证新演员泛化。

IMITATE/RANK 共享 bank、前缀、温度、KL、优化器和更新预算，但损失尺度/梯度不同。日志记录梯度范数、裁剪比例和参数变化；不能将固定超参数下一次对比扩大成“某类方法普遍优于另一类”。

方法背景：margin 的一般思想参考 [Large Margin Methods for Structured and Interdependent Output Variables](https://www.jmlr.org/papers/v6/tsochantaridis05a.html)。这里是本项目的简化局部损失，不是该论文算法的复现。

也考虑过只把 RL baseline 换成 greedy reward：[Self-critical Sequence Training](https://arxiv.org/abs/1612.00563) 使用测试时解码的奖励作为 baseline。但对标准、停止梯度且不依赖该次采样动作的 baseline，减去它主要改变梯度估计的方差，期望目标仍是采样回报；这本身不足以保证 greedy 被改善。因此本轮直接检验动作排名监督。

## 固定预算和数据规则

- 3 折 × seed 7/11/23 = 9 个起点；3 个训练组，共 **27 个新训练分支**。
- 固定追加 10 轮，batch=32，AdamW lr=1e-4、weight_decay=0，梯度裁剪 1。
- 相同独立录音、训练顺序、epoch 和更新次数；不声称算力相同。CONT_RL 每轮重新采样，监督组共享一次生成的 bank。候选生成也是成本。
- 只报告固定最后一轮；不选 best checkpoint。INNER 每轮用于记录，不做自动提前停止或调参。
- 所有 27 个分支训练完成后，才打开 OUTER 评估，共 **36 组 greedy 外层预测**。
- 复用原演员折和 TRAIN PCA，排除旧 test；此前已查看过这些数据，所有结果仍是 post-test exploratory。
- 不重复温度搜索、不加覆盖约束、不改变部署 M1。本轮主要终点是 greedy，不额外加入新采样推理对比。

## GPU 命令

需要原服务器上的 Round 4 完整 fold_cache/frames 和 Round 5 完整结果；只下载结果 ZIP 不够。沿用 Round 5/6 的 Python 环境，不升级依赖。代码包只增加本轮目录和启动脚本。

将 `hw4-round7-greedy-alignment-code.zip` 上传至 GPU 项目根目录：

```bash
cd /sfs/weka/scratch/wsn4bd/deep_learning_hws/hw4-speech-lab
unzip -o hw4-round7-greedy-alignment-code.zip
sha256sum -c experiments/greedy_alignment_round7/release_sha256.txt

export HW4_R7_PYTHON="$(command -v python)"
export HW4_R7_SOURCE=runs/round5_controlled_rl_v1
export HW4_R7_ROUND4=runs/round4_cross_actor_v1
export HW4_R7_RUNS=runs/round7_greedy_alignment_v1
export HW4_R7_DEVICE=cuda
export HW4_R7_MINUTES=120

bash scripts/run_round7_greedy_alignment.sh preflight
```

应显示 `preflight=PASS, source_models=9, training_runs=27, smoke=false`。

```bash
bash scripts/run_round7_greedy_alignment.sh smoke
```

smoke 使用已有 `runs/round5_controlled_rl_smoke` 和 `runs/round4_cross_actor_smoke`，只跑 seed23、2 轮、4 条采样候选。应完成 **3 个 bank、9 个训练分支、12 个外层评估**，`complete=true, smoke=true`。

若旧 smoke 路径不同，设置 `HW4_R7_SMOKE_SOURCE` 与 `HW4_R7_SMOKE_ROUND4`。不要把正式目录冒充 smoke 来源。

## 正式先生成 bank，再训练

```bash
bash scripts/run_round7_greedy_alignment.sh bank
cat runs/round7_greedy_alignment_v1/summary/BANK_REPORT.md
```

这一阶段应该有 `banks_completed=9, trained=0, outer_evaluations=0, complete=false`。先看 `rescuable_wrong`：若几乎没有可救回的样本，这个候选预算提供的纠错监督就不足。报告可以发回分析，不需要据此临时改温度或扩大候选池。

按预设方案继续：

```bash
bash scripts/run_round7_greedy_alignment.sh run
```

脚本验证并跳过现有 bank，完成训练后自动执行外层评估。首次训练时检查 greedy INNER 预测能否复现父模型；外层 BASE 检查原 RL-final 的 OUTER 预测。参考 BASE 的外层 F1 约 **60.36%**，不是旧 L_ALIGN 的 60.34%。

## 续跑与完成状态

`HW4_R7_MINUTES=120` 是本次调用预算，不是预计完成时间，也不延长集群 allocation。候选生成按 batch 保存，训练按 epoch 保存，可能超出预算一个 batch/epoch；给 GPU 到期留出余量。

重新连接后恢复项目目录、Python 环境及上述 exports，重复 `run`。保留服务器上的 bank chunks 和 `last.pt`；不要同时启动两个相同输出任务。中途强制终止会从最后完整 batch/epoch 重算，随机数及优化器状态随 checkpoint 保存。

```bash
bash scripts/run_round7_greedy_alignment.sh summarize
cat runs/round7_greedy_alignment_v1/summary/status.json
cat runs/round7_greedy_alignment_v1/summary/RUN_REPORT.md
```

全部完成应显示：

```json
{
  "complete": true,
  "banks_completed": 9,
  "banks_expected": 9,
  "trained": 27,
  "expected_trained": 27,
  "outer_evaluations": 36,
  "expected_outer_evaluations": 36,
  "smoke": false,
  "old_test_evaluated": false
}
```

## 跑完要看什么，什么时候停止这个方向

1. `BANK_REPORT.md` / `candidate_banks.csv`：训练录音中原本正确、有正确采样可救回、没有正确候选的数量。
2. `train_mechanisms.csv`：初始和末轮的目标帧 top-1 比例、整条 greedy 路径匹配率、可救回样本实际救回比例、原本正确样本保留比例、margin violation。
3. `aggregate.csv` / `paired.csv`：固定末轮 greedy OOF F1，主要比较 RANK−IMITATE，再比较 RANK−CONT_RL 和 RANK−BASE。
4. `fold_seed.csv` / `per_actor.csv`：是否有跨折/seed/演员的一致性；条件演员 Accuracy 区间不等于 F1 区间，也不包含全部重训不确定性。
5. `compute.csv` 和每组 `history.json`：耗时、更新数、梯度范数/裁剪、参数变化。训练 loss 降低不等于 greedy 改善。

预先固定一个**后续投入门槛**：RANK 的外层 F1 至少比 BASE 高 **0.5 个百分点**，且超过 IMITATE 和 CONT_RL。这个门槛是为了控制继续研究的成本，不是统计显著性标准；仍需看 seed/演员差异，不能据此声称独立确认。

- 候选中缺少正确路径：当前搜索预算或冻结分类器下缺少可用监督；不能直接判定所有可能选帧都不行。
- 有正确目标，但 TRAIN top-1/greedy 匹配做不到：共享 query 的容量、约束冲突或本次优化设置值得优先检查。
- TRAIN 能救回，OUTER 不改善：当前学习主要没有转移到外层演员；不要继续用“采样/greedy 不一致”解释全部问题。
- RANK 与 IMITATE 都改善且接近：正确轨迹监督可能有用，但没有证据说明 margin 是关键。
- RANK 稳定优于三个对照：才值得继续研究这种对齐方式；仍不是证明它能补齐软读出基线的差距。

如果未达到门槛，这轮可以作为 query-only 路线的收尾，不自动延长 epoch、换最好 seed、扩大搜索或继续扫 margin。

## 打包下载

```bash
bash scripts/run_round7_greedy_alignment.sh package
```

下载输出的 `hw4-round7-greedy-alignment-results-<UTC时间>.zip`。包含固定候选 bank、最终权重、预测、训练日志、机制指标、协议和代码；排除用于服务器续跑的 last.pt 和冗余 bank chunks。服务器上保留这些续跑文件。

部分结果可用：

```bash
bash scripts/run_round7_greedy_alignment.sh package --allow-partial
```

## 验证范围

本地测试覆盖目标筛选、margin 梯度、目标前缀回放、冻结参数、TRAIN-only 标签使用、候选生成中断续跑、三种训练方法的精确续跑、共享 bank、外层门控及完整合成流程。另检查实际 shell 入口和结果打包。

本地 CPU 合成检查只证明工程流程，不能代替 A100 smoke，也不构成本轮真实语音性能结果。
