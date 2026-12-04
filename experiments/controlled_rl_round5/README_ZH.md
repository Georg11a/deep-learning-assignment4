# Round 5：从 L_ALIGN 出发的受控选帧 RL

本轮回答：在同一个已适配硬读出的 L_ALIGN 起点上，仅调整选帧策略，RL 是否比不更新和继续 CE 更有效？

这不是再次训练主线 M1，也不是更改原 test 或部署模型。沿用 Round 4 的 3 个演员划分、3 个 seed、各折 TRAIN 拟合的 PCA。原来的 18 位 test 演员不参与。这些外层演员此前已经分析过，因此结果属于探索性复验，不是新独立测试。

## 固定方案

| 项目 | 设置 |
|---|---|
| 起点 | 每折、每 seed 的 Round 4 `L_ALIGN/best.pt`；INNER 选择，共 9 个 |
| BASE | 原 checkpoint 不更新 |
| CE | 继续硬读出交叉熵；确定性选择，straight-through 梯度，反向温度 0.5 |
| RL | 帧选择的 on-policy REINFORCE；每条录音 8 条独立轨迹，leave-one-out baseline |
| 可训练参数 | CE 和 RL 都只有 4×256 个选帧 query 参数；分类头、GRU、投影等固定，dropout 关闭 |
| 动作空间 | 全部有效帧，可重复选择，共 4 步；不增加覆盖约束 |
| RL 奖励 | 采样帧之后，确定性类别 argmax 正确为 1，否则 0；不采样情绪答案 |
| RL 采样温度 | 0.1，在查看本轮诊断前固定；策略为 softmax(scores / 0.1) |
| KL | 权重 0.02；在当前采样前缀上计算当前与初始冻结策略的条件分类分布 KL，按步和轨迹平均 |
| 优化器 | AdamW，lr=1e-4，weight_decay=0，梯度裁剪 1 |
| 追加预算 | 10 轮，batch=32；同一数据顺序、录音遍数和更新次数 |
| 主要终点 | 固定追加第 10 轮的 greedy 外层预测 |
| 次要终点 | 按 INNER greedy Macro-F1 选择最佳 checkpoint，候选包括初始 epoch 0 |

RL 的优势为 `A_i = r_i - mean(r_j, j != i)`；策略损失为 `-mean(A_i * sum_k log pi(a_ik | prefix))`。每批重新采样后只更新一次。KL 使用同一个动作前缀进行参考策略回放，不用旧轨迹做多轮 PPO 更新。

CE 和 RL 匹配的是数据及更新预算，**不匹配计算量**：RL 每条录音有 8 条轨迹和参考策略回放，耗时会更大。它们的采样与梯度估计也不同，所以正结果支持“这套 RL 训练方案有增益”，不能单独归因为奖励的因果作用。这不是复现 ReaLVR 或 GRPO。

## 第一阶段：只诊断，不训练

每个冻结起点在该折 INNER 演员上比较：

- greedy：1 次。
- 温度 0.1：20 次独立单轨迹评估。
- 温度 1.0：20 次独立单轨迹评估。

总计 9×41=369 次评估，输出每折/seed 的 F1、采样标准差、相对 greedy 的差值和 NLL。不做概率集成，也不把 20 次采样当作 20 个独立训练 seed。

greedy 必须复现 Round 4 `inner_best` 的动作和预测类别，概率差异容忍 1e-5。外层 BASE 也校验 `outer_best`。温度 0.1 是训练预设值，不根据诊断结果自动挑选温度。低温度仍可能导致大量同奖励轨迹；代码会记录 `zero_variance_groups`，不把没有学习信号误写成“RL 本身无效”。

## GPU 使用步骤

需要原 GPU 项目的 Round 4 完整目录，包括 `fold_cache/frames`、`prepared.json`、PCA、`L_ALIGN/best.pt` 及原预测。下载给助手的结果 ZIP 不包含帧特征，因此不能只靠结果 ZIP 重建这一轮。

沿用完成 Round 4 的 Python 环境，不要升级 PyTorch。正式 preflight 会核对原协议、9 个父 checkpoint、折特征清单、帧文件以及依赖代码哈希。新文件只放在 `experiments/controlled_rl_round5` 和新启动脚本；旧实验代码不会被补丁覆盖。

将 `hw4-round5-controlled-rl-code.zip` 上传至 GPU 项目根目录，然后运行：

```bash
cd /sfs/weka/scratch/wsn4bd/deep_learning_hws/hw4-speech-lab
unzip -o hw4-round5-controlled-rl-code.zip
sha256sum -c experiments/controlled_rl_round5/release_sha256.txt

export HW4_R5_PYTHON="$(command -v python)"
export HW4_R5_SOURCE=runs/round4_cross_actor_v1
export HW4_R5_RUNS=runs/round5_controlled_rl_v1
export HW4_R5_DEVICE=cuda
export HW4_R5_MINUTES=120

python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
bash scripts/run_round5_controlled_rl.sh preflight
bash scripts/run_round5_controlled_rl.sh smoke
```

smoke 使用既有的 `runs/round4_cross_actor_smoke`，输出到 `runs/round5_controlled_rl_smoke`，不会占用正式输出目录。它用 3 折、seed 23、追加 2 轮、G=4、每种随机温度 2 次评估，完成状态应为 `diagnostics=3, trained=6, outer_evaluations=18, complete=true, smoke=true`。

若原 smoke 目录在其他位置，先设置：

```bash
export HW4_R5_SMOKE_SOURCE=你的原Round4_smoke目录
```

如果原 smoke 目录确实不存在，可以在原环境先补跑 `bash scripts/run_round4_cross_actor.sh smoke`，再运行 Round 5 smoke。不要将正式 Round 4 目录冒充 smoke 来源。

随后先做正式诊断：

```bash
bash scripts/run_round5_controlled_rl.sh diagnose
cat runs/round5_controlled_rl_v1/summary/status.json
cat runs/round5_controlled_rl_v1/summary/INITIAL_GAP.md
```

这一阶段应为 `diagnostics=9, trained=0, outer_evaluations=0, complete=false`。这是正常状态，表示只完成了诊断。可以把 `INITIAL_GAP.md` 发回来先分析；训练温度和奖励已固定，脚本不会据此选最优设置。

按既定方案继续：

```bash
bash scripts/run_round5_controlled_rl.sh run
```

它会检查并跳过已有诊断，训练 CE/RL 共 18 个分支。所有训练结束后才开放外层评估，最终生成 54 组预测（3 方法×3 折×3 seed×2 终点）。BASE 两个终点复用同一个原始 checkpoint。

## 断线、时间预算和继续

`HW4_R5_MINUTES=120` 是**每次命令**的工作预算，不是整个实验的预计耗时，也不是 SLURM 申请时长。脚本在每个诊断 pass 和每轮训练边界检查时间。训练可能超过设置时间一个 epoch；给 GPU allocation 留出余量。默认命令也不会延长集群分配。

训练每轮原子保存 `last.pt`、优化器和随机数状态。如果被强制杀死，重跑会从最后完整 epoch 继续；未完成的 epoch 会重算。重新获得 GPU 后恢复原环境、项目目录及上述 exports，然后重复同一个 `run`。已完成的分支会跳过。不要同时启动两个写同一输出目录的任务；输出锁会阻止这种情况。

`SIGTERM`/`SIGUSR1` 会请求在训练 epoch 保存后退出；若集群直接 `SIGKILL`，只能依赖已落盘的上一轮。前台脚本不会解决 SSH/Jupyter 会话本身的断开问题；请沿用你的集群作业运行方式。

```bash
bash scripts/run_round5_controlled_rl.sh summarize
cat runs/round5_controlled_rl_v1/summary/status.json
```

正式全部结束应显示：

```json
{"complete":true,"diagnostics":9,"expected_diagnostics":9,"trained":18,"expected_trained":18,"outer_evaluations":54,"expected_outer_evaluations":54,"smoke":false,"old_test_evaluated":false}
```

## 跑完看什么

1. `summary/INITIAL_GAP.md` / `initial_gap.csv`：初始采样损失与 greedy 的差距。温度 1 很差不代表低温度 RL 必然失败；温度 0.1 接近 greedy 也不代表其奖励梯度一定有足够变化。
2. `summary/RUN_REPORT.md` / `aggregate.csv`：**先看固定 10 轮 RL−CE，再看 RL−BASE**；最佳 checkpoint 是补充，不能只挑有利终点。
3. `summary/fold_seed.csv`、`oof_per_seed.csv`、`paired_actor.csv`：收益是否跨折、seed、演员一致。演员区间是条件 Accuracy 区间，不是 F1 区间，也不包含重训不确定性。
4. 每个 RL 的 `history.json`：训练奖励、`zero_variance_groups`、KL、熵；配合 INNER F1、query 参数变化范数、greedy 预测翻转率、动作位置变化率。参数在动但动作/预测不动，与策略根本没获得梯度，是两种不同情况。
5. `summary/compute.csv`：更新次数和实际训练秒数，说明 RL 的额外计算成本。

如果 RL 只超过 BASE，却不超过 CE，更可能是追加适配有用，不能声称 RL 有独立优势。如果采样奖励提高但 greedy F1 没有提高，需要继续检查训练目标与部署解码的偏差。如果多数组全对或全错，leave-one-out 优势为零，此轮应报告奖励信号不足；不要直接转去外层数据上搜索奖励。

## 打包返回

```bash
bash scripts/run_round5_controlled_rl.sh summarize
bash scripts/run_round5_controlled_rl.sh package
```

下载输出的 `hw4-round5-controlled-rl-results-<UTC时间>.zip`。包含诊断逐次预测、best/final 权重、训练历史、54 组外层预测、OOF 结果、协议和代码；排除用于续跑的 `last.pt`。**服务器上保留 last.pt，不要删除。**

如果只完成了诊断，或 GPU 到时还未完成，可以先导出部分结果：

```bash
bash scripts/run_round5_controlled_rl.sh package --allow-partial
```

这不代表完整实验结束；协议和结果中会保留未完成状态。

## 已做的本地验证

测试代码：`experiments/controlled_rl_round5/test_round5.py`。覆盖旧 greedy 等价、动作回放、padding、无额外情绪动作、LOO 策略梯度的枚举期望、冻结参数、确定性奖励、CE/RL 精确续跑、外层门控和完整合成流程。CPU 合成测试不能代替真实 A100 smoke，也不提供本轮真实语音准确率。
