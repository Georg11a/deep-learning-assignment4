# 第一轮：硬读出＋交叉熵＋软教师蒸馏

这是独立的 post-test exploratory 实验。先把硬读出模型训练充分，再在下一轮测试 RL 的增量收益。本轮没有 RL、奖励项或证据损失，不运行 test，不修改原来的最终 M1 seed 23。

## 1. 四组实验与固定条件

| 代码 | 四个位置怎么选 | 训练目标 |
|---|---|---|
| U_CE | 均匀时间位置，每步一个表示 | CE |
| U_KD | 同上 | CE＋软教师蒸馏 |
| L_CE | 可学习位置，训练用 straight-through Gumbel-Softmax | CE |
| L_KD | 同上 | CE＋软教师蒸馏 |

每组运行 seed 7、11、23，总共 12 个 run。每个 seed 的四组都从同一个 `runs/full/R0_recurrent_s<seed>/best.pt` 初始化，教师也是该 checkpoint 的 soft 前向。均匀位置为每段四分之一中的中心位置，依赖音频有效长度，不读取标签、声能或证据区间。

训练集 5235 条，验证集 732 条，演员不重叠；复用原来的冻结 WavLM/PCA 特征。每组固定 10 epoch、batch 32、AdamW lr=1e-4、weight_decay=1e-4、梯度裁剪 1。所有学生 dropout=0；不微调 WavLM。教师始终 eval 且无梯度。

蒸馏损失：`CE(y, student_logits) + 1.0 × T² × KL(teacher_T || student_T)`，T=2。学生的投影、GRU、LayerNorm、类别读出均可训练；L 组额外学习位置查询。U 组未使用的位置查询冻结。

L 组前向始终只读取一个 contextual frame；反向使用有偏的软近似梯度。Gumbel 温度从 2.0 线性降至 0.5，它控制反向近似，**不是逐步减少前向抽样随机性**。验证时不加 Gumbel 噪声，只用 greedy argmax。当前训练仍是随机选帧、验证为确定性选帧，但两者的 GRU 输入都是单帧，不再是训练全帧平均、评估单帧。

同样初始化和每 epoch 数据顺序、同样训练次数。全量不早停：主结果取该组原生硬读出的最佳 validation macro-F1（相同时取最早 epoch），同时报告最后 epoch。所有选择都留在验证集，不能用旧 test 再调参。

## 2. 上传这个增量包

下载 `hw4-hard-round1-code.zip`，在 Jupyter 左侧进入原项目 `hw4-speech-lab`，上传 ZIP 到该目录。在远程终端：

```bash
cd /sfs/weka/scratch/wsn4bd/deep_learning_hws/hw4-speech-lab
unzip -o hw4-hard-round1-code.zip
sha256sum -c experiments/hard_readout_round1/release_sha256.txt
```

ZIP 只包含这一轮的新代码、脚本、文档及工程验证记录，不含也不会覆盖 `runs/full`、`cache/full` 或 `speechlab`。不用再次下载数据或 WavLM，不用重新运行 prepare/gain/旧 pipeline。

沿用之前可以成功 `import torch` 的 Python 环境。若要重新激活，使用你原来那套环境，不要另外安装一个随机版本的 PyTorch。

## 3. 在已分配的 GPU 会话中：先检查，再 smoke

```bash
cd /sfs/weka/scratch/wsn4bd/deep_learning_hws/hw4-speech-lab
export HW4_R1_PYTHON="$(command -v python)"
export HW4_R1_CACHE=cache/full
export HW4_R1_PARENTS=runs/full
export HW4_R1_RUNS=runs/round1_hard_v1
export HW4_R1_DEVICE=cuda
export PYTHONUNBUFFERED=1
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); assert torch.cuda.is_available()"

bash scripts/run_round1_hard.sh preflight
bash scripts/run_round1_hard.sh smoke
```

preflight 会验证 5967 个 train/val 特征文件、PCA 哈希、三个 R0 checkpoint、原模型代码版本和演员划分，不读取 test 帧。预期输出 `preflight: PASS`、`n_train: 5235`、`n_val: 732`、`expected_runs: 12`。

smoke 使用 48 条 train、48 条 val、seed 23、四组各 2 epoch。结束应该是 `complete: true, completed: 4`。输出单独保存在 `runs/round1_hard_smoke`。低分或相似分数不代表方法失败：这是工程检查。

如果你在无 GPU 的登录节点只想 preflight：

```bash
HW4_R1_DEVICE=cpu bash scripts/run_round1_hard.sh preflight
```

如果 full frames 缺失，请确认连的是原共享 scratch 项目，而不是只包含结果的下载 ZIP。这里需要 `cache/full/frames/*.npz`，不需要 `cache/full/evidence`。

## 4. 正式运行：推荐 Slurm batch，避免浏览器断开影响

先在原 Python 环境里提交，沿用自己已有权限的 account 与 GPU partition：

```bash
export HW4_R1_PYTHON="$(command -v python)"
export HW4_ACCOUNT='替换为你原来使用的 allocation account'
export HW4_GPU_PARTITION=gpu
bash slurm/submit_round1_hard.sh run
```

如果不记得 account，可查看你已有作业的 `squeue -u "$USER" -o '%.18i %.20a %.16P %.2t %.30j'`，或在 allocation 页面查询；不要猜别人的 account。分区也应沿用自己已有权限的配置。

脚本请求 1 GPU、4 CPU、16 GB 主机内存、4 小时，依次跑完 12 个 run。4 小时是调度上限，不是实测耗时。脚本继承提交时的 Python 可执行文件和环境，不会自动重建 conda。

```bash
squeue -u "$USER"
tail -n 30 logs/round1_hard_<jobid>.out
sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

把 `<jobid>` 替换为提交返回的数字。`COMPLETED` 且 `ExitCode=0:0`，再加 summary 显示 12/12，才算完整完成。

如果你已有足够时长的交互 GPU 会话，也可以直接运行：

```bash
bash scripts/run_round1_hard.sh run
```

交互命令不会独立获得新的 GPU allocation，现有 allocation 到期会中断；Slurm batch 更适合这次任务。不要在同一个输出目录同时启动两份正式训练。

可以先只跑 seed 23 查看工程稳定性，再补齐其他 seed：

```bash
HW4_R1_SEEDS='23' bash scripts/run_round1_hard.sh run
# 随后全部运行，已完成的 seed 23 会自动保留：
unset HW4_R1_SEEDS
bash scripts/run_round1_hard.sh run
```

单 seed 时 summary 会明确显示未完成 12/12。不能据它选择“最好 seed”作为正式结论。

## 5. 断线、到时、抢占后怎么接上

重新连接 GPU、激活同一环境、回到项目目录，重新运行同一个命令，或重新提交同一个 batch job。

```bash
bash scripts/run_round1_hard.sh run
# 或
bash slurm/submit_round1_hard.sh run
```

每个 epoch 结束保存一次原子的 `last.pt`，内含学生参数、AdamW 状态、CPU/CUDA 随机状态、历史和最佳参数。意外断线最多重做当前未保存的 epoch；已完成的 run 会跳过。若中断发生在最终评估中，重跑会重新生成评估。

`RESUME ... 4/10 completed epochs` 表示从第 5 个 epoch 开始。`KEEP completed ...` 表示保留完成的 run。

不要删除 `last.pt`，不要挪走未完成目录，不要中途改 lr/epoch/温度再把它算作同一次实验。代码、配置、教师或数据改变时会拒绝恢复；有意改超参数请另设 `HW4_R1_RUNS=runs/round1_hard_v2`。

## 6. 跑完先看这些结果

正式 run 结束会自动汇总；也可手动执行（无需 GPU）：

```bash
bash scripts/run_round1_hard.sh summarize
cat runs/round1_hard_v1/summary/status.json
cat runs/round1_hard_v1/summary/RUN_REPORT.md
```

主要文件：

- `summary/status.json`：应 `complete: true`、`completed: 12`、无 missing。
- `summary/aggregate.csv`：四组的三 seed 均值与 SD。
- `summary/per_seed.csv`：每个 seed 的分数、最佳 epoch、最后 epoch、均匀/随机覆盖控制。
- `summary/paired_comparisons.csv`：蒸馏收益和学习选帧收益；附演员等权准确率差异的 bootstrap 区间。
- `summary/references.csv`：同 seed 的固定 R0 soft/hard/uniform 参考。
- `summary/round1_validation.png`：训练曲线和三 seed 柱图。
- `L_KD_s23/history.json` 等：逐 epoch 的 CE、蒸馏 KL、验证 F1、选择熵和实际读取的不同位置数。
- `*/controls.json`：同一最佳 checkpoint 改用均匀、随机选帧的对照。

CSV 里的 F1/accuracy 是 0–1 小数，例如 0.65 是 65%；差值 0.01 是 1 个百分点。paired CI 是 **actor-equal accuracy** 的区间，不能当作 Macro-F1 的区间。五次随机选帧评估不是五次训练、也不是 ensemble。

按这个顺序判断：

1. **U_CE/L_CE 是否明显高于原 R0 hard？** 是则说明让模型直接适应硬输入有用，但不是 RL 增益。
2. **L_KD 是否优于 L_CE；U_KD 是否优于 U_CE？** 这回答教师蒸馏是否有用。
3. **L_KD 是否优于 U_KD，L_CE 是否优于 U_CE？** 这回答学习选位置是否优于简单均匀位置。
4. **对同一 L_KD checkpoint 改用均匀位置，性能是否明显下降？** 如果几乎不变，分数提高可能主要来自读出适配，不宜声称模型已学到更好的证据位置。
5. **硬模型与 R0 soft 的差距是否缩小？** 这回答硬读取瓶颈是否缓解；不要求这轮必然超过 soft。
6. **三个 seed 的方向是否一致？最佳 epoch 是否总在第 10 个？** 一个 seed 的小提升不是稳定结论；如果还在持续改善，下一轮再预先声明更长预算，不能中途悄悄延长。

这里比较的全是 validation；不要把新 val F1 与之前 R1 的 test 57.09% 放在同一列。原来的 M1 test、FINAL_SELECTION 和原报告主结果保持不动。

下一轮 RL 的公平基线是本轮训练充分的硬模型，而非原来未经适配就硬化的 R0。只改变奖励时，初始化、结构、训练预算等应保持一致，才能归因额外收益。完整泛化结论仍需要新的未参与选择的数据或预先固定的外层演员划分。

## 7. 打包给我分析

```bash
bash scripts/run_round1_hard.sh package
```

终端会输出 `DOWNLOAD .../hw4-round1-hard-results-<UTC时间>.zip`。在 Jupyter 文件列表里下载这个 ZIP，再上传给我。

它包含 12 个最佳权重、验证预测、控制实验、曲线、配置、数据/代码哈希和日志；不包含音频、WavLM 大权重或 frames。为减小体积不包含 `last.pt` 和重复的 `final.pt`，它们仍留在 GPU 共享目录以便恢复。

完整包要求 12/12。如果出错需要我排查，可明确打一个不完整的调试包：

```bash
bash scripts/run_round1_hard.sh package --allow-partial
```

## 8. 已做的本地验证与限制

- CPU 上验证硬前向等价于原 rollout，padding 不改变结果。
- 验证 straight-through 的实际前向是单帧，CE/KD 可以把梯度传给选择器，教师无梯度。
- 验证连续训练与中断一个 epoch 后恢复得到逐参数完全一致的结果；配置改变会拒绝恢复。
- 用原 R0 seed 23、固定全量 PCA、真实语音的 48 train/48 val 完成四组各两 epoch，输出、汇总和配对比较通过。
- 本机没有 CUDA；GPU smoke 与正式全量训练需要在集群执行。这里没有宣称新方法已经提升最终性能。

参考：PyTorch 2.8 `F.gumbel_softmax(hard=True)` 官方说明：https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.gumbel_softmax.html
