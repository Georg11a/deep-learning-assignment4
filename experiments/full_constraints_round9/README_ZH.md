# Round 9：完整 TRAIN 的固定目标可行性与收敛

这轮回答两个问题：当前共享 query 能否同时实现完整 TRAIN 的指定正确路径？如果不能，剩余损失究竟是优化未收敛，还是这些固定约束在检查范围内不能同时满足？

Round 8 的32条子集可以拟合，但所得 query 损害其他训练样本。本轮把全部有正确候选的 TRAIN 样本同时放进目标，不再抽取平衡子集。

## 固定协议

- 3 folds × 3 seeds，共9个源模型。父模型仍为 Round5 RL-final，对照为 Round7 RANK-final，候选路径仍用 Round7 bank；核对已审计 Round8 的来源。
- 总计28,125个 eligible 模型／样本实例，各模型3,021–3,231条。这些实例有重复，不是28,125条独立录音。
- 其余1,830个 TRAIN 模型／样本实例在 bank 中没有正确候选，不能指定正确目标路径。它们不进路径 hinge，但仍进完整 TRAIN 的 greedy 指标和 KL。
- 冻结特征、GRU、分类器。只有辅助 query 可以改变，限制为相对 Round5 RL-final 每个坐标 ±1。
- 不使用 INNER、OUTER 或旧 test；无 SGD/backward，但 LP 使用 TRAIN 标签拟合 query。这是诊断性拟合，不是“没有训练”的独立评估。
- 不覆盖旧模型，不生成部署 checkpoint。

## 三组全量问题

| 组 | 固定路径 | margin | 目的 |
|---|---|---:|---|
| original | 原始保留＋纠错目标 | 0.1 | 主对比：完整 TRAIN 能否同时满足 |
| alternate | 原正确路径不动；纠错路径改用预先固定的另一正确候选 | 0.1 | 检查目标选择的影响 |
| weak_margin | 原始目标 | 0.0001 | 排除只是 margin 要求过强的解释 |

alternate 的规则与 Round8 相同：取不同动作序列中正确类概率最高的正确候选，没有另一条就保留原目标。**它只是一套替代，不等同于搜索全部多路径组合。**

每组四步 query 独立求解，共108个全量步级问题，主组36个先运行。四步全部可行才说明完整指定路径集合可行；任意一步有不可行证据就说明该集合在此边界下不可行。

## 如何确认收敛，而不是只看 loss 曲线

每步最小化所有 eligible TRAIN 样本的平均 hinge。帧特征与目标前缀固定，因此这是有明确边界的凸线性规划。

采用约束逐步加入：

1. 起始纳入 SOURCE/RANK 下每条录音最违反要求的竞争帧。
2. 解当前较小的 LP。
3. 扫描完整 TRAIN 的全部有效帧，得到真正的全量目标上界 U，并加入每条录音新的最强竞争帧。
4. 用经过独立数值校验的对偶权重得到下界 L。即使只用了部分约束，这个下界也对完整问题有效。
5. 当 `U - L <= 0.0001 + 0.001 * U` 时，才记为已达到预设收敛精度。

始终保留完整 hinge 最好的候选，RANK 本身也在候选中。因此输出 FULL_LP 的全量几何 hinge 不会高于 RANK。这个保证不适用于分类 F1 或含 KL 的目标。

每步最多24轮约束加入。普通 master LP 限时15秒；非成功求解且无法加入新约束时，按预设规则重试一次60秒时限。没有有效证据时记为 unresolved，不把超时当成不可行。

对偶校验沿用有限框界：`L >= -b^T lambda - R * ||C^T lambda||_1`，权重非负，每条录音权重之和不超过1/n，并扣除浮点误差 allowance；同时利用 hinge 非负的下界0。这是数值校验，不是精确有理数证明。参见 [SciPy HiGHS](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs.html) 的状态、边界与 time_limit 定义。

**关键区别：**这里可以认证的是不含 KL 的全量固定路径 hinge 最优值区间。原训练目标为 hinge + 0.02 KL，本轮不会声称证明了它的全局收敛。实际回放仍计算同一份完整 TRAIN 的原目标，用来判断是否真的找到了更好的原训练点。

## 冲突组诊断

若原目标某一步有正的不可行下界：选下界最大的一步，根据对偶权重总量排序样本，依次检查前32、64、128条（不足时用全部有正权重的样本）。这是预先规定的自适应 TRAIN 诊断。

找到可验证的共享冲突组后，对组内每条录音分别求解其四步 query，检查是否逐条可行。

- **共享不可行、逐条四步都可行：**说明对这组指定目标，使用同一组 query 是限制之一。输入条件化 query 值得做受控试验。
- **个别录音本身不可行：**不能假定仅让 query 随输入变化就能解决；还应检查路径、参数范围或冻结特征。
- **未找到小冲突组或个别 LP 超时：**证据不足，不作容量结论。

这不是最小冲突集。每条录音独立配置 query 是表达能力上界，**不证明一个可训练的条件化网络能学会这些 query，更不证明能泛化。**

## 如何决定是否换架构或目标

| 观察 | 下一步的证据方向 |
|---|---|
| 全量原目标可行；RANK 明显未达到；FULL_LP 的实际原训练目标也更低 | 优先检查优化，不急着改架构 |
| 原目标不可行，alternate 可行 | 有构造性证据说明目标路径选择是问题，优先研究多正确路径目标 |
| 原目标共享不可行、冲突组逐条可行，小 margin 也未解除全量不可行 | 支持试验输入条件化 query；仍不能排除更好的目标组合 |
| margin 0.1 不可行、0.0001 可行 | 先研究 margin，而非据此扩大模型 |
| hinge 已收敛且接近最优，但 F1 仍差 | 这个固定路径目标的改善未转化为分类收益，不能继续只靠多跑优化 |
| gap 大、证据未决 | 先解决求解预算/数值问题，不作架构判断 |

一套 alternate 失败，不能证明多路径目标无效。即使原目标不可行，也只是固定特征、指定路径、±1范围下的结论。**本轮能提供“值得测试哪种改法”的证据，不能证明某种架构是唯一必要解。**

## GPU 操作

把 `hw4-round9-full-constraints-code.zip` 上传到服务器项目根目录。这是增量包，依赖此前 Round4/5/7/8 的代码、源模型、bank 和 Round4 原始 fold_cache。

```bash
cd /sfs/weka/scratch/wsn4bd/deep_learning_hws/hw4-speech-lab
unzip -o hw4-round9-full-constraints-code.zip
sha256sum -c experiments/full_constraints_round9/release_sha256.txt

export HW4_R9_PYTHON="$(command -v python)"
unset PYTHONNOUSERSITE
export PYTHONPATH="/home/wsn4bd/.local/lib/python3.13/site-packages${PYTHONPATH:+:$PYTHONPATH}"
"$HW4_R9_PYTHON" -c "import torch, scipy; print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('SciPy:', scipy.__version__)"

export HW4_R9_SOURCE=runs/round7_greedy_alignment_v1
export HW4_R9_PARENT=runs/round5_controlled_rl_v1
export HW4_R9_ROUND4=runs/round4_cross_actor_v1
export HW4_R9_ROUND8=runs/round8_query_constraints_v1
export HW4_R9_RUNS=runs/round9_full_constraints_v1
export HW4_R9_DEVICE=cuda
export HW4_R9_MINUTES=120

bash scripts/run_round9_full_constraints.sh preflight
bash scripts/run_round9_full_constraints.sh smoke
```

保持原来的 Torch `2.15.0+cu132`、SciPy 环境和 CUDA True；这里的 PYTHONPATH 是你此前的 Python3.13用户包路径。不要为了本轮升级 Torch。

preflight 应显示：PASS、models 9、primary_steps 36、total_global_steps 108、eligible_model_clip_instances 28125。

smoke 使用此前4个 smoke 目录，默认分别为 `runs/round7_greedy_alignment_smoke`、`runs/round5_controlled_rl_smoke`、`runs/round4_cross_actor_smoke`、`runs/round8_query_constraints_smoke`。如名称不同，设置 `HW4_R9_SMOKE_SOURCE`、`HW4_R9_SMOKE_PARENT`、`HW4_R9_SMOKE_ROUND4`、`HW4_R9_SMOKE_ROUND8`。不要拿 full 数据冒充 smoke。

smoke 完整计数为 global_steps 36/36、cores 3/3、train_replays 12/12；检查 `complete: true`、`warnings: []`。其可行/不可行结论不代表真实实验结果，`global_steps_converged` 是另一个独立字段。

通过后：

```bash
bash scripts/run_round9_full_constraints.sh run
bash scripts/run_round9_full_constraints.sh summarize
cat runs/round9_full_constraints_v1/summary/status.json
cat runs/round9_full_constraints_v1/summary/RUN_REPORT.md
```

完整计数：geometry 9/9、global_steps 108/108、cores 9/9、train_replays 36/36。**complete 只表示所有预定诊断尝试结束，不等于108个问题都收敛。**

特征提取和实际回放用 GPU；LP 用 CPU 和主机内存。完整几何需要额外磁盘空间，全量约束矩阵也比 Round8 大。不能根据 A100 GPU 利用率判断进度；看 `iteration`、`master_rows`、`upper/lower/gap` 日志。

120分钟是软退出预算，不是保证完成时间。到时或断线后，重新取得计算资源、恢复同样变量并重跑 `run`，会从已保存的 LP 迭代继续，不覆盖旧模型。不要同时运行同一结果目录。

如果 `complete: false`，可继续同一命令；如果 `complete: true` 但某些步 `converged: false`，同一命令不会无限重试这些已结束的诊断，应先看 gap/stop_reason，再决定是否另开协议扩大预算。

可选阶段：`extract` 只准备几何；`solve` 跑到所有全量 LP；`cores` 再做冲突组；`run` 包括全部回放。默认一条 run 即可。

## 结果怎么读、怎么交回

- `global_steps.csv`：每一步的上下界、gap、是否收敛、RANK 距最优值还有多少。
- `full_paths.csv`：三组全量目标的四步联合结论。
- `architecture_evidence.csv`：目标选择证据、共享冲突证据、margin 证据。
- `train_replay.csv`：SOURCE、RANK、FULL_LP、ALT_LP 的完整 TRAIN 指标和原 hinge+KL 目标。

FULL_LP 的几何 hinge 会核对真实模型全量回放；若四步都可行，会检查全部 eligible 的实际 greedy 是否遵循目标路径。非可行解可能存在近并列，跨设备路径不保证逐项相同。

```bash
bash scripts/run_round9_full_constraints.sh package
```

下载 `DOWNLOAD` 指向的 ZIP 发来。默认包含原始协议、证据约束行、辅助 query、冲突组结果、迭代历史、预测和摘要；不含庞大的全量几何缓存、中间续跑文件、音频或模型。

完整几何仍在服务器，可按需 `package --include-geometry`；要独立从原帧特征重构所有约束时需要它。默认包能重算对偶数值证据，但仅靠摘要哈希不能独立重建其全部源帧。未完成需排查时用 `package --allow-partial`。

## 工程验证

发布包附验证日志：8项测试包含全帧扫描、与稠密 LP 最优值比较、负 query、超时不误判、迭代级续跑、共享冲突／单条可行／替代路径可行的人工案例，以及完整 synthetic 流程和缓存读取的一致性。流程检查 TRAIN-only、无 optimizer/backward、源 checkpoint 不变、全量 eligible 覆盖、证据重算、续跑一致性。

2026-11-29 I/O 修复：全量目标选择改为每个 bank 数组只解压一次。对真实9个 bank 的28,125条目标记录核对，路径、样本与顺序完全一致；目标、优化器和数值协议未改变。此修复应在尚未写出 Round9 协议时安装，已有旧协议不能混用新代码哈希。

本地验证使用 CPU/PyTorch2.8 synthetic 数据，另检查实际 shell smoke 和结果打包；尚未运行真实 A100 全量实验。合成测试通过不预告语音实验结论。
