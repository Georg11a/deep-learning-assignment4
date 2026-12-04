# Round 8：固定目标的可学习性与冲突诊断

这轮不以刷新 F1 为目标。Round 7 的 RANK 没有稳定超过 BASE，而且降低 TRAIN 排名损失没有同时保住原来正确的路径。我们需要先问：指定的正确路径，能否由当前共享 query 同时实现？

这不是“不训练”的性能评估：没有 SGD、backward 或神经网络微调，但线性规划会使用 TRAIN 标签拟合辅助 query。它们只用于诊断，不是新的部署模型。原始模型文件不变；不运行 INNER、OUTER 或旧 test。

## 固定了什么

- 继续使用已核对的 Round 7 bank、Round 5 RL-final 和 Round 7 RANK-final，全部 3 folds × 3 seeds。源文件、代码依赖和 TRAIN 特征均校验 SHA256。
- 每个模型按文件名哈希预选 16 条原来正确的 preserve 录音和 16 条存在正确候选的 rescue 录音。共 288 个模型/录音实例，可能重复，不是 288 个独立样本。这是平衡的诊断子集，不代表原始训练分布。
- 编码器、GRU、分类器固定。只有四个 query 可以变化，且四步各自独立求解。
- 相对 Round 5 RL-final query，每个坐标的改变量限制在 ±0.1 或 ±1.0。小框包含实际 Round 7 RANK 改变量（已核对最大约 0.057–0.072）。这是有限参数区域，不是无界容量检验。
- 同时检查 0.1 和 0.0001 两档排名 margin，后者避免把纯粹并列分数当成成功。

## 为什么可以直接检查可行性

固定目标前缀后，帧特征 v 和前缀状态 s 都固定。第 k 步目标帧 a 超过竞争帧 j 的约束是：

```
(v_j - v_a) · delta / (sqrt(D) * temperature)
    <= -margin - (v_j - v_a) · (q0_k + s_k) / (sqrt(D) * temperature)
```

这是关于 query 改变量 delta 的线性不等式。代码包含每条录音的所有有效竞争帧，不抽样负帧。用一个非负 slack 表示每条录音最大的违反量，最小化各录音 slack 的均值。

四步都满足严格排名时，递归 greedy 应该走完整条指定路径；代码另做原模型 float32 replay 来检查，不仅依赖公式。

求解使用 SciPy/HiGHS。显式设置 query 的正负边界，避免 `linprog` 默认非负变量造成错误；求解超时不是不可行。参考：[linprog](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html)、[HiGHS 状态与时限](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs.html)。

## 比较矩阵

1. **每条单独拟合**：每条录音各有自己的 query，仅作可实现性上界；margin 0.1、半径 1。
2. **preserve 组共享**：只要求保住原来正确的指定路径。
3. **rescue 组共享**：只要求实现纠错目标路径。
4. **两组合并共享**：同时保住正确路径和实现纠错路径。
5. **另一套固定目标**：preserve 不变；rescue 换成候选 bank 中另一条正确、动作序列不同、正确类概率最高的路径。没有替代时保留原目标；报告实际替换数量。只检验这一套替代，不遍历候选寻找最好结果。

第 2–5 项交叉两档边界和两档 margin。每个模型 64 个共享 LP + 128 个单条 LP，正式共 **1728 个主 LP**。原目标合并组的 margin 0.1 另尝试同最优损失下尽量接近 RANK query 的解，减少任意极端解影响；这些二次求解不另计主 LP。

每个 LP 单独保存：结果、候选 query、对偶权重、目标名称、最高权重约束和原始特征几何。最高权重约束只是诊断线索，不是最小冲突集。

## 三种结果的含义

- `verified_feasible`：在参数框内找到解，独立重算所有约束，最大违反量不超过 1e-6。
- `verified_infeasible_within_box`：独立校验的对偶下界大于 1e-6，表明该框内不可能把这些固定约束的 hinge 全降到零。
- `unresolved`：没有上述证据，不能判断容量。包括无有效证据的超时。

对于约束 C delta <= b，对偶非负权重 lambda 每条录音总和不超过 1/n。有限框半径 R 下，一个有效的平均 hinge 下界为：

```
-b^T lambda - R * ||C^T lambda||_1
```

实现还减去浮点误差 allowance。这是有数值校验的证据，不是精确有理数证明。几何由 float32 模型提取，LP 用 float64。若实际 float32 greedy 不遵循一个已判可行的目标路径，报告 warnings，不隐瞒误差。

## 完整 TRAIN 回放

每个模型回放 SOURCE、RANK、LP_radius_0.1、LP_radius_1，共 **36 次**。两种 LP 都使用原始合并组、margin 0.1 的四步解，不挑最好的一种。如果某步没有有限候选，则明确记为 skipped。

输出实际 greedy F1/Accuracy/NLL、目标路径遵循率、纠错/保留计数，以及完整 TRAIN 的：

```
global_objective = 所有 eligible 录音的平均四步 hinge
                   + 0.02 * 所有 TRAIN 录音的平均四步 KL
```

这是统一按整个数据集归一化的比较，不能直接和旧训练日志里各 batch 归一化后再平均的 loss 混用。子集 LP 本身不含 KL，因此“子集可行”不等于“完整正则化目标优化失败”。SOURCE/RANK 的完整 TRAIN 计数与 hinge 会核对 Round 7 记录，发生不一致就停止。

## GPU 上运行

把 `hw4-round8-query-constraints-code.zip` 上传到服务器的 `hw4-speech-lab` 根目录。这是增量包，需要之前 Round 4/5/7 的代码、模型、bank 和 Round 4 `fold_cache`（不能只上传总结报告）。

```bash
cd /sfs/weka/scratch/wsn4bd/deep_learning_hws/hw4-speech-lab
unzip -o hw4-round8-query-constraints-code.zip
sha256sum -c experiments/query_constraints_round8/release_sha256.txt

export HW4_R8_PYTHON="$(command -v python)"
unset PYTHONNOUSERSITE
export PYTHONPATH="/home/wsn4bd/.local/lib/python3.13/site-packages${PYTHONPATH:+:$PYTHONPATH}"
"$HW4_R8_PYTHON" -c "import sys, torch, scipy; print(sys.executable); print('Torch:', torch.__version__, 'CUDA:', torch.cuda.is_available()); print('SciPy:', scipy.__version__)"

export HW4_R8_SOURCE=runs/round7_greedy_alignment_v1
export HW4_R8_PARENT=runs/round5_controlled_rl_v1
export HW4_R8_ROUND4=runs/round4_cross_actor_v1
export HW4_R8_RUNS=runs/round8_query_constraints_v1
export HW4_R8_DEVICE=cuda
export HW4_R8_MINUTES=120

bash scripts/run_round8_query_constraints.sh preflight
bash scripts/run_round8_query_constraints.sh smoke
```

上面的 PYTHONPATH 是你之前的 Python 3.13 用户包路径，仅适用于当前这个环境；应显示 Torch `2.15.0+cu132`、CUDA True。不要为了本轮更换 Torch 版本。只有缺 SciPy 时，才用同一个解释器运行 `"$HW4_R8_PYTHON" -m pip install --user scipy`，随后重新检查环境。

preflight 应显示 PASS、9 个源模型、1728 个主 LP。smoke 默认依赖此前三个 smoke 目录：`runs/round7_greedy_alignment_smoke`、`runs/round5_controlled_rl_smoke`、`runs/round4_cross_actor_smoke`。若当时改过名称，用 `HW4_R8_SMOKE_SOURCE`、`HW4_R8_SMOKE_PARENT`、`HW4_R8_SMOKE_ROUND4` 指向相应目录，不能拿 full 目录冒充 smoke。

smoke 应为 complete true、240/240 LP、12/12 TRAIN replay，warnings 为空。LP 有不可行结论是有效诊断结果，不是程序失败；smoke 的性能不能当成研究结果。如果 smoke 缺旧缓存，不要清空旧 full 结果，先修正目录。

检查通过后：

```bash
bash scripts/run_round8_query_constraints.sh run
bash scripts/run_round8_query_constraints.sh summarize
cat runs/round8_query_constraints_v1/summary/status.json
cat runs/round8_query_constraints_v1/summary/RUN_REPORT.md
```

正式完成状态应为 geometry 9/9、LP 1728/1728、TRAIN replay 36/36、smoke false、missing 空。**complete true 只说明所有任务已尝试，不说明所有问题都成功求解。** 还要看 unresolved、skipped、warnings。

特征提取和 TRAIN 回放用 GPU，线性规划在 CPU 上求解；中间 GPU 利用率低是正常的。每个主 LP 最多 8 秒，少数再做 8 秒二次求解。120 分钟是软退出预算，不保证全部完成；单次求解/回放会在安全边界后退出。日志会说明如何继续。

断线或到时后，重新获得分配的 GPU，恢复上述环境变量，直接重跑同一条 `run`。已写完的几何、LP 和回放按哈希跳过；不要删除结果目录，不要同时开两个相同目录的 run。修改代码、数据或协议会拒绝混用旧输出。

可选分阶段执行 `extract`（几何）、`solve`（含尚未完成的几何及 LP），最后 `run` 完成回放。默认一条 `run` 已包含全部阶段。

打包：

```bash
bash scripts/run_round8_query_constraints.sh package
```

下载终端 `DOWNLOAD .../hw4-round8-query-constraints-results-时间.zip` 指向的文件。包中包含几何、数值证据和诊断预测，不包含原音频或大型模型。未完成也需发来排查时，用 `package --allow-partial`，不能把它称为完整结果。

## 跑完怎么决定下一步

| 观察 | 支持的解释 | 下一步 |
|---|---|---|
| 单条都可行，共享合并不可行 | 指定路径在共享 query 和当前参数框下互相冲突 | 才考虑输入条件化 query；先保持其它模块冻结 |
| 两组各自可行，合并不可行 | 保留与纠错之间存在共享约束冲突 | 考虑保护原正确预测或多正确路径目标 |
| 原目标不可行，预设替代目标可行 | 目标路径选择有影响 | 研究允许多条正确路径的目标，而非只模仿一条 |
| 小框不可行，大框可行 | 参数区域限制影响结论 | 检查更新幅度和 KL 代价，不能直接归咎容量 |
| 大 margin 不可行，小 margin 可行 | margin 要求影响结论 | 才值得研究 margin，而不是盲目加训练轮数 |
| 找到更低完整 TRAIN 正则化目标，RANK 未达到 | 同一模型族存在未达到的更好训练点 | 才优先检查优化强度/收敛 |
| 大量 unresolved | 本轮尚不能定位 | 先检查求解时限和数值，不新增 RL 变体 |

这些原因可以同时存在，表格不是互斥的病因分类。即使全部约束可行，也不能推断新演员上会变好；即使指定路径不可行，也不代表不存在其它可正确分类的路径。若本轮仍无清楚证据，停止扩大实验，把限制如实写进报告，比继续换奖励更有价值。

子集结论有方向性：一个子集已证明冲突，则包含它的完整固定目标集合在同一参数框内也无法全部满足；子集可行却不能推出完整集合可行。本轮单条测试只覆盖 radius 1、margin 0.1，不会把它冒充其它边界/margin 下的单条结果。

## 本地工程验证

发布包附 `verification/validation.json` 和日志：8 项测试，包括可行/冲突/边界/超时/对偶校验、完整 synthetic 流程、证据重算、TRAIN-only、禁止 optimizer/backward、原 checkpoint 不变及续跑校验。另经实际 shell smoke 和打包校验。

本地使用 CPU/PyTorch 2.8 的 synthetic 数据，只证明工程流程；未在你的 A100 或真实 TRAIN 特征上运行 Round 8，不能预告实验结论。
