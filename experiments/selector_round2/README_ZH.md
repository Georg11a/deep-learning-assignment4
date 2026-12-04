# Round 2：延长训练对照＋选帧修正

先读 [Round 1 核对与决定](ROUND1_AUDIT_ZH.md)。本轮目标是区分训练预算、训练/评估选帧噪声差异、时间覆盖三种因素。所有新实验只用 train/val，不更新最终 M1，不跑 test。

## 1. 方案已经固定

| 组 | 父模型 | 新增的改变 |
|---|---|---|
| U_MORE | U_CE 第 10 轮 | 原规则继续训练 |
| L_MORE | L_CE 第 10 轮 | 原规则继续训练，Gumbel 噪声幅度保持 1 |
| L_ALIGN | 同一 L_CE 第 10 轮 | 噪声在追加 epoch 1–10 从 1 降至 0，之后保持 0 |
| L_COVER | 同一 L_CE 第 10 轮 | 同样降低噪声，并按四个时间区间依次选一帧 |

四组 × seed 7/11/23，共 12 个 run，各追加 20 epoch，到总 epoch 30。仍用 CE，batch 32；学习率和 AdamW 状态直接从第一轮继承，不重置优化器；tau 固定为 0.5。原父目录只读。没有新依赖。

主要指标是 **固定 epoch 30 的 val F1**；次要指标是 epoch 10–30 中最佳验证分数。最佳 checkpoint 可以仍是初始化，防止把继续训练后的退步隐藏掉。汇总会显示两者。

## 2. 上传并检查

把 `hw4-round2-selector-code.zip` 上传到原 GPU 项目文件夹，在 Terminal 执行：

```bash
cd /sfs/weka/scratch/wsn4bd/deep_learning_hws/hw4-speech-lab
unzip -o hw4-round2-selector-code.zip
sha256sum -c experiments/selector_round2/release_sha256.txt

export HW4_R2_PYTHON="$(command -v python)"
export HW4_R2_CACHE=cache/full
export HW4_R2_SOURCE=runs/round1_hard_v1
export HW4_R2_RUNS=runs/round2_selector_v1
export HW4_R2_DEVICE=cuda

python -c "import torch; print(torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available()"
bash scripts/run_round2_selector.sh preflight
```

沿用第一轮环境。你提供的正式日志记录的是 PyTorch 2.15.0；脚本要求继续训练时版本与父模型一致。不要为了这一轮重新升级/降级 PyTorch。

预期看到 train 5235、val 732、expected_runs 12、inherited_optimizer true、preflight PASS。

**必须在原 GPU 共享目录运行。** 下载给我的 round1 ZIP 没有 `last.pt`，但它仍留在原来的 `runs/round1_hard_v1/U_CE_s*/`、`L_CE_s*/` 中。新代码需要这 6 份 optimizer/RNG 断点。若报 Missing last.pt，先确认目录，不要把 best.pt 改名冒充 last.pt。

新包只增加 round2 文件，不覆盖 round1 代码、权重或原 `speechlab`。它会校验原代码、父模型和特征哈希；如果报不匹配，保留报错，不要绕过检查。

## 3. GPU smoke，然后正式训练

```bash
bash scripts/run_round2_selector.sh smoke
```

它使用 48 train/48 val、seed 23、四组各追加两轮，保存到 `runs/round2_selector_smoke`。期望 complete true、completed 4。smoke 的分数不是性能结论。正式 smoke 从 GPU 的父模型 epoch 10 开始，结束在 12；本地工程测试使用了 CPU smoke 父模型，因此本地结束 epoch 不同。

正式运行：

```bash
bash scripts/run_round2_selector.sh run
```

脚本自动依次训练 12 个 run，结束时汇总。不需要再次解压原 final-test 工具、重跑 prepare/gain 或 test。

如果希望关闭浏览器后继续，推荐从同一 Python 环境提交 Slurm：

```bash
export HW4_ACCOUNT='你原来使用的 allocation account'
export HW4_GPU_PARTITION=gpu
bash slurm/submit_round2_selector.sh run
```

账户与分区沿用你已有权限的配置。脚本申请 1 GPU、4 CPU、16 GB 主机内存、4 小时时限；这不是实测耗时。不要同时向同一输出目录提交两个训练任务。

```bash
squeue -u "$USER"
tail -n 30 logs/round2_selector_<jobid>.out
sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

## 4. 断线怎么接

恢复相同环境和以上 HW4_R2_* 变量后，重新运行同一条 run 命令，或重新提交 Slurm。每个追加 epoch 结束都会原子保存学生参数、优化器、CPU/CUDA RNG、历史和最佳状态。最多重做尚未保存的一个 epoch。

新目录中 `last.pt` 是 round2 恢复点；原 round1 的 `last.pt` 始终保留作为分叉来源。不要删除、移动或改名。配置或代码改变会拒绝继续，以免不同实验混在一起。

## 5. 日志怎么看

- `epoch`：累计训练轮次，正式应为 11–30。
- `additional_epoch`：本轮追加轮次 1–20。
- `noise_scale`：L_MORE 始终 1；L_ALIGN/L_COVER 第 11 轮为 1、第 20 轮降到 0、第 21–30 轮保持 0。
- `tau`：始终 0.5；它不是噪声幅度。
- `mean_quarters_covered`：L_COVER 的原生预测应为 4。
- `mean_unique_actions`：L_COVER 原生预测应为 4。
- `entropy_over_allowed_frames`：在各组自己的允许位置集合内归一化。L_COVER 候选集合不同，不能仅凭与 L_MORE 的熵数值差异推断更好。
- `mean_top1_top2_score_gap`：选择分数第一、第二名的平均差距；只作稳定性诊断，不代表证据正确。

## 6. 跑完看哪些结果

```bash
bash scripts/run_round2_selector.sh summarize
cat runs/round2_selector_v1/summary/status.json
cat runs/round2_selector_v1/summary/RUN_REPORT.md
```

预期完整 12/12、smoke false、test_evaluated false。主要产物：

- `summary/aggregate.csv`：各组三 seed 均值与 SD。
- `summary/per_seed.csv`：初始、固定末轮、最佳 checkpoint、均匀和随机覆盖对照。
- `summary/paired_final.csv`：固定末轮的配对差异及演员等权 Accuracy 区间，不是 F1 区间。
- `summary/round2_validation.png`：从 epoch 11 开始的曲线与固定末轮比较。
- 每个 run 的 `val_final` 是主结果；`val_best` 为补充；`val_initial` 是该组约束下、尚未追加训练的表现。
- 每个 run 的 `controls_final.json`、`controls_best.json`：改均匀选帧与 5 次随机选帧的对照。L_COVER 的随机位置按四个区间分别采样，其余组在全句采样。

按顺序比较：

1. U_MORE/L_MORE 相对各自初始值：多训练是否有帮助？
2. L_ALIGN − L_MORE：相同追加预算下，减少抽样噪声是否有帮助？
3. L_COVER − L_ALIGN：覆盖/顺序先验是否有帮助？
4. L_COVER 或 L_ALIGN − U_MORE：学习选帧是否终于比均匀规则更好？
5. 同一 checkpoint 的均匀/随机覆盖对照：提升来自学习位置还是覆盖规则本身？

不要用“best checkpoint 的最高分”替换预先规定的末轮主结果；若二者结论不同，要一起报告。不要只挑一个 seed，也不要重新用旧 test 调参。

若本轮学习选帧依旧没有稳定优于均匀规则，建议停止为 HW4 增加 RL 复杂度，报告这个负结果。继续研究并不是作业必须做到新方法胜出的要求。

## 7. 打包给我

```bash
bash scripts/run_round2_selector.sh package
```

下载终端 `DOWNLOAD` 后的 `hw4-round2-selector-results-……UTC.zip`。包含 best/final 权重、所有验证预测和对照、配置、来源哈希、曲线、日志与代码；不含音频、WavLM 或优化器 `last.pt`。原 GPU 中的 `last.pt` 不受影响。

如果出错需要诊断未完成的实验：

```bash
bash scripts/run_round2_selector.sh package --allow-partial
```

## 8. 本地验证范围

已检查噪声幅度为 1 时与原 round1 sampler 一致、噪声为 0 时硬训练前向与 greedy 推理一致且有选择器梯度、时间分区与 padding、继承 optimizer step、断点恢复逐参数一致，以及真实语音四组小规模 CPU 流程。本机没有 CUDA；GPU smoke 和正式追加训练需在集群执行。没有宣称 round2 已改善性能。
