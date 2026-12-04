# Round 3：冻结模型，只改变推理选帧

本轮不训练、不用 optimizer、不改变部署模型，也不读取 test 音频或特征。目标是区分：在相同权重下，推理时带不带选帧噪声，究竟能造成多大的变化。

## 已固定的方案

- 父模型：上传并已核对的 Round 2 第 30 个 epoch 的 `final.pt`，4 组 × 3 个训练 seed，共 12 个。无需 `last.pt`。
- 三个学习选帧组：Gumbel 噪声幅度 `[0, 0.1, 0.3, 1.0]`。0 是 greedy，1 是原训练噪声。
- 每个非零噪声条件运行 20 次独立单轨迹推理，采样 seed 1001–1020；greedy 运行一次。
- 均匀选帧组保持原来的确定性规则，不人为给它添加噪声。
- 共 `9 × (1 + 3 × 20) + 3 = 552` 次完整验证集推理，每次 732 条录音。
- **主要比较**：同一个 L_MORE checkpoint 的噪声 1 与 greedy；其他模型和低噪声作为次要诊断，避免看完再挑最漂亮的主结果。
- 统计每次独立推理的 F1/NLL 再求均值，不做概率集成、不挑最好的随机次数。
- 相同采样 seed、相同 batch 顺序使不同噪声条件尽可能配对。训练 seed 与采样 seed 分开报告。

直接做 inference 完全可行，之前报告的本来就是 greedy inference。`forward(training=True)` 在复用的函数中只表示调用 Gumbel 硬选帧分支；本轮始终 `model.eval()`、`torch.inference_mode()`，参数禁止求梯度，没有 loss.backward 或 optimizer。

## 上传和运行

把 `hw4-round3-inference-code.zip` 上传到原 GPU 项目目录，沿用 Round 2 Python 环境。不要升级或重装依赖。

```bash
cd /sfs/weka/scratch/wsn4bd/deep_learning_hws/hw4-speech-lab
unzip -o hw4-round3-inference-code.zip
sha256sum -c experiments/inference_round3/release_sha256.txt

export HW4_R3_PYTHON="$(command -v python)"
export HW4_R3_SOURCE=runs/round2_selector_v1
export HW4_R3_CACHE=cache/full
export HW4_R3_RUNS=runs/round3_inference_v1
export HW4_R3_DEVICE=cuda
export HW4_R3_MINUTES=150

bash scripts/run_round3_inference.sh preflight
bash scripts/run_round3_inference.sh smoke
```

完整 preflight 预期 732 val、9 val actors、64 train actors、expected_evaluations 552。smoke 是 seed 23、48 条验证录音、4 组、三档噪声，每个非零噪声重复 3 次，预期 22/22。smoke 只验证工程流程。

通过后正式运行：

```bash
bash scripts/run_round3_inference.sh run
```

每个 checkpoint 的第一步都先重放 greedy，并与第二轮保存的 `val_final` 比较：动作、预测类别要求一致，概率允许微小数值误差。如果不一致，脚本会停止；保留报错，不要跳过检查。只加载验证特征，不需要抽取 WavLM 或重新训练。

150 分钟是推理循环的时间预算，不是实测耗时；它在一个完整评估结束后检查，且不包含预检查和最后汇总。运行中显示已完成数量与粗略 ETA。GPU 版本、CPU/IO 速度会影响实际耗时。剩余 4 小时足够先启动这项有预算上限的诊断，但本地不能保证集群实测速度。

## 断线与剩余时间

每次完整评估都会原子保存预测和元数据。恢复相同环境和上面的变量后，重跑相同 `run` 命令即可跳过已完成的评估。中途中断最多重做一遍 732 条录音的推理。

超过预算后会保留已完成项，汇总显示 incomplete。可再次运行继续；若 GPU 即将到期，先打包已有结果：

```bash
bash scripts/run_round3_inference.sh package --allow-partial
```

已有集群 allocation 内直接运行即可。浏览器断线和 allocation 到期不同：前者进程可能仍在，后者会被终止。再次启动前先确认没有同一个任务仍在运行；脚本也用文件锁阻止同时写入。

## 完成后下载

```bash
cat runs/round3_inference_v1/summary/status.json
cat runs/round3_inference_v1/summary/RUN_REPORT.md
bash scripts/run_round3_inference.sh package
```

完整运行应为 `completed: 552`、`complete: true`、`smoke: false`、`no_training: true`、`test_evaluated: false`。下载终端 `DOWNLOAD` 后的 `hw4-round3-inference-results-……UTC.zip`。

主要文件：

- `summary/aggregate.csv`：每个模型与噪声幅度的 F1、NLL、预测翻转率；分别列出训练 seed SD 和采样 SD。
- `summary/per_seed.csv`、`per_draw.csv`：检查是不是一个 seed 或少数幸运采样撑起均值。
- `summary/per_actor.csv`、`actor_aggregate.csv`：每位演员的表现。
- `summary/paired_actor.csv`：与同一模型 greedy、与均匀训练基线的演员等权 Accuracy 差异、区间、改善/退步演员数。
- `greedy_replay.json`：原 checkpoint 的重放检查。
- `summary/inference_diagnosis.png`：噪声曲线与演员热图。

## 如何解读

1. 如果 L_MORE 的原噪声推理比自身 greedy 明显好，支持固定权重下存在推理方式不匹配的贡献。
2. 如果原噪声推理没有更好，弱化“仅改推理就能补回性能”的解释；训练时噪声仍可能通过优化和正则影响最终模型。
3. 如果 L_ALIGN/L_COVER 加噪声后下降，说明它们依赖已适配的确定性选帧，不能据此直接推出找到了情绪证据。
4. 同时看 F1 和平均 NLL：训练的概率目标与分类 F1 并不等价。
5. 多个噪声幅度是探索性诊断，未作多重比较校正，不把挑出的最高均值当作独立验证。

## 跨演员的价值和边界

原数据已经是说话人不重叠划分：64 位训练演员、9 位验证演员。我们关心情绪识别能否迁移到没参与训练的人，而不只是记住熟悉声线。

本轮按这 9 位演员分别统计：哪些人改善、哪些人下降、最低演员表现、演员等权平均和差异区间。Bootstrap 的独立单位是演员；20 次采样和三个训练 seed 不能冒充更多独立演员。区间是 Accuracy 的区间，条件于这组已训练模型，不包含完整的模型重训练不确定性。

这仍然是反复使用过的验证集，不能声称对新的独立人群得到确认。更强的后续研究需要预先固定的说话人分组外层评估、在内层选择设置，并在每个训练折重新拟合 PCA 和训练模型；不能简单打乱录音后做随机切分，也不能用已经查看的旧 test 反复调参。这项更大实验不混进本轮机制诊断。

## 本地检查

单元检查覆盖采样复现、原噪声分支等价、模型无梯度/无参数更新、覆盖约束、断点恢复与完整运行一致、损坏结果拒绝、按独立推理指标汇总而不做概率集成。另做真实语音 CPU smoke。正式 GPU 结果以你的集群运行输出为准。
