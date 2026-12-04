# Round 6：冻结最终模型的采样诊断

目标：判断 Round 5 的 RL 是否改善了采样策略，却没有改善 greedy；或者采样与 greedy 都没有可靠收益。

本轮仅推理，不创建优化器、不反向传播、不更新或保存 checkpoint。只用 Round 4 的每折 INNER 演员，不运行 OUTER 或原 test，不修改部署模型。由于这些 INNER 数据此前用于选择模型，本轮属于探索性诊断，不是新独立验证。

## 比较什么

| 模型 | 固定权重 |
|---|---|
| BASE | Round 4 每折/seed 的 L_ALIGN/best.pt，即 Round 5 起点 |
| CE | Round 5 CE/final.pt，固定追加第 10 轮 |
| RL | Round 5 RL/final.pt，固定追加第 10 轮 |

3 折 × 3 个训练 seed × 3 模型 = 27 个固定模型。

每个模型运行：greedy 1 次，温度 0.1 的独立单轨迹采样 20 次，共 **567 次评估**。采样只决定帧位置，最终情绪类别始终使用分类 logits 的 argmax。

三模型使用相同的 draw seed（1001–1020）、batch=32、数据顺序和 sampler。它们配对的是随机数流，不要求动作相同。每次分别计算 Accuracy、Macro-F1、NLL 后汇总，不平均概率后集成分类。

不增加温度搜索，不根据结果挑选 checkpoint。27 个正式 checkpoint、Round 5 协议、207 份参考预测及依赖代码都绑定了已核对结果的哈希。

## 需要保留的服务器文件

- `runs/round4_cross_actor_v1`：协议、原 L_ALIGN/best.pt、各折 PCA/特征清单和 INNER 帧特征。
- `runs/round5_controlled_rl_v1`：完整正式结果，包括协议、完成状态、CE/RL final.pt、INNER final 预测、原 BASE 诊断预测。
- smoke 使用相应的 `runs/round4_cross_actor_smoke` 和 `runs/round5_controlled_rl_smoke`。

下载给助手的结果 ZIP 不包含原帧特征，不能只靠它运行本轮。沿用 Round 5 的 Python/PyTorch 环境，不要升级依赖。

## 上传、检查和 smoke

将 `hw4-round6-final-sampling-code.zip` 上传到 GPU 项目根目录，然后运行：

```bash
cd /sfs/weka/scratch/wsn4bd/deep_learning_hws/hw4-speech-lab
unzip -o hw4-round6-final-sampling-code.zip
sha256sum -c experiments/final_sampling_round6/release_sha256.txt

export HW4_R6_PYTHON="$(command -v python)"
export HW4_R6_SOURCE=runs/round5_controlled_rl_v1
export HW4_R6_ROUND4=runs/round4_cross_actor_v1
export HW4_R6_RUNS=runs/round6_final_sampling_v1
export HW4_R6_DEVICE=cuda
export HW4_R6_MINUTES=120

bash scripts/run_round6_final_sampling.sh preflight
```

正式检查应显示：

```json
{"preflight":"PASS","models":27,"evaluations":567,"smoke":false,"no_training":true}
```

随后：

```bash
bash scripts/run_round6_final_sampling.sh smoke
```

smoke 用已有的小型 Round 5 模型，不再训练。它运行 3 折 × seed23 × 3 模型 ×（greedy 1 次 + 采样 2 次）= **27 次评估**。正常完成为 `complete=true, completed=27, expected=27, smoke=true, no_training=true`。

如果旧 smoke 目录使用了不同名称，可以设置 `HW4_R6_SMOKE_SOURCE` 和 `HW4_R6_SMOKE_ROUND4` 为实际目录。不要把正式结果当作 smoke 来源。

## 正式运行

preflight 和 smoke 通过后：

```bash
bash scripts/run_round6_final_sampling.sh run
```

程序会检查：

1. 全部模型的 greedy 动作、类别与 Round 5 保存结果一致；概率误差容忍 1e-5。
2. BASE 的 20 次采样也复现 Round 5 初始诊断。
3. 每个输出对应正确的 INNER 录音、标签、演员及 checkpoint 哈希。
4. 输入 checkpoint 在运行结束时未变化。

因此 BASE 的 greedy/采样平均 F1 应大致复现 **59.05% / 54.55%**。这是 INNER 每折/seed 指标的等权均值；不要与上一轮 **60.34% 的 OUTER OOF F1** 直接作差。

如遇复现或哈希检查失败，保留日志排查环境/源文件；不要删除检查条件或修改期望哈希来强行运行。

## 时间限制和断线续跑

`HW4_R6_MINUTES=120` 是每次命令的工作预算，不是预计总耗时，也不会延长 GPU allocation。每个推理 pass 后检查停止条件；请留出一个 pass 及汇总的时间余量。

每次完整评估后保存预测与指标；断线或到时后，恢复目录、Python 环境和上述 exports，重复同一条 `run`。完成且哈希匹配的 pass 会跳过，未完整保存的 pass 会重算。已有文件损坏会报错，不会静默当成完成。输出锁禁止两个进程同时写同一目录。

SIGTERM/SIGUSR1 会请求完成当前 pass 后退出；如果集群直接杀死进程，仍可依赖已完成的 pass 继续。脚本不会解决交互会话或集群 allocation 本身的断开问题。

## 完成后看哪些文件

```bash
bash scripts/run_round6_final_sampling.sh summarize
cat runs/round6_final_sampling_v1/summary/status.json
cat runs/round6_final_sampling_v1/summary/RUN_REPORT.md
```

正式完成应为：

```json
{
  "complete": true,
  "completed": 567,
  "expected": 567,
  "smoke": false,
  "no_training": true,
  "outer_evaluated": false,
  "test_evaluated": false,
  "missing": []
}
```

主要产物：

- `RUN_REPORT.md` / `aggregate.csv`：三种模型各自 greedy 与采样的 Accuracy、Macro-F1、NLL；采样相对 greedy 的差距。
- `paired.csv`：RL−BASE、RL−CE、CE−BASE 的配对差值，分别报告 greedy 与采样。
- `paired_fold_seed.csv`：每折、每训练 seed 的差值，检查总体均值是否掩盖方向不同的变化。
- `per_draw.csv` / `per_fold_seed.csv`：每次独立评估和每个固定模型的指标、采样标准差、预测翻转及选帧变化率。
- `gap_change.csv`：采样方式下的方法差值减去 greedy 下的方法差值。

`paired_sampling_mcse` 是固定模型/数据下有限采样次数产生的 Monte Carlo 标准误，**不是新演员泛化的置信区间**。Greedy 的采样标准误为 0，只说明它确定性运行，不代表性能没有其他不确定性。

INNER 演员可能跨折重复，训练数据也有重叠。20 次采样不等于 20 个训练 seed，9 个折/seed 单元也不等于 9 次完全独立实验。不将 INNER 预测拼接成 OOF 或据此重新声称跨演员显著提升。

## 怎样解释

先比较 RL−BASE，再看 RL−CE，两个解码方式都要保留。

- **采样改善、greedy 不改善**：支持固定权重下两种解码的收益不一致，值得研究如何把采样策略的收益转成实际部署收益；不能据此宣称 greedy 性能提升。
- **采样和 greedy 都接近持平**：当前追加适配的观察收益有限，不能主要归咎于最后一步 greedy；奖励、可训练容量和优化方式仍是不同假设。
- **差距缩小但 greedy 下降**：不能写成采样改善。必须查看绝对指标，避免把退步造成的差距缩小当成成功。
- **Accuracy 与 F1 方向不同**：原奖励优化分类正确率，不直接优化 Macro-F1；如实同时报告。

本轮不会自动延长训练、换奖励或选择更有利的温度/模型。

## 打包发回

```bash
bash scripts/run_round6_final_sampling.sh package
```

下载命令打印的 `hw4-round6-final-sampling-results-<UTC时间>.zip`。包含所有逐次预测、汇总、协议、复现记录、代码和日志；不复制模型权重或帧特征。

时间到但尚未完成时，可以打包部分结果：

```bash
bash scripts/run_round6_final_sampling.sh package --allow-partial
```

保留服务器原结果，之后用同一条 `run` 续跑。部分包会明确标记未完成。

## 本地验证范围

`test_round6.py` 使用合成数据，覆盖 INNER 限制、全部参数冻结、禁止 optimizer/backward、部分运行与精确继续、原预测复现、配对汇总、checkpoint/结果篡改检测。另用实际 shell 入口验证 smoke 和打包。

这些是 CPU 工程验证，不是本轮真实语音结果，也不能代替你的 A100 smoke。
