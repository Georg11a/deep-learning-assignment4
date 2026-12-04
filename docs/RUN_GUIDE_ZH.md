# 从零到完成：运行指南

## 0. 先认识三个产物

- 实验代码：`speechlab/`、配置和 shell 脚本。
- 运行报告：`speechlab.summarize` 根据真实预测输出 CSV、图和 `RUN_REPORT.md`。
- 作业 report：3–5 页英文稿；必须把全量结果填进去，并由你解释结果。生成脚本不能代替你的判断。

本次交付带真实 36 条录音 smoke 验证记录。正式 train/val/test 是 5,235/732/1,475 条，三种子；两者严格放在不同 cache/runs 目录。

## 1. Mac 本地：检查和演示

以下终端命令在项目根目录执行。当前机器路径：

```bash
cd /Users/georgia/Documents/ChatGPT/coursework/hw4-speech-lab
source .venv/bin/activate
export HW4_AUDIO=/Users/georgia/Downloads/deep-learning-assignment2/data/crema
export HF_HOME="$PWD/cache/huggingface"
export NUMBA_CACHE_DIR="$PWD/cache/numba"
export MPLCONFIGDIR="$PWD/cache/matplotlib"
python -m unittest discover -s tests -v
streamlit run app.py
```

本次已在这个目录建好本地 venv 并缓存 WavLM。收到压缩包、换机器或没有 venv 时先：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export HF_HOME="$PWD/cache/huggingface"
python scripts/download_model.py
```

推荐 Python 3.11。本机代码也测试过 Python 3.9，但不建议新建环境继续使用系统 Python。不要复制 Mac 的 venv 到 Linux。

重新从头跑 smoke：确保 `cache/smoke` 和 `runs/smoke` 尚不存在，或把旧目录改名保留。然后：

```bash
bash scripts/pipeline.sh smoke
```

它选 train/val/test 各 2 位演员的 DFA 句子，共 36 条；每个模型监督训练 2 epoch，RL 1 epoch。检查代码能运行，不估计模型性能。

## 2. 上传到 UVA HPC

在 Mac 终端把 `<ID>` 换成你的 computing ID：

```bash
scp /Users/georgia/Documents/ChatGPT/coursework/hw4-speech-lab.zip <ID>@login.hpc.virginia.edu:/scratch/<ID>/
ssh <ID>@login.hpc.virginia.edu
```

远程终端：

```bash
cd /scratch/$USER
unzip hw4-speech-lab.zip
cd hw4-speech-lab
module spider miniforge
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -n hw4speech python=3.11 -y
conda activate hw4speech
python -m pip install -r requirements.txt
export HF_HOME="$PWD/cache/huggingface"
python scripts/download_model.py
```

这是文件和环境准备；提取特征、PCA、训练和全量评估通过 Slurm 运行。若环境安装被登录节点资源限额终止，在 Open OnDemand 的交互计算会话中完成安装。

音频可以从 Mac 传输：

```bash
# 这条在 Mac 上执行；目标目录 data 已随包存在
rsync -av /Users/georgia/Downloads/deep-learning-assignment2/data/crema/ <ID>@login.hpc.virginia.edu:/scratch/<ID>/hw4-speech-lab/data/crema/
```

或在远程运行 `python scripts/download_crema.py --workers 4`。不要只下载 CREMA-D 仓库普通 ZIP 中的 Git LFS 指针文件。

## 3. 设置本次作业环境

在 HPC 项目根目录：

```bash
export HW4_AUDIO="$PWD/data/crema"
export HW4_ACCOUNT='替换成你的分配账号'
export HW4_ENV=hw4speech
export HW4_GPU_PARTITION=gpu
export HW4_CPU_PARTITION=standard
export HW4_CACHE=cache/full
export HW4_RUNS=runs/full
export HW4_SEEDS='7 11 23'
export HW4_EVAL_SPLIT=val
mkdir -p logs
```

`HW4_ACCOUNT` 必须是你已经有权使用的 allocation。用 `sacctmgr show assoc user=$USER format=Account,Partition` 查看关联（若集群允许），或在自己的 allocation 信息页确认。分区以你的账号和现场 `sinfo` 为准。

作业脚本请求 1 GPU、4 CPU、32 GB RAM、4 小时上限。RAM 是主机内存，不是 GPU 显存。可按实际日志调整，不保证各阶段固定耗时。

## 4. 按顺序提交

先提交 smoke，并检查成功后再做全量：

```bash
bash slurm/submit.sh smoke
squeue -u "$USER"
```

日志在 `logs/hw4_speech_<jobid>.out`。成功应有 `Wrote reports/val_smoke`。完整 smoke 命令内部使用 `cache/smoke`/`runs/smoke`，不污染全量。

全量准备及主线可以使用成功依赖：

```bash
prep_job=$(bash slurm/submit.sh prepare)
main_job=$(HW4_DEPENDENCY="$prep_job" bash slurm/submit.sh main)
val_job=$(HW4_DEPENDENCY="$main_job" bash slurm/submit.sh evaluate)
summary_job=$(HW4_DEPENDENCY="$val_job" bash slurm/submit.sh summarize)
```

这里 `HW4_EVAL_SPLIT=val`，没有读取测试表现。prepare 完成时应有：

```text
cache/full/manifest.json
cache/full/pca.npz
cache/full/pca_info.json
cache/full/frames/*.npz
cache/full/evidence/*.npz
cache/full/evidence_audit.json
```

main 完成时，M1/M2/M3/M4 各 3 seeds，共 12 个 `run_info.json`。检查学习曲线、缺失负样本比例、NaN、best epoch 是否正常，再进入下一阶段。

消融和 RL 可以在主线检查后依次运行：

```bash
abl_job=$(bash slurm/submit.sh ablations)
rl_job=$(HW4_DEPENDENCY="$abl_job" bash slurm/submit.sh rl)
val_job=$(HW4_DEPENDENCY="$rl_job" bash slurm/submit.sh evaluate)
HW4_DEPENDENCY="$val_job" bash slurm/submit.sh summarize
```

RL 脚本会检查主线是否完成，再训练共享的 R0 初始化，之后分别从 R0 开始 R1/R2。不要把 R1 训练后的模型再接着训练成 R2，这样失去公平对照。

查看作业状态及资源：

```bash
squeue -u "$USER"
sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed,MaxRSS
tail -n 40 logs/hw4_speech_<jobid>.out
```

`COMPLETED` 且 ExitCode 为 `0:0` 才视为脚本成功；还要检查预期输出是否齐全。排队不等于出错。`DependencyNeverSatisfied` 通常表示上游作业失败。

## 5. 验证集上的优化

默认配置包含早停和 LR 调度。需要更系统的超参数探索时，在计算节点运行：

```bash
python scripts/tune.py --cache cache/full --config configs/M4_evidence.json --out runs/tuning
```

它搜索 4 个组合，只用 seed 7 的 validation macro-F1 选型。不要在登录节点直接跑。可用 `srun --account="$HW4_ACCOUNT" --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=02:00:00 --pty bash` 申请交互计算 shell，然后加载环境运行。

选出的配置在 `runs/tuning/selected_config.json`。若采用它，另起一个明确名字 `M4_tuned_s7/s11/s23` 重跑三种子；不要覆盖原 M4。报告搜索预算、选型指标，并给主要基线相近预算。也可以保留本版预设，不追加调参。

## 6. 冻结选型，再做 test

根据验证结果选应用模型，不预设必须选 M4 或 R2。举例，若最终选 M4 seed 7：

```bash
python scripts/freeze_selection.py \
  --runs runs/full \
  --checkpoint runs/full/M4_evidence_s7/best.pt \
  --reason '在验证集性能、诊断和推理成本之间选择；请替换成你的实际理由'
```

脚本记录选择时间、checkpoint hash 和 validation 指标。不要机械复制示例理由。

冻结后重提取测试音量条件，再评估所有已声明配置：

```bash
export HW4_EVAL_SPLIT=test
gain_job=$(bash slurm/submit.sh gain)
eval_job=$(HW4_DEPENDENCY="$gain_job" bash slurm/submit.sh evaluate)
HW4_DEPENDENCY="$eval_job" bash slurm/submit.sh summarize
```

gain 对同一 WAV 的 0/-6/+6 dB 重新计算 SSL 和 HW3 特征，不施加 clipping。若没有这些文件，evaluation 的 gain 字段为 null，不能填成 0。

## 7. 收集成果

主结果位于 `reports/test_full/`：

- `aggregate.csv`：每个配置的三种子均值和标准差。
- `per_run.csv`：每个种子的原始结果。
- `paired_actor_intervals.json`：相对 B 的演员配对 bootstrap 区间。
- `macro_f1.png`、`*_confusion.png`：报告用图。
- `RUN_REPORT.md`：事实性运行汇总。

每个 `runs/full/<model>_s<seed>/eval_test/` 还有 `evaluation.json`、`predictions.npz` 和 `cases.csv`。`evaluation.json` 中含弱证据对齐、slot 替换、匹配录音对和 gain 指标。

从 Mac 取回结果：

```bash
rsync -av <ID>@login.hpc.virginia.edu:/scratch/<ID>/hw4-speech-lab/reports/ /Users/georgia/Documents/ChatGPT/coursework/hw4-speech-lab/reports/
rsync -av <ID>@login.hpc.virginia.edu:/scratch/<ID>/hw4-speech-lab/runs/full/ /Users/georgia/Documents/ChatGPT/coursework/hw4-speech-lab/runs/full/
rsync -av <ID>@login.hpc.virginia.edu:/scratch/<ID>/hw4-speech-lab/cache/full/ /Users/georgia/Documents/ChatGPT/coursework/hw4-speech-lab/cache/full/
```

上面 cache 包含所有原始特征，方便继续分析但文件较大。仅做上传推理至少需要匹配的 `manifest.json`、`pca.npz`、`pca_info.json`，以及本地能取得同 revision 的 WavLM 权重。显示数据集弱证据还需要对应 evidence 文件。

## 8. 完成应用、report 与视频

本机启动 `streamlit run app.py`。模型列表自动查找 `runs/full/*/best.pt`；只有 smoke 时会明确提示。应用支持上传/录音/数据集例子、HW3 B/C 比较、gain、概率和 slot 时间热图。部署选择记录仍由你保存，列表不是自动按测试分数排序。

正式报告：见 REPORT_GUIDE_ZH.md。运行 `python scripts/build_report.py --summary reports/test_full --out reports/REPORT_RESULTS_DRAFT.pdf` 生成含真实表格的 5 页草稿；另需安装 `pip install reportlab`，或者在已提供 reportlab 的环境里运行。输出仍有人工分析待填项，不会自动替你声称方法有效。

提交前完成：新环境按 README 安装、上传一条未缓存音频跑通、非法输入有错误提示、模型文件下载说明可用、3–5 页 report 无待填项、4–5 分钟视频完整、AI 说明及实际时长填写。

## 9. 常见故障

| 现象 | 处理 |
|---|---|
| 无法找到模型 / offline 模式失败 | 在同一 HF_HOME 下执行 download_model.py；不要在计算节点临时依赖外网 |
| module miniforge 不存在 | module spider miniforge，改成当前可用版本；同步改 job.sbatch |
| CUDA=False | 检查是否处于 GPU 作业、torch 是否为 CUDA 构建、驱动是否兼容；不要继续把 CPU 跑数称为 GPU |
| 训练目录已存在但不完整 | 保留并改名该 run 目录，重新运行这一模型；不支持训练优化器断点恢复 |
| 提取中断 | 原参数同 out 重跑；按音频 hash 复用完整单文件缓存 |
| PCA 已有但投影不完整 | 保留整个失败 cache 的审计记录；新建 cache 或根据 raw 缓存重新构建 PCA/frames，不能混用不同 PCA |
| 某一类 recall=0 | 先看是否小样本 smoke、类别覆盖、训练曲线；不是程序自动判定为成功模型 |
| RL reward 不变 | 查看 zero_variance_groups、KL 和 R0_hard；如实报告，不修改 test 来调参 |
| gain 结果为 null | 先跑 gain 阶段；null 表示未计算，不是鲁棒性完美 |
| Numba cache 权限错误 | export NUMBA_CACHE_DIR="$PWD/cache/numba" |

## 10. 官方运行参考

校外 SSH 需要 UVA 网络/VPN；Open OnDemand 是另一入口。计算任务运行在计算节点，登录节点用于准备和提交。[UVA 连接说明](https://learning.rc.virginia.edu/notes/hpc-intro/connecting_to_the_system/connecting_logging_on/)

用 `module spider miniforge` 查看现场版本。[UVA Miniforge 文档](https://staging.rc.virginia.edu/userinfo/hpc/software/miniforge/)

GPU partition 要请求 GPU；账号、分区以你的 allocation 为准。[UVA GPU 说明](https://learning.rc.virginia.edu/notes/multigpu-inference/uva-gpus/)

本交付没有登录你的 HPC，也没有替你提交收费计算作业。Slurm 文件经过 shell 语法检查，实际账号/CUDA/集群环境须通过 smoke 作业验证。
