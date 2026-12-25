# 单卡训练和恢复

在项目目录用 WSL2 Ubuntu 24.04 的 Bash 执行。如从 Windows 进入，先运行 `wsl.exe -d Ubuntu-24.04`。下文假设模型已在 `~/models/Qwen3-1.7B`，独立 Python 环境为 `.repro/train`，详见 [环境](environment.md)。必须有支持 BF16 的 CUDA 卡，本配置启动前检查至少 12 GiB 可用。训练限定本地文件，全部输出写入新目录。推理和训练均采用同一套动作菜单。

## 本机预检

2026-12-23，RTX 5090 Laptop GPU，单步 8 个最长的训练动作，最多 172 个上下文 token。1,605,632 个可训练参数，梯度范数 0.8614，权重变化 L2 为 0.04972。含首次运算预热，单步 3.665 秒，1,376 个提示 token，375.4 token/s。该吞吐计入前向处理的非填充上下文，不代表自由文本生成速度。峰值显存分配 6.663 GiB，保留 7.098 GiB。另一个按轮测试批次产生 16 条轨迹、68 个动作，4 组均为终局同分，局部过程信号触发了 2 次优化，峰值分配 8.56 GiB。烟测后丢弃权重。预计完整单卡实验 10–30 分钟，本机不计电费，无接口或租机费用。

## 固定配置

- 训练集 96 题。按题筛选的规则教师覆盖 448 个动作。随机种子 20261223，BF16 基座，LoRA 注入 q_proj 和 v_proj，秩 8，alpha 16，dropout 0。显式冻结其余参数。右侧填充，最长 512 token，溢出直接报错。
- SFT 一轮，每批 16 个动作，微批至多 12，AdamW 学习率 6e-5。每步用最后一个上下文隐状态，取原 LM head 的 A–H 八行做合法动作内归一化。用户、环境返回及填充均不作目标，作答也被编码为一个候选字母。首条对齐示例见 `sft/alignment.json`。
- 每个强化学习分支重新加载相同的 SFT 权重及种子。每批 4 题，每题独立采样 4 条，温度 1.35，各跑一轮。每个有优势信号的批次做两次更新，AdamW 学习率 8e-6，梯度范数上限 1，裁剪 0.2。对合法动作计算当前分布相对冻结 SFT 的精确 KL，权重 0.02。相同状态共享前向，每个样本仍独立抽取并参与损失。评测用贪心选择。
- 每题至多 6 次工具和 1 个终止动作，追问至多一次。三个分支依次为终局、奖励相加、按轮近似。按轮折扣 0.9，局部系数 0.25。固定配置见 `train_lab.py` 和每次输出的 `config.json`。

## 已用的预检命令与正式运行入口

```bash
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
p=.repro/train/bin/python
"$p" -B -u smoke_lab.py runs/smoke-01
"$p" -B -u train_lab.py fit runs/probe-01 --smoke
"$p" -B -u train_lab.py fit runs/qwen-01
for split in dev test
do
  "$p" -B -u train_lab.py predict runs/qwen-01 runs/qwen-01/"$split" --split "$split"
done
```

## 中断后按阶段恢复

以下是备用命令。将第二个路径指向原实验，第一处输出使用未占用的新名字。只复用已通过保存、回读并写出 done.json 的完整阶段。中途停止的阶段按相同种子重跑，无批次级优化器续存。配置与训练集指纹必须匹配。如只需重新评测，直接给 predict 第二个路径换名。

```bash
p=.repro/train/bin/python
"$p" -B -u train_lab.py fit runs/resumed-01 --resume runs/qwen-01
"$p" -B -u train_lab.py predict runs/resumed-01 runs/resumed-01/test --split test
```
