# SciQ 训练与恢复

## 预检与冻结配置

沿用 [WSL 训练依赖及模型校验](environment.md)。基座为本机 Qwen3-1.7B，独立新建 LoRA，未载入旧合成实验适配器。单卡 RTX 5090 Laptop GPU，BF16，q_proj 与 v_proj，rank 8，alpha 16，1,605,632 个可训练参数。仅在本地执行，预估 10–30 分钟，训练全程无付费接口和云主机。

训练输入先构造各深度的 6,144 个可见状态，最长提示 322 token。预检取最深状态最长的 64 题做 74 个监督动作和 3 次更新，峰值分配 7.676 GiB。随后用 16 题每题四条采样，3 组有信号，2 次策略更新，峰值分配 6.926 GiB。两个阶段权重变化 L2 分别为 0.07020 和 0.01241。预检权重丢弃，正式训练重新初始化。

- 训练采样种子 20261223。SFT 一轮，学习率 3e-5，batch 32，微批 8，按长度分桶后打乱批次。只监督每步 1 个动作 token，提示、检索文本与 padding 不作目标。单条段落最多取前 88 个基座 token，输入总长上限 512，超限报错。
- 教师由训练题的真实基座预测和该题标注共同构造。先屏蔽检索字母 E，仅在 A–D 内重算概率。若闭卷答对且置信度至少 0.9，教直接作答。否则先看第 1 条。若看到第 1 条仍错、读第 2 条才转对，教再看一次。其余有命中时教只读 1 条。末步始终监督训练金标，这不代表所有教师回答都有文段支持。训练过程中看不到验证集和测试集的答案。
- GRPO 从上述 SFT 开始。按种子 20261224 随机取训练集中的 1,024 题，每批 16 题，每题采样 4 条，温度 1.35。答对 +1，答错 −1，读取一条额外扣 0.08。沿用合并奖励算法，对同题四个总分做标准化，广播给每步。无差异组置零。对有信号的批次执行两步更新，学习率 5e-6，clip 0.2，参考 SFT 的精确 KL 系数 0.02。这里没有再做逐轮近似或 OPD。
- 评测用贪心选择，固定检索和闭卷控制使用与自主策略相同的提示，强制在相应深度选择 A–D。每道题预计算同一状态的 logits 复用于控制组，未读段落不进入当前状态。工具调用数表示策略实际请求的段落数，不能用来直接推算批量评测耗时。

## WSL Bash 命令

下面记录首次完整训练路径。初评发现将零次与一次检索的提示放在同一批中会改变 BF16 推理的填充形状，换库后有一道 GRPO 闭卷选择发生改变。保留首次权重与所有原始输出，随后按已读段落数分批前向，重新推理三个评测条件。最终取 `runs/sciq-02` 的成绩，首次预览不计入结论。

已生成输入 `runs/sciq-ready` 后在项目内执行。每次输出目录必须是新名字。

```bash
set -e
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
p=.repro/train/bin/python
"$p" -B -u sciq_train.py fit runs/sciq-ready runs/sciq-smoke-01 --smoke
"$p" -B -u sciq_train.py fit runs/sciq-ready runs/sciq-01
for split in valid test
do
  "$p" -B -u sciq_train.py predict runs/sciq-ready runs/sciq-01 runs/sciq-01/"$split" --split "$split"
  "$p" -B -u sciq_eval.py runs/sciq-ready runs/sciq-01/"$split" --split "$split"
done
```

备用恢复命令以原目录为输入，新目录为输出。已完成阶段按 done.json 复用，未完成的阶段重新执行。不能用预检权重恢复正式训练。若只需推理，直接换一个新的预测目录。

```bash
.repro/train/bin/python -B sciq_train.py fit runs/sciq-ready runs/sciq-02 --resume runs/sciq-01
```

上面的阶段恢复命令已实际执行。完整三组预测命令见[运行手册](sciq-run.md)。在另一台机器从头训练时，直接创建新目录即可。
