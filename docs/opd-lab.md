## 开始前核对两套 Python 和两份模型

### 从 PowerShell 进到 WSL

先切换到 `agentic-search-rl` 文件夹。这里沿用原有的学生训练环境，第一次换机请先看原手册第 05、09、10、12 节。数据应放在 `runs/sciq-ready` 和 `runs/sciq-strict`。请保留 `runs/sciq-02` 里的两份适配器和三套预测，脚本会检查来源。

```powershell
wsl.exe -d Ubuntu-24.04
```

接下来的命令在 Ubuntu 里输入。复制时保留引号，别把 PowerShell 的盘符写进 Linux 路径。

```bash
pwd  # 确认当前目录是 agentic-search-rl
P=.repro/train/bin/python
T=$HOME/.local/share/aiops-01/qwen35/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=3
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
for p in "$P" "$T"; do
  "$p" -c 'import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.is_available())'
done
ls ~/models/Qwen3-1.7B ~/models/Qwen3.5-4B
```

### 为什么要单开一个教师进程

学生沿用 Transformers 4.57.1、PEFT 0.17.1 和 veRL 0.6.0。教师需要能加载 Qwen3.5 文本主干的环境，本机复用了已有的 Transformers 5.5.4，两边 PyTorch 都是 2.7.1+cu128。教师环境目录名含 aiops-01，只复用解释器，训练代码、学生模型和样本都在项目 02。

换机时可新建独立环境，按学生环境相同的 CUDA 版本装好 PyTorch，再安装教师依赖，修改 `opd.json` 的 `teacher_python` 和 `teacher` 两个本地路径。两次检查都应显示 True。训练期间保持电脑唤醒，先关闭占用显存的其他模型。

---

## 先跑 64 题预检和 48 题小实验

### 第一步，排除动作对不齐

继续使用上一节的 Ubuntu 窗口。所有命令写到自己的新目录，避免覆盖交付记录。下面先选择还没用过的目录名。后面各节都沿用变量 R 和 P。

```bash
R=runs/my-opd-01
"$P" -Bu opd_train.py probe "$R/opd-probe"
cat "$R/opd-probe/done.json"
"$P" -Bu opd_train.py smoke "$R/opd-smoke"
cat "$R/opd-smoke/done.json"
head -1 "$R/opd-smoke/actions.jsonl"
```

**预检口径。** 取同一随机顺序的前 64 道训练题，均为未读取的初始状态。暂时屏蔽 E 时，SFT 学生答对 55 题，教师答对 59 题。恢复 E 后，按最大概率选择，学生有 8 题想读取，教师为 0。两者给 E 的平均概率分别为 11.69% 和 1.93%。这个结果支持试用教师的答题分布，也提示它可能不擅长示范检索。

**小实验口径。** 学生抽样处理 48 题，先后访问 48、6、1 个状态，共有 55 个决策、7 次读取和 2 次参数更新。LoRA 参数变化的 L2 范数约 0.01097。教师看到了学生真实访问的读后状态。小实验的整卡占用字段受 WSL 统计口径影响，正式日志已换用 nvidia-smi，对照以前后两个进程各自分配峰值为准。

### 第二步，判断程序有没有真的学习

`actions.jsonl` 的第一条记录包含 `code`、`allowed`、`student_p`、`teacher_p` 及损失。核对两侧概率各自加总为 1。只有上一轮抽到 E 的题才应有后续动作。一批里前向计算可以分块完成，但中途不会改权重。

> 预检和预跑都使用训练题，不代表泛化效果。正式 OPD 从原 SFT 重新开始。预跑权重不会被拼接到正式训练里。

---

## 走读源码，盯住三个容易写错的地方

### 先找谁生成输入

`sciq_train.Reader.states` 复用学生分词器，把每段结果限制在 88 个 token。`sciq_policy.observe` 只保留题干、选项和候选正文。`view` 根据当前深度拼出已经读过的段落，结果列表仅仅是候选。程序可以提前构造后续状态，但只有实际抽到 E 后才把相应状态交给模型。

`opd_teacher.payload` 只把可见文字和菜单送给本机教师进程。进程使用自己的聊天模板，双方都关闭思考输出，系统指令相同。分别检查 A 至 E 能否各自编码成一个 token，按字母重新对应。两份记录里字母恰好都是 32 至 36，代码仍会分别读取。教师返回状态摘要值，若顺序对不上就中止。

### 再看概率从哪一个 token 取

`qwen_lab.Qwen.logprobs` 用每行最后一个有效输入位置的隐藏向量去预测下一动作。短行的填充位被屏蔽，动作本身不进入这一步输入。学生用原 LM 输出层中候选字母对应的行。教师在 `opd_teacher.worker` 做同样的投影，按各自的分词长度取末位。

原学生动作头支持 A 至 H。SciQ 只开放 A 至 E，额度用完后再关闭 E。双方各自在合法集合上做一次 log-softmax。非法位置填入有限极小值，指数下溢为零，避免直接算负无穷减负无穷。

### 最后沿着梯度走一遍

`online_batch` 用同一份学生前向结果做两件事。第一份截断梯度后传给 `torch.multinomial`，决定后续访问。第二份传给 `reverse_kl`，保留学生概率和学生对数概率两条梯度。每块损失按深度加权反传，全部轨迹结束后才把累计梯度除以总权重，裁剪范数至 1，执行一次 AdamW。

> 读懂这三处，就能回答为什么没有回传教师梯度、为什么没有用正确答案监督、为什么工具输出很长也不会多算几十个训练动作。

---

## 复跑收费对照、在线蒸馏和加权版本

先确认预跑有 `done.json`。以下命令串行执行，两个 OPD 分支从同一份 SFT 重新加载。原收费组的权重和预测已保存，不必重训。若要单独重训收费组，给 `sciq_cost.py` 指定另一个新目录并加 `--cost 0.08`。

```bash
"$P" -Bu sciq_cost.py "$R/cost-smoke" --smoke
"$P" -Bu sciq_cost.py "$R/cost-zero"
"$P" -Bu opd_train.py opd "$R/opd-full"
"$P" -Bu opd_train.py step "$R/opd-step"
"$P" -Bu sciq_audit.py runs/sciq-ready runs/sciq-02 --control "$R/cost-zero"
"$P" -Bu opd_eval.py "$R/opd-eval" --root "$R"
"$P" -Bu opd_report.py "$R/opd-eval" --root "$R" --save
```

### 配置表应该从哪一项读起

| 配置 | 本机值 | 影响 |
|---|---|---|
| 训练题数 | 1,024 | 原 2,048 题中按相同随机次序取前半 |
| 学生温度 | OPD 1.0，GRPO 1.35 | 前者直接抽归一化动作，后者增加组内探索 |
| 学习率 | 0.000005 | AdamW 不加权重衰减 |
| 整批与微批 | OPD 24 题、每块最多 6 个状态 | 控制前向激活峰值 |
| LoRA | 秩 8，缩放参数 16 | 只改 q_proj、v_proj 上的 1,605,632 个参数 |
| 普通与加权 | 1 / 1 / 1 和 1 / 2 / 2 | 读后状态稀少，提高这类样本的相对贡献 |

### 加权版到底做了什么

首步也可能是答案，第二步也可能再次检索。这里按**已经读了几次**区分决策阶段，避免根据刚抽中的动作倒推权重。2 倍是预先设定的启发式值，未根据测试结果调参。没有引入价值网络、未来回报估计或教师选路，也没有复现特定论文的全部算法。

---

## 原来的信用分配，具体改了哪里

### 先认清两条实验线

`credit_lab.estimate` 保留了三种估计。原目录任务里，终局奖励看答案、证据和能否合理弃答。过程项包括真正拿到证据、重复搜索和多余追问。SciQ 的 GRPO 单独用答对 +1、答错 −1 和实际读取成本，采用整条轨迹计分。OPD 不调用这三个优势估计器。

| 方案 | 先做什么 | 每步拿到什么 |
|---|---|---|
| grpo_terminal | 只标准化终局奖励 | 同一条轨迹每步相同 |
| grpo_sum | 把过程项与终局奖励相加再标准化 | 同样广播到全部动作 |
| grpo_turn | 终局标准化，另按共同前缀计算局部过程差 | 最后一步取终局优势，前面按 0.9 倍下一步优势加 0.25 倍局部值递推 |

### 前缀相同到底指什么

两条路径可能先查不同对象，随后看到文字相同的工具返回。旧分组依赖题号、轮次与当前状态。现在同时看从开始到当前的可见状态和本步之前的所有模型动作。分组不能看当前选项，否则恰好要比较的两种下一步决策会被拆开。训练和审计都显式传入历史动作。

**零方差。** 一道题下的四个终局奖励都相等时，终局优势为零。同前缀的过程奖励仍可能有差异。样本只有一条或局部分数完全相同，局部优势置零。短路径结束后不再参与深层比较，填充位置不会计成一次动作。

### 在自己的机器上验证

```bash
"$P" -B -m unittest -v test_credit_lab test_opd
"$P" -B audit_lab.py runs/qwen-01
```

原三组各 384 条轨迹，换成更严格的前缀键后仍通过重算。这里做的是旧轨迹一致性验证。没有重训原目录任务，也不能据此宣称新分组提升了正确率。

> 这是一种同前缀兄弟样本近似。没有从同一状态额外展开大量反事实采样，不能把局部奖励相关性解释为某个动作的因果贡献。

---

## 如何从原始记录复算训练和成绩

### 没有显卡也可以查哪几件事

在有本机实验目录的 Windows 上，从项目根目录打开 PowerShell。第一行指定原有虚拟环境。如果只拿到展示包，打开内附的汇总 JSON 与动作文件阅读，全量复算仍需要原工程的数据和逐题预测。

```powershell
$p = '.\.venv\Scripts\python.exe'
& $p -B -m unittest -q
& $p -B opd_report.py runs/opd-eval
Get-Content runs/opd-full/updates.jsonl -TotalCount 1
Get-Content runs/opd-step/done.json
```

`opd_report.py` 逐条核对状态访问顺序、合法菜单、概率之和、对数概率、反向 KL 和整批加权损失，再把逐题输出与原始题库的编号、答案和读取顺序匹配。最后重新生成统计值与已保存报告比较。若从零复跑，第一次需要 `--save`，以后的核验不要带这个参数。

### 有原分词器时，再验证模型到底看过什么

```bash
"$P" -B opd_check.py
"$P" -B sciq_audit.py runs/sciq-ready runs/sciq-02
"$P" -B sciq_audit.py runs/sciq-ready runs/sciq-02 --control runs/cost-zero
```

本机复核了 1,084 + 1,087 个学生输入及送入教师的可见状态，散列值都能由对应题的访问深度重建。收费和免费 GRPO 的 4,096 个题号顺序相同。第一次更新前，64 条轨迹的动作与旧对数概率一致。第一次更新改变策略后，两边自然会走上不同的路径。

### 中断时怎样接着跑

两个未完成的目录 `opd-interrupted`、`opd-interrupted-02` 仅保留排错现场。第一次 CUDA 错误与 Windows 进入待机时间相符，第二次具体原因未定。两次均不计入成绩。正式版用新目录从 SFT 起跑，每八批将适配器、优化器、采样随机状态和批次日志一起保存到 `progress.pt`。

```bash
"$P" -Bu opd_train.py opd runs/recovered --continue-from runs/my-interrupted
```

该命令是恢复模板。旧目录必须含有完整断点。若缺少断点，换新目录从 SFT 开始。正式两次完整训练均从头跑完。另取普通版第 40 批断点重跑最后 3 批，`runs/opd-resume-check` 的动作日志和最终适配器与完整训练逐字节一致。

