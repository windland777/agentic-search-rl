# Agentic Search RL：多轮检索与在线策略蒸馏

[打开真实 OPD 轨迹](docs/opd.html) · [训练命令](docs/opd-lab.md) · [20 道面试追问](docs/opd-interview.md) · [简历四条](docs/opd-career.md)

把科学问答变成一个小型决策问题。每一步可以提交 A 至 D 中的一个答案，或者选 E 再读一段。第二阶段复用第一阶段的 Qwen3-1.7B LoRA SFT、环境和评测协议，冻结本机 Qwen3.5-4B 文本模型，检验学生学到教师的偏好后，会如何使用检索工具。主动追问与拒答仍由原可控目录任务独立验证。

## 从一道题开始

先跟读“人工选择”这道题。学生连续读了两段才提交 D，第二段内容与题目关系很弱。对照学生和教师的阅读概率，再看看同一道题的四条路径是怎样得到不同优势的。

在本机项目目录打开 PowerShell。以下只读练习使用已有记录，不需要显卡。

~~~powershell
$p = '.\.venv\Scripts\python.exe'
& $p -B -X utf8 study.py trace
& $p -B -X utf8 study.py group
& $p -B -X utf8 study.py kl
& $p -B -X utf8 study.py compare
~~~

第一项跟随真实学生轨迹，第二项另选一组 GRPO 样本。第三项重算师生反向 KL 与批损失，第四项从逐题动作复算三种评测条件。需要本机 runs 数据。

## 第二阶段实测

每格为正确数 / 读取总次数，每个条件都是 1,000 题。六行均为自主检索。常规池含匿名支持原文，严格池只含训练文档。历史测试案例已分析过，均按探索性复测解读。

| 策略 | 验证 | 常规测试 | 严格测试 | 验证前 64 题的反向 KL |
|---|---:|---:|---:|---:|
| Base | 893 / 11 | 885 / 20 | 881 / 22 | 0.48594 |
| SFT | 901 / 131 | 898 / 140 | 873 / 165 | 0.45260 |
| SFT + GRPO | 897 / 12 | 904 / 17 | 899 / 20 | 0.39517 |
| SFT + GRPO 零成本 | 906 / 79 | 913 / 79 | 897 / 95 | 0.37259 |
| SFT + OPD | 897 / 18 | 894 / 19 | 888 / 21 | 0.37549 |
| SFT + Step-Aware OPD | 897 / 19 | 891 / 23 | 884 / 26 | 0.37090 |

两种蒸馏都使学生在相同状态上更接近教师。普通版在常规池相对 SFT 少答对 4 题，严格池多答对 15 题。加权版未观察到额外准确率收益。取消 GRPO 读取费用后两池读取都明显回升，正确率变化方向不同。常规池固定读一段的原基座仍有 918/1,000。

[双池结果与无效检索定义](docs/opd-results.md) · [训练耗时与显存](docs/opd-training.md) · [零费用对照与置信区间](docs/opd-cost.md) · [可复核 JSON](docs/opd-results.json) · [方法与手算](docs/opd-guide.md) · [来源说明](SOURCES.md)

## 从代码看一次真实在线更新

![SciQ 在线蒸馏训练流程](docs/opd-flow.svg)

| 路径 | 负责什么 |
|---|---|
| [opd.json](opd.json)、[opd_common.py](opd_common.py) | 本机模型、两个运行环境、训练集与适配器来源校验 |
| [opd_train.py](opd_train.py)、[opd_teacher.py](opd_teacher.py) | 当前学生在线采样，冻结教师逐状态反馈，合法动作归一化，反向 KL、深度权重、LoRA 更新和恢复 |
| [sciq_cost.py](sciq_cost.py)、[sciq_train.py](sciq_train.py) | 原组采样与优势路径中同步改变每步成本和回报账本 |
| [credit_lab.py](credit_lab.py)、[audit_lab.py](audit_lab.py) | 目录任务按完整前缀分组，验证原有奖励、优势和掩码 |
| [opd_eval.py](opd_eval.py)、[opd_report.py](opd_report.py)、[opd_check.py](opd_check.py) | 六分支对照、原始日志复算和输入重建 |
| [opd_demo.py](opd_demo.py)、[test_opd.py](test_opd.py) | 可离线查看的动作回放、数值与路径测试 |

本机原工程可在项目目录打开 PowerShell，执行下面两行重算全部统计和标准库测试。若仅下载演示包，解压后双击 index.html。完整训练环境依赖独立的学生与教师 Python，模型和 SciQ 逐题数据保存在本机。

```powershell
& .\.venv\Scripts\python.exe -B opd_report.py runs/opd-eval
& .\.venv\Scripts\python.exe -B -m unittest -q
```

## 第一阶段 · 多轮检索与主动澄清


## 公开问答 · SciQ

**[打开 SciQ 交互报告](docs/sciq.html)**。任选一行查看正确率、检索开销和证据命中分组。切换到“仅训练段落”能看到相同的 1,000 道题和相同权重，在没有测试原文时的表现。独立离线 HTML 只保留汇总指标。

从官方训练集去重后抽取 2,048 道四选一题，训练新的 Qwen3-1.7B LoRA。用其中 1,024 题采样 4,096 条交互轨迹做 GRPO。完整验证集和测试集各 1,000 题。BM25 只以题干为输入，每轮可以提交 A–D 或读取下一段，自主策略最多读取两段。分开对照闭卷、固定检索和自主检索。数据没有用户意图标注，这部分不测追问或弃答。

在包含匿名测试原文的常规文档池，SFT 自主策略答对 898/1,000，读取 140 段。GRPO 自主策略答对 904/1,000，读取 17 段。**读取次数减少 87.9%**。准确率相差 0.6 个百分点，配对区间覆盖零。固定读一段的基座达到 918/1,000，仍是常规条件下答对最多的一组。指标只适用于当前检索协议。

[实测结论](docs/sciq-results.md) · [复跑与逐题检查](docs/sciq-run.md) · [数据与去重](docs/sciq-data.md) · [训练与恢复](docs/sciq-training.md) · [评分口径](docs/sciq-metrics.md) · [来源与许可](SOURCES.md) · [简历与速讲](简历与速讲.md)

本机 PowerShell 可在项目目录直接检查同一道题的 8 种已保存预测。需要本机原始数据和预测，命令只用标准库。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 sciq_review.py --event helped
.\.venv\Scripts\python.exe -B -X utf8 sciq_review.py --event hurt
```

## 合成目录 · 主动澄清与超时重试

**直接打开 [docs/search.html](docs/search.html)**。页面内嵌 48 道合成留出题、8 种策略的真实评测记录。桌面浏览器双击即可使用，无需联网、安装 Python 或启动模型。

1. 点东区和西区，观察同一问句为何得到 25 和 34。
2. 在“逐题回放”选择第 14 题，切换 GRPO 终局与逐轮，比较超时后重试和直接弃答。
3. 看第 22 题的冲突记录。两份资料给出 76 和 84，核验报告冲突，模型仍答 76。

[两行简历与 30 秒讲稿](简历与速讲.md) · [五个面试追问](docs/interview.md) · [完整实验报告](docs/experiment.md) · [实测记录](PROGRESS.md) · [来源与边界](SOURCES.md)

## 合成实验做了什么

在已有的离线检索环境上接入本机 Qwen3-1.7B，模型从每步合法菜单中选动作。程序根据已见的信息构造检索词、文档 ID、地区追问以及答案候选。环境支持 search、open_document、clarify、verify、answer、abstain。每题最多 6 个工具动作，含至多 1 次追问，回答或弃答另留一步。

训练 / 开发 / 留出分别为 96 / 24 / 48 道合成题。筛选 288 条规则示范保留 96 条，448 个动作做 LoRA SFT，再从相同权重分别采样和更新三种 GRPO 策略。每个分支有 96 × 4 条交互轨迹。使用锁定版 verl 的两个核心算子，按轮方法采用同前缀近似。模型不生成任意检索词或自由文本答案。未接入真实网页或公开问答集。

| 策略 | 答对 / 48 | 已答 / 48 | 冗余 / 总检索 | 超时恢复 / 8 |
|---|---:|---:|---:|---:|
| 动态规则无追问 | 24 | 24 | 0/64 | 8 |
| 动态规则可追问 | 32 | 32 | 0/72 | 8 |
| LoRA SFT | 15 | 16 | 8/53 | 3 |
| 终局 GRPO | 30 | 33 | 18/88 | 6 |
| 合并 GRPO | 29 | 32 | 7/75 | 5 |
| 逐轮近似 | 29 | 32 | 9/78 | 5 |

其中 16 题没有唯一答案。终局组的正确数在模型中最高，仍低于强规则。过程奖励减少了冗余检索，也少恢复一次超时。详见[全部 8 组及匹配覆盖风险](docs/experiment.md)和[机器可读结果](docs/results.json)。

## 直接运行合成实验

在本目录使用 PowerShell。已有环境时仅运行后两条。Windows 规则版只用 Python 3.10 标准库，默认显示 07、11、22。

```powershell
if (!(Test-Path .\.venv\Scripts\python.exe)) { py -3.10 -m venv .venv }
.\.venv\Scripts\python.exe -B -X utf8 play_lab.py
.\.venv\Scripts\python.exe -B -X utf8 -m unittest -q
```

本机已有 WSL 模型和权重时，下面两条可从 PowerShell 直接启动真实模型及独立训练日志审计。第一条逐题新推理，浏览器页面使用批量评测时保存的轨迹。个别动作的概率可能因批次形状略有变化。

```powershell
wsl.exe -d Ubuntu-24.04 --exec .repro/train/bin/python -B play_lab.py grpo_turn 7 11 14 22
wsl.exe -d Ubuntu-24.04 --exec /usr/bin/env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 .repro/train/bin/python -B audit_lab.py runs/qwen-01
```

## 从头复跑合成实验

先按[环境安装与权重校验](docs/environment.md)准备独立环境，再参考[单步预检、正式训练与恢复](docs/training.md)。本机已占用 qwen-01，复跑时更换运行名。WSL Bash 中的后续示例直接使用本地模型。

```bash
set -e
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
p=.repro/train/bin/python
run=runs/qwen-$(date +%Y%m%d-%H%M%S)
"$p" -B -u train_lab.py fit "$run"
CUDA_VISIBLE_DEVICES="" "$p" -B audit_lab.py "$run"
for split in dev test
do
  "$p" -B train_lab.py predict "$run" "$run/$split" --split "$split"
  "$p" -B eval_lab.py "$run/$split" --split "$split"
done
"$p" -B demo_lab.py "$run/test" "$run/index.html"
CUDA_VISIBLE_DEVICES="" "$p" -B -m unittest -q
```

## 代码地图

| 路径 | 阅读重点 |
|---|---|
| [corpus_lab.py](corpus_lab.py) 和 [数据说明](docs/data.md) | 按项目与问句模板隔离，规则示范过滤 |
| [search_agent.py](search_agent.py) 和 [policy_lab.py](policy_lab.py) | 六动作环境、可见观测、参数约束、批量交互 |
| [qwen_lab.py](qwen_lab.py) 和 [smoke_lab.py](smoke_lab.py) | 受限词表、掩码、低秩权重保存与回读 |
| [credit_lab.py](credit_lab.py) 和 [分配方式](docs/credit.md) | 两个 verl 算子、奖励归一化、同前缀按轮近似 |
| [train_lab.py](train_lab.py) 和 [audit_lab.py](audit_lab.py) | 分支训练、参数恢复、轨迹与奖励重算 |
| [eval_lab.py](eval_lab.py) 和 [指标说明](docs/metrics.md) | 逐题重放、分母、匹配覆盖风险、按簇配对抽样 |
| [play_lab.py](play_lab.py) 和 [demo_lab.py](demo_lab.py) | 现场执行与独立 HTML 导出 |

本机的 `runs/qwen-01` 下保留四份适配器、训练日志与 dev/test 预测。原始训练轨迹、模型、虚拟环境不入 Git。下文是为兼容旧命令保留的第一轮记录，仅涉及 12 道小样本，与上述训练数据和分数分开。

## 早期 CPU 规则实验

在本目录用 PowerShell 运行。仅依赖 Python 3.10.9 标准库，CPU 即可。

```powershell
python -m venv .venv
.\.venv\Scripts\python search_agent.py demo
$run = Join-Path runs ([guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python search_agent.py batch $run
.\.venv\Scripts\python report.py "$run/comparison.csv"
.\.venv\Scripts\python search_agent.py replay "$run/full-t05.json"
.\.venv\Scripts\python -m unittest -v
```

批量命令要求新目录，防止改写实验。benchmark.py 定义冻结语料和六类问句模板。search_agent.py 实现六动作环境和规则策略；report.py 只读取逐题评分；model_policy.py 提供本地兼容 API 的策略工厂，可将返回的 callable 传给 episode 的 decide 参数。本轮只实测规则。

|策略|正确/全部|正确/已答|覆盖率|弃答|答错/全部|搜索|取证与追问调用|
|---|---|---|---|---|---|---|---|
|固定搜索后回答|3/12|3/6|6/12|6/12|3/12|12|20|
|动态搜索不追问|6/12|6/6|6/12|6/12|0/12|16|38|
|动态搜索可追问|8/12|8/8|8/12|4/12|0/12|18|42|

全部结果来自十二道人工合成题、六类模板，每类两题。完整策略比动态基线多答对同名实体两题，额外用了两次追问和两次检索。三个策略的成功查询冗余数均为零。固定、动态和完整策略的检索超时恢复分别为 0/2、2/2、2/2。完整策略有效追问 2/2，非歧义问题误追问 0/10。报告合并开发和保留模板用于流程验收，样本量不支持泛化结论。每题成本用调用数计，未运行模型，未产生模型 token。

上下文版本 lexical-v2，检索按文档 ID 排序、词集匹配、最多返回四条。config.json 记录语料指纹和确定性配置。策略只可见问题与工具历史，题号和耗时在决策前移除。模拟器掌握 region 属性，评分器掌握最终容量。冲突或资料不足时完整策略弃答，总体正确率以全部问题为分母。每题最多六次非终止动作及一次终止机会。查看[逐题对照](results-v4/comparison.csv)和[指标汇总](results-v4/metrics.json)。

成本按实际执行的非终止动作计数。有效追问指在有隐藏地区意图的样本中成功取得该地区，误追问率以无歧义题为分母。冗余查询指与先前成功检索的词集相同且未引入新文档的搜索，占所有执行检索的比例。验证动作只汇总已打开文档的容量值及冲突状态。优势和损失掩码算子使用手工数列，见[面试走读](docs/interview.md)。


本地模型服务启动后可运行 python search_agent.py demo --model MODEL_NAME --endpoint http://127.0.0.1:8000/v1/chat/completions；batch 同样支持这些参数。模型未返 usage 时 tokens 为 null，调用失败记录停止原因。
