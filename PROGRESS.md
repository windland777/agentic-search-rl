# 实验与验收记录

## 2026-12-23 · 第二阶段在线蒸馏与成本消融

1. 固定 `runs/sciq-02` 和两种原文档池，训练取同一随机顺序前 1,024 题。SFT 权重摘要以 `1744f3e4` 开头。原 SFT、GRPO、追问与逐步信用分配结果均保留。
2. `runs/opd-probe` 检查同系列本地 Qwen3.5-4B。64 题强制作答命中 59，学生命中 55，教师贪心选择 E 为 0 次。`runs/opd-smoke` 有 48 题、55 动作、2 次更新。`runs/cost-smoke` 有 32 题、128 轨迹。
3. `runs/opd-interrupted` 和 `runs/opd-interrupted-02` 是发生 CUDA 中断的排错日志，缺少完整权重，不用于汇报。首轮中断与系统进入待机时间一致。后续训练期间临时阻止空闲睡眠，引入周期断点。原权重重新初始化后完整跑通 `runs/opd-full` 和 `runs/opd-step`，分别为 1,084 与 1,087 个真实状态，43 次更新，训练阶段耗时 121.174 和 119.827 秒。
4. `runs/cost-zero` 在原组采样和参考策略上将成本改为 0，119 组有信号，更新 100 次。动作、概率、掩码、更新计划和适配器通过检查。两组第一次更新前的 64 次采样相同。收费与免费分支各 4,096 条轨迹。常规池正确数由 904 变为 913，严格池由 899 变为 897。
5. 训练与审计改用完整前缀键。`audit_lab.py runs/qwen-01` 重算三组旧轨迹，`opd_check.py` 重建全部师生状态与提示摘要。WSL 实测 117 项通过。Windows 无训练依赖时执行同一套测试，15 项跳过。`docs/opd.html` 为少量真实训练动作离线回放。
6. [完整结果](docs/opd-results.md) · [训练计时](docs/opd-training.md) · [收费消融](docs/opd-cost.md) · [复算命令](docs/opd-lab.md)。保留全部分支，不按已分析过的测试题选模型。
7. 在 `runs/opd-resume-check` 重载 `runs/opd-full/progress.pt`，接续第 40 批后保存的优化器、LoRA 与随机状态。重跑最后 3 批后与原版逐字节比较，动作日志与适配器均完全一致，摘要分别以 `a358e922885d`、`27c434c7977a` 开头。仅作恢复验证，不增加训练样本数。


## 2026-12-23 · 公开科学问答扩展

### 1. 范围与输入

原合成实验保留。扩展前基线为 70 项测试，Windows CPU 版 60 项通过，10 项训练依赖跳过。沿用本项目独立环境，新增数据准备、比较和 HTML 导出只使用标准库。修改 qwen_lab.Qwen 允许子类指定任务指令，原合成策略仍使用旧指令。

Windows 使用 curl.exe 下载 [AI2 的 SciQ.zip](https://s3-us-west-2.amazonaws.com/ai2-website/data/SciQ.zip)，核对压缩包授权及 SHA-256。按[数据文档](docs/sciq-data.md)运行 sciq_data.py 和 sciq_strict.py。原始 13,679 题，保留训练候选 11,434 题，抽取 2,048 题做 SFT。保留官方验证及测试各 1,000 题。没有把无参考段落的样本当成不可回答，也没有虚构意图。常规测试库 11,131 篇，严格库 10,247 篇。训练输入完全相同，库切换改变了 786 题的前两篇结果或顺序。

### 2. 单卡实训

在 WSL 的项目虚拟环境执行 [预检、正式训练与恢复](docs/sciq-training.md)。短训 64 题后重新初始化，正式目录为 runs/sciq-01。两阶段均完成真实更新和逐张量回读，未接外部模型服务。

| 阶段 | 训练题数 | 采样轨迹 | 监督或优化动作 | 参数更新 | 用时 | 峰值分配 GiB | 权重变化 L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LoRA SFT | 2,048 | 2,048 条示范 | 2,363 | 74 | 72.47 秒 | 8.95 | 0.89026 |
| 合并奖励 GRPO | 1,024 | 4,096 | 4,229 | 110 | 84.48 秒 | 8.11 | 0.19857 |

SFT 示范中零次、一次、两次读取分别为 1,762、257、29 题。GRPO 采样对应分布为 3,987、85、24 条。1,024 组中 106 组终局结果有差异，30 组只有检索成本不同，888 组无信号。最大显存保留量 12.38 GiB，阶段计时含教师预测与阶段内保存，不含公共模型加载、后续评测与审计。CPU 审计重建两阶段共 6,592 个动作位置，校验输入、掩码、分组、奖励和权重指纹。

### 3. 修复与复核

- 仅训练文档池里有一条文档含 Unicode U+2028，按字符串 splitlines 误拆出第 1,001 行。改按字节分隔物理行并增加单测，全部测试题保留。
- 初版批量推理混排已读与未读提示。两组中有 1 道 GRPO 闭卷题的预测字母发生变化，三份闭卷预测还存在概率差异。改为按阅读深度分别计算，避免其他候选长度影响未读状态的批次形状，加入换库一致性检查。
- 保留初版结果，使用 fit --resume 将两份权重原样恢复到 runs/sciq-02。SHA-256 与训练原件一致。冻结配置后重新执行验证、常规测试、仅训练文档测试。复跑的辅助基座门限只由验证集选择。
- [最终命令与复核](docs/sciq-run.md)中的训练入口是从头执行示例。本机先在 runs/sciq-01 实训，再以 runs/sciq-02 恢复命令开始最终推理。实际的独立审计与导出命令如下。

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 .repro/train/bin/python -B sciq_audit.py runs/sciq-ready runs/sciq-02
.repro/train/bin/ruff check *sciq*.py qwen_lab.py
```

```powershell
$p = '.\.repro\cpu-clean\Scripts\python.exe'
& $p -B -X utf8 -m unittest -q
& $p -B -X utf8 sciq_demo.py runs/sciq-02/test/eval/summary.json docs/sciq.html --strict runs/sciq-02/strict/eval/summary.json
```

- 全新 WSL 临时项目按 126 个包的版本锁离线安装，依赖检查通过，108 项测试通过。全新 Windows 标准库环境 98 项通过，另 10 项需训练库。两次训练日志审计输出逐字节一致，新增和修改的 16 个 Python 文件通过 Ruff。训练权重、原始数据和逐题输出均被 Git 忽略。
- 最终报告见 [SciQ 成绩](docs/sciq-results.md)。常规库 SFT 自主 898/1,000，读取 140 段，GRPO 自主 904/1,000，读取 17 段。正确率差不作显著提升解释。后续若研究泛化，优先做多个训练种子和独立来源语料的对照。未接外部网页服务，未提交或推送。

- 换库后所有基座、SFT、GRPO 闭卷记录一致，两组自主策略首步的动作、概率及 token 数也完全一致。严格条件 GRPO 自主策略 899/1,000，读取 20 段。在 1,366、1,024、895、390、320 像素宽度下验收 HTML 双文档池切换、56 对策略比较及 201 档预算，未发出外部资源请求。压缩包已核验，内含与报告相同的 HTML 及打开说明。

## 2026-12-23 · 本机模型实验

### 1. 保留旧实验，检查可运行路径

Windows PowerShell，Python 3.10.9。初始 Git 分支 main 无提交，本目录原文件未跟踪。未清理原结果或改动 01、03。初始 CPU 测试 23 项通过。在独立目录复跑初版 12 题结果，验证与 results-v4 同批逐题分数一致。固定、动态、完整规则各答对 3、6、8 题，已答 6、6、8 题。没有找到任务书描述的历史网页项目或预测。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest -q
.\.venv\Scripts\python.exe -B -X utf8 search_agent.py batch runs/baseline-01
```

### 2. 数据与预检

[数据筛选](docs/data.md)固定训练、开发、测试各 96、24、48 题。训练集候选 288，过滤重复 88、过早弃答 48、未核验 24、错误答案 24、未消解歧义 8，保留 96 条，共 448 个模型决策。教师全来自强规则。未生成网页样本。

[训练环境](docs/environment.md)是独立的 WSL2 Python 3.10.22，读取已有重依赖，另装固定版 verl。运行 [smoke_lab 与 train_lab 的预检命令](docs/training.md)，前向、反向、掩码、采样、两次策略更新通过。小张量验证终局同分、0.02 分差、变长轨迹、单样本、裁剪与屏蔽梯度。无付费接口或租机。

### 3. 训练与评测

执行[正式命令](docs/training.md)写入 `runs/qwen-01`。四阶段均有非零权重变化，适配器保存后逐张量回读。计时包含阶段内写盘和校验，不含公共模型加载、后续评测和文档。吞吐按训练阶段处理的非填充提示 token 总数计，含采样、参考策略与重复前向。

| 阶段 | 决策数 | 更新次数 | 终局有差异的组 | 训练秒数 | 前向 token/s | 分配峰值 GiB | 权重变化 L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SFT | 448 | 28 | — | 14.89 | 3927 | 8.63 | 0.9370 |
| 终局 GRPO | 1770 | 40 | 35/96 | 43.81 | 6913 | 9.35 | 0.1520 |
| 合并 GRPO | 1757 | 46 | 36/96 | 48.84 | 6579 | 9.35 | 0.1431 |
| 按轮近似 | 1768 | 46 | 35/96 | 46.98 | 6988 | 9.55 | 0.1470 |

PyTorch 分配峰值为 9.552 GiB，缓存池保留峰值为 16.162 GiB，二者不能互换。训练配置及四个权重 SHA-256 保存在 [docs/results.json](docs/results.json)。三种 GRPO 合计 1,152 条，5,295 个模型动作。CPU 从训练记录重建全部轨迹和提示，复算掩码、奖励、优势和更新次数，审计通过。审计不能单靠日志证明梯度来源。

以下 PowerShell 命令在项目目录执行过。新建目录及页面的命令不可覆盖，请复跑时改名。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m venv --without-pip .repro\cpu-clean
$p = '.\.repro\cpu-clean\Scripts\python.exe'
& $p -B -X utf8 eval_lab.py runs/qwen-01/dev --split dev
& $p -B -X utf8 eval_lab.py runs/qwen-01/test --split test
& $p -B -X utf8 demo_lab.py runs/qwen-01/test docs/search.html
& $p -B -X utf8 play_lab.py
& $p -B -X utf8 -m unittest -q
```

以下为 WSL 实际审计、模型现场执行和测试入口。

```bash
p=.repro/train/bin/python
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$p" -B audit_lab.py runs/qwen-01
"$p" -B play_lab.py grpo_turn 7 11 14 22
CUDA_VISIBLE_DEVICES="" "$p" -B -m unittest -q
.repro/train/bin/ruff check *_lab.py
```

[完整结果](docs/experiment.md)中开发 192 条、留出 384 条均重放无异常。八组留出正确数依次为 12、24、32、0、15、30、29、29。没有支持“无损降低冗余”或“逐轮胜过合并”的结论。

### 4. 新环境和交付检查

- 全新 Windows 纯标准库环境通过 60 项，另 10 项依赖训练包跳过。全新 WSL 临时副本通过锁定包的依赖检查和 70 项单测，包括上述 10 项。在 WSL 副本跑 16 条短训样本，用 fit --resume 复用原实验已完成的四阶段，然后重算留出集。并未从头再次训练全部权重。
- 逐题比较 384 条预测，移除 elapsed_ms 后完全一致。页面和训练日志审计的输出与主实验逐字节相同。早期对比中 Windows 写 CRLF 而 Linux 写 LF，已统一 HTML 行尾。WSL 临时目录在会话间被回收过一次，此后将新建、安装和核验放到同一进程。
- 初版新测试误以为损坏前缀会直接抛错，核对原环境后改为断言 format_error 且未执行。基座全弃答导致全组共同覆盖为零，保留未定义口径，展示页改用各策略与 SFT 单独匹配。页面在 Chrome 的 1366、1024、390、320 像素宽度测试 8 × 48 条轨迹，每个宽度包含 1,654 个步骤。
- Git diff --check 与未跟踪清单已检查。模型、采样、虚拟环境与本地浏览器测试缓存已忽略。未在 Git 中提交或推送。离线压缩包仅含页面与说明。

### 5. 边界和后续

任务书的前两轮已按可用本机条件执行。暂未做第三轮可选 OPD，规则教师不提供学生在访状态上的完整词表概率。继续研究时优先用独立的新任务验证冲突时直接作答的风险、超时重试和多种子稳定性。公开 QA、真人交互和开放网页上的泛化均未验证。

## 早期第一轮记录

已用全新独立 venv 执行 README 中的 demo、batch（实际目录 results）、report、replay、unittest，14 项 CPU 测试通过。git diff --check 已执行。未提交或推送。原仓库、旧预测、训练模型及奖励文件缺失，旧策略无法对照；本次固定基线为独立实现。训练、真实网页检索和模型推理未运行。下一轮先收集独立题及带证据轨迹，再评估训练收益。

注意规则对英文模板及结构化属性有先验。语料只支持容量和地区；同义改写、多属性追问、模型端到端成本仍待验证。超时为环境注入的可重复故障。模型适配器仅供接入，本轮 token 字段为规则路径实测零。
模板审计发现初版所有意图使用了同一句式。第二次实验改成六个不同句式，新增去实体后的跨切分模板检查，15 项测试通过。以 results-v2 为准，保留 results 原始实验。两轮指标相同。
第三次验收以 results-v3 为准，逐步记录 executed，report 自动汇总调用成本、追问、冗余与重试。19 项单测通过，另实测关闭端口模型调用会保存 model_error 和 null token。未运行真实模型。

## 最终验收 results-v4

lexical-v2 将任务编号和时间从策略输入移除，校验六类工具参数，明确 verify 的支持、冲突和证据不足状态。冻结版本与语料指纹在 config.json。保留前三轮实验。以下命令已在新环境运行。

```powershell
python -m venv .venv-verify
.\.venv-verify\Scripts\python -m unittest -q
.\.venv-verify\Scripts\python search_agent.py batch results-v4
.\.venv-verify\Scripts\python report.py results-v4/comparison.csv
.\.venv-verify\Scripts\python search_agent.py demo
.\.venv-verify\Scripts\python search_agent.py replay results-v4/full-t05.json
```

23 项 CPU 测试通过。36 条轨迹对应 12 题乘 3 种规则策略。剔除耗时后 demo 与 t05 回放相同，CSV 重算与 metrics.json 一致。固定、动态、完整策略分别答对 3、6、8 题，总搜索分别 12、16、18 次。完整策略多答对两道歧义题，额外消耗两次追问和两次搜索。两次注入超时均重试成功，三组冗余查询均为 0。当前样本没有证明冗余下降。尚无旧预测、网页实测、模型训练和独立泛化评估。
