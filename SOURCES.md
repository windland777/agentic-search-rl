# 来源与贡献

## 第二阶段 · 在线策略蒸馏

- **原有工程。** 复用下文 SciQ 切分、BM25 次序、`sciq_policy.py`、Qwen3-1.7B LM 输出层与 LoRA、原 SFT 和 GRPO 适配器及固定预测。veRL 继续提供原组内优势与策略损失算子，OPD 使用 PyTorch 自动微分。训练数据及原权重保持在本机。
- **教师。** 使用本机已有 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 的文本主干，本地 LICENSE 标为 Apache 2.0。[文件指纹](docs/opd-teacher.sha256)记录实际加载目录中的配置、模板、分词器和权重分片，未核验下载时的具体远端修订号。复用本机现有教师 Python 环境。torch 2.7.1+cu128、transformers 5.5.4、accelerate 1.15.0、tokenizers 0.22.2、huggingface-hub 1.33.0、safetensors 0.8.0。
- **新增实现。** `opd_train.py` 和 `opd_teacher.py` 在本机实现学生在线采样、逐状态教师反馈、同动作空间反向 KL 与按已读深度加权。`sciq_cost.py` 仅改变原 GRPO 的检索费用。`opd_eval.py`、`opd_report.py`、`opd_check.py` 和 `opd_demo.py` 负责匹配评测、复算、上下文校验与回放。方法按本任务设计，没有移植外部训练仓库。`credit_lab.py` 增加完整路径前缀检查。
- **展示范围。** 第二阶段网页含五条训练轨迹的动作分布、样本标识与摘要，不含原题或原始段落。项目从未把公开测试题用于 OPD 教师反馈或更新。第一阶段已分析过这些测试样本，新增结果标为探索性复测。


## 公开问答扩展 · SciQ

数据来源为 Johannes Welbl、Nelson F. Liu、Matt Gardner 的 [Crowdsourcing Multiple Choice Science Questions，2017](https://aclanthology.org/W17-4413/)。使用 AI2 的 [SciQ 原版压缩包](https://s3-us-west-2.amazonaws.com/ai2-website/data/SciQ.zip)，[AllenAI 数据卡](https://huggingface.co/datasets/allenai/sciq)可交叉核对。压缩包内 license.txt 标注 [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/)，用于本地非商业学习实验。版本以 ZIP 的 SHA-256 `7f3312f6ac6b09970b32942d106a8c44ec0dad46a0369f17d635aff8e348a87c` 为准。

题目、干扰项、答案和部分支持段落来自原数据。项目重排选项、按题与参考段落过滤训练集、以首 88 个 token 截取每条检索结果用于模型输入。本地实现 BM25 排名、两种语料库、动作菜单、训练示范、奖励、核验和汇总展示。没有引入第三方训练工程。底座、训练依赖和算子来源沿用下表，使用新适配器，与旧实验相互独立。原文、逐题轨迹和权重均保存在忽略目录，离线演示只含汇总数据。与原论文的语料池和推理协议不同，未声称复现论文成绩。

## 本机模型实验，2026-12-23

当前工作区没有任务书提到的 3,248 条历史轨迹、1,012 道评测题和网页搜索训练工程。沿用本目录的六动作环境与规则代码，独立编写新语料、动作编码、训练循环、三组优势对照、评分器、审计与展示。

| 资料 | 核对版本与许可 | 实际使用范围 |
|---|---|---|
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) | 本地下载元数据 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e，模型卡与本地 LICENSE 为 Apache-2.0 | 沿用本机基座、分词器和聊天模板。[实测文件指纹](docs/environment.md)。仅训练 q、v 的 LoRA |
| [verl 核心算子](https://github.com/verl-project/verl/blob/v0.6.0/verl/trainer/ppo/core_algos.py) | PyPI 0.6.0，Git 标签 ddd86f527a4af75095e4677b02b5aa272913a088，Apache-2.0 | 调用 compute_grpo_outcome_advantage 和 compute_policy_loss_vanilla。单元素置零、同前缀分组与按轮递推由本项目实现 |
| [Transformers](https://github.com/huggingface/transformers/tree/v4.57.1)、[PEFT](https://github.com/huggingface/peft/tree/v0.17.1)、[PyTorch](https://github.com/pytorch/pytorch/tree/v2.7.1) | 4.57.1 / 0.17.1，Apache-2.0。torch 2.7.1+cu128，BSD-3-Clause | 本地模型、LoRA、自动微分及优化器。其余依赖见 [版本锁](requirements-train.lock) |
| [Search-R1](https://github.com/PeterGriffinJin/Search-R1/tree/598e61bd1d36895726d28a8d06b3a15bed19f5d3) | 598e61bd1d36895726d28a8d06b3a15bed19f5d3，Apache-2.0 | 参考模型与检索工具交替交互的思路，未安装或复制仓库及其内置 verl |
| [论文 v3](https://arxiv.org/html/2505.11821v3)、[MT-GRPO 仓库](https://github.com/SaratBobbili/MT-GRPO/tree/7dbdd08bdb27810019bc1511dbd0af3c7cfaac7a) | 论文 2505.11821v3，代码 7dbdd08bdb27810019bc1511dbd0af3c7cfaac7a，仓库首页未确认明确代码许可 | 仅读取设计。按轮近似没有逐状态完整分支，详见[公式与差异](docs/credit.md) |

每轮只选一个动作，工具环境在当前进程执行。未采用 [Agent Loop](https://verl.readthedocs.io/en/latest/advance/agent_loop.html) 分布式接口、vLLM、MCP、SQLite、网页数据或旧在线模型服务。[AskBench](https://github.com/jialeuuz/askbench) 和 [ReOPD](https://github.com/BaohaoLiao/ReOPD) 是任务书给出的后续线索，未使用其数据、代码或成绩。规则教师没有学生访问状态上的教师概率，未做 OPD。

## 以下为早期 CPU 实验的原始记录

本项目从空目录实现。未安装或复制 Search-R1、MT-GRPO、verl、AskBench 的代码。语料、任务、环境、规则、统计、测试均在本目录独立编写。Python 3.10.9，无第三方包。未使用商业数据、教师轨迹或用户历史项目。
任务书背景入口：[Search-R1](https://github.com/PeterGriffinJin/Search-R1)、[MT-GRPO](https://github.com/SaratBobbili/MT-GRPO)、[verl](https://github.com/verl-project/verl)、[AskBench](https://github.com/jialeuuz/askbench)。本轮没有接入这些上游 API 或验证其训练结果。
