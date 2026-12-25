# SciQ 实验运行手册

在 `agentic-search-rl` 内操作。直接打开 [离线页面](sciq.html) 即可对照公开测试集的不同策略与文档池，页面仅含汇总结果。以下代码依次介绍如何检查本机结果以及从头复跑。原始问题、检索文档和权重仅保留在本机。

## 查看已保存的真实轨迹

Windows PowerShell，使用已有 Python 3.10 标准库环境。如在新机器上，先执行 `py -3.10 -m venv .venv`。运行下面的脚本还需要本地数据及已评分的预测文件。每份记录都校验输入和预测的 SHA-256。打印的是源段落预览，实际进入模型的是对应文档的前 88 个 token。

```powershell
$p = '.\.venv\Scripts\python.exe'
& $p -B -X utf8 sciq_review.py --event helped
& $p -B -X utf8 sciq_review.py --event hurt
& $p -B -X utf8 sciq_review.py --case 1
& $p -B -X utf8 sciq_review.py runs/sciq-02/strict --data runs/sciq-strict --case 1
& $p -B -X utf8 -m unittest -q
```

helped 和 hurt 按数据顺序定位第一道基座闭卷与固定检索从错到对或从对到错的题。case 从 1 开始。页面和命令行都不调用模型服务。

## 全新复跑示例

下面是新机器的模板。本机已存在同名目录，请保持原文件不动，重跑时改用新的数据、运行和页面路径。下载来自 [AI2 原始 ZIP](https://s3-us-west-2.amazonaws.com/ai2-website/data/SciQ.zip)，先核对 [来源及 CC BY-NC 3.0](../SOURCES.md)。数据准备只需 PowerShell 和 Python 标准库，原压缩包约 2.8 MB。

```powershell
$p = '.\.venv\Scripts\python.exe'
$archive = 'runs/sciq-data/SciQ.zip'
if (!(Test-Path $archive)) {
    New-Item -ItemType Directory -Force runs/sciq-data | Out-Null
    curl.exe -fLsS 'https://s3-us-west-2.amazonaws.com/ai2-website/data/SciQ.zip' -o $archive
}
& $p -B -X utf8 sciq_data.py $archive runs/sciq-ready
& $p -B -X utf8 sciq_strict.py $archive runs/sciq-ready runs/sciq-strict
```

[准备 WSL 独立环境和 Qwen3-1.7B](environment.md)。在 WSL 的 Bash 中执行下列命令。先在验证集确定辅助门限，再读取测试结果。原实验采用相同的输入输出路径。冒烟测试与中断恢复另见[训练记录](sciq-training.md)。

```bash
set -e
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
p=.repro/train/bin/python
run=runs/sciq-02
"$p" -B sciq_train.py fit runs/sciq-ready "$run"
CUDA_VISIBLE_DEVICES="" "$p" -B sciq_audit.py runs/sciq-ready "$run"
for phase in valid test strict
do
  data=runs/sciq-ready
  split=$phase
  if [ "$phase" = strict ]
  then
    data=runs/sciq-strict
    split=test
  fi
  "$p" -B sciq_train.py predict "$data" "$run" "$run/$phase" --split "$split"
  "$p" -B sciq_eval.py "$data" "$run/$phase" --split "$split"
  if [ "$phase" = valid ]
  then
    "$p" -B sciq_compare.py calibrate "$run"
  fi
done
"$p" -B sciq_compare.py compare "$run"
"$p" -B sciq_demo.py "$run/test/eval/summary.json" "$run/index.html" --strict "$run/strict/eval/summary.json"
CUDA_VISIBLE_DEVICES="" "$p" -B -m unittest -q
```

## 文件与解释

- [sciq_data.py](../sciq_data.py) 和 [sciq_strict.py](../sciq_strict.py) 保留官方验证集和测试集，提供同题换库的检索结果。详见[去重与检索](sciq-data.md)。
- [sciq_policy.py](../sciq_policy.py) 隔离策略观测，逐次开放证据。[sciq_train.py](../sciq_train.py) 复用本项目原有的 Qwen 动作投影、PEFT 适配器、verl 优势与策略损失。
- [sciq_audit.py](../sciq_audit.py) 只需本机分词器和训练依赖，逐步重建输入、动作边界、掩码与组内优势。它核验训练记录和检查点指纹，不能凭日志证明某个梯度来自特定前向。
- [sciq_eval.py](../sciq_eval.py) 输出独立评分与按来源分组的配对区间。[评测口径](sciq-metrics.md)区分检索命中、实际阅读和回答正确。
- [sciq_compare.py](../sciq_compare.py) 对比同一模型不同策略，还提供一个基于验证集选择置信度门限的控制实验。只复用基座闭卷和固定一次的已记录预测。它没有额外训练模型。
- [sciq_demo.py](../sciq_demo.py) 从两个聚合报告生成不联网的 HTML。[sciq_review.py](../sciq_review.py) 只在本机展示指定题目的原始轨迹。
