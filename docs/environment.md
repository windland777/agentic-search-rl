# 02 的本地环境

Windows 下的规则演示、数据生成与离线页面使用独立的 Python 3.10.9 和标准库。模型训练在 WSL2 Ubuntu-24.04 x86_64 下运行。请在 `agentic-search-rl` 目录内执行命令，已有的虚拟环境可直接使用。

## 本机已执行

以下为训练环境创建记录。WSL 使用 uv 0.12.23 和 CPython 3.10.22。项目环境的 `search-deps.pth` 在本地包之后加入现有依赖目录，仅读取其中的 PyTorch 等包。veRL 0.6.0 的 wheel 单独装在项目环境中，不改动共用目录。

```bash
~/.local/bin/uv venv --offline --python ~/venvs/verl/bin/python .repro/train
printf '%s\n' "$HOME/venvs/verl/lib/python3.10/site-packages" > .repro/train/lib/python3.10/site-packages/search-deps.pth
~/.local/bin/uv pip install --python .repro/train/bin/python --no-deps --reinstall verl==0.6.0 --index-url https://pypi.org/simple --system-certs
```

[训练依赖锁](../requirements-train.lock)记录实测版本。以 torch、peft、transformers、accelerate、verl、safetensors、numpy、omegaconf 为入口，按 `importlib.metadata` 的 Requires-Dist 递归解析。按本机平台条件及所需的 `ray[default]`、`fsspec[http]` 和 `opentelemetry-exporter-http-transport[urllib3]` 展开，核验了 126 个包的版本、Python 条件及依赖约束。没有把其他项目的可编辑路径、vLLM 或可选训练框架写进来。该清单锁定版本，不含 wheel 的哈希。项目仅调用 veRL 的优势估计和策略损失算子。

## 全新环境复核

Windows CPU 版可使用 PowerShell 中的 `py -3.10 -m venv .venv`，随后执行 `.\.venv\Scripts\python.exe -B -X utf8 -m unittest -q`。本机另建空的 `.repro/cpu-clean` 验证过标准库版。

训练版需要支持 CUDA 12.8 的 NVIDIA 驱动、WSL2 和 uv。在 Ubuntu 终端内用下面的命令独立安装，无需旧的共用目录。先单独从 PyTorch 源获取对应的 CUDA wheel，其他条目来自 PyPI。清单已含传递依赖，按锁逐项安装后用 `uv pip check` 验证。安装和获取模型需要网络与本地磁盘空间。

本机在新建的 WSL 临时工程副本中执行同样安装，Python 和 torch 使用 uv 离线缓存，其余包从缓存和 PyPI 安装。126 个包全部通过依赖检查，随后用该独立环境恢复训练阶段并实跑留出集。下面给出允许联网的通用命令，在已有本机工程中勿重复创建同名环境。

```bash
set -euo pipefail
uv=~/.local/bin/uv
test ! -e .repro/train
"$uv" venv --python 3.10.22 .repro/train
py=.repro/train/bin/python
"$uv" pip install --python "$py" --system-certs --no-deps --index-url https://download.pytorch.org/whl/cu128 'torch==2.7.1+cu128'
grep -v '^torch==' requirements-train.lock | "$uv" pip install --python "$py" --system-certs --no-deps --index-url https://pypi.org/simple -r -
"$uv" pip check --python "$py"
"$py" -B -c 'import credit_lab, qwen_lab'
```

## 模型文件实测指纹

将 [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) 放在 WSL 的 `~/models/Qwen3-1.7B`。本机两份权重共约 4.08 GB，配置显示 Qwen3ForCausalLM，模型卡标注 Apache-2.0。11 份下载元数据的 revision 均为上方链接的版本。下列 SHA-256 对应本地实际使用文件。模型文件不随代码提交。

```bash
(cd ~/models/Qwen3-1.7B && sha256sum --check - <<'HASH'
1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197  config.json
2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2  generation_config.json
0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d  model.safetensors.index.json
8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5  merges.txt
aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4  tokenizer.json
d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101  tokenizer_config.json
ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910  vocab.json
169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5  model-00001-of-00002.safetensors
912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9  model-00002-of-00002.safetensors
HASH
)
```
