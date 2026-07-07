# DexJoCo 本地评测说明

## 结论

`recap` 主仓、`dexjoco` 环境、`openpi` 服务建议分成 **两个 conda 环境**：

- `recap`：安装当前主仓（Python 3.10）
- `dexjoco` + `openpi`：建议拆成两个 Python 3.11 环境，分别叫 `dexjoco` 和 `openpi`

原因：

- 主仓 `pyproject.toml` / `requirements-ubuntu.txt` 以 **Python 3.10** 为主。
- `dexjoco/environment-dexjoco.yaml` 明确要求 **Python 3.11**。
- `dexjoco/openpi/pyproject.toml` 也明确要求 **Python >= 3.11**，并且依赖 `jax[cuda12]==0.5.3`、`flax==0.10.2`、`numpy>2.0.0`。
- 主仓和 `openpi` 的深度学习/数值栈差异较大，强行合并到一个环境里，后续非常容易在 `numpy`、`jax`、`torch`、`transformers`、`mujoco` 上冲突。

所以实际推荐：

- `recap` 单独一个环境
- `dexjoco` 和 `openpi` 可以分开两个环境（最稳）

## 你的本地资源

仓库根目录下已经有：

- `pi05_model_dexjoco_pick/pi05_dexjoco_ckpt/pick_bucket`：DexJoCo `pick_bucket` 微调权重
- `siglip2`：SigLIP2 权重目录/文件
- `gemma`：Gemma 权重目录/文件

此外我已新增一键评测脚本：

- `dexjoco/scripts/run_dexjoco_pick_eval.sh`

它会：

1. 激活 `openpi` 环境并启动 policy server
2. 直接加载本地 `pick_bucket` checkpoint
3. 切换到 `dexjoco` 环境运行 benchmark evaluation

## 推荐执行顺序

### 1. 创建环境

```bash
conda create -y -n recap python=3.10
conda create -y -n dexjoco python=3.11
conda create -y -n openpi python=3.11
```

### 2. 安装主仓（recap）

```bash
conda activate recap
cd /home/yangrongzheng/Evo-RL
pip install -e .
```

### 3. 安装 DexJoCo

```bash
conda activate dexjoco
cd /home/yangrongzheng/Evo-RL/dexjoco
conda env update -n dexjoco -f environment-dexjoco.yaml --prune
```

如果 `conda env update` 不方便，也可以手装：

```bash
conda activate dexjoco
pip install av glfw gymnasium==1.0.0 mujoco==3.4.0 numcodecs numpy==1.26.4 scipy 'zarr<3'
pip install -e /home/yangrongzheng/Evo-RL/dexjoco/dexjoco
pip install -e /home/yangrongzheng/Evo-RL/dexjoco/openpi/packages/openpi-client
```

### 4. 安装 OpenPI

```bash
conda activate openpi
cd /home/yangrongzheng/Evo-RL/dexjoco/openpi
pip install -e .
```

如果你机器是 CUDA 12，并且 JAX wheel 需要额外源，按报错再补装。

## 本地权重评测

### rand_obj 评测

```bash
cd /home/yangrongzheng/Evo-RL
bash dexjoco/scripts/run_dexjoco_pick_eval.sh
```

### 指定参数

```bash
cd /home/yangrongzheng/Evo-RL
PORT=8008 SEED=0 EPISODES=50 MODE=rand_obj bash dexjoco/scripts/run_dexjoco_pick_eval.sh
```

### rand_full 评测

```bash
cd /home/yangrongzheng/Evo-RL
MODE=rand_full SEED=0 EPISODES=50 bash dexjoco/scripts/run_dexjoco_pick_eval.sh
```

## 说明

当前脚本默认使用：

- policy config: `pick_bucket` 或 `pick_bucket_rand_full`
- checkpoint dir: `pi05_model_dexjoco_pick/pi05_dexjoco_ckpt/pick_bucket`
- eval config: `dexjoco/configs/rand_obj/pick_bucket.yaml` 或 `dexjoco/configs/rand_full/pick_bucket.yaml`

根据当前仓库代码，`openpi` 在评测时会优先直接加载：

- `pi05_model_dexjoco_pick/pi05_dexjoco_ckpt/pick_bucket/params`

也就是说，对 **JAX/OpenPI 这条评测链路** 来说，`pick_bucket/params` 很可能已经包含了评测所需的完整模型参数；
`siglip2` 和 `gemma` 不一定会在这条链路里被单独读取。

目前已经明确会单独访问的额外资源是：

- `paligemma_tokenizer.model`

所以如果启动时报缺资源，优先先看是不是 tokenizer 问题，而不一定是 `siglip2/gemma`。

policy server 日志会写到：

- `dexjoco_pick_server_8008.log`

## 后续可能需要补的点

如果 `openpi` 在首次加载时还要求下载 tokenizer/基础模型资源，而它没有自动识别你根目录下的 `siglip2` / `gemma`，就需要再改一层 `openpi` 的本地资源解析逻辑，把它们显式映射到本地路径。那一步我可以继续帮你补。

目前我已经补了一步：`openpi` 的 PaliGemma tokenizer 支持通过环境变量走本地文件。

如果你本机已经有 `paligemma_tokenizer.model`，可在启动评测前加：

```bash
export OPENPI_PALIGEMMA_TOKENIZER_PATH=/你的路径/paligemma_tokenizer.model
```

然后再运行：

```bash
bash dexjoco/scripts/run_dexjoco_pick_eval.sh
```
