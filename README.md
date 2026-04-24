<div align="center">
<h1><img src="static/images/ShadowKV.png" height="40px"> ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference</h1>

**training-free, high-throughput long-context LLM inference**
</div>
<div align="center">
<b><a href="https://github.com/preminstrel">Hanshi Sun</a></b><sup>1,2</sup>,
<b><a href="https://lchang20.github.io/">Li-Wen Chang</a></b><sup>2</sup>,
<b><a href="https://sites.google.com/view/wenleibao/">Wenlei Bao</a></b><sup>2</sup>,
<b><a href="https://sizezheng.github.io/">Size Zheng</a></b><sup>2</sup>,
<b><a href="https://zheng-ningxin.github.io/">Ningxin Zheng</a></b><sup>2</sup>,
<b><a href="https://scholar.google.com/citations?user=ZMfk2F8AAAAJ&hl=zh-CN">Xin Liu</a></b><sup>2</sup>,
<br>
<b><a href="https://www.andrew.cmu.edu/user/harryd/">Harry Dong</a></b><sup>1</sup>,
<b><a href="https://users.ece.cmu.edu/~yuejiec/">Yuejie Chi</a></b><sup>1</sup>,
<b><a href="https://www.andrew.cmu.edu/user/beidic/">Beidi Chen</a></b><sup>1</sup>
</div>
<div align="center">
<sup>1</sup>Carnegie Mellon University
<sup>2</sup>ByteDance Seed
</div>
<div align="center">
[<a href="https://arxiv.org/abs/2410.21465">Paper</a>] | [<a href="https://ByteDance-Seed.github.io/ShadowKV">Blog</a>]
</div>
<br>

<div align="center">
<img src="static/images/icml_frame.png" align="top"/>
<figcaption>ShadowKV Framework</figcaption>
</div>

## 🔥 News
- **[2025.05]** ShadowKV has been accepted by **ICML 2025** as **Spotlight**!
- **[2024.10]** We have released the code.

---

## 🧪 RTX 5060 Laptop (8GB) 小规模复现 [Fork]

> 本仓库在原项目之上增加了一组 **消费级 GPU 小规模复现**：在单张 **RTX 5060 Laptop (8GB, Blackwell sm_120)** + WSL2 + CUDA 12.8 上，把 ShadowKV 的算法 pipeline 完整跑通并做端到端验证。
>
> 原项目的目标硬件是 A100 80GB × 8 + Llama-3-8B @ 128K ctx；对只有 8GB 消费卡的人来说无法直接复现。这个 fork 的目的是**验证算法正确性、理解实现细节**，不是追求论文级吞吐。

### 目的

1. **把 ShadowKV 移植到 Blackwell (sm_120)**：原项目依赖 flash-attn / flashinfer / vllm 等库，目前这些库没有 sm_120 的预编译 wheel。验证能否用 PyTorch 原生算子软替换后完整跑通。
2. **验证算法正确性**：在 8K-16K ctx 上跑 needle-in-a-haystack，对比 `full` 和 `shadowkv` 的输出，确认稀疏检索是否无损。
3. **理解实现**：通过小模型小 ctx 让 prefill / decode 可以在分钟级完成，方便观察 SVD、landmark、chunk retrieval 的运行时行为。

### 源码修改（`+61 / -18` lines, 5 files）

| 文件 | 修改 | 原因 |
|---|---|---|
| `models/base.py` | `flash_attn_with_kvcache` → PyTorch SDPA shim | flash-attn 无 sm_120 wheel |
| `models/tensor_op.py` | `flashinfer.norm.rmsnorm` → 纯 PyTorch `layer_norm`；`minference` 改 try/except | flashinfer 无 sm_120 wheel |
| `models/glm.py` | `import vllm` → try/except | vllm 依赖链在 sm_120 上难装，Qwen 路径不需要 |
| `models/llama.py` | `import vllm`、`minference` → try/except | 同上 |
| `models/qwen.py` | 补 `self.cos_sin_cache = None` 占位 | `base.py` 在 ShadowKV 路径会传入此字段，GPU 版本 ShadowKVCache 实际不使用 |

编译需要的环境变量（避免 OOM Killer 杀 nvcc）：

```fish
set -x MAX_JOBS 2          # 只起 2 路 nvcc（15GB RAM 兜得住）
set -x NVCC_THREADS 1
set -x TORCH_CUDA_ARCH_LIST "12.0"   # 只为 Blackwell 编一份
python setup.py build_ext --inplace
```

### 测试脚本（均在 `rtx5060_tests/` 下）

| 脚本 | 作用 | 耗时 |
|---|---|---|
| `mini_test.py` | Qwen1.5-0.5B @ 4608 ctx，`full` vs `shadowkv` 双模式输出对比 | ~1 min |
| `scaling_test.py` | 扫 ctx ∈ {2K, 4K, 6K, 8K, 16K}，测 VRAM / prefill / decode tok/s | ~8 min |
| `niah_test.py` | 8K ctx，needle 插入深度 10/50/90%，验证稀疏检索不漏检 | ~4 min |

```fish
conda activate shadowkv
python rtx5060_tests/mini_test.py      # 最简 e2e
python rtx5060_tests/scaling_test.py   # 扩展性
python rtx5060_tests/niah_test.py      # 精度
```

### 结论

**✅ 算法正确性（NIAH）**：ShadowKV 与 Full Attention 在 3 个 needle 深度上的输出**逐字一致**（3/3）。`sparse_budget=256`（~3% 稀疏度）足以无损检索 8K 上下文中的任意位置信息。

**⚠️ 本硬件规模下 ShadowKV 是劣势**（符合预期，不是 bug）：

| 指标 | Full | ShadowKV | 评价 |
|---|---|---|---|
| Prefill @ 16K | 1.97 s | 7.72 s | SVD 主导，~5× 慢 |
| Decode @ 16K | 41 tok/s | 27 tok/s | 慢 30-50% |
| Peak VRAM @ 16K | 2.72 GB | 3.06 GB | 多 0.34 GB |

原因：Qwen1.5-0.5B 的 full KV cache @ 16K 只有 ~1.6 GB，而 ShadowKV 的辅助结构（`k/v_cache_buffer`、`U/SV`、landmark、copy_stream buffer）常数项已经接近这个数。**ShadowKV 的收益在 "KV cache 本身变成瓶颈" 之后才出现**——估算显示 Qwen1.5-0.5B 的 VRAM 反转点在 20-30K（超过 8GB 卡 full 模式上限）。论文主战场 Llama-3-8B @ 128K 的 full KV 就是 16GB，那里 ShadowKV 才有 8-10× 的 VRAM 收益。

**🎯 正面意义**：证明 RTX 5060 Laptop + sm_120 + CUDA 12.8 能正确编译和运行 ShadowKV 的全部 CUDA kernel；稀疏检索算法在小模型上也**完全无损**；为后续在更强硬件上测性能红利打通了通路。

📄 **完整报告**：
- [`rtx5060_tests/RTX5060_PORT_REPORT.md`](rtx5060_tests/RTX5060_PORT_REPORT.md) — 编译修复、源码修改、首次 e2e
- [`rtx5060_tests/SCALING_NIAH_REPORT.md`](rtx5060_tests/SCALING_NIAH_REPORT.md) — Scaling 扫描 + NIAH 精度

---

## Environment Set Up
To reproduce the results in the paper, you need to set up the environment as follows with a single A100 GPU:
```bash
# create env
conda create -n ShadowKV python=3.10 -y
conda activate ShadowKV

# install packages
pip install -r requirements.txt
pip install flash-attn --no-build-isolation

# nemo dependencies (for dataset building)
pip install wheel
pip install Cython
pip install youtokentome
pip install nemo_toolkit[all]==1.23

# flashinfer
pip install flashinfer -i https://flashinfer.ai/whl/cu121/torch2.3/

# cutlass
mkdir 3rdparty
git clone https://github.com/NVIDIA/cutlass.git 3rdparty/cutlass

# build kernels for ShadowKV
python setup.py build_ext --inplace
```
## Supported Models
Currently, we support the following LLMs:
- Llama-3-8B-1M: [gradientai/Llama-3-8B-Instruct-Gradient-1048k](https://huggingface.co/gradientai/Llama-3-8B-Instruct-Gradient-1048k)
- GLM-4-9B-1M: [THUDM/glm-4-9b-chat-1m](https://huggingface.co/THUDM/glm-4-9b-chat-1m)
- Llama-3.1-8B: [meta-llama/Meta-Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct)
- Yi-9B-200K: [01-ai/Yi-9B-200K](https://huggingface.co/01-ai/Yi-9B-200K)
- Phi-3-Mini-128K: [microsoft/Phi-3-mini-128k-instruct](https://huggingface.co/microsoft/Phi-3-mini-128k-instruct) (only NIAH test supported)
- Qwen2-7B-128K: [Qwen/Qwen2-7B-Instruct](https://huggingface.co/Qwen/Qwen2-7B-Instruct) (only NIAH test supported)

## Accuracy Evaluations
Here we provide an example to build the dataset and run evaluation for the [RULER](https://github.com/hsiehjackson/RULER) benchmark with Llama-3-8B-1M.

### Build Datasets
To build RULER dataset, please run the following command:
```bash
# build RULER
python -c "import nltk; nltk.download('punkt')"
cd data/ruler
bash create_dataset.sh "gradientai/Llama-3-8B-Instruct-Gradient-1048k" "llama-3"
```

### Run Evaluations
For the accuracy evaluation, please run the following command with 8xA100 GPUs:

```bash
# Full attention
OMP_NUM_THREADS=48 torchrun --standalone --nnodes=1 --nproc_per_node 8 test/eval_acc.py --datalen 131072 --method full --dataset_name "ruler/niah_single_1,ruler/niah_single_2,ruler/niah_single_3,ruler/niah_multikey_1,ruler/niah_multikey_2,ruler/niah_multiquery,ruler/niah_multivalue,ruler/vt,ruler/fwe,ruler/qa_1,ruler/qa_2" --model_name "gradientai/Llama-3-8B-Instruct-Gradient-1048k"

# ShadowKV
OMP_NUM_THREADS=48 torchrun --standalone --nnodes=1 --nproc_per_node 8 test/eval_acc.py --datalen 131072 --method shadowkv --dataset_name "ruler/niah_single_1,ruler/niah_single_2,ruler/niah_single_3,ruler/niah_multikey_1,ruler/niah_multikey_2,ruler/niah_multiquery,ruler/niah_multivalue,ruler/vt,ruler/fwe,ruler/qa_1,ruler/qa_2" --sparse_budget 2048 --rank 160 --chunk_size 8
```

#### Compatibility with MInference
ShadowKV is compatible with pre-filling acceleration techniques, such as MInference. To enable MInference, please add the `--minference` flag to the command. For example:

```bash
# Full attention with MInference
OMP_NUM_THREADS=48 torchrun --standalone --nnodes=1 --nproc_per_node 8 test/eval_acc.py --datalen 131072 --method full --dataset_name "ruler/niah_single_1,ruler/niah_single_2,ruler/niah_single_3,ruler/niah_multikey_1,ruler/niah_multikey_2,ruler/niah_multiquery,ruler/niah_multivalue,ruler/vt,ruler/fwe,ruler/qa_1,ruler/qa_2" --minference

# ShadowKV with MInference
OMP_NUM_THREADS=48 torchrun --standalone --nnodes=1 --nproc_per_node 8 test/eval_acc.py --datalen 131072 --method shadowkv --dataset_name "ruler/niah_single_1,ruler/niah_single_2,ruler/niah_single_3,ruler/niah_multikey_1,ruler/niah_multikey_2,ruler/niah_multiquery,ruler/niah_multivalue,ruler/vt,ruler/fwe,ruler/qa_1,ruler/qa_2" --sparse_budget 2048 --rank 160 --chunk_size 8 --minference
```

## Efficiency Evaluations
For the efficiency evaluation, please run the following command with a single A100 GPU:

```bash
python test/e2e.py --model_name "meta-llama/Meta-Llama-3.1-8B-Instruct" --datalen "122k"
```
## Citation
If you find ShadowKV useful or relevant to your project and research, please kindly cite our paper:

```bibtex
@article{sun2024shadowkv,
  title={ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference},
  author={Sun, Hanshi and Chang, Li-Wen and Bao, Wenlei and Zheng, Size and Zheng, Ningxin and Liu, Xin and Dong, Harry and Chi, Yuejie and Chen, Beidi},
  journal={arXiv preprint arXiv:2410.21465},
  year={2024}
}
```
