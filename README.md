<div align="center">

# DUET

**Discrete Weight Updates for Extreme Low-Bit Training without Master Weights**

Seung-gyeom Kim &nbsp;·&nbsp; Sukmin Yun<br>
Hanyang University

[![arXiv](https://img.shields.io/badge/arXiv-2612.18371-B31B1B)](https://arxiv.org/abs/2612.18371)
[![Project Page](https://img.shields.io/badge/Project-Page-2563EB)](https://hyu-vail.github.io/DUET)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E)](https://huggingface.co/HYU-VAIL)
[![License](https://img.shields.io/badge/License-Apache%202.0-238636)](LICENSE)

[Results](#results) &nbsp;·&nbsp; [Quick start](#quick-start) &nbsp;·&nbsp; [Training](#training) &nbsp;·&nbsp; [Inference](#inference) &nbsp;·&nbsp; [Configuration](#configuration) &nbsp;·&nbsp; [Citation](#citation)

</div>

**DUET trains ternary and binary models without full-precision master weights.** It stores quantized weights as packed codes and learned scales. At each step, the optimizer selects weights in each output channel and moves them one level up or down.

We fine-tuned **Qwen3-235B-A22B on four H200 GPUs**, using **102.9 GiB per GPU** and reaching **90.15%** average zero-shot accuracy across eight commonsense benchmarks.

## Results

### Qwen3 fine-tuning

We fine-tuned [CAT-Q](https://huggingface.co/IntelLabsChina/CAT-Q) ternary checkpoints on Commonsense170K with compressed optimizer states. Memory is the peak per GPU on four H200s.

| Model | Architecture | Avg. accuracy ↑ | Peak memory / GPU ↓ |
|:---|:---|---:|---:|
| Qwen3-8B | Dense | 83.43% | 11.1 GiB |
| Qwen3-14B | Dense | 86.84% | 16.1 GiB |
| Qwen3-32B | Dense | 89.92% | 26.0 GiB |
| Qwen3-30B-A3B | MoE | 86.03% | 23.4 GiB |
| **Qwen3-235B-A22B** | **MoE** | **90.15%** | **102.9 GiB** |

### Llama-3.2-1B quantization-aware training

We [trained a ternary Llama-3.2-1B](#quantizing-a-pretrained-model) on 10B English tokens from Ultra-FineWeb. DUET reached **52.0%** average zero-shot accuracy with both FP32 and compressed optimizer states.

| Method | FP32 optimizer states ↑ | Compressed optimizer states ↑ |
|:---|---:|---:|
| DQT | 41.3% | 41.3% |
| ECO | 49.7% | 42.6% |
| **DUET** | **52.0%** | **52.0%** |

We averaged accuracy across ARC-E, ARC-C, HellaSwag, PIQA and WinoGrande. See [Table 3](https://arxiv.org/pdf/2612.18371#page=10) for individual scores and the BF16 and STE baselines.

<details>
<summary><strong>Pretraining results on C4</strong></summary>

Validation loss after training from scratch with FP32 optimizer states. Lower is better.

| Model | Weights | STE | ECO | DUET ↓ |
|:---|:---|---:|---:|---:|
| Llama-200M | Ternary | 3.0401 | 3.0737 | **2.9821** |
| Llama-200M | Binary | 3.1596 | 3.1934 | **3.0646** |
| Gemma-3 1B | Ternary | 3.028 | 3.105 | **2.992** |

All three runs use 20B tokens. See the [paper](https://arxiv.org/abs/2612.18371) for the 30M–100M models and ablations.

</details>

## Quick start

Fine-tune **Qwen3-14B** on Commonsense170K with four GPUs using [`configs/finetune.yaml`](configs/finetune.yaml).

<a id="installation"></a>

### 1. Install dependencies

Training requires NVIDIA GPUs with BF16 support. We tested Python 3.10, PyTorch 2.13 and Transformers 5.14.

```bash
pip install -r requirements.txt
```

### 2. Prepare the dataset and checkpoint

```bash
python tools/prepare_commonsense.py data/commonsense
python tools/convert.py Qwen/Qwen3-14B checkpoints/qwen3-14b --catq qwen3-14B
```

### 3. Fine-tune

```bash
torchrun --nproc_per_node 4 -m duet.train configs/finetune.yaml
```

> [!NOTE]
> The fine-tuning runs in Tables 1 and 2 used a different `code.accumulation` mode from the default, `adama`. See [`CodeConfig`](duet/layer.py) for all modes.

### 4. Evaluate

```bash
torchrun --nproc_per_node 4 tools/evaluate.py runs/qwen3-14b/ternary --exact
```

For comparisons with the paper, keep the default batch size of 16. The evaluator uses the end-of-sequence token from `config.json` to match training-time evaluation.

<details>
<summary><strong>Evaluate an existing DUET checkpoint</strong></summary>

Prepare the commonsense data as in step 2 and skip conversion and training. Set the process count to the number of GPUs.

```bash
torchrun --standalone --nproc_per_node 2 tools/evaluate.py /path/to/Qwen3-8B-DUET-Commonsense --exact
```

</details>

## Training

### Fine-tuning

All five Qwen3 models share the same configuration. Choose the matching `--catq` value during conversion, then set `model` and `output` for your run.

| Hugging Face model | `--catq` |
|:---|:---|
| `Qwen/Qwen3-8B` | `qwen3-8b` |
| `Qwen/Qwen3-14B` | `qwen3-14B` |
| `Qwen/Qwen3-32B` | `qwen3-32B` |
| `Qwen/Qwen3-30B-A3B` | `qwen3-moe-30B-A3B` |
| `Qwen/Qwen3-235B-A22B` | `qwen3-moe-235B-A22B` |

```bash
python tools/convert.py Qwen/Qwen3-8B checkpoints/qwen3-8b --catq qwen3-8b
torchrun --nproc_per_node 4 -m duet.train configs/finetune.yaml \
    model=checkpoints/qwen3-8b output=runs/qwen3-8b
```

With `--catq`, all weights come from the ternary GGUF file of CAT-Q; only the config and the tokenizer of the Qwen3 model are downloaded. Without `--catq`, the converter rounds the original weights to ternary values. You can also set `model` to a packed DUET checkpoint on [Hugging Face](https://huggingface.co/HYU-VAIL).

### Quantizing a pretrained model

Convert Llama-3.2-1B to ternary weights and continue training on 10B tokens of Ultra-FineWeb. The [QAT configuration](configs/llama-3.2-1b-qat.yaml) uses compressed optimizer states by default and trains the embeddings.

```bash
python tools/convert.py meta-llama/Llama-3.2-1B checkpoints/llama-3.2-1b
python tools/prepare_text.py data/ultrafineweb --source ultrafineweb --files 23 \
    --tokenizer meta-llama/Llama-3.2-1B --row 1024
torchrun --nproc_per_node 4 -m duet.train configs/llama-3.2-1b-qat.yaml
```

To run QAT with FP32 optimizer states, use the same data and starting checkpoint with a separate output directory.

```bash
torchrun --nproc_per_node 4 -m duet.train configs/llama-3.2-1b-qat.yaml \
    code.compress=false code.accumulation=buffer output=runs/llama-3.2-1b-qat-fp32
```

We [unpacked the checkpoint](#inference) for evaluation with [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

### Pretraining

Train a ternary Llama-30M from scratch on C4. Append `code.binary=true` to the training command for binary weights.

```bash
python tools/prepare_text.py data/c4 --files 20
torchrun --nproc_per_node 4 -m duet.train configs/llama-30m/pretrain.yaml
```

Each configuration includes its data preparation command.

| Model | Configurations |
|:---|:---|
| Llama | [30M](configs/llama-30m/pretrain.yaml) · [50M](configs/llama-50m/pretrain.yaml) · [100M](configs/llama-100m/pretrain.yaml) · [200M](configs/llama-200m/pretrain.yaml) |
| Gemma-3 | [1B](configs/gemma-1b/pretrain.yaml) |

### Run outputs and resuming

The [quick start](#quick-start) writes the following files under `runs/qwen3-14b/`. Set `output` to choose a different directory.

| Path | Contents |
|:---|:---|
| `config.yaml` | Training configuration, including defaults and command-line overrides |
| `train.log` | Training progress, validation loss and checkpoint messages |
| `ternary/` | Final packed model and tokenizer |

Set `save_every` to the number of steps between checkpoints. Each GPU writes its own checkpoint file. To resume, use the same `output` directory and GPU count. Training picks up from the latest saved step, updates `config.yaml` and appends to `train.log`.

## Inference

Load a packed checkpoint as a Transformers model. The inference kernels use 2-bit codes in GPU memory.

```python
from duet.inference import load

model = load("runs/qwen3-14b/ternary", device="cuda")
```

| Mode | How it works |
|:---|:---|
| Default | Multiplies directly from packed codes for short inputs. Long inputs use a temporary BF16 matrix per layer. |
| `exact=True` | Unpacks each layer to BF16 for every product. Use this mode or `tools/evaluate.py --exact` for comparisons with an unpacked model. |

The first call for each shape tunes the kernels and can take a few seconds. Packed kernels accumulate in FP32 and round to BF16. Small numerical differences across kernels or GPU runs can change the answer in beam search.

<details>
<summary><strong>Export to BF16 and evaluate across GPUs</strong></summary>

For tools that expect a standard Transformers checkpoint, unpack the model first.

```bash
python tools/unpack.py runs/qwen3-14b/ternary runs/qwen3-14b/hf
```

The evaluator loads one packed model per GPU. For an unpacked model, `--device-map auto` distributes the model across GPUs and `--threads 4` runs several batches concurrently.

```bash
python tools/evaluate.py runs/qwen3-14b/hf --device-map auto --threads 4
```

</details>

## Configuration

Override any YAML option with `key=value` on the command line. See [`Config`](duet/train.py) for training options and [`CodeConfig`](duet/layer.py) for `code.*` options.

### Gradient accumulation

If a batch does not fit in memory, set `micro_batch` to the number of rows per GPU per backward pass. For dense layers, the modes differ in when they square each gradient contribution.

| `code.accumulation` | Second-moment statistic | Keeps gradients until the step ends |
|:---|:---|:---:|
| `adama` (default) | Square each GPU's contribution for each micro-batch, then sum | No |
| `buffer` | Sum across all GPUs and micro-batches, then square | Yes |

All modes sum the contributions for the first moment. For MoE experts, tokens from all GPUs reach the owning GPU before gradient computation, so `adama` squares the sum over GPUs for each micro-batch.

<details>
<summary><strong>Multi-GPU training with ZeRO</strong></summary>

The `zero` option controls how dense layers are distributed. MoE experts are always split across GPUs.

| `zero` | Optimizer state | Weights | Summed gradient |
|:---|:---|:---|:---|
| `0` | Replicated | Replicated | Every GPU |
| `1` | Sharded | Replicated | Every GPU |
| `2` | Sharded | Replicated | Owner only |
| `3` (default) | Sharded | Sharded | Owner only |

Different reduction orders can lead to small differences in loss and discrete updates across stages.

</details>

<details>
<summary><strong>FP32 optimizer states and <code>torch.compile</code></strong></summary>

Set `code.compress=false` and `code.accumulation=buffer` to keep both moments as FP32 matrices. On dense models with ZeRO stages 0–2, `compile=true` compiles the transformer blocks with their ternary layers. Each layer keeps its packed codes and scales and decodes a temporary weight separately for forward and backward. With `zero=2`, each layer sends its gradient to its owner during backward. The first steps include compilation time.

```bash
torchrun --nproc_per_node 4 -m duet.train configs/finetune.yaml \
    model=checkpoints/qwen3-8b output=runs/qwen3-8b-fp32 \
    code.compress=false code.accumulation=buffer zero=2 compile=true
```

</details>

## Checkpoint format

Training writes a packed checkpoint to `<output>/ternary`. Each quantized projection has two tensors.

| Tensor | Storage |
|:---|:---|
| `<layer>.code` | Five base-3 digits per byte, lowest digit first |
| `<layer>.scale` | One scale per group of 128 input weights in each row |

## Code

| File | Purpose |
|:---|:---|
| [`duet/train.py`](duet/train.py) | Training loop and configuration |
| [`duet/layer.py`](duet/layer.py) | Quantized linear layers and discrete weight updates |
| [`duet/kernels.py`](duet/kernels.py) | Triton kernels for packed weights and 8-bit moments |
| [`duet/optim.py`](duet/optim.py) | Learning-rate schedules and AdamW for continuous parameters |
| [`duet/parallel.py`](duet/parallel.py) | Dense layer distribution across GPUs |
| [`duet/moe.py`](duet/moe.py) | Mixture-of-experts routing and expert parallelism |
| [`duet/inference.py`](duet/inference.py) | Packed model loading and inference kernels |
| [`tools/`](tools/) | Conversion, data preparation and evaluation |

Run the tests on CPU with `pytest tests`.

## Citation

```bibtex
@article{kim2026discrete,
  title={Discrete Weight Updates for Extreme Low-Bit Training without Master Weights},
  author={Kim, Seung-gyeom and Yun, Sukmin},
  journal={arXiv preprint arXiv:2612.18371},
  year={2026}
}
```
