# M1 Layer Roofline Benchmarking (`benchmark_roofline.py`)

A standalone Python benchmark for measuring per-layer execution latency and attained compute throughput ($\text{GFLOP/s}$) of a compact Vision Transformer-style block across **CPU**, **MPS (Metal Performance Shaders)**, and **Core ML** on Apple Silicon (M1), plotted against a hardware **Roofline model**.

---

## Overview

`benchmark_roofline.py` isolates five representative neural network layers (`patch_conv`, `qkv_proj`, `attn_out`, `ffn_up`, and `ffn_down`) from a lightweight vision block (`SmallVisionBlock`) and evaluates each layer independently across available backends:

* **CPU** (`torch.device("cpu")`)
* **MPS** (`torch.device("mps")`, when available on macOS)
* **Core ML** (`coremltools` ML Program using `ComputeUnit.ALL` across CPU, GPU, and Apple Neural Engine)

For each `(layer, backend)` pair, the script:
1. Computes theoretical MACs, $\text{FLOPs}$ ($2 \times \text{MACs}$), minimum memory traffic (input + output + weights in FP32 bytes), and **Arithmetic Intensity ($\text{AI}$)** in $\text{FLOPs/Byte}$.
2. Runs warmup passes followed by timed iterations (using `torch.mps.synchronize()` on MPS) and records median latency.
3. Calculates attained performance ($\text{GFLOP/s}$) and compares it against an M1 reference Roofline ceiling ($67.0\text{ GB/s}$ DRAM bandwidth and approximate backend peak compute ceilings).
4. Saves a log-log Roofline plot to `m1_roofline.png` in the working directory.

---

## Model & Layer Breakdown

Default input: single RGB image tensor of shape `[1, 3, 224, 224]`, yielding $196$ patch tokens ($14 \times 14$ grid with $16 \times 16$ patches) and `embed_dim = 256`, `mlp_dim = 1024`.

| Layer Name | Module Type | Input Shape | Output Shape |
| :--- | :--- | :--- | :--- |
| `patch_conv` | `nn.Conv2d(3, 256, k=16, s=16)` | `[1, 3, 224, 224]` | `[1, 256, 14, 14]` |
| `qkv_proj` | `nn.Linear(256, 768)` | `[1, 196, 256]` | `[1, 196, 768]` |
| `attn_out` | `nn.Linear(256, 256)` | `[1, 196, 256]` | `[1, 196, 256]` |
| `ffn_up` | `nn.Linear(256, 1024)` | `[1, 196, 256]` | `[1, 196, 1024]` |
| `ffn_down` | `nn.Linear(1024, 256)` | `[1, 196, 1024]` | `[1, 196, 256]` |

---

## Requirements

* **Hardware:** Apple Silicon Mac (tested on M1 MacBook Air; runs CPU-only on non-MPS systems)
* **Python:** 3.10 – 3.12
* **Dependencies:**
  * `torch`
  * `numpy`
  * `coremltools`
  * `matplotlib`

### Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch numpy coremltools matplotlib
```

---

## Usage

Run the benchmark directly from the repository root:

```bash
python benchmark_roofline.py
```

### Example Console Output

```text
patch_conv | cpu    | AI= 48.49 FLOP/B | Lat= 0.137 ms | Perf= 560.51 GFLOP/s
patch_conv | mps    | AI= 48.49 FLOP/B | Lat= 0.790 ms | Perf=  97.57 GFLOP/s
patch_conv | coreml | AI= 48.49 FLOP/B | Lat= 0.282 ms | Perf= 273.38 GFLOP/s
qkv_proj   | cpu    | AI= 48.49 FLOP/B | Lat= 0.075 ms | Perf=1025.32 GFLOP/s
...
Saved Roofline plot to m1_roofline.png
```

### Generated Artifact

* **`m1_roofline.png`** — Log-log Roofline chart showing:
  * Dashed memory-bandwidth slope ($\text{AI} \times 67.0\text{ GB/s}$)
  * Reference compute ceilings for CPU ($120\text{ GFLOP/s}$), MPS ($2600\text{ GFLOP/s}$), and Core ML ($5500\text{ GFLOP/s}$)
  * Annotated scatter points for every measured `(layer, backend)` combination

---

## Configuration & Customization

You can adjust hardware reference ceilings and workload dimensions directly in `benchmark_roofline.py`:

* **Hardware Constants (top of file):**
  * `DRAM_BW_GBPS`: Memory bandwidth ceiling in $\text{GB/s}$ (`67.0` for base M1).
  * `PEAK_GFLOPS_REF`: Reference peak compute ceilings used for visual context on the plot.
* **Model Dimensions (`main()`):**
  * `batch_size` (default: `1`)
  * `embed_dim` (default: `256`)
  * `mlp_dim` (default: `1024`)
* **Timing Iterations (`time_torch_layer` / `time_coreml_layer`):**
  * Adjust `warmup` and `iters` to balance runtime against measurement stability.

---

## Notes & Caveats

* **Small Tensor Dispatch Overhead:** At `batch_size = 1` and `embed_dim = 256`, individual layers are small enough that kernel launch and framework dispatch overhead on MPS and Core ML can exceed pure matrix-multiplication time, making CPU appear faster on single small layers. Increasing `batch_size` or `embed_dim` shifts workloads toward the compute-bound regime.
* **First-Run Core ML Compilation:** `ct.convert` compiles each layer into a Core ML `mlprogram` before warmup and timing loops begin. Conversion time is excluded from reported layer latency (`Lat`), though script startup will take a few seconds per layer.
* **`coremltools` Version Notices:** If running newer versions of `torch`, `scikit-learn`, or `xgboost`, `coremltools` may emit compatibility warnings on startup. These warnings do not affect PyTorch `Conv2d`/`Linear` conversion in this benchmark.
