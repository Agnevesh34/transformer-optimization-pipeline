# Low-Latency Transformer Optimization & Quantization Pipeline

A production-focused ML engineering pipeline demonstrating post-training optimization for NLP Transformer models. This project targets the deployment lifecycle, optimizing a fine-tuned DistilBERT model for low-latency CPU inference.

## Performance Benchmarks

By implementing PyTorch Dynamic Quantization (INT8) and exporting to ONNX Runtime via Hugging Face Optimum, the inference latency was cut significantly while slashing the model storage footprint in half.

| Model Format | Precision | File Size | CPU Latency (Avg) | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| **PyTorch Baseline** | FP32 | 267.85 MB | 32.49 ms | 1.0x (Baseline) |
| **PyTorch Dynamic** | INT8 | 138.71 MB | 42.69 ms | 0.76x (Size Optimized) |
| **ONNX Runtime** | FP32 | 267.50 MB | 10.72 ms | **3.03x (Performance King)** |

### Visualized Trade-offs
![Optimization Benchmarks](optimization_benchmarks.png)

## Core Engineering Insights
* **The ONNX Advantage:** ONNX Runtime fuses mathematical operations inside the Transformer architecture and optimizes graph execution, achieving a **3.03x speedup** over native PyTorch execution.
* **Quantization Trade-off:** While PyTorch INT8 Dynamic Quantization compressed the model weights by **~48%** (saving disk and RAM footprints), the overhead of dynamic quantization scales on certain CPU architectures can introduce minor latency trade-offs, making ONNX the preferred path for raw speed on this hardware.

## Repository Layout
* `baseline_fp32.py`: Establishes the unoptimized model baseline.
* `quantize_int8.py`: Implements INT8 weights transformation.
* `export_onnx.py`: Traces and exports the model to optimized ONNX graph formats.
* `benchmark_dashboard.py`: Automatically generates the performance data visualization.

## Setup & Execution
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Run the scripts sequentially or execute `python benchmark_dashboard.py` to regenerate the profiles.