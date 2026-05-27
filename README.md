# Segmented Convolution Explorer

>A small demo that compares CPU vs GPU (Numba CUDA) implementations of 2D convolution and a tiled/segmented mean operation. It includes a tiny CNN (`KernelNet`) that recommends a convolution kernel for an input image, trains on synthetic data, applies pruning, and is used by the Gradio UI to propose a kernel automatically.

---

## Features

- GPU-accelerated convolution and segmented mean using Numba CUDA kernels (`kernels.py`).
- CPU reference implementations using OpenCV / NumPy for correctness comparison.
- A compact PyTorch CNN (`model.py`) trained on synthetic images to predict which kernel is suitable for a given image.
- Interactive demo and benchmarking UI powered by Gradio (`app.py`).
- Example images in the `images/` folder for quick testing.

---

## Repository Structure

- [app.py](app.py): Gradio demo, orchestration, benchmarking, session logging, and main entry point.
- [model.py](model.py): `KernelNet` definition, synthetic-data generator, training, pruning, and `predict_kernel()` helper.
- [kernels.py](kernels.py): Numba CUDA kernels (`conv2d_kernel`, `conv2d_shared_kernel`, `segmented_mean_kernel`) and CPU fallbacks (`conv_cpu`, `segmented_mean_cpu`).
- [requirements.txt](requirements.txt): Python dependency list used by the project.
- images/: example images used by the demo (e.g., `lena.png`, `chest_xray.jpg`).

---

## Quick Requirements

This project is built for a CUDA-enabled environment. At minimum you will need:

- Python 3.8+ (3.10/3.11 recommended)
- CUDA-enabled GPU with CUDA toolkit installed
- Numba with CUDA support
- PyTorch with a CUDA build (if you want GPU-accelerated model training/inference)
- OpenCV, NumPy, Gradio

The provided `requirements.txt` includes `cudf-cu12` and other packages. Installing `cudf` (RAPIDS) can be system-specific; if you cannot install RAPIDS/cuDF, the code gracefully falls back to `pandas` for session analytics.

Install the Python requirements (note: adapt the `cudf`/`torch` lines per your CUDA version):

```bash
python -m venv .venv
# On Windows
.\.venv\Scripts\activate
# On macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
# If PyTorch install fails from requirements, install from https://pytorch.org/ with the matching CUDA version
```

If `cudf` fails to install, remove/comment `cudf-cu12` from `requirements.txt` and re-run `pip install -r requirements.txt` — the app will use `pandas` instead.

---

## Running the Demo

Run the Gradio demo with:

```bash
python app.py
```

Notes:

- On startup `app.py` calls `train_and_prune()` (from `model.py`) to train `KernelNet` on synthetic data and prune weights. This prints training progress and returns the model and two accuracy numbers (before/after pruning). Training is intentionally small but may still take time depending on your machine.
- `app.py` will raise `RuntimeError("CUDA is not available — run on a CUDA-enabled runtime (e.g., Colab GPU).")` if it cannot find a CUDA device. To experiment without a GPU you can comment out that check, but GPU kernels in `kernels.py` require Numba CUDA to run.

### Gradio UI Overview

- Upload an image (or use an example from `images/`).
- Choose a kernel or select `Auto (CNN Recommended)` to let `KernelNet` propose a kernel.
- Choose a tile size (affects the segmented/tiled mean computations).
- Click `Process & Benchmark` to run CPU and GPU variants and see timings, overlays, and per-session logs.

Outputs provided by the demo include:

- Convolved grayscale image (uint8)
- Overlay with tile boundaries and tile means
- Execution timings and measured benchmark table
- Session logs (optionally using cuDF if available)

---

## Implementation Details

### `model.py` (KernelNet)

- `KernelNet` is a small CNN: Conv -> Pool -> Conv -> Pool -> FC -> FC predicting 7 classes (each class maps to one kernel).
- `generate_synthetic_data()` creates simple 64×64 grayscale images with geometric patterns and applies different kernels to produce labeled examples for training.
- `train_and_prune()` trains the network, evaluates validation accuracy, performs global unstructured L1 pruning (50%), restores original weights into `weight_orig` before retraining, and reports accuracy before/after pruning. The function returns the trained `model` and two floats `acc_before`, `acc_after`.
- `predict_kernel(model, image_bgr)` resizes and normalizes an input BGR image, runs a forward pass, and returns a kernel name plus a confidence score.

### `kernels.py` (Numba CUDA kernels)

- `conv2d_kernel`: a straightforward GPU kernel where each thread computes one output pixel reading from global memory.
- `conv2d_shared_kernel`: a shared-memory optimized variant that copies a local tile (including halo) into shared memory before computing convolutions — usually faster for larger kernels and properly-tuned block sizes.
- `segmented_mean_kernel`: computes the mean value per fixed-size tile (tile_h × tile_w). The host helper `segmented_mean_gpu` prepares the arrays and launches this kernel.
- Host fallbacks: `conv_cpu` (uses `cv2.filter2D`) and `segmented_mean_cpu` (NumPy loops and `np.mean`) for correctness comparisons and benchmarking.

Important implementation notes:

- `conv_gpu_shared` computes a `shared_mem_size` in bytes and launches the shared kernel with dynamic shared memory. The helper already takes care of converting arrays to device arrays and copying results back.
- Thread/block layout and shared memory sizing are parameters that can be tuned for your GPU architecture.

---

## Programmatic API (useful for scripting)

The main processing function in `app.py` is `process(input_image, kernel_choice, tile_size)` and returns:

```python
conv_uint8, overlay_rgb, timings, benchmark_results, summary_df = process(input_image, kernel_choice, tile_size)
```

- `conv_uint8`: convolved grayscale image clipped to uint8
- `overlay_rgb`: RGB image showing tile rectangles and means
- `timings`: human-readable timing summary string
- `benchmark_results`: list suitable for display in the Gradio table (CPU/GPU times)
- `summary_df`: a pandas/cudf DataFrame containing session logs

You can reuse `run_benchmark(gray, kernel, tile_size)` to get a single-case benchmark across CPU, GPU global, and GPU shared implementations.

---

## Tips, Troubleshooting, and Tuning

- If you see `RuntimeError: CUDA is not available`, verify your CUDA driver/toolkit and that Numba can see the device. On Windows, ensure the NVIDIA drivers and CUDA toolkit versions are compatible with the Numba/CUDA toolchain you installed.
- To skip model training at startup (faster demo), modify `app.py` to load a pre-trained state dict instead of calling `train_and_prune()`:

```python
# Example: save after a training run in model.py
torch.save(CNN_MODEL.state_dict(), "kernelnet.pth")

# Later, instead of calling train_and_prune():
model = KernelNet()
model.load_state_dict(torch.load("kernelnet.pth"))
model.eval()
```

- If cuDF installation is problematic, remove `cudf-cu12` from `requirements.txt`. The code will use `pandas` as a fallback for session logs.
- Pay attention to color-space conversions: OpenCV loads images in BGR; Gradio provides RGB. `app.py` converts between these appropriately but be careful if you change input handling.

---

## Examples

Use the included images in `images/` for quick experiments: `lena.png` and `chest_xray.jpg`.

Programmatically, you can call `process()` from `app.py` after importing it in a Python REPL (provide a NumPy RGB image), or simply use the Gradio UI to run benchmarks.

---

## Contributing

Contributions are welcome. Please open issues or PRs with focused changes. If you add larger performance experiments (e.g., autotuning thread/block sizes or measuring memory-bandwidth bound regimes), include scripts and reproducible commands.

---

## License

This project is provided as-is for educational/demo purposes. Add your preferred license if you plan to publish or share widely.
