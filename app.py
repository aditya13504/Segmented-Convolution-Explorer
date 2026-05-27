import os
import time
import cv2
import numpy as np
import gradio as gr
from numba import cuda
import pandas as pd

try:
    import cudf
    USE_CUDF = True
except ImportError:
    cudf = pd
    USE_CUDF = False

from kernels import conv_gpu, segmented_mean_gpu, conv_cpu, segmented_mean_cpu, conv_gpu_shared
from model import train_and_prune, predict_kernel

if not cuda.is_available():
    raise RuntimeError("CUDA is not available — run on a CUDA-enabled runtime (e.g., Colab GPU).")

print("Training and pruning KernelNet...")
CNN_MODEL, ACC_BEFORE, ACC_AFTER = train_and_prune()
print(f"KernelNet Training Complete. Accuracy Before Pruning: {ACC_BEFORE*100:.1f}%, After: {ACC_AFTER*100:.1f}%")

SESSION_LOGS = []

KERNELS = {
    'blur3': np.array([[1/9, 1/9, 1/9], [1/9, 1/9, 1/9], [1/9, 1/9, 1/9]], dtype=np.float32),
    'sharpen3': np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32),
    'edge3': np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32),
    'emboss3': np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32),
    'gaussian3': np.array([[1/16, 2/16, 1/16], [2/16, 4/16, 2/16], [1/16, 2/16, 1/16]], dtype=np.float32),
    'sobel_x': np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32),
    'sobel_y': np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32),
}

def run_benchmark(gray_orig, kernel, tile_size):
    results = []
    
    _ = conv_gpu(gray_orig, kernel)
    _ = conv_gpu_shared(gray_orig, kernel)
    
    h, w = gray_orig.shape
    size_str = f"{w}x{h}"
    
    t0 = time.time()
    conv_c = conv_cpu(gray_orig, kernel)
    _ = segmented_mean_cpu(conv_c, tile_size, tile_size)
    t_cpu = time.time() - t0
    
    t0 = time.time()
    conv_g = conv_gpu(gray_orig, kernel)
    _ = segmented_mean_gpu(conv_g.astype(np.float32), tile_size, tile_size)
    t_gpu_global = time.time() - t0
    
    t0 = time.time()
    conv_s = conv_gpu_shared(gray_orig, kernel)
    _ = segmented_mean_gpu(conv_s.astype(np.float32), tile_size, tile_size)
    t_gpu_shared = time.time() - t0
    
    speedup_shared = t_cpu / t_gpu_shared if t_gpu_shared > 0 else 0
    results.append([size_str, round(t_cpu, 4), round(t_gpu_global, 4), round(t_gpu_shared, 4), round(speedup_shared, 2)])
        
    return results

def process(input_image, kernel_choice, tile_size):
    if input_image is None:
        raise ValueError('Please upload an image')

    img_rgb = input_image.copy()
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    
    cnn_pred, cnn_conf = predict_kernel(CNN_MODEL, img_bgr)
    
    if kernel_choice == 'Auto (CNN Recommended)':
        kernel_name = cnn_pred
    else:
        kernel_name = kernel_choice
        
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    kernel = KERNELS[kernel_name].astype(np.float32)

    t0 = time.time()
    conv_c = conv_cpu(gray, kernel)
    t_conv_cpu = time.time() - t0

    t0 = time.time()
    _ = segmented_mean_cpu(conv_c, tile_size, tile_size)
    t_mean_cpu = time.time() - t0

    _ = conv_gpu(gray, kernel)
    _ = conv_gpu_shared(gray, kernel)

    t0 = time.time()
    conv = conv_gpu(gray, kernel)
    t_conv_global = time.time() - t0

    t0 = time.time()
    means = segmented_mean_gpu(conv.astype(np.float32), tile_size, tile_size)
    t_mean = time.time() - t0

    t0 = time.time()
    conv_shared = conv_gpu_shared(gray, kernel)
    t_conv_shared = time.time() - t0

    conv_uint8 = np.clip(conv, 0, 255).astype(np.uint8)
    overlay = cv2.cvtColor(conv_uint8, cv2.COLOR_GRAY2BGR)

    h, w = conv.shape
    n_tiles_y, n_tiles_x = means.shape
    for ty in range(n_tiles_y):
        for tx in range(n_tiles_x):
            y0 = ty * tile_size
            x0 = tx * tile_size
            y1 = min(y0 + tile_size - 1, h - 1)
            x1 = min(x0 + tile_size - 1, w - 1)
            cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 255, 0), 1)
            label = f"{int(means[ty, tx])}"
            cv2.putText(overlay, label, (x0 + 2, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)

    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    tot_cpu = t_conv_cpu + t_mean_cpu
    tot_gpu_global = t_conv_global + t_mean
    tot_gpu_shared = t_conv_shared + t_mean
    
    speedup_global = tot_cpu / tot_gpu_global if tot_gpu_global > 0 else 0
    speedup_shared = tot_cpu / tot_gpu_shared if tot_gpu_shared > 0 else 0

    timings = (
        f"CPU: conv: {t_conv_cpu:.3f}s, mean: {t_mean_cpu:.3f}s (Total: {tot_cpu:.3f}s)\n"
        f"GPU (Global): conv: {t_conv_global:.3f}s, mean: {t_mean:.3f}s (Total: {tot_gpu_global:.3f}s)\n"
        f"GPU (Shared): conv: {t_conv_shared:.3f}s, mean: {t_mean:.3f}s (Total: {tot_gpu_shared:.3f}s)\n"
        f"Speedup vs Shared: {speedup_shared:.2f}x"
    )

    benchmark_results = run_benchmark(gray, kernel, tile_size)

    global SESSION_LOGS
    SESSION_LOGS.append({
        'Image Size': f"{img_bgr.shape[1]}x{img_bgr.shape[0]}",
        'Selected Mode': kernel_choice,
        'Applied Kernel': kernel_name,
        'CNN Confidence': round(cnn_conf, 3),
        'GPU Timing (s)': round(tot_gpu_shared, 4)
    })
    
    df = cudf.DataFrame(SESSION_LOGS)
    summary_df = df.to_pandas() if USE_CUDF else df

    return conv_uint8, overlay_rgb, timings, benchmark_results, summary_df

with gr.Blocks(title="Segmented Convolution Explorer") as iface:
    gr.Markdown("# Segmented Convolution Explorer")
    gr.Markdown("GPU-accelerated demo: compares Numba CUDA kernels vs CPU for convolution and segmented mean.")
    
    with gr.Tabs():
        with gr.TabItem("Demo"):
            with gr.Row():
                with gr.Column():
                    input_image = gr.Image(type='numpy', label='Input Image')
                    kernel_radio = gr.Radio(['Auto (CNN Recommended)'] + list(KERNELS.keys()), label='Convolution Kernel', value='Auto (CNN Recommended)')
                    tile_dropdown = gr.Dropdown(choices=[8, 16, 24, 32, 48, 64, 128, 256], value=32, label='Tile Size (px)')
                    base_dir = os.path.dirname(os.path.abspath(__file__))
                    examples = gr.Examples(examples=[[os.path.join(base_dir, "images", "lena.png"), "Auto (CNN Recommended)", 32], [os.path.join(base_dir, "images", "chest_xray.jpg"), "Auto (CNN Recommended)", 16]], inputs=[input_image, kernel_radio, tile_dropdown])
                    btn = gr.Button("Process & Benchmark")
                
                with gr.Column():
                    out_conv = gr.Image(type='numpy', label='Convolved (grayscale)')
                    out_overlay = gr.Image(type='numpy', label='Overlay with tile means')
                    out_timings = gr.Textbox(label='Execution Timings', lines=4)
                    out_benchmark = gr.Dataframe(headers=["Image Size", "CPU Time (s)", "GPU (Global) (s)", "GPU (Shared) (s)", "Speedup (Shared)"], label="Benchmark (Actual Image Size)")
                    
        with gr.TabItem("Session Analytics"):
            gr.Markdown("## KernelNet (CNN) Details")
            gr.Markdown(f"**Accuracy Before Pruning**: {ACC_BEFORE*100:.1f}%\n\n**Accuracy After Pruning (25% reduction)**: {ACC_AFTER*100:.1f}%")
            gr.Markdown("## Inference Logs (cuDF)")
            out_logs = gr.Dataframe(label="Session Logs")

    btn.click(fn=process, inputs=[input_image, kernel_radio, tile_dropdown], outputs=[out_conv, out_overlay, out_timings, out_benchmark, out_logs])

def main():
    iface.launch(share=True)

if __name__ == '__main__':
    main()
