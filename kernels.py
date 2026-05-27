from numba import cuda
import numba
import numpy as np
import math
import cv2


@cuda.jit
def conv2d_kernel(img, out, kernel, k_h, k_w):
    i, j = cuda.grid(2)
    height = img.shape[0]
    width = img.shape[1]
    if i < height and j < width:
        half_h = k_h // 2
        half_w = k_w // 2
        acc = 0.0
        for ki in range(k_h):
            for kj in range(k_w):
                ii = i + ki - half_h
                jj = j + kj - half_w
                if 0 <= ii < height and 0 <= jj < width:
                    acc += img[ii, jj] * kernel[ki, kj]
        out[i, j] = acc


@cuda.jit
def conv2d_shared_kernel(img, out, kernel, k_h, k_w):
    s_img = cuda.shared.array(0, numba.float32)
    
    i, j = cuda.grid(2)
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    bw = cuda.blockDim.x
    bh = cuda.blockDim.y
    
    height = img.shape[0]
    width = img.shape[1]
    
    halo_h = k_h // 2
    halo_w = k_w // 2
    
    s_h = bw + 2 * halo_h
    s_w = bh + 2 * halo_w
    
    linear_tid = tx * bh + ty
    block_threads = bw * bh
    s_size = s_h * s_w
    
    start_i = i - tx - halo_h
    start_j = j - ty - halo_w
    
    for idx in range(linear_tid, s_size, block_threads):
        s_i = idx // s_w
        s_j = idx % s_w
        
        img_i = start_i + s_i
        img_j = start_j + s_j
        
        if 0 <= img_i < height and 0 <= img_j < width:
            s_img[idx] = img[img_i, img_j]
        else:
            s_img[idx] = 0.0

    cuda.syncthreads()

    if i < height and j < width:
        acc = 0.0
        for ki in range(k_h):
            for kj in range(k_w):
                s_i = tx + ki
                s_j = ty + kj
                acc += s_img[s_i * s_w + s_j] * kernel[ki, kj]
        out[i, j] = acc


@cuda.jit
def segmented_mean_kernel(img, means, tile_h, tile_w):
    ty, tx = cuda.grid(2)
    n_tiles_y = means.shape[0]
    n_tiles_x = means.shape[1]
    height = img.shape[0]
    width = img.shape[1]
    if ty < n_tiles_y and tx < n_tiles_x:
        start_y = ty * tile_h
        start_x = tx * tile_w
        end_y = start_y + tile_h
        end_x = start_x + tile_w
        if end_y > height:
            end_y = height
        if end_x > width:
            end_x = width
        s = 0.0
        count = 0
        for y in range(start_y, end_y):
            for x in range(start_x, end_x):
                s += img[y, x]
                count += 1
        means[ty, tx] = s / count if count > 0 else 0.0


def conv_gpu(img, kernel, threadsperblock=(16, 16)):
    img_dev = cuda.to_device(img)
    out_dev = cuda.device_array_like(img)
    kernel_dev = cuda.to_device(kernel)
    k_h, k_w = kernel.shape
    blockspergrid_x = math.ceil(img.shape[0] / threadsperblock[0])
    blockspergrid_y = math.ceil(img.shape[1] / threadsperblock[1])
    conv2d_kernel[(blockspergrid_x, blockspergrid_y), threadsperblock](
        img_dev, out_dev, kernel_dev, k_h, k_w
    )
    return out_dev.copy_to_host()


def conv_gpu_shared(img, kernel, threadsperblock=(16, 16)):
    img_dev = cuda.to_device(img)
    out_dev = cuda.device_array_like(img)
    kernel_dev = cuda.to_device(kernel)
    k_h, k_w = kernel.shape
    blockspergrid_x = math.ceil(img.shape[0] / threadsperblock[0])
    blockspergrid_y = math.ceil(img.shape[1] / threadsperblock[1])
    
    halo_h = k_h // 2
    halo_w = k_w // 2
    s_h = threadsperblock[0] + 2 * halo_h
    s_w = threadsperblock[1] + 2 * halo_w
    shared_mem_size = s_h * s_w * 4
    
    conv2d_shared_kernel[(blockspergrid_x, blockspergrid_y), threadsperblock, 0, shared_mem_size](
        img_dev, out_dev, kernel_dev, k_h, k_w
    )
    return out_dev.copy_to_host()


def segmented_mean_gpu(img, tile_h, tile_w, threadsperblock=(8, 8)):
    n_tiles_y = (img.shape[0] + tile_h - 1) // tile_h
    n_tiles_x = (img.shape[1] + tile_w - 1) // tile_w
    img_dev = cuda.to_device(img)
    means = np.zeros((n_tiles_y, n_tiles_x), dtype=np.float32)
    means_dev = cuda.to_device(means)
    blocks_y = math.ceil(n_tiles_y / threadsperblock[0])
    blocks_x = math.ceil(n_tiles_x / threadsperblock[1])
    segmented_mean_kernel[(blocks_y, blocks_x), threadsperblock](
        img_dev, means_dev, tile_h, tile_w
    )
    return means_dev.copy_to_host()


def conv_cpu(img, kernel):
    return cv2.filter2D(img, -1, kernel)


def segmented_mean_cpu(img, tile_h, tile_w):
    h, w = img.shape
    n_tiles_y = (h + tile_h - 1) // tile_h
    n_tiles_x = (w + tile_w - 1) // tile_w
    means = np.zeros((n_tiles_y, n_tiles_x), dtype=np.float32)
    for ty in range(n_tiles_y):
        for tx in range(n_tiles_x):
            start_y = ty * tile_h
            start_x = tx * tile_w
            end_y = min(start_y + tile_h, h)
            end_x = min(start_x + tile_w, w)
            means[ty, tx] = np.mean(img[start_y:end_y, start_x:end_x])
    return means

