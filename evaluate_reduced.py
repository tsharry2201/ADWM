import os
import h5py
import json
import numpy as np
import scipy.io as sio
import cv2
from math import sqrt

# ----------------- 工具函数 (完全按照metrics.py的计算方法) -----------------
def sam(img1, img2):
    """SAM for 3D image, shape (H, W, C); uint or float[0, 1]"""
    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    assert img1.ndim == 3 and img1.shape[2] > 1, "image n_channels should be greater than 1"
    img1_ = img1.astype(np.float64)
    img2_ = img2.astype(np.float64)
    inner_product = (img1_ * img2_).sum(axis=2)
    img1_spectral_norm = np.sqrt((img1_ ** 2).sum(axis=2))
    img2_spectral_norm = np.sqrt((img2_ ** 2).sum(axis=2))
    # numerical stability
    cos_theta = (inner_product / (img1_spectral_norm * img2_spectral_norm + np.finfo(np.float64).eps)).clip(min=0, max=1)
    # 转换为角度表示 (弧度转角度)
    return np.mean(np.arccos(cos_theta)) * 180.0 / np.pi

def psnr(img1, img2, dynamic_range=255):
    """PSNR metric, img uint8 if 225; uint16 if 2047"""
    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    img1_ = img1.astype(np.float64)
    img2_ = img2.astype(np.float64)
    mse = np.mean((img1_ - img2_) ** 2)
    if mse <= 1e-10:
        return np.inf
    return 20 * np.log10(dynamic_range / (np.sqrt(mse) + np.finfo(np.float64).eps))

def ergas(img_fake, img_real, scale=4):
    """ERGAS for 2D (H, W) or 3D (H, W, C) image; uint or float [0, 1].
    scale = spatial resolution of PAN / spatial resolution of MUL, default 4."""
    if not img_fake.shape == img_real.shape:
        raise ValueError('Input images must have the same dimensions.')
    img_fake_ = img_fake.astype(np.float64)
    img_real_ = img_real.astype(np.float64)
    if img_fake_.ndim == 2:
        mean_real = img_real_.mean()
        mse = np.mean((img_fake_ - img_real_) ** 2)
        return 100 / scale * np.sqrt(mse / (mean_real ** 2 + np.finfo(np.float64).eps))
    elif img_fake_.ndim == 3:
        means_real = img_real_.reshape(-1, img_real_.shape[2]).mean(axis=0)
        mses = ((img_fake_ - img_real_) ** 2).reshape(-1, img_fake_.shape[2]).mean(axis=0)
        return 100 / scale * np.sqrt((mses / (means_real ** 2 + np.finfo(np.float64).eps)).mean())
    else:
        raise ValueError('Wrong input image dimensions.')

def _qindex(img1, img2, block_size=8):
    """Q-index for 2D (one-band) image, shape (H, W); uint or float [0, 1]"""
    assert block_size > 1, 'block_size shold be greater than 1!'
    img1_ = img1.astype(np.float64)
    img2_ = img2.astype(np.float64)
    window = np.ones((block_size, block_size)) / (block_size ** 2)
    # window_size = block_size**2
    # filter, valid
    pad_topleft = int(np.floor(block_size / 2))
    pad_bottomright = block_size - 1 - pad_topleft
    mu1 = cv2.filter2D(img1_, -1, window)[pad_topleft:-pad_bottomright, pad_topleft:-pad_bottomright]
    mu2 = cv2.filter2D(img2_, -1, window)[pad_topleft:-pad_bottomright, pad_topleft:-pad_bottomright]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.filter2D(img1_ ** 2, -1, window)[pad_topleft:-pad_bottomright,
                pad_topleft:-pad_bottomright] - mu1_sq
    sigma2_sq = cv2.filter2D(img2_ ** 2, -1, window)[pad_topleft:-pad_bottomright,
                pad_topleft:-pad_bottomright] - mu2_sq
    sigma12 = cv2.filter2D(img1_ * img2_, -1, window)[pad_topleft:-pad_bottomright,
              pad_topleft:-pad_bottomright] - mu1_mu2

    # all = 1, include the case of simga == mu == 0
    qindex_map = np.ones(sigma12.shape)
    # sigma == 0 and mu != 0
    idx = ((sigma1_sq + sigma2_sq) < 1e-8) * ((mu1_sq + mu2_sq) > 1e-8)
    qindex_map[idx] = 2 * mu1_mu2[idx] / (mu1_sq + mu2_sq)[idx]
    # sigma !=0 and mu == 0
    idx = ((sigma1_sq + sigma2_sq) > 1e-8) * ((mu1_sq + mu2_sq) < 1e-8)
    qindex_map[idx] = 2 * sigma12[idx] / (sigma1_sq + sigma2_sq)[idx]
    # sigma != 0 and mu != 0
    idx = ((sigma1_sq + sigma2_sq) > 1e-8) * ((mu1_sq + mu2_sq) > 1e-8)
    qindex_map[idx] = ((2 * mu1_mu2[idx]) * (2 * sigma12[idx])) / (
            (mu1_sq + mu2_sq)[idx] * (sigma1_sq + sigma2_sq)[idx])

    return np.mean(qindex_map)

def qindex(img1, img2, block_size=8):
    """Q-index for 2D (H, W) or 3D (H, W, C) image; uint or float [0, 1]"""
    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    if img1.ndim == 2:
        return _qindex(img1, img2, block_size)
    elif img1.ndim == 3:
        qindexs = [_qindex(img1[..., i], img2[..., i], block_size) for i in range(img1.shape[2])]
        return np.array(qindexs).mean()
    else:
        raise ValueError('Wrong input image dimensions.')


# ----------------- 数据集配置 -----------------
DATASETS = {
    "WV3": {
        "gt_file": "dataset/WV3/test_wv3_multiExm1.h5",
        "gt_key": "gt",
        "ratio": 4,
        "result_dir": "test_outputs/WV3_Reduced/BWNET_LAGConv/results"
    },
    "WV2": {
        "gt_file": "dataset/WV2/test_wv2_multiExm1.h5",
        "gt_key": "gt",
        "ratio": 4,
        "result_dir": "test_outputs/WV2_Reduced/BWNET_LAGConv/results"
    },
    "QB": {
        "gt_file": "dataset/QB/test_qb_multiExm1.h5",
        "gt_key": "gt",
        "ratio": 4,
        "result_dir": "test_outputs/QB_Reduced/BWNET_LAGConv/results"
    },
    "GF2": {
        "gt_file": "dataset/GF2/test_gf2_multiExm1.h5",
        "gt_key": "gt",
        "ratio": 4,
        "result_dir": "test_outputs/GF2_Reduced/BWNET_LAGConv/results"
    }
}

# ----------------- 主流程 -----------------
def evaluate_dataset(name, cfg):
    print(f"\n===== Evaluating {name} =====")
    with h5py.File(cfg["gt_file"], "r") as f:
        gt = f[cfg["gt_key"]][...]   # (N, C, H, W)

    psnr_list, sam_list, ergas_list, q_list = [], [], [], []
    bands = gt.shape[1]
    print(f"GT shape: {gt.shape}")
    Q_name = ""
    if bands == 8:
        Q_name = "Q8"
    elif bands == 4:
        Q_name = "Q4"
    else:
        Q_name = "Q"
    print(f"Bands: {bands}")
    
    for i in range(gt.shape[0]):
        sr_file = os.path.join(cfg["result_dir"], f"output_mulExm_{i}.mat")
        if not os.path.exists(sr_file):
            print(f"⚠️ Missing {sr_file}, skip")
            continue

        sr = sio.loadmat(sr_file)["sr"]   # (H, W, C)
        sr = np.transpose(sr, (2, 0, 1)) # -> (C, H, W)
        gt_i = gt[i]  # (C, H, W)
        
        # 转换为metrics.py期望的格式 (H, W, C)
        sr_3d = np.transpose(sr, (1, 2, 0))  # (H, W, C)
        gt_3d = np.transpose(gt_i, (1, 2, 0))  # (H, W, C)

        # 使用metrics.py的计算方法
        psnr_val = psnr(sr_3d, gt_3d, dynamic_range=2047)
        sam_val = sam(sr_3d, gt_3d)
        ergas_val = ergas(sr_3d, gt_3d, scale=cfg["ratio"])
        q_val = qindex(sr_3d, gt_3d)

        psnr_list.append(psnr_val)
        sam_list.append(sam_val)
        ergas_list.append(ergas_val)
        q_list.append(q_val)

    results = {
        "PSNR": float(np.mean(psnr_list)),
        "SAM": float(np.mean(sam_list)),
        "ERGAS": float(np.mean(ergas_list)),
        Q_name: float(np.mean(q_list))
    }

    print(f"PSNR : {results['PSNR']:.3f}")
    print(f"SAM  : {results['SAM']:.3f}")
    print(f"ERGAS: {results['ERGAS']:.3f}")
    print(f"{Q_name}: {results[Q_name]:.3f}")

    return results

if __name__ == "__main__":
    all_results = {}
    for name, cfg in DATASETS.items():
        if os.path.exists(cfg["gt_file"]):
            all_results[name] = evaluate_dataset(name, cfg)
        else:
            print(f"⚠️ Skip {name}, no GT file found.")
        break

    # 保存到 json 文件
    with open("evaluation_results.json", "w") as f:
        json.dump(all_results, f, indent=4)

    print("\n✅ Results saved to evaluation_results.json")
