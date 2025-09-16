# main_test.py
import os
import cv2
import h5py
import torch
import numpy as np
import scipy.io as sio
import torch.backends.cudnn as cudnn


# ----------------- 高频提取 -----------------
def get_edge(data):
    """
    高通滤波 (原图 - 平滑)，用于提取边缘/纹理信息
    data: (N,H,W) 或 (N,H,W,C)
    return: 同形状的高频分量
    """
    rs = np.zeros_like(data)
    N = data.shape[0]
    for i in range(N):
        if len(data.shape) == 3:      # (N,H,W)
            rs[i, :, :] = data[i, :, :] - cv2.boxFilter(data[i, :, :], -1, (5, 5))
        else:                         # (N,H,W,C)
            rs[i, :, :, :] = data[i, :, :, :] - cv2.boxFilter(data[i, :, :, :], -1, (5, 5))
    return rs


# ----------------- 数据加载 -----------------
def load_h5py(file_path):
    """加载普通 h5，返回 ms, pan"""
    with h5py.File(file_path, "r") as f:
        ms = np.array(f["ms"][...], dtype=np.float32) / 2047.0
        pan = np.array(f["pan"][...], dtype=np.float32) / 2047.0

    ms = torch.from_numpy(ms)    # 期望 NCHW
    pan = torch.from_numpy(pan)  # 期望 NCHW
    return ms, pan


def load_h5py_hp(file_path):
    """加载 h5，并生成高频分量"""
    with h5py.File(file_path, "r") as f:
        ms = np.array(f["ms"][...], dtype=np.float32) / 2047.0   # (N,C,H,W) or (N,H,W,C)
        pan = np.array(f["pan"][...], dtype=np.float32) / 2047.0 # (N,1,H,W) or (N,H,W,1)

    # 转成 torch
    ms = torch.from_numpy(ms)
    pan = torch.from_numpy(pan)

    # 生成高频分量 (转成 NHWC -> edge -> NCHW)
    ms_hp = get_edge(ms.permute(0, 2, 3, 1).numpy())  # (N,H,W,C)
    ms_hp = torch.from_numpy(ms_hp).permute(0, 3, 1, 2)  # (N,C,H,W)

    pan_hp = get_edge(pan.permute(0, 2, 3, 1).numpy())  # (N,H,W,1)
    pan_hp = torch.from_numpy(pan_hp).permute(0, 3, 1, 2)  # (N,1,H,W)

    return ms, ms_hp, pan, pan_hp


# ----------------- 模型初始化 -----------------
def init_test(config):
    cudnn.benchmark = False
    cudnn.deterministic = True
    device = torch.device(config["device"])

    if config["model_type"] == "BWNET_LAGConv":
        from model.bwnet_lagconv_sota import BWNet
    elif config["model_type"] == "BWNET_DICNN":
        from model.bwnet_dicnn import BWNet
    elif config["model_type"] == "BWNET_FusionNet":
        from model.bwnet_fusionnet import BWNet
    elif config["model_type"] == "BWNET_LGPNet":
        from model.bwnet_lgpnet import BWNet
    else:
        raise ValueError(f"Unknown model {config['model_type']}")

    if config["dataset_type"] == "wv3" or config["dataset_type"] == "wv2":
        model = BWNet(ms_dim=8).to(device).eval()
    elif config["dataset_type"] in ["gf2", "qb"]:
        model = BWNet(ms_dim=4).to(device).eval()
    else:
        raise ValueError(f"Unknown dataset {config['dataset_type']}")

    # 加载权重
    state = torch.load(config["ckpt"], map_location=device)
    model.load_state_dict(state, strict=True)
    return model, device


# ----------------- 测试 -----------------
@torch.no_grad()
def test(config):
    model, device = init_test(config)

    if config["dataset_scale"].lower() == "reduced":
        file_path = os.path.join(config["data_path"], f"test_{config['dataset_type']}_multiExm1.h5")
    else:
        file_path = os.path.join(config["data_path"], f"test_{config['dataset_type']}_OrigScale_multiExm1.h5")

    save_path = os.path.join(config["save_path"],
                             f"{config['dataset_type'].upper()}_{config['dataset_scale']}",
                             config["model_type"], "results")
    os.makedirs(save_path, exist_ok=True)

    # 选择是否加载高频
    if config["use_highpass"]:
        ms, ms_hp, pan, pan_hp = load_h5py_hp(file_path)
    else:
        ms, pan = load_h5py(file_path)
        ms_hp, pan_hp = None, None

    B = ms.shape[0]
    for k in range(B):
        MS = ms[k:k+1].to(device).float()
        PAN = pan[k:k+1].to(device).float()

        # 如果模型需要 hp，可以拼接
        if config["use_highpass"]:
            MS_hp = ms_hp[k:k+1].to(device).float()
            PAN_hp = pan_hp[k:k+1].to(device).float()
            output = model(MS, PAN, MS_hp, PAN_hp)  # 假设模型 forward 定义了 4 输入
        else:
            output = model(MS, PAN)

        output = torch.clamp(output, 0, 1)
        out_np = output.squeeze(0).permute(1, 2, 0).cpu().numpy() * 2047.0
        save_name = os.path.join(save_path, f"output_mulExm_{k}.mat")
        sio.savemat(save_name, {"sr": out_np})

        if (k + 1) % 10 == 0 or (k + 1) == B:
            print(f"[INFO] Saved {k+1}/{B}: {save_name}")


# ----------------- 主入口 -----------------
if __name__ == "__main__":
    config = {
        "ckpt": "weights/wv3/BWNET_LAGConv/model_epoch_490.pth",
        "data_path": "./dataset/WV2",
        "save_path": "./test_outputs",
        "dataset_type": "wv2",           # 'wv3' | 'gf2' | 'qb'
        "dataset_scale": "Full",      # 'Reduced' | 'Full'
        "model_type": "BWNET_LAGConv",    # 与训练保持一致
        "device": "cuda",
        "use_highpass": False,            # <<<<<< 是否启用高频通道
    }
    test(config)
