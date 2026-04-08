import numpy as np
import os

def gcd(a, b):
    while b:
        a, b = b, a % b
    return a

def get_common_factors(h, w):
    g = gcd(h, w)
    factors = set()
    for i in range(1, int(g ** 0.5) + 1):
        if g % i == 0:
            factors.add(i)
            factors.add(g // i)
    return sorted(list(factors))

def split_image(img, k):
    H, W = img.shape
    h_out = H // k
    w_out = W // k
    num_out = k * k
    outs = [np.zeros((h_out, w_out), dtype=img.dtype) for _ in range(num_out)]

    for i in range(h_out):
        for j in range(w_out):
            window = img[i*k:(i+1)*k, j*k:(j+1)*k]
            idx = 0
            for ki in range(k):
                for kj in range(k):
                    outs[idx][i, j] = window[ki, kj]
                    idx += 1
    return outs

def process_npz_file(npz_path, key='image', n=-1, reverse=False): # 处理导入的 npz 并切割
    data = np.load(npz_path)
    img = data[key]
    h, w = img.shape

    factors = get_common_factors(h, w)
    if n == -1:
        selected = factors
    else:
        selected = factors[:n]
    if reverse:
        selected = selected[::-1]

    root_dir = "split_results"
    os.makedirs(root_dir, exist_ok=True)
    split_results = {}

    for k in selected:
        if k == 1:
            continue
        outs = split_image(img, k)
        k_dir = os.path.join(root_dir, f"k_{k}_npz")
        os.makedirs(k_dir, exist_ok=True)
        idx = 0
        for ki in range(k):
            for kj in range(k):
                img_out = outs[idx]
                out_path = os.path.join(k_dir, f"window_{ki}_{kj}.npz")
                np.savez(out_path, image=img_out)
                idx += 1
        split_results[f"k_{k}"] = outs

    return split_results, selected, img.shape

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DAEFormer (num_classes=1).to(device)
model_path = "model_out/best_model.pth"
checkpoint = torch.load(model_path, map_location=device)
model.load_state_dict(checkpoint['state_dict'])
model = model.to(device)
model.eval()

def model_forward(patch): # 模型前向推理
    
    patch = patch.astype(np.float32)
    patch = (patch - patch.min()) / (patch.max() - patch.min() + 1e-8)

    tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(tensor)
        pred = torch.sigmoid(pred)

    return pred.squeeze().cpu().numpy() # 输出置信图


def get_edge_weight(size_h, size_w, edge_weight = 1.5, center_weight = 1.0): # 获取边缘强化权重矩阵
    
    weight = np.ones((size_h, size_w), dtype=np.float32)
    weight[0:size_h//4, :] = edge_weight
    weight[-size_h//4:, :] = edge_weight
    weight[:, 0:size_w//4] = edge_weight
    weight[:, -size_w//4:] = edge_weight

    weight[size_h//4:-size_h//4, size_w//4:-size_w//4] = center_weight
    return weight


def weighted_confidence_fusion(original_shape, split_results, weights, k_thresh): # 置信度融合
    H, W = original_shape
    fused = np.zeros((H, W), dtype=np.float32)
    weight_sum = np.zeros((H, W), dtype=np.float32)

    for k_key, patches in split_results.items():
        k = int(k_key.split('_')[1])
        w_k = weights[k]
        t_k = k_thresh[k]
        h_out = H // k
        w_out = W // k
        idx = 0

        for ki in range(k):
            for kj in range(k):
                patch = patches[idx]
                conf = model_forward(patch)

                for i in range(h_out):
                    for j in range(w_out):
                        x = j * k + kj
                        y = i * k + ki
                        fused[y, x] += conf[i, j] * w_k
                        weight_sum[y, x] += w_k
                idx += 1

    fused = np.divide(fused, weight_sum, out=np.zeros_like(fused), where=weight_sum != 0)
    return fused

if __name__ == "__main__":

    split_results, selected, (H, W) = process_npz_file(
        "test.npz",
        key="image",
        n=5,
        reverse=False
    )

    weights = {k: 1.0 - 0.03 * k for k in [2, 4, 8, 16]}
    k_thresh = {
        2: 0.7,
        4: 0.6,
        8: 0.5,
        16: 0.4
    }

    fused_conf = weighted_confidence_fusion(
        (H, W),
        split_results,
        weights,
        k_thresh
    )

    final_thresh = 0.5
    tumor_mask = fused_conf >= final_thresh

    for k_name, out_imgs in split_results.items():
        print(f"{k_name}: {len(out_imgs)} windows, shape: {out_imgs[0].shape}")

    np.savez("fused_result.npz",
             fused_confidence=fused_conf,
             tumor_mask=tumor_mask)