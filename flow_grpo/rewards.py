import sys
sam2_path = '/mnt/nfs/workspace/ghy/flow_grpo/flow_grpo'
sys.path.append(sam2_path)
from PIL import Image
import io
import numpy as np
import torch
from collections import defaultdict
from torchvision import transforms
from transformers import CLIPProcessor, CLIPModel
import torch.nn.functional as F
import requests
from requests.adapters import HTTPAdapter, Retry
from io import BytesIO
import pickle
import torch.nn.functional as F
import os
import json
import torch
import gc
from PIL import Image
from torchvision.transforms import PILToTensor
import torch.nn.functional as F
import torch.nn as nn
from src.models.dift_sd import SDFeaturizer
#from flow_grpo.foreground_utils import load_foreground_extractor, extract_foreground_pil


def clip_score(device):
    from flow_grpo.clip_scorer import ClipScorer
    #print('device:', device)
    scorer = ClipScorer(device=device).to(dtype=torch.float32)

    def _fn(images, prompts, metadata):
        if isinstance(images[0], Image.Image):
            # PIL list → numpy array → NHWC
            images = np.array([np.array(img.convert("RGB")) for img in images])  # shape: [B, H, W, C]

        if not isinstance(images, torch.Tensor):
            images = images.transpose(0, 3, 1, 2)  # NHWC -> NCHW
            images = torch.tensor(images, dtype=torch.uint8)/255.0
        scores = scorer(images, prompts)
        scores = [min(s, 0.85) for s in scores]
        #print('scores:', scores)
        return scores, {}

    return _fn





import os
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np

from flow_grpo.same_apple import ForegroundFeatureAveraging
_SEG = {}

@torch.inference_mode()
def scorer_edge_detection(
    img_a: torch.Tensor,              # [B,C,H,W], 值域建议在[0,1]
    img_b: torch.Tensor,              # [B,C,H,W]
    device: str = "cuda:0",
    target_size: int = 336,          # 先把最长边缩到 target_size，再白边补齐到正方形
    edge_method: str = "scharr",      # "scharr" 或 "sobel"
    gauss_sigma: float = 1,         # 0 关闭高斯平滑
    thresh_mode: str = "percentile",  # "percentile" | "absolute" | "sigma" | "target_ratio"
    edge_percent: float = 0.90,       # percentile 的分位数
    edge_abs: float = 0.10,           # absolute 的绝对阈值（0~1 的梯度幅值）
    edge_sigma_k: float = 0.8,        # sigma 模式: mean + k*std
    edge_target_ratio: float = 0.05,  # target_ratio 模式: 目标边缘像素占比
    min_neighbors: int = 8,           # 0~8；>0 则做3x3邻域清噪
        # —— 全局对比度增强（新增，可选） ——
    enable_contrast: bool = True,     # 开关
    plow: float = 2.0,                # 低分位数（%），常用 1~5
    phigh: float = 98.0,              # 高分位数（%），常用 95~99.5
    gamma: float = 0.8,               # gamma 校正；>1 变暗提边，<1 变亮

    # —— 调试输出（新增） ——
    save_edge_dir: str | None = None, # 目录路径；None 不保存
    save_prefix: str = "",            # 文件名前缀；可留空
) -> torch.Tensor:

    assert img_a.dim() == 4 and img_b.dim() == 4, "输入应为 [B,C,H,W]"
    assert img_a.shape[0] == img_b.shape[0], "batch 大小需一致"
    B = img_a.shape[0]

    if save_edge_dir is not None:
        os.makedirs(save_edge_dir, exist_ok=True)

    # 懒加载 ForegroundFeatureAveraging
    seg_key = f"{device}"
    if seg_key not in _SEG:
        _SEG[seg_key] = ForegroundFeatureAveraging(device=device)
    segmentor = _SEG[seg_key]

    def _rgb_to_gray(x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            return x
        assert x.shape[1] >= 3, "通道数不足，需 >=1(灰) 或 >=3(RGB)"
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        return (0.2989 * r + 0.5870 * g + 0.1140 * b)

    def _center_pad_square(x: torch.Tensor, value: float = 0.0):
        """
        现在的作用：把长边缩放到 target_size，保持比例，不做 padding。
        返回缩放后的张量和覆盖全图的 bbox。
        """
        _, C, H, W = x.shape
        scale = target_size / float(max(H, W))
        new_h = max(1, int(round(H * scale)))
        new_w = max(1, int(round(W * scale)))
        x_resized = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)
        # bbox 覆盖整张图（从 0,0 开始）
        bbox = (0, 0, new_w, new_h)
        return x_resized, bbox

    def _gaussian_kernel(ks=5, sigma=gauss_sigma, dev=device):
        if sigma is None or sigma <= 0:
            return None
        ax = torch.arange(ks, device=dev) - (ks - 1) / 2.0
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        k = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        k = k / k.sum()
        return k.view(1, 1, ks, ks)

    def _sobel_kernels(dev=device):
        kx = torch.tensor([[1, 0, -1],
                           [2, 0, -2],
                           [1, 0, -1]], dtype=torch.float32, device=dev).view(1,1,3,3)
        ky = torch.tensor([[1, 2, 1],
                           [0, 0, 0],
                           [-1,-2,-1]], dtype=torch.float32, device=dev).view(1,1,3,3)
        return kx, ky

    def _scharr_kernels(dev=device):
        kx = torch.tensor([[3, 0, -3],
                           [10, 0, -10],
                           [3, 0, -3]], dtype=torch.float32, device=dev).view(1,1,3,3)
        ky = torch.tensor([[3, 10, 3],
                           [0,  0,  0],
                           [-3,-10,-3]], dtype=torch.float32, device=dev).view(1,1,3,3)
        return kx, ky

    def _prune_by_neighbors(edge_bool: torch.Tensor, min_nei: int):
        if min_nei <= 0:
            return edge_bool
        kernel = torch.ones((1,1,3,3), dtype=torch.float32, device=edge_bool.device)
        kernel[0,0,1,1] = 0.0
        neigh = F.conv2d(edge_bool.float(), kernel, padding=1, groups=1)
        keep = neigh >= float(min_nei)
        return keep.bool()

    def _global_contrast(x_gray: torch.Tensor, bbox, pl=2.0, ph=98.0, g=1.0):
        """
        x_gray: [B,1,S,S] float32 in [0,1]（或任意实数，内部会 minmax）
        仅用 bbox 内像素估计低/高分位阈值，再对整幅图做线性拉伸；可选 gamma。
        """
        B_, _, H, W = x_gray.shape
        ox, oy, nw, nh = bbox

        # bbox 右下角坐标，注意分别 clamp 到 W / H
        x2 = min(W, ox + nw)
        y2 = min(H, oy + nh)
        mask = torch.zeros((B_, 1, H, W), dtype=torch.bool, device=x_gray.device)
        mask[:, :, oy:y2, ox:x2] = True

        xg = x_gray.to(torch.float32)
        sel = xg[mask]
        if sel.numel() == 0:
            return xg  # 没内容就不处理

        # 分位数（用 bbox 内）
        lo = torch.quantile(sel, pl/100.0)
        hi = torch.quantile(sel, ph/100.0)
        # 防止 lo==hi
        if (hi - lo) < 1e-6:
            return xg

        # 线性拉伸到 [0,1]
        y = (xg - lo) / (hi - lo)
        y = torch.clamp(y, 0.0, 1.0)

        # gamma（g=1不变；g>1更强调暗部对比，常见取 1.2~1.6）
        if abs(g - 1.0) > 1e-6:
            y = torch.clamp(y, 1e-6, 1.0) ** g

        return y


    def _edge_map(x_rgb: torch.Tensor, bbox):
        B_ = x_rgb.shape[0]
        x_gray = _rgb_to_gray(x_rgb)
                # —— 全局对比度增强（先做，再高斯/梯度） ——
        if enable_contrast:
            x_gray = _global_contrast(x_gray, bbox, pl=plow, ph=phigh, g=gamma)

        if gauss_sigma and gauss_sigma > 0:
            gk = _gaussian_kernel(ks=5, sigma=gauss_sigma, dev=x_rgb.device)
            x_gray = F.conv2d(x_gray, gk, padding=2, groups=1)

        if edge_method.lower() == "scharr":
            kx, ky = _scharr_kernels(x_rgb.device)
        else:
            kx, ky = _sobel_kernels(x_rgb.device)

        gx = F.conv2d(x_gray, kx, padding=1)
        gy = F.conv2d(x_gray, ky, padding=1)
        mag = torch.sqrt(gx*gx + gy*gy).to(torch.float32)  # [B,1,S,S]

        # ==== 这里开始改：用 H,W 而不是 S,S ====
        B_, _, H, W = mag.shape
        ox, oy, nw, nh = bbox
        x2 = min(W, ox + nw)
        y2 = min(H, oy + nh)

        mask = torch.zeros((B_,1,H,W), dtype=torch.bool, device=mag.device)
        mask[:, :, oy:y2, ox:x2] = True

        mflat = mag[mask]
        if mflat.numel() == 0:
            edges = torch.zeros_like(mag, dtype=torch.bool)
        else:
            mode = thresh_mode.lower()
            if mode == "percentile":
                thr = torch.quantile(mflat, edge_percent)
            elif mode == "absolute":
                thr = mag.new_tensor(edge_abs, dtype=torch.float32)
            elif mode == "sigma":
                mean = mflat.mean()
                std  = mflat.std(unbiased=False)
                thr  = mean + edge_sigma_k * std
            elif mode == "target_ratio":
                lo = float(mflat.min().item()); hi = float(mflat.max().item())
                thr = (lo + hi) * 0.5; target = edge_target_ratio
                for _ in range(16):
                    cur = (mag >= thr) & mask
                    ratio = cur.float().mean().item()
                    if ratio > target: thr = min(hi, (thr + hi) * 0.5)
                    else:              thr = max(lo, (lo + thr) * 0.5)
                thr = mag.new_tensor(thr, dtype=torch.float32)
            else:
                raise ValueError(f"Unknown THRESH_MODE: {thresh_mode}")
            edges = (mag >= thr) & mask

        if min_neighbors > 0:
            edges = _prune_by_neighbors(edges, min_neighbors)

        return edges  # [B,1,S,S] bool

    def _prep_from_tensor(x: torch.Tensor):
        x = x.to(device, dtype=torch.float32, non_blocking=True)
        x = torch.clamp(x, 0.0, 1.0)
        x_resized, bbox = _center_pad_square(x, value=0.0)
        return x_resized, bbox
    
    # <<< 新增：把边缘贴到 336×336 的黑布上（做完边缘之后）
    def _edge_on_black_canvas(edge_bool: torch.Tensor, size: int) -> torch.Tensor:
        # edge_bool: [1,1,H,W] (当前 batch 内我们是单张)
        B_, C_, H, W = edge_bool.shape
        canvas = edge_bool.new_zeros((B_, C_, size, size))  # 全 False = 全黑
        off_y = (size - H) // 2
        off_x = (size - W) // 2
        canvas[:, :, off_y:off_y + H, off_x:off_x + W] = edge_bool
        return canvas

    def _edge_bool_to_pil(edge_bool: torch.Tensor) -> Image.Image:
        # 先放到 336×336 黑布上，再转成 0/255 图
        edge_bool_sq = _edge_on_black_canvas(edge_bool, target_size)
        arr = edge_bool_sq.squeeze(0).squeeze(0).to(torch.uint8).mul(255).detach().cpu().numpy()
        return Image.fromarray(arr, mode="L").convert("RGB")

    dists = []
    for i in range(B):
        a, bbox_a = _prep_from_tensor(img_a[i:i+1])
        b, bbox_b = _prep_from_tensor(img_b[i:i+1])

        ea = _edge_map(a, bbox_a)      # [1,1,S,S] bool
        eb = _edge_map(b, bbox_b)      # [1,1,S,S] bool

        # —— 保存调试边缘图（可选） ——
        if save_edge_dir is not None:
            pil_a = _edge_bool_to_pil(ea)
            pil_b = _edge_bool_to_pil(eb)
            fn_a = f"{save_prefix}pair{i:04d}_A_edge.png"
            fn_b = f"{save_prefix}pair{i:04d}_B_edge.png"
            pil_a.save(os.path.join(save_edge_dir, fn_a))
            pil_b.save(os.path.join(save_edge_dir, fn_b))

        # —— ForegroundFeatureAveraging 相似度（越大越像）——
        pil_a = _edge_bool_to_pil(ea)
        pil_b = _edge_bool_to_pil(eb)
        sim = segmentor("Crop-Img", [pil_a], [pil_b])

        if isinstance(sim, (list, tuple)):
            sim_val = float(np.mean([
                (s.detach().float().mean().item() if torch.is_tensor(s) else float(s))
                for s in sim
            ]))
        elif torch.is_tensor(sim):
            sim_val = sim.detach().float().mean().item()
        else:
            sim_val = float(sim)

        dist = float(sim_val)  # ★ 修正：返回距离
        dists.append(torch.tensor(dist, device=device, dtype=torch.float32))

    return torch.stack(dists).mean()



def dreamsim_patch_sim_edge(device):
    from src.models.dift_sd import SDFeaturizer
    from flow_grpo.dreamsim import dreamsim
    from torchvision import transforms
    from PIL import Image
    import torch.nn.functional as F
    import torch
    import os, json, gc

    dift = SDFeaturizer(device=device)
    print('dift initialized')
    img_size = 768
    ensemble_size = 8
    up_ft_index = 1
    window_stride = 16  # 滑窗步长

    def _fn(images, prompts, ref_images, boxes_path, type='train'):
        assert len(images) == len(ref_images) == len(boxes_path)
        t = transforms.ToTensor()

        def gem_pool(feat_chw: torch.Tensor) -> torch.Tensor:
            """
            feat_chw: (C, h, w)  —— 建议feat已做过按像素的L2归一 (见下面 normalize)
            返回: (1, C) 的 L2 归一描述符
            """
            # clamp→p次方→均值→开p次根  （对大响应更敏感，抑制背景均值稀释）
            x = F.adaptive_avg_pool2d(feat_chw, (1, 1)).flatten()
            return F.normalize(x.unsqueeze(0), dim=1)  # (1, C)

        all_scores = []

        for img, ref_img, box_path in zip(images, ref_images, boxes_path):
            prompt1 = "a photo of a product"
            prompt2 = "a photo of a product in a scene"
            source_img = ref_img.convert("RGB").resize((img_size, img_size))
            target_img = img.convert("RGB").resize((img_size, img_size))

            ft_src = dift.forward(
                (PILToTensor()(source_img).to(device) / 255.0 - 0.5) * 2,
                prompt=prompt1,
                up_ft_index=up_ft_index,
                ensemble_size=ensemble_size
            )[0]
            ft_trg = dift.forward(
                (PILToTensor()(target_img).to(device) / 255.0 - 0.5) * 2,
                prompt=prompt1,
                up_ft_index=up_ft_index,
                ensemble_size=ensemble_size
            )[0]

            ft_src = nn.Upsample(size=(img_size, img_size), mode="bilinear")(ft_src.unsqueeze(0))[0]
            ft_trg = nn.Upsample(size=(img_size, img_size), mode="bilinear")(ft_trg.unsqueeze(0))[0]

            with open(box_path, 'r') as f:
                boxes = json.loads(f.readline())
                #boxes = json.load(f)["left"]

            W, H = img_size, img_size

            scores = []

            for i, (x1r, y1r, x2r, y2r) in enumerate(boxes):
                sample_id = os.path.basename(os.path.dirname(box_path))
                save_prefix = f"{sample_id}_box{i:02d}_"
                x1s, y1s = int(x1r * W), int(y1r * H)
                x2s, y2s = int(x2r * W), int(y2r * H)
                h, w = y2s - y1s, x2s - x1s
                if x2s <= x1s or y2s <= y1s:
                    continue
                
                with torch.no_grad():
                    patch_feat = gem_pool(ft_src[:, y1s:y2s, x1s:x2s])  # (1,C)

                best_sim, best_box = -1e9, None
                for ty in range(0, H - h + 1, window_stride):
                    for tx in range(0, W - w + 1, window_stride):
                        trg_patch = ft_trg[:, ty:ty + h, tx:tx + w]
                        if trg_patch.shape[1] != h or trg_patch.shape[2] != w:
                                continue
                        trg_feat = gem_pool(trg_patch)  # (1,C)
                        sim = F.cosine_similarity(patch_feat, trg_feat).item()
                        if sim > best_sim:
                            best_sim = sim
                            best_box = (tx, ty, tx + w, ty + h)

                if best_box is None:
                    print('best_box is None')
                    continue
                bx1, by1, bx2, by2 = best_box
                # 左上和右下两个点
                ft_topleft = F.normalize(ft_src[:, y1s, x1s].unsqueeze(0), dim=1)
                ft_bottomright = F.normalize(ft_src[:, y2s-1, x2s-1].unsqueeze(0), dim=1)
                #右上左下
                ft_topright = F.normalize(ft_src[:, y1s, x2s-1].unsqueeze(0), dim=1)
                ft_bottomleft = F.normalize(ft_src[:, y2s-1, x1s].unsqueeze(0), dim=1)

                trg_region = ft_trg[:, by1:by2, bx1:bx2]
                trg_region_flat = trg_region.reshape(trg_region.shape[0], -1).T  # (h*w, C)
                trg_region_norm = F.normalize(trg_region_flat, dim=1)

                sim_tl = torch.matmul(ft_topleft, trg_region_norm.T).squeeze(0)
                sim_br = torch.matmul(ft_bottomright, trg_region_norm.T).squeeze(0)

                sim_tr = torch.matmul(ft_topright, trg_region_norm.T).squeeze(0)
                sim_bl = torch.matmul(ft_bottomleft, trg_region_norm.T).squeeze(0)

                idx_tl = torch.argmax(sim_tl).item()
                idx_br = torch.argmax(sim_br).item()

                h_r, w_r = by2 - by1, bx2 - bx1
                y1t, x1t = divmod(idx_tl, w_r)
                y2t, x2t = divmod(idx_br, w_r)

                # 转换回全图坐标
                x1t += bx1
                x2t += bx1
                y1t += by1
                y2t += by1

                idx_tr = torch.argmax(sim_tr).item()
                idx_bl = torch.argmax(sim_bl).item()
                y3t, x3t = divmod(idx_tr, w_r)
                y4t, x4t = divmod(idx_bl, w_r)

                x3t += bx1; y3t += by1  # right-top
                x4t += bx1; y4t += by1  # left-bottom

                if x1t>=x2t or x4t>=x3t:
                    continue
                ratio = (y2s-y1s)/(x2s-x1s)
                ratio_tlbr = (y2t-y1t)/(x2t-x1t)
                ratio_trbl = (y4t-y3t)/(x3t-x4t)

                diff_tlbr = abs(ratio_tlbr - ratio)
                diff_trbl = abs(ratio_trbl - ratio)
                if diff_tlbr <= diff_trbl:
                    #print('using tlbr')
                    x_min, y_min = min(x1t, x2t), min(y1t, y2t)
                    x_max, y_max = max(x1t, x2t), max(y1t, y2t)
                    if x_max <= x_min or y_max <= y_min:
                        #print(f"非法框跳过: {(x_min, y_min, x_max, y_max)}")
                        continue
                else:
                    #print('using trbl')
                    x_min, y_min = min(x3t, x4t), min(y3t, y4t)
                    x_max, y_max = max(x3t, x4t), max(y3t, y4t)
                    if x_max <= x_min or y_max <= y_min:
                        #print(f"非法框跳过: {(x_min, y_min, x_max, y_max)}")
                        continue
                ref_crop_raw = source_img.crop((x1s, y1s, x2s, y2s))  # PIL
                matched_crop_raw = target_img.crop((x_min, y_min, x_max, y_max))  # PIL
                # 判断是否比例差距太大，跳过不合法 crop
                w1, h1 = matched_crop_raw.size
                w2, h2 = ref_crop_raw.size
                ratio1 = w1/h1
                ratio2 = w2/h2
                if max(ratio1, ratio2) / min(ratio1, ratio2) >= 1.5:
                    print(f"匹配框比例异常跳过: ratio={max(ratio1, ratio2) / min(ratio1, ratio2)}")
                    continue

                ref_crop = t(ref_crop_raw).unsqueeze(0).to(device)
                matched_crop = t(matched_crop_raw).unsqueeze(0).to(device)

                # === 计算相似度分数 ===
                #mse_score = 1 - 2.0*F.mse_loss(ref_crop, matched_crop, reduction='mean').item()
                edge_score = scorer_edge_detection(
                        ref_crop, matched_crop,
                        device=device,
                        save_edge_dir="/mnt/nfs/workspace/ghy/flow_grpo/benchmark_flux_crop_score_English/edge_detection_results",   # 保存目录
                        save_prefix=save_prefix) 
                # print('mse_score: ', mse_score)
                # print('edge_score: ', edge_score)
                score = edge_score
                #print(f"score = {score}")

                # === 保存 PIL 图像（注意：不能保存 Tensor）===
                #ref_crop_raw.save(os.path.join(matched_dir, f"ref_{i}.jpg"))
                #matched_crop_raw.save(os.path.join(os.path.dirname(box_path), f"dift_flux_crop_combv2.jpg"))
                # save_dir = os.path.join(os.path.dirname(box_path), 'matched_with_combined')
                # os.makedirs(save_dir,  exist_ok=True)
                # matched_crop_raw.save(os.path.join(save_dir, f"matched_crop{i}.jpg"))
                scores.append(score)
            if scores:
                avg_score = sum(scores) / len(scores)  
            else:
                avg_score = None
            all_scores.append(avg_score)
            print(f"avg = {avg_score}")

            torch.cuda.empty_cache()
            gc.collect()

        valid_scores = [float(s) for s in all_scores if s is not None]
        if valid_scores:
            mean_valid = sum(valid_scores) / len(valid_scores)
            all_scores = [
                torch.tensor(s if s is not None else mean_valid, device=device, dtype=torch.float32)
                for s in all_scores
            ]
        else:
            if type == 'eval':
                mean_valid = torch.tensor(0.7, device=device, dtype=torch.float32)
            else:
                mean_valid = torch.tensor(0.65, device=device, dtype=torch.float32)
            all_scores = [mean_valid for _ in all_scores]

        print(f"最终 all_scores 平均值填补后: {mean_valid}")
        return all_scores, {}

    return _fn



def multi_score(device, score_dict):
    score_functions = {
        "clipscore": clip_score,
        "dreamsim_patch_sim_edge": dreamsim_patch_sim_edge,
    }
    score_fns={}
    for score_name, weight in score_dict.items():
        score_fns[score_name] = score_functions[score_name](device) if 'device' in score_functions[score_name].__code__.co_varnames else score_functions[score_name]()

    # only_strict is only for geneval. During training, only the strict reward is needed, and non-strict rewards don't need to be computed, reducing reward calculation time.
    def _fn(images, prompts, metadata, ref_images=None, only_strict=True, gt_images=None, boxes_path=None, type='train', global_step=None):
        total_scores = []
        score_details = {}
        
        for score_name, weight in score_dict.items():
            if score_name == "geneval":
                scores, rewards, strict_rewards, group_rewards, group_strict_rewards = score_fns[score_name](images, prompts, metadata, only_strict)
                score_details['accuracy'] = rewards
                score_details['strict_accuracy'] = strict_rewards
                for key, value in group_strict_rewards.items():
                    score_details[f'{key}_strict_accuracy'] = value
                for key, value in group_rewards.items():
                    score_details[f'{key}_accuracy'] = value
            elif score_name == "image_similarity" or score_name == "dreamsim" or score_name == "dinov2_seg" or score_name == "dinov2_dreamsim" or score_name=="dinov2_dreamsim_mse" :
                scores, rewards = score_fns[score_name](images, ref_images)
                if "mse_loss" in rewards:
                    score_details["mse_loss"] = rewards["mse_loss"]
            elif score_name == "DiffSim" or score_name == "grounded_dreamsim" :
                scores, rewards = score_fns[score_name](images=images, ref_images=ref_images, gt_images=gt_images, prompts=prompts, metadata=metadata)
            elif score_name == 'dreamsim_patch_sim' or score_name == 'dreamsim_patch_sim_edge':
                scores, rewards = score_fns[score_name](images=images, prompts=prompts, ref_images=ref_images, boxes_path=boxes_path,type=type)
            else: 
                scores, rewards = score_fns[score_name](images, prompts, metadata)
            score_details[score_name] = scores

            weighted_scores = [weight * score for score in scores]

            if not total_scores:
                total_scores = weighted_scores
            else:
                total_scores = [total + weighted for total, weighted in zip(total_scores, weighted_scores)]
        
        score_details['avg'] = total_scores
        return score_details, {}

    return _fn

def main():
    import torchvision.transforms as transforms

    image_paths = [
        "nasa.jpg",
    ]

    transform = transforms.Compose([
        transforms.ToTensor(),  # Convert to tensor
    ])

    images = torch.stack([transform(Image.open(image_path).convert('RGB')) for image_path in image_paths])
    prompts=[
        'A astronaut’s glove floating in zero-g with "NASA 2049" on the wrist',
    ]
    metadata = {}  # Example metadata
    score_dict = {
        "unifiedreward": 1.0
    }
    # Initialize the multi_score function with a device and score_dict
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scoring_fn = multi_score(device, score_dict)
    # Get the scores
    scores, _ = scoring_fn(images, prompts, metadata)
    # Print the scores
    print("Scores:", scores)


if __name__ == "__main__":
    main()