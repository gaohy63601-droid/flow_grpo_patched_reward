import sys
sys.modules["bitsandbytes"] = None
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw
import os
import requests
import pickle
from io import BytesIO
from util import dinov2_vitb14
# from flow_grpo.util import dinov2_vitb14
# from grounding_dino.groundingdino.util.inference import load_model, load_image, predict
from torchvision.transforms import ToPILImage
import torchvision.transforms.functional as TF
import supervision as sv
import cv2
import numpy as np
from torchvision.ops import box_convert
import json
from flow_grpo.extract_foreground import ForegroundFeatureAveraging
from torchvision.transforms.functional import to_pil_image
import json
from flow_grpo.dreamsim import dreamsim
#from flow_grpo.diffsim.diffsim import DiffSim


def extract_box_features(image, boxes, extractor, device):
    feats = []
    for box in boxes:
        x1, y1, x2, y2 = map(float, box)  # 转成 Python float
        crop = image.crop((x1, y1, x2, y2)).convert("RGB").resize((224, 224))
        crop_tensor = T.ToTensor()(crop).unsqueeze(0).to(device)  # ✅ 不再写 .cuda()
        with torch.no_grad():
            out = extractor.forward_features(crop_tensor)
            patch_tokens = out["x_norm_patchtokens"]  # shape: [1, N, D]
            feat = patch_tokens.mean(dim=1).squeeze(0)  # shape: [D]
            feats.append(feat)
    return feats


def filter_matched_boxes(boxes_A, matched_boxes_B, scores_B, labels_B, iou_threshold=0.8):
    assert len(boxes_A) == len(matched_boxes_B)
    n = len(matched_boxes_B)
    to_remove = set()

    def area(box):
        return max(0, box[2] - box[0]) * max(0, box[3] - box[1])

    for i in range(n):
        box_i = matched_boxes_B[i]
        if box_i is None:
            continue
        box_i = box_i.tolist() if isinstance(box_i, torch.Tensor) else box_i
        area_i = area(box_i)

        for j in range(i + 1, n):
            box_j = matched_boxes_B[j]
            if box_j is None:
                continue
            box_j = box_j.tolist() if isinstance(box_j, torch.Tensor) else box_j
            area_j = area(box_j)

            # 交集
            xx1 = max(box_i[0], box_j[0])
            yy1 = max(box_i[1], box_j[1])
            xx2 = min(box_i[2], box_j[2])
            yy2 = min(box_i[3], box_j[3])
            inter_w = max(0, xx2 - xx1)
            inter_h = max(0, yy2 - yy1)
            inter_area = inter_w * inter_h

            if inter_area == 0:
                continue

            ratio_i = inter_area / area_i
            ratio_j = inter_area / area_j

            if ratio_i > iou_threshold or ratio_j > iou_threshold:
                if area_i < area_j:
                    to_remove.add(i)
                    # print(
                    #     f"❌ 删除 B_box[{i}] 和 A_box[{i}]（被 B_box[{j}] 重叠比例={max(ratio_i, ratio_j) * 100:.1f}%，面积小）")
                else:
                    to_remove.add(j)
                    # print(
                    #     f"❌ 删除 B_box[{j}] 和 A_box[{j}]（被 B_box[{i}] 重叠比例={max(ratio_i, ratio_j) * 100:.1f}%，面积小）")

    # 过滤
    filtered_boxes_A = [boxes_A[i] for i in range(n) if i not in to_remove]
    filtered_boxes_B = [matched_boxes_B[i] for i in range(n) if i not in to_remove]
    filtered_scores_B = [scores_B[i] for i in range(n) if i not in to_remove]
    filtered_labels_B = [labels_B[i] for i in range(n) if i not in to_remove]
    return filtered_boxes_A, filtered_boxes_B, filtered_scores_B, filtered_labels_B


def get_object_boxes_in_edited_image(image_A, image_B, extractor, device,
                                     prompt="all objects",
                                     text_threshold=0.0, box_threshold=0.35):
    # === A图检测
    buffer = BytesIO()
    image_A.save(buffer, format="JPEG")
    if isinstance(device, torch.device):  # add by ghy
        if device.type == "cuda":
            gpu_rank = device.index
    elif isinstance(device, str) and device.startswith("cuda:"):
        gpu_rank = int(device.split(":")[1])  # add by ghy
    url = f"http://127.0.0.1:{8080 + gpu_rank}"
    payload = {
        "images": [buffer.getvalue()],
        "prompts": [prompt],
        "gpu_rank": gpu_rank,
        "only_box": True,
        "text_threshold": text_threshold,
        "box_threshold": box_threshold,
    }
    # print("🔁 请求前")
    result = pickle.loads(requests.post(url, data=pickle.dumps(payload)).content)
    # print("✅ 请求成功")
    result_A = result["foregrounds"][0]
    boxes_A_raw = torch.tensor(result_A["boxes"]).float()
    scores_A = result_A["scores"]
    labels_A = result_A["labels"]

    w, h = image_A.size
    boxes_A = boxes_A_raw.to(device) * torch.tensor([w, h, w, h], device=device)
    boxes_A = box_convert(boxes_A, in_fmt="cxcywh", out_fmt="xyxy")
    feats_A = extract_box_features(image_A, boxes_A, extractor, device)

    # === B图检测
    buffer = BytesIO()
    image_B.save(buffer, format="JPEG")
    payload["images"] = [buffer.getvalue()]
    result = pickle.loads(requests.post(url, data=pickle.dumps(payload)).content)
    result_B = result["foregrounds"][0]
    boxes_B_raw = torch.tensor(result_B["boxes"]).float()
    scores_B = result_B["scores"]
    labels_B = result_B["labels"]

    w, h = image_B.size
    boxes_B = boxes_B_raw.to(device) * torch.tensor([w, h, w, h], device=device)
    boxes_B = box_convert(boxes_B, in_fmt="cxcywh", out_fmt="xyxy")
    feats_B = extract_box_features(image_B, boxes_B, extractor, device)

    # === 特征匹配（只保留成功匹配）
    boxes_A_filtered = []
    boxes_B_filtered = []
    scores_B_filtered = []
    labels_B_filtered = []

    for idx_a, feat_a in enumerate(feats_A):
        sims = [torch.cosine_similarity(feat_a, feat_b, dim=0).item() for feat_b in feats_B]
        if len(sims) == 0:
            continue
        best_idx = np.argmax(sims)
        best_score = sims[best_idx]
        print(f"🔍 A_box[{idx_a}] best match in B: idx={best_idx}, score={best_score:.4f}")
        if best_score > 0.45:
            boxes_A_filtered.append(boxes_A[idx_a].tolist())
            boxes_B_filtered.append(boxes_B[best_idx].tolist())
            scores_B_filtered.append(scores_B[best_idx])
            labels_B_filtered.append(labels_B[best_idx])
        else:
            print(f"❌ A_box[{idx_a}] no good match in B (best_score={best_score:.4f}), skipped")

    return boxes_A_filtered, boxes_B_filtered, scores_B_filtered, labels_B_filtered, scores_A, labels_A


def generate_cropped_image_with_white_background(image, box):
    """
    将图像中除了 box 区域外的内容变为白色。
    box: [x1, y1, x2, y2]
    """
    image = image.convert("RGB")
    mask = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle(box, fill=255)
    white_bg = Image.new("RGB", image.size, (255, 255, 255))
    result = Image.composite(image, white_bg, mask)
    return result.crop(box)


def resize_to_multiple(img_pil, multiple=14):
    w, h = img_pil.size
    new_w = (w // multiple) * multiple
    new_h = (h // multiple) * multiple
    return img_pil.resize((new_w, new_h), Image.BICUBIC)


def extract_matched_output_images(input_images: list, output_images: list, device: torch.device) -> list[
    list[Image.Image]]:
    """
    对每组 input/output 图像进行目标检测 + 匹配 + 前景裁剪。

    Args:
        input_images (list[PIL.Image]): 原图像列表
        output_images (list[PIL.Image]): 编辑图像列表
        device (torch.device): 用于前景提取和特征计算的设备（如 cuda）

    Returns:
        List[List[PIL.Image]]: 每组图像对应的多个输出 crop（白底 + segmentor 后，RGB 格式）
    """
    from flow_grpo.extract_foreground import ForegroundFeatureAveraging
    from flow_grpo.util import dinov2_vitb14

    assert len(input_images) == len(output_images), "input_images 和 output_images 数量必须相等"

    segmentor = ForegroundFeatureAveraging(device=device)
    extractor = dinov2_vitb14(pretrained=True).to(device)  # ✅ 模型放入 device
    all_output_groups = []
    all_input_groups = []
    dummy_flags = []
    for idx, (image_input, image_output) in enumerate(zip(input_images, output_images)):
        #print(f"\n📍 Processing image pair {idx}...")

        image_input = image_input.convert("RGB")
        image_output = image_output.convert("RGB")
        image_output = resize_to_multiple(image_output, 14)

        # ✅ 添加 device 显式传入特征提取函数中
        boxes_input, boxes_output, scores_output, labels_output, scores_input, labels_input = get_object_boxes_in_edited_image(
            image_input, image_output, extractor,
            prompt="all objects",
            text_threshold=0.0,
            box_threshold=0.35,
            device=device,  # ✅ 这里传进去，内部调用 feature 提取必须 to(device)
        )

        boxes_input, boxes_output, scores_output, labels_output = filter_matched_boxes(
            boxes_input, boxes_output, scores_output, labels_output, iou_threshold=0.8
        )
        dummy_flag = False
        if len(boxes_input) == 0 or len(boxes_output) == 0:
            boxes_input = [[0, 0, 1, 1]]
            boxes_output = [[0, 0, 1, 1]]
            dummy_flag = True
        # print(f"[DEBUG] image pair {idx}: matched A:{len(boxes_input)} boxes, B:{len(boxes_output)} boxes")
        group_output_images = []
        group_input_images = []
        for i, (box_output, box_input) in enumerate(zip(boxes_output, boxes_input)):
            cropped_output = generate_cropped_image_with_white_background(image_output, box_output)
            cropped_input = generate_cropped_image_with_white_background(image_input, box_input)

            # print(f"[TRACE] crop size: output={cropped_output.size}, input={cropped_input.size}")
            # try:
            #     images_output = segmentor("Crop-Feat", [cropped_output.resize((224, 224), Image.BICUBIC)], img_type='output')
            #     images_input = segmentor("Crop-Feat", [cropped_input.resize((224, 224), Image.BICUBIC)], img_type='ref')
            # except Exception as e:
            #     print(f"[ERROR] segmentor failed at image pair {idx}, crop {i}: {e}")
            #     continue
            #print('cropped_output: ', cropped_output.size)
            #print(type(cropped_output))
            #print('cropped_input: ', cropped_input.size)
            #print(type(cropped_input))
            group_output_images.append(cropped_output)
            group_input_images.append(cropped_input)
            # print(f"[OK] crop {i} done")

        all_output_groups.append(group_output_images)
        all_input_groups.append(group_input_images)
        dummy_flags.append(dummy_flag)

    return all_output_groups, all_input_groups, dummy_flags


if __name__ == "__main__":

    metadata_list = []
    with open('dataset/customize_generation/test_openai_metadata.jsonl',
              'r') as f:
        for i, line in enumerate(f):
            if i > 50:
                break
            metadata = json.loads(line.strip())
            metadata_list.append(metadata)
    print("📦 Loading DINOv2 ViT extractor...")
    device = torch.device('cuda:0')
    #diffsim = DiffSim(torch.float16, device, ip_adapter=False)
    scorer, _ = dreamsim(cache_dir='pretrained_model/dreamsim_ensemble_checkpoint', device=device,
                         dreamsim_type="ensemble")
    segmentor = ForegroundFeatureAveraging(device=device)
    extractor = dinov2_vitb14(pretrained=True).to(device)
    for metadata in metadata_list:
        # metadata = {
        #     "tag": "customization",
        #     "prompt": "The person is holding the mask while wearing it on their face.",
        #     "product": "Sadoer Milk Peach Moisture Nourish Mask",
        #     "img": "./OpenAI-Data/data_input/Product/input2/1595.jpg",
        #     "edit_img": "./OpenAI-Data/data_input/Product/output/1595.png"
        # }
        # metadata = {"tag": "customization", "prompt": "The woman is standing beside the table, her hand resting on her hip as she looks at the items on top.", "product": "A round wooden table with a white cone-shaped base.", "img": "./OpenAI-Data/data_input/Product/input2/1761.jpg", "edit_img": "./OpenAI-Data/data_input/Product/output/1761.png"}
    #metadata = {"tag": "customization", "prompt": "The woman is leaning casually against the marble table while holding her hand near her chest.", "product": "A modern marble table with a unique black line design.", "img": "./OpenAI-Data/data_input/Product/input2/1759.jpg", "edit_img": "./OpenAI-Data/data_input/Product/output/1759.png"}

        image_A_path = os.path.join("dataset/customize_generation",
                                    metadata['img'])
        image_B_path = os.path.join("dataset/customize_generation",
                                    metadata['edit_img'])

        file_idx = os.path.splitext(os.path.basename(image_A_path))[0]

        print("🚀 Requesting boxes from GroundingDINO server...")
        image_A = Image.open(image_A_path).convert("RGB")
        image_B = Image.open(image_B_path).convert("RGB")
        image_input = image_A
        # _, image_output = load_image(image_B)
        image_output = image_B
        image_output = resize_to_multiple(image_output, 14)
        print('size:', image_output.size)

        boxes_input, boxes_output, scores_output, labels_output, scores_input, labels_input = get_object_boxes_in_edited_image(
            image_input, image_output, extractor,
            prompt="all objects",
            text_threshold=0.0,
            box_threshold=0.35,
            device=device
        )

        boxes_input, boxes_output, scores_output, labels_output = filter_matched_boxes(
            boxes_input, boxes_output, scores_output, labels_output, iou_threshold=0.8
        )

        # === 绘制 output 图（红框）
        draw_image_output = image_output.copy()
        draw_output = ImageDraw.Draw(draw_image_output)
        for i, (box, score, label) in enumerate(zip(boxes_output, scores_output, labels_output)):
            draw_output.rectangle(box, outline="red", width=3)
            draw_output.text((box[0], box[1] - 10), f"{label} ({score:.2f})", fill="red")

        save_path = os.path.join("detected", f"{file_idx}")
        os.makedirs(save_path, exist_ok=True)
        draw_image_output.save(os.path.join(save_path, "boxes_on_output_image.jpg"))
        print(f"📸 Saved result image with boxes as {os.path.join(save_path, 'boxes_on_output_image.jpg')}")

        # === 绘制 input 图（蓝框）
        draw_image_input = image_input.copy()
        draw_input = ImageDraw.Draw(draw_image_input)
        for i, (box, score, label) in enumerate(zip(boxes_input, scores_input, labels_input)):
            draw_input.rectangle(box, outline="blue", width=3)
            draw_input.text((box[0], box[1] - 10), f"{label} ({score:.2f})", fill="blue")

        draw_image_input.save(os.path.join(save_path, "input_image_filtered.jpg"))
        print(f"📸 Saved input image with final boxes as {os.path.join(save_path, 'input_image_filtered.jpg')}")

        output_images = []
        scores = []
        # === 保存 crop 图（白底保留框内）
        for i, (box_output, box_input) in enumerate(zip(boxes_output, boxes_input)):
            cropped_output = generate_cropped_image_with_white_background(image_output, box_output)
            cropped_input = generate_cropped_image_with_white_background(image_input, box_input)

            images_output = segmentor("Crop-Feat", [cropped_output], img_type='output')
            images_input = segmentor("Crop-Feat", [cropped_input], img_type='ref')

            output_images.append(images_output[0].convert("RGB"))
            # print('images_output:', len(images_output))
            images_output[0].convert("RGB").save(os.path.join(save_path, f"crop_output_{i}.jpg"))
            images_input[0].convert("RGB").save(os.path.join(save_path, f"crop_input_{i}.jpg"))
            import torchvision.transforms as T

            transform = T.Compose([
                T.Resize((224, 224)),       # Resize 到 224x224
                T.ToTensor(),               # 转为 Tensor
            ])

            input_tensor = transform(images_input[0].convert("RGB")).unsqueeze(0).to(dtype=torch.float32).to(device)
            output_tensor = transform(images_output[0].convert("RGB")).unsqueeze(0).to(dtype=torch.float32).to(device)
            score = 1-scorer(input_tensor, output_tensor)
            # score = diffsim.diffsim(image_A=images_input[0].resize((128, 128), Image.BICUBIC),
            #                         image_B=images_output[0].resize((128, 128), Image.BICUBIC),
            #                         img_size=224,
            #                         prompt=metadata['prompt'],
            #                         target_block='up_blocks',
            #                         target_layer=0,
            #                         target_step=750,
            #                         ip_adapter=False,
            #                         seed=2334,
            #                         device=device,
            #                         similarity='cosine')
            print('score: ', score)
            scores.append(score)
            print(f"✅ Saved cropped pair: crop_input_{i}.jpg and crop_output_{i}.jpg")

        print('avg_score: ', sum(scores) / len(scores))

        # 构造字典：crop_pair_i -> score
        score_dict = {f"crop_pair_{i}": float(score) for i, score in enumerate(scores)}

        # 保存到 JSON 文件
        json_path = os.path.join(save_path, "scores_dreamsim.json")
        with open(json_path, "w") as f:
            json.dump(score_dict, f, indent=4)

        print(f"📄 Saved scores to {json_path}")