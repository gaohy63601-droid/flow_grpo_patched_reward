# app.py
import io
import json
from typing import List, Dict

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

app = FastAPI()

# 挂载静态文件目录：/static/index.html
app.mount("/static", StaticFiles(directory="static"), name="static")

# CORS，方便你本地或别的机器访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def run_model_predict_boxes(
    white_img: Image.Image,
    gen_img: Image.Image,
    white_boxes: List[Dict[str, float]],
) -> List[Dict[str, float]]:
    """
    现在是“假模型”：直接按比例把白底图的框映射到生成图上。
    后面你只需要改这个函数内部内容，换成真正的模型推理。
    """
    w_w, h_w = white_img.size
    w_g, h_g = gen_img.size

    pred_boxes: List[Dict[str, float]] = []
    for b in white_boxes:
        x1 = float(b["x1"])
        y1 = float(b["y1"])
        x2 = float(b["x2"])
        y2 = float(b["y2"])

        # 简单合法化
        x1 = max(0, min(w_w - 1, x1))
        y1 = max(0, min(h_w - 1, y1))
        x2 = max(0, min(w_w, x2))
        y2 = max(0, min(h_w, y2))
        if x2 <= x1 or y2 <= y1:
            continue

        # 按比例映射到生成图
        sx = w_g / w_w
        sy = h_g / h_w
        gx1 = x1 * sx
        gy1 = y1 * sy
        gx2 = x2 * sx
        gy2 = y2 * sy

        pred_boxes.append({
            "x1": gx1,
            "y1": gy1,
            "x2": gx2,
            "y2": gy2,
        })

    return pred_boxes


@app.post("/api/predict")
async def api_predict(
    white_image: UploadFile = File(...),
    gen_image: UploadFile = File(...),
    boxes: str = Form(...),
):
    """
    请求是 multipart/form-data：
      - white_image: 白底图
      - gen_image: 生成图
      - boxes: JSON 字符串 [{"x1":..., "y1":..., "x2":..., "y2":...}, ...]
        坐标单位是：白底图原始像素坐标（前端帮你转好了）
    """
    # 读图
    white_bytes = await white_image.read()
    gen_bytes = await gen_image.read()
    white_img = Image.open(io.BytesIO(white_bytes)).convert("RGB")
    gen_img = Image.open(io.BytesIO(gen_bytes)).convert("RGB")

    # 解析 boxes
    try:
        white_boxes = json.loads(boxes)
        assert isinstance(white_boxes, list)
    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"error": f"boxes 解析失败: {e}"},
        )

    pred_boxes = run_model_predict_boxes(white_img, gen_img, white_boxes)

    return {
        "pred_boxes": pred_boxes,
        "gen_width": gen_img.size[0],
        "gen_height": gen_img.size[1],
    }


@app.get("/")
async def root():
    return {"msg": "Open /static/index.html"}
