import os
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import json
from io import BytesIO
from PIL import Image, ImageDraw
from flask import Flask, request, send_file, render_template_string
from flow_grpo.rewards import dreamsim_patch_sim

app = Flask(__name__)
match_fn = dreamsim_patch_sim(device="cuda:0")

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>关键点匹配</title>
    <style>
        canvas { border: 1px solid black; }
        #container { display: flex; gap: 20px; }
    </style>
</head>
<body>
    <h2>关键点匹配工具</h2>
    <form id="upload-form" enctype="multipart/form-data">
        原图: <input type="file" name="source" accept="image/*" required><br>
        生成图: <input type="file" name="target" accept="image/*" required><br>
        <button type="submit">上传图片</button>
    </form>

    <div id="container" style="margin-top:20px">
        <div>
            <p>原图 (画框)</p>
            <canvas id="source-canvas" width="512" height="512"></canvas>
        </div>
        <div>
            <p>匹配结果</p>
            <img id="result-img" style="max-width:512px">
            <p id="score"></p>
        </div>
    </div>

    <button id="match-btn" disabled>开始匹配</button>
    <script>
        const canvas = document.getElementById('source-canvas');
        const ctx = canvas.getContext('2d');
        let imgData = null, boxes = [], isDrawing = false, startX, startY;

        const sourceFile = document.querySelector('input[name="source"]');
        const targetFile = document.querySelector('input[name="target"]');
        let sourceImgFile, targetImgFile;

        // 上传图像预览
        document.getElementById('upload-form').onsubmit = async (e) => {
            e.preventDefault();
            const formData = new FormData(e.target);
            sourceImgFile = formData.get('source');
            targetImgFile = formData.get('target');
            const reader = new FileReader();
            reader.onload = (e) => {
                const img = new Image();
                img.onload = () => {
                    canvas.width = img.width;
                    canvas.height = img.height;
                    ctx.drawImage(img, 0, 0);
                    imgData = img;
                };
                img.src = e.target.result;
            };
            reader.readAsDataURL(sourceImgFile);
            document.getElementById("match-btn").disabled = false;
        };

        // 鼠标画框
        canvas.onmousedown = (e) => {
            startX = e.offsetX;
            startY = e.offsetY;
            isDrawing = true;
        };
        canvas.onmouseup = (e) => {
            if (!isDrawing) return;
            isDrawing = false;
            const endX = e.offsetX, endY = e.offsetY;
            boxes.push([startX, startY, endX, endY]);
            ctx.strokeStyle = 'red';
            ctx.lineWidth = 2;
            ctx.strokeRect(startX, startY, endX - startX, endY - startY);
        };

        // 匹配按钮提交
        document.getElementById('match-btn').onclick = async () => {
            const formData = new FormData();
            formData.append('source', sourceImgFile);
            formData.append('target', targetImgFile);
            formData.append('boxes', JSON.stringify(boxes));

            const res = await fetch('/match', {
                method: 'POST',
                body: formData
            });
            if (res.ok) {
                const blob = await res.blob();
                document.getElementById('result-img').src = URL.createObjectURL(blob);
                document.getElementById('score').innerText = "匹配完成（图已更新）";
            } else {
                document.getElementById('score').innerText = "匹配失败";
            }
        };
    </script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/match", methods=["POST"])
def match():
    source = Image.open(request.files["source"]).convert("RGB")
    target = Image.open(request.files["target"]).convert("RGB")
    boxes = json.loads(request.form["boxes"])

    W, H = source.size
    norm_boxes = [[x1/W, y1/H, x2/W, y2/H] for (x1, y1, x2, y2) in boxes]

    with open("temp_boxes.json", "w") as f:
        json.dump(norm_boxes, f)

    scores, _ = match_fn([target], [source], ["temp_boxes.json"])

    # 画框
    draw = ImageDraw.Draw(target)
    for x1, y1, x2, y2 in boxes:
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)

    buf = BytesIO()
    target.save(buf, format="PNG")
    buf.seek(0)
    return send_file(buf, mimetype='image/png')

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
