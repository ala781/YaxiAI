
import os
import tempfile
from pathlib import Path

import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from ultralytics import YOLO
from paddleocr import PaddleOCR

app = FastAPI(title="YAXI.AI Plate OCR")

MODEL_PATH = "best.pt"
MODEL_URL = "https://huggingface.co/Koushim/yolov8-license-plate-detection/resolve/main/best.pt"

if not os.path.exists(MODEL_PATH):
    import urllib.request
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

detector = YOLO(MODEL_PATH)

ocr = PaddleOCR(
    lang="en",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False
)

@app.get("/")
def home():
    return {"service": "YAXI.AI PLATE OCR", "status": "online"}

@app.get("/health")
def health():
    return {"status": "online", "ocr": True}

@app.post("/scan")
async def scan(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, "No file uploaded")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in [".jpg", ".jpeg", ".png", ".mp4", ".mov", ".avi"]:
        raise HTTPException(400, "Unsupported file type")

    content = await file.read()
    if not content:
        raise HTTPException(400, "Empty file")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
        temp.write(content)
        temp_path = temp.name

    readings = []

    try:
        if suffix in [".jpg", ".jpeg", ".png"]:
            image = cv2.imread(temp_path)
            frames = [image] if image is not None else []
        else:
            video = cv2.VideoCapture(temp_path)
            frames = []
            fps = video.get(cv2.CAP_PROP_FPS) or 1
            total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total / fps if fps else 0

            for second in range(min(int(duration) + 1, 30)):
                video.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
                ok, frame = video.read()
                if ok:
                    frames.append(frame)
            video.release()

        for frame in frames:
            results = detector(frame, verbose=False)

            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    crop = frame[max(0,y1):max(0,y2), max(0,x1):max(0,x2)]

                    if crop.size == 0:
                        continue

                    output = ocr.predict(crop)

                    for item in output:
                        data = item.json
                        if isinstance(data, str):
                            import json
                            data = json.loads(data)

                        rec = data.get("res", {})
                        texts = rec.get("rec_texts", [])
                        scores = rec.get("rec_scores", [])

                        for text, score in zip(texts, scores):
                            text = str(text).strip()
                            if text and float(score) >= 0.5:
                                readings.append({
                                    "plate": text,
                                    "confidence": round(float(score), 3)
                                })

        unique = {}
        for item in readings:
            unique[item["plate"]] = item

        return {
            "service": "YAXI.AI",
            "status": "scan_complete",
            "plates": list(unique.values()),
            "total": len(unique)
        }

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
