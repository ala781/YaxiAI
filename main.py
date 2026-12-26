
import os
import io
import json

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from google import genai
from google.genai import types
from reportlab.pdfgen import canvas

app = FastAPI(title="YAXI.AI BLACKSITE")

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

client = genai.Client(api_key=API_KEY) if API_KEY else None

last_result = {}

PROMPT = """
You are YAXI.AI, a professional visual inspection AI.

Analyze the uploaded image and return ONLY valid JSON:
{
  "image_type": "ordinary_photo or xray_image or unknown",
  "object_count": 0,
  "anomaly_count": 0,
  "objects": [
    {
      "label": "object name",
      "count": 1,
      "anomaly": false,
      "reason": "explanation",
      "confidence": 0.95,
      "bbox_2d": [100,100,300,300]
    }
  ],
  "summary": "inspection summary",
  "limitations": "what cannot be confirmed"
}

Rules:
- Count visible objects only.
- Never invent hidden objects.
- Mark unusual objects for human review.
- Never claim ordinary photos are X-rays.
- Be honest about uncertainty.
- Bounding boxes use coordinates from 0 to 1000.
"""

@app.get("/")
def home():
    from pathlib import Path
    return FileResponse(Path(__file__).parent / "scanner.html")


@app.get("/api/status")
def status():
    return {
        "system": "YAXI.AI BLACKSITE",
        "status": "ONLINE" if client else "API KEY MISSING",
        "model": MODEL
    }


@app.post("/api/inspect")
async def inspect(file: UploadFile = File(...)):
    global last_result

    if not client:
        raise HTTPException(500, "Gemini API key is missing")

    allowed = ["image/jpeg", "image/png", "image/webp"]

    if file.content_type not in allowed:
        raise HTTPException(400, "Unsupported image format")

    data = await file.read()

    if not data or len(data) > 10 * 1024 * 1024:
        raise HTTPException(400, "Invalid image or exceeds 10 MB")

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=[
                types.Part.from_bytes(
                    data=data,
                    mime_type=file.content_type
                ),
                PROMPT
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1
            )
        )

        result = json.loads(response.text)

        last_result = {
            **result,
            "filename": file.filename,
            "status": "review_required"
            if result.get("anomaly_count", 0) > 0
            else "analysis_complete"
        }

        return last_result

    except Exception:
        raise HTTPException(500, "AI inspection failed")


@app.get("/api/report")
def report():
    if not last_result:
        raise HTTPException(404, "No inspection available")

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)

    pdf.setTitle("YAXI.AI Inspection Report")
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(40, 800, "YAXI.AI BLACKSITE")

    pdf.setFont("Helvetica", 11)
    y = 765

    for key, value in last_result.items():
        if y < 60:
            pdf.showPage()
            y = 800
            pdf.setFont("Helvetica", 11)

        pdf.drawString(40, y, f"{key}: {str(value)}"[:110])
        y -= 22

    pdf.save()
    buffer.seek(0)

    return StreamingResponse(
        buffer,
        media_type="application/pdf",
        headers={
            "Content-Disposition":
            "attachment; filename=yaxi_report.pdf"
        }
    )

