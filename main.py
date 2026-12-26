
import os
import io
import json
import logging
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from google import genai
from google.genai import types
from reportlab.pdfgen import canvas

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("YAXI.AI")

app = FastAPI(
    title="YAXI.AI BLACKSITE",
    version="2.0.0"
)

BASE_DIR = Path(__file__).resolve().parent
SCANNER_FILE = BASE_DIR / "scanner.html"

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

client = genai.Client(api_key=API_KEY) if API_KEY else None
last_result = {}

PROMPT = """
You are YAXI.AI, a professional visual inspection AI.

Analyze only the visible contents of the uploaded image.
Return ONLY valid JSON using this structure:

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
- Flag suspicious or unusual visible objects for human review.
- Never call an ordinary photo an X-ray.
- Be honest about uncertainty.
- Bounding boxes use coordinates from 0 to 1000.
"""

@app.get("/")
def home():
    if not SCANNER_FILE.is_file():
        logger.error("scanner.html not found: %s", SCANNER_FILE)
        raise HTTPException(404, "Scanner interface not found")

    return FileResponse(
        str(SCANNER_FILE),
        media_type="text/html"
    )


@app.get("/api/status")
def status():
    return {
        "system": "YAXI.AI BLACKSITE",
        "status": "ONLINE" if client else "API KEY MISSING",
        "model": MODEL,
        "version": "2.0.0"
    }


@app.post("/api/inspect")
async def inspect(file: UploadFile = File(...)):
    global last_result

    if client is None:
        raise HTTPException(503, "Gemini API key is missing")

    allowed = {
        "image/jpeg",
        "image/png",
        "image/webp"
    }

    if file.content_type not in allowed:
        raise HTTPException(415, "Unsupported image format")

    data = await file.read()

    if not data:
        raise HTTPException(400, "Empty image")

    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "Image exceeds 10 MB")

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
            "status": (
                "review_required"
                if result.get("anomaly_count", 0) > 0
                else "analysis_complete"
            )
        }

        return last_result

    except json.JSONDecodeError:
        logger.exception("Gemini returned invalid JSON")
        raise HTTPException(502, "AI returned invalid data")

    except Exception:
        logger.exception("Image inspection failed")
        raise HTTPException(502, "AI inspection service failed")


@app.get("/api/report")
def report():
    if not last_result:
        raise HTTPException(404, "No inspection available")

    try:
        buffer = io.BytesIO()
        pdf = canvas.Canvas(buffer)

        pdf.setTitle("YAXI.AI Inspection Report")
        pdf.setFont("Helvetica-Bold", 18)
        pdf.drawString(40, 800, "YAXI.AI BLACKSITE")

        pdf.setFont("Helvetica", 10)
        y = 765

        for key, value in last_result.items():
            if y < 60:
                pdf.showPage()
                y = 800
                pdf.setFont("Helvetica", 10)

            line = f"{key}: {str(value)}"
            pdf.drawString(40, y, line[:110])
            y -= 20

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

    except Exception:
        logger.exception("PDF report generation failed")
        raise HTTPException(500, "Report generation failed")

