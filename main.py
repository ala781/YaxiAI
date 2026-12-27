
import os
import io
import json
import logging
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import FileResponse, StreamingResponse
from google import genai
from google.genai import types
from reportlab.pdfgen import canvas

# ==============================
# YAXI.AI BLACKSITE v4.0
# ==============================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("YAXI")

app = FastAPI(
    title="YAXI.AI BLACKSITE",
    version="4.0.0"
)

BASE_DIR = Path(__file__).resolve().parent
SCANNER_FILE = BASE_DIR / "scanner.html"

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

client = genai.Client(api_key=API_KEY) if API_KEY else None

last_result = {}


# ==============================
# HOME
# ==============================

@app.get("/")
async def home():
    if not SCANNER_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="Scanner interface not found"
        )

    return FileResponse(SCANNER_FILE)


# ==============================
# SYSTEM STATUS
# ==============================

@app.get("/api/status")
async def status():
    return {
        "system": "YAXI.AI BLACKSITE",
        "version": "4.0.0",
        "status": "ONLINE" if client else "API KEY MISSING",
        "model": MODEL,
        "modes": ["standard", "xray"]
    }


# ==============================
# AI PROMPTS
# ==============================

STANDARD_PROMPT = """
You are YAXI.AI, a visual inspection assistant.

Analyze the uploaded ordinary photograph.

IMPORTANT:
- Identify only objects visibly present in the image.
- Do not claim to see inside sealed packages.
- Do not invent hidden objects.
- Report uncertainty clearly.
- Flag suspicious or unclear visual details for human review.

Return ONLY valid JSON using this structure:

{
  "image_type": "ordinary_photo",
  "object_count": 0,
  "anomaly_count": 0,
  "confidence": "low",
  "objects": [],
  "summary": "",
  "limitations": []
}
"""

XRAY_PROMPT = """
You are YAXI.AI, an experimental X-ray image analysis assistant.

Analyze the uploaded image ONLY if it appears to be a genuine
security or baggage X-ray image.

IMPORTANT:
- Analyze visible shapes and density patterns only.
- Never claim certainty about concealed objects.
- Do not identify dangerous items as confirmed facts.
- Flag unclear or unusual regions for human review.
- If the image is not clearly an X-ray image, say so.
- This is experimental AI assistance, not certified security screening.

Return ONLY valid JSON using this structure:

{
  "image_type": "xray_or_uncertain",
  "object_count": 0,
  "anomaly_count": 0,
  "confidence": "low",
  "objects": [],
  "summary": "",
  "limitations": []
}
"""


# ==============================
# IMAGE INSPECTION
# ==============================

@app.post("/api/inspect")
async def inspect(
    file: UploadFile = File(...),
    mode: str = Form("standard")
):
    global last_result

    if not client:
        raise HTTPException(
            status_code=503,
            detail="Gemini API key is not configured"
        )

    if mode not in ["standard", "xray"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid scan mode"
        )

    allowed_types = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, PNG and WEBP images are supported"
        )

    image_data = await file.read()

    if not image_data:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty"
        )

    if len(image_data) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds 10 MB limit"
        )

    prompt = (
        XRAY_PROMPT if mode == "xray"
        else STANDARD_PROMPT
    )

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=[
                types.Part.from_bytes(
                    data=image_data,
                    mime_type=file.content_type
                ),
                prompt
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2
            )
        )

        result = json.loads(response.text)

        required_fields = [
            "image_type",
            "object_count",
            "anomaly_count",
            "confidence",
            "objects",
            "summary",
            "limitations"
        ]

        for field in required_fields:
            if field not in result:
                result[field] = (
                    [] if field in ["objects", "limitations"]
                    else 0 if field in ["object_count", "anomaly_count"]
                    else ""
                )

        result["mode"] = mode
        result["system"] = "YAXI.AI BLACKSITE"

        if mode == "xray":
            result["limitations"].append(
                "Experimental X-ray image analysis only. "
                "Professional equipment and human verification are required."
            )
        else:
            result["limitations"].append(
                "Ordinary photographs cannot reveal objects inside sealed packages."
            )

        last_result = result

        return result

    except json.JSONDecodeError:
        logger.exception("AI returned invalid JSON")
        raise HTTPException(
            status_code=502,
            detail="AI returned an invalid analysis result"
        )

    except Exception:
        logger.exception("Image inspection failed")
        raise HTTPException(
            status_code=500,
            detail="Image inspection failed. Please try again."
        )


# ==============================
# PDF FORENSIC REPORT
# ==============================

@app.get("/api/report")
async def report():

    if not last_result:
        raise HTTPException(
            status_code=404,
            detail="No inspection report available"
        )

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)

    width, height = 595, 842
    y = height - 55

    pdf.setTitle("YAXI.AI BLACKSITE REPORT")

    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawString(45, y, "YAXI.AI BLACKSITE")
    y -= 28

    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(45, y, "FORENSIC IMAGE ANALYSIS REPORT")
    y -= 35

    pdf.setFont("Helvetica", 10)

    lines = [
        f"Scan mode: {last_result.get('mode', 'unknown')}",
        f"Image type: {last_result.get('image_type', 'unknown')}",
        f"Objects: {last_result.get('object_count', 0)}",
        f"Review flags: {last_result.get('anomaly_count', 0)}",
        f"Confidence: {last_result.get('confidence', 'unknown')}",
        "",
        "AI SUMMARY:",
        str(last_result.get("summary", "")),
        "",
        "DETECTED OBJECTS:"
    ]

    for obj in last_result.get("objects", []):
        if isinstance(obj, dict):
            lines.append(
                "- " + str(obj.get("name", obj))
            )
        else:
            lines.append("- " + str(obj))

    lines.extend(["", "LIMITATIONS:"])

    for item in last_result.get("limitations", []):
        lines.append("- " + str(item))

    for line in lines:
        if y < 65:
            pdf.showPage()
            y = height - 55
            pdf.setFont("Helvetica", 10)

        pdf.drawString(
            45,
            y,
            str(line).encode("latin-1", "replace").decode("latin-1")[:100]
        )
        y -= 17

    pdf.save()
    buffer.seek(0)

    return StreamingResponse(
        buffer,
        media_type="application/pdf",
        headers={
            "Content-Disposition":
            "attachment; filename=YAXI_BLACKSITE_REPORT.pdf"
        }
    )


# ==============================
# HEALTH CHECK
# ==============================

@app.get("/health")
async def health():
    return {"status": "healthy"}
