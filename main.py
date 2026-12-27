
import os
import io
import json
import logging
from pathlib import Path
from datetime import datetime, timezone

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from google import genai
from google.genai import types

# ==========================================
# YAXI.AI — BLACKSITE SYSTEM
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

SCANNER_FILE = BASE_DIR / "scanner.html"
TRAFFIC_FILE = BASE_DIR / "traffic.html"

APP_NAME = "YAXI.AI BLACKSITE"
VERSION = "2.0.0"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("YAXI")

app = FastAPI(
    title=APP_NAME,
    version=VERSION,
    description="YAXI AI Scanner and Traffic Intelligence Platform"
)

# ==========================================
# AI CONFIGURATION
# ==========================================

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

client = genai.Client(api_key=API_KEY) if API_KEY else None

last_result = {
    "status": "waiting",
    "result": None,
    "updated_at": None
}

# ==========================================
# SYSTEM HELPERS
# ==========================================

def get_file_response(file_path: Path):
    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Interface not found: {file_path.name}"
        )
    return FileResponse(file_path)


def require_ai():
    if client is None:
        raise HTTPException(
            status_code=503,
            detail="AI service is not configured. Add GEMINI_API_KEY."
        )
    return client


# ==========================================
# MAIN INTERFACES
# ==========================================
 
HOME_FILE = BASE_DIR / "home.html"

@app.get("/")
async def home():
    return get_file_response(HOME_FILE)

@app.get("/scanner")
@app.get("/scanner.html")
async def scanner():
    return get_file_response(SCANNER_FILE)

@app.get("/traffic")
@app.get("/traffic.html")
async def traffic():
    return get_file_response(TRAFFIC_FILE)


# ==========================================
# SYSTEM STATUS
# ==========================================

@app.get("/api/status")
async def system_status():
    return {
        "application": APP_NAME,
        "version": VERSION,
        "status": "online",
        "scanner": SCANNER_FILE.exists(),
        "traffic": TRAFFIC_FILE.exists(),
        "ai_configured": client is not None,
        "vehicle_detection": "not_connected",
        "license_plate_recognition": "not_connected",
        "speed_estimation": "not_connected",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": APP_NAME
    }


# ==========================================
# YAXI SCANNER AI
# ==========================================

@app.post("/api/inspect")
async def inspect_file(file: UploadFile = File(...)):

    ai = require_ai()

    if not file.filename:
        raise HTTPException(400, "Filename is required")

    content = await file.read()

    if not content:
        raise HTTPException(400, "Uploaded file is empty")

    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(413, "File exceeds 20 MB limit")

    mime_type = file.content_type or "application/octet-stream"

    allowed_types = [
        "image/jpeg",
        "image/png",
        "image/webp",
        "application/pdf",
        "text/plain"
    ]

    if mime_type not in allowed_types:
        raise HTTPException(415, "Unsupported file type")

    try:
        response = ai.models.generate_content(
            model=MODEL,
            contents=[
                types.Part.from_bytes(
                    data=content,
                    mime_type=mime_type
                ),
                """
                You are YAXI AI BLACKSITE, a professional
                digital file and image analysis assistant.

                Analyze the uploaded content carefully.

                Identify:
                1. What the file contains.
                2. Important visible or readable information.
                3. Possible security concerns.
                4. Suspicious indicators, if present.
                5. Limitations and uncertainty.

                Never claim that malware was detected unless
                there is actual evidence.

                Return a clear professional report.
                """
            ]
        )

        result = response.text or "No analysis result returned."

        last_result.update({
            "status": "completed",
            "result": result,
            "updated_at": datetime.now(timezone.utc).isoformat()
        })

        return {
            "status": "success",
            "filename": file.filename,
            "analysis": result
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Scanner analysis failed")
        raise HTTPException(
            status_code=500,
            detail="AI analysis failed. Check server logs."
        )


# ==========================================
# SCANNER REPORT DATA
# ==========================================

@app.get("/api/last-result")
async def get_last_result():
    return last_result


# ==========================================
# TRAFFIC AI — FOUNDATION
# ==========================================

@app.get("/api/traffic/status")
async def traffic_status():
    return {
        "module": "YAXI TRAFFIC AI",
        "status": "online",
        "camera_connected": False,
        "vehicle_detection": False,
        "plate_recognition": False,
        "speed_estimation": False,
        "message": (
            "Traffic AI interface is ready. "
            "Detection engine and camera connection "
            "have not been installed yet."
        )
    }


@app.post("/api/traffic/analyze")
async def traffic_analyze():
    raise HTTPException(
        status_code=501,
        detail=(
            "Vehicle detection engine is not installed yet. "
            "This endpoint is reserved for the future AI engine."
        )
    )


# ==========================================
# ERROR HANDLING
# ==========================================

@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"error": "Resource not found"}
    )


# ==========================================
# STARTUP
# ==========================================

@app.on_event("startup")
async def startup_event():
    logger.info("%s v%s started", APP_NAME, VERSION)
    logger.info("Scanner interface: %s", SCANNER_FILE.exists())
    logger.info("Traffic interface: %s", TRAFFIC_FILE.exists())
    logger.info("Gemini configured: %s", client is not None)
