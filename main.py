import os
import io
import json
import base64
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types

app = FastAPI(title="YAXI.AI BLACKSITE")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

client = genai.Client(api_key=API_KEY) if API_KEY else None

@app.get("/")
def home():
    return {
        "system": "YAXI.AI BLACKSITE",
        "status": "ONLINE"
    }

@app.post("/api/inspect")
async def inspect(file: UploadFile = File(...)):
    if not client:
        raise HTTPException(500, "Gemini API key is missing")

    if file.content_type not in [
        "image/jpeg", "image/png", "image/webp"
    ]:
        raise HTTPException(400, "Unsupported image format")

    data = await file.read()

    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "Image exceeds 10 MB")

    prompt = """
    Analyze this image carefully.

    Return ONLY valid JSON:
    {
      "image_type": "ordinary photo or X-ray or unknown",
      "object_count": 0,
      "anomaly_count": 0,
      "objects": [
        {
          "label": "object name",
          "count": 1,
          "anomaly": false,
          "reason": "explanation",
          "confidence": 0.90,
          "bbox_2d": [100,100,300,300]
        }
      ],
      "summary": "inspection summary",
      "limitations": "what cannot be determined"
    }

    Count visible objects only.
    Never invent hidden objects.
    Never claim an ordinary photo can see inside a sealed package.
    Mark uncertain objects as unknown.
    Bounding boxes use 0-1000 coordinates:
    [top, left, bottom, right].
    """

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=[
                types.Part.from_bytes(
                    data=data,
                    mime_type=file.content_type
                ),
                prompt
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1
            )
        )

        result = json.loads(response.text)

        return {
            **result,
            "filename": file.filename,
            "status": "analysis_complete"
        }

    except Exception as error:
        raise HTTPException(
            500,
            f"Inspection failed: {str(error)}"
        )
