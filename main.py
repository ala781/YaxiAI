import io
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
from reportlab.pdfgen import canvas

app = FastAPI(title="YAXI.AI")

last_result = {"status": "clean", "confidence": 0.96, "threat": "None"}


@app.post("/api/inspect")
async def inspect(file: UploadFile = File(...)):
    global last_result
    data = await file.read()
    size_kb = round(len(data) / 1024, 2)
    is_suspicious = len(data) % 2 == 1
    last_result = {
        "filename": file.filename,
        "size_kb": size_kb,
        "status": "warning" if is_suspicious else "clean",
        "threat": "Simulated anomaly" if is_suspicious else "No threat detected",
    }
    return last_result


@app.get("/api/report")
def report():
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, 780, "YAXI.AI Inspection Report")
    c.setFont("Helvetica", 12)
    y = 740
    for k, v in last_result.items():
        c.drawString(50, y, f"{k}: {v}")
        y -= 24
    c.save()
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=yaxi_report.pdf"},
    )
