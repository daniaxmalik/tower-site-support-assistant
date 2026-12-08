"""Tower Site Support Assistant - FastAPI web app (deployable on Vercel or run locally with uvicorn)."""
import os

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response

import rag

app = FastAPI(title="Tower Site Support Assistant")
ROOT = os.path.dirname(os.path.abspath(__file__))
MAX_UPLOAD = 4 * 1024 * 1024  # 4 MB (Vercel request limit is 4.5 MB)


@app.get("/", response_class=HTMLResponse)
def home():
    return open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()


@app.get("/api/health")
def health():
    return {"status": "ok", "chunks": len(rag.CHUNKS), "api_key_set": bool(os.getenv("GOOGLE_API_KEY")),
            "llm_model": rag.LLM_MODEL}


@app.post("/api/chat")
async def chat(question: str = Form(...), screenshot: UploadFile | None = File(None)):
    question = question.strip()[:2000]
    if not question:
        return JSONResponse({"error": "Please type a question."}, status_code=400)
    data, mime = None, "image/png"
    if screenshot is not None and screenshot.filename:
        data = await screenshot.read()
        mime = screenshot.content_type or "image/png"
        if len(data) > MAX_UPLOAD:
            return JSONResponse({"error": "Screenshot is too large (max 4 MB)."}, status_code=400)
        if mime not in ("image/png", "image/jpeg", "image/webp"):
            return JSONResponse({"error": "Please upload a PNG, JPG or WEBP image."}, status_code=400)
    try:
        return rag.answer(question, data, mime)
    except RuntimeError as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    except Exception as e:
        msg = str(e)
        if "503" in msg or "UNAVAILABLE" in msg or "429" in msg:
            msg = "The AI service is busy right now. Please try again in a moment."
        return JSONResponse({"error": f"Something went wrong: {msg[:300]}"}, status_code=502)


@app.get("/images/{name}")
def image(name: str):
    try:
        return Response(rag.image_bytes(f"images/{os.path.basename(name)}"), media_type="image/png",
                        headers={"Cache-Control": "public, max-age=86400"})
    except FileNotFoundError:
        return JSONResponse({"error": "not found"}, status_code=404)
