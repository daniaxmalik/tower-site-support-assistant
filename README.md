# Tower Site Support Assistant (Session 3)

A web chat assistant for JazzWorld customer connectivity, roaming and billing support. It uses the Module 8 **advanced multimodal RAG** pipeline on the course knowledge base (fictional training data).

## Features
| Feature | How |
|---|---|
| Knowledge base | 9 course `.txt` files (one chunk per paragraph), the **OCR'd tariff table image**, and the **troubleshooting diagram catalogue** (43 chunks total) |
| Query decomposition + metadata filtering | Gemini splits the question into sub-queries and picks categories; archived policies are excluded unless asked for |
| Keyword search | BM25 (`rank-bm25`) with product codes such as `RB-7D-1GB-QA` kept as whole words |
| Semantic search | Gemini embeddings + cosine similarity (falls back to BM25-only if no embedding model is available) |
| Hybrid search | Reciprocal Rank Fusion (k = 60) |
| Multimodal | Retrieves and shows the original **diagram**, sends it to Gemini with the text; accepts a **billing screenshot** upload |
| Safety | Screenshot text is treated as untrusted data (prompt-injection safe); never promises refunds or invents outages |
| Traceability | Every answer shows numbered sources and a "How this answer was found" trace |

## Project structure
```
tower_site_assistant/
├── app.py                  FastAPI web app (routes: /, /api/chat, /api/health)
├── rag.py                  RAG engine (decomposition, filtering, BM25, embeddings, RRF, Gemini answer)
├── diagram.py              draws the decision-guide diagram if the image file is not shipped
├── templates/index.html    Chat UI
├── knowledge/
│   ├── *.txt               9 course knowledge files
│   ├── image_catalogue.json   diagram metadata catalogue
│   └── tariff_ocr.json     OCR result of the tariff table image (rows are turned into chunks at startup)
├── public/images/          tariff table, troubleshooting diagram, sample billing screenshot
├── scripts/build_knowledge.py   offline OCR step that creates tariff_ocr.json
├── requirements.txt
└── vercel.json
```

## Run locally
```bash
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt uvicorn
set GOOGLE_API_KEY=your-ai-studio-key     # macOS/Linux: export GOOGLE_API_KEY=...
uvicorn app:app --reload
```
Open http://127.0.0.1:8000

Optional settings (environment variables): `LLM_MODEL` (default `gemini-3.5-flash-lite`), `EMBEDDING_MODEL`.

To re-run OCR on the tariff table: `pip install rapidocr_onnxruntime` then `python scripts/build_knowledge.py`.

## Deploy (Vercel)
1. Deploy this folder to Vercel (framework preset: FastAPI).
2. In the Vercel project: **Settings → Environment Variables** → add `GOOGLE_API_KEY` (your Google AI Studio key).
3. Redeploy. Check `/api/health` shows `"api_key_set": true`.
