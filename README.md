<<<<<<< HEAD

# OmniAI: Multimodal Multi-Agent Platform

A FastAPI + LangGraph backend and React frontend. A **supervisor agent** reads each request (and its attachments),
routes it to specialist agents (text, image, audio, video, document RAG) that can collaborate, and a synthesizer
merges their results. Every run is traced step by step in the UI.

```
Browser (React/Vite/Tailwind)
   │  REST + Server-Sent Events         (nginx proxies /api in Docker)
FastAPI ── auth (API key) ── rate limit ── request-id/logging ── structured errors
   │
ChatService ── loads history from PostgreSQL ──┐
   │                                           │
LangGraph StateGraph                           │
  input_classifier → supervisor ─┬→ text_agent ─┤ (tool calls: calculator, time, documents, MCP…)
                                 ├→ image_agent │ (vision LLM)
                                 ├→ audio_agent │ (Whisper STT → LLM; Edge TTS for speech)
                                 ├→ video_agent │ (OpenCV frames → vision LLM → LLM)
                                 └→ rag_agent ──┘ (ChromaDB + embeddings, cited answers)
                      → response_synthesizer (LLM fusion when >1 agent) → final_response
```

## Quick start (local)

```bash
# backend
cd backend
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env              # set OMNI_GROQ_API_KEY, or OMNI_LLM_PROVIDER=mock to run without a key
pytest                            # 95 tests, no network or keys needed
uvicorn app.main:create_app --factory --reload

# frontend (another terminal)
cd frontend && npm install && npm run dev      # http://localhost:5173 (proxies /api to :8000)
```

`OMNI_LLM_PROVIDER=mock` gives a deterministic offline model: the whole app works, but answers are canned echoes.

## Docker

```bash
cp .env.example .env   # set POSTGRES_PASSWORD, OMNI_API_KEYS, OMNI_GROQ_API_KEY
docker compose up --build            # UI at http://localhost:8080 ; paste one of your OMNI_API_KEYS in Settings
INSTALL_ML=true docker compose build # optional: bake in sentence-transformers for true semantic search
```

PostgreSQL is not published to the host. Data lives in the `pgdata` and `appdata` volumes.

## API

All routes except `/api/health` need `X-API-Key` (skipped only when `OMNI_ENVIRONMENT=development` and no keys are set).
Data is scoped to the key's owner: conversations, files, documents and approvals of other keys return **404**.

| Method       | Path                                                      | Purpose                                                                                         |
| ------------ | --------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| POST         | `/api/chat`                                               | One turn through the graph. Body: `message`, `conversation_id?`, `attachment_ids?`, `speak?`    |
| POST         | `/api/chat/stream`                                        | Same, as SSE: `start`, `step`, `token`, `final`, `error`                                        |
| POST         | `/api/uploads`                                            | Validate + store a file (documents are indexed immediately); returns an id for `attachment_ids` |
| GET/DELETE   | `/api/files/{id}`                                         | Download (owner only) / delete                                                                  |
| POST         | `/api/image/analyze`                                      | multipart `file`, `question`                                                                    |
| POST         | `/api/audio/transcribe`, `/api/audio/ask`                 | multipart `file` (+ `question`, `speak`)                                                        |
| POST         | `/api/video/analyze`                                      | multipart `file`, `question`                                                                    |
| POST         | `/api/documents/upload`, `/api/documents/query`           | index a PDF/DOCX; cited Q&A                                                                     |
| GET/DELETE   | `/api/documents`, `/api/documents/{id}`                   | list / delete (removes vectors and file)                                                        |
| POST         | `/api/documents/evaluate`                                 | retrieval hit-rate@k and MRR over your labelled questions                                       |
| GET          | `/api/conversations`, `/api/conversations/{id}`           | history (with stored traces)                                                                    |
| PATCH/DELETE | `/api/conversations/{id}`                                 | rename / delete                                                                                 |
| POST         | `/api/conversations/{id}/rewind`                          | drop the last turn (used by Regenerate)                                                         |
| GET/POST     | `/api/approvals`, `/api/approvals/{id}/decision`          | human approval of sensitive tool calls                                                          |
| GET          | `/api/agents/status`, `/api/usage`, `/api/metrics/agents` | agent status, token usage, per-agent latency/error stats                                        |
| GET/PUT      | `/api/settings`                                           | server status; switch models (allow-list; applies to all users)                                 |
| GET          | `/api/health`                                             | liveness                                                                                        |

Errors are always `{"error", "message", "request_id", "details"}`.

## Security model

- Uploads: type decided by **magic bytes**, extension must match, per-kind size limits enforced while streaming,
  filenames sanitized and never used for storage (uuid names, per-owner directory, mode 0600), images re-encoded
  (strips EXIF/GPS; decompression-bomb guard), DOCX must be a real DOCX, encrypted/scanned PDFs rejected.
- Sensitive tools (`delete_document`, and every MCP tool unless in `OMNI_MCP_AUTO_APPROVE`) never run from the model's
  request: an approval record is created and the tool runs only after the owner approves, once (atomic claim → 409 on replay).
- The calculator uses an AST allow-list, never `eval`. Document text is passed to the model as untrusted context.
- Secrets only via environment; model-provider keys never reach the browser. The UI stores only the OmniAI access key
  you paste, in `localStorage`.
- Rate limiting is **in-memory, per process** (per IP and per key); use a shared store for multi-replica deployments.

## What was verified, and how

| Area                      | Evidence                                                                                                                                               |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Backend logic             | 95 pytest tests (SQLite) pass; the same suite passes against **real PostgreSQL 16** (`OMNI_TEST_DATABASE_URL=...`)                                     |
| Real components exercised | ChromaDB, pypdf + reportlab PDFs, python-docx, OpenCV on synthetic videos, Pillow, a real stdio **MCP server**, SSE over real uvicorn                  |
| Security tests            | cross-owner access, spoofed/corrupt/bomb files, replayed approvals, calculator abuse; key checks were mutation-tested (removing them makes tests fail) |
| Frontend                  | 27 Vitest tests (jsdom) + production build; the real API/SSE client was run against a live backend + PostgreSQL                                        |
| Clean install             | `requirements-dev.txt` installed into a fresh venv and the suite re-run (see below)                                                                    |

## What was NOT verified (sandbox had no credentials or access)

- **Real Groq calls**: routing JSON reliability of `llama-3.1-8b-instant`, tool calling, the vision model, and Whisper
  were never called live. Provider code is thin and constructed correctly, but treat first real runs as untested.
  Supervisor and tool loops fail safe (fallback to the text agent / error reported to the model), by design.
- **Edge TTS** (network blocked) and **sentence-transformers** embeddings (never installed/run): without the ML extras the app
  uses hash embeddings, which match keywords, not meaning.
- **Docker/compose** files were written and YAML-validated but never built or run.
- **The UI was never rendered in a real browser** (no visual or accessibility review beyond the semantic/ARIA structure tested in jsdom).
- No load, concurrency, or long-running tests.

## Deviations from the original spec

- **Tool Executor** is a service called by agents inside their node (visible in that agent's trace), not a separate graph node.
- **YOLO** is not implemented; image analysis and OCR use the vision LLM. **Gemini** and **Redis** are not integrated.
- **Whisper** runs via Groq's API (OpenAI-compatible), not a local model. Video **audio tracks are not transcribed**.
- Agents chosen together run **in parallel**, not as a dependent pipeline; the synthesizer fuses their outputs.
- Token streaming happens when exactly one agent answers; multi-agent answers arrive at the end (steps still stream).
- **Human approval** is asynchronous (the run finishes with a pending approval) rather than pausing/resuming the graph.
- Schema is created with `create_all`; there are no Alembic migrations yet. Model switching in Settings is server-wide.
- "RAG evaluation" measures retrieval only (hit-rate@k, MRR), not answer faithfulness. Monitoring is API/DB-based (no Prometheus).

## Layout

`backend/app/{api,agents,graph,services,tools,database,schemas,middleware,utils}`, `backend/tests`,
`frontend/src/{components,pages,services,hooks,context,test}`, `docker-compose.yml`.
=======

# Multi_model_omni_AI

> > > > > > > 168c0d5f2e4eb116ac925582dc39a0f75a70360d
