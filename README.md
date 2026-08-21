# Huvo Northstar Agent

An enterprise-ready AI conversational sales assistant (**"Aanya"**) for real estate (**Northstar One, Sector 79, Gurugram**). The agent qualifies leads, answers project queries strictly from verified facts without hallucination, handles price and competitor objections, and collects site-visit booking details over text and voice-mode conversations.

---

## Table of Contents

1. [System Architecture](#1-system-architecture)
2. [Key Features](#2-key-features)
3. [Quick Start & Local Setup](#3-quick-start--local-setup)
4. [Project Structure](#4-project-structure)
5. [API Reference & Endpoints](#5-api-reference--endpoints)
6. [Environment Variables](#6-environment-variables)
7. [Voice & Speech Capabilities](#7-voice--speech-capabilities)
8. [Session Storage & State Management](#8-session-storage--state-management)
9. [Error Handling & Retry Resilience](#9-error-handling--retry-resilience)
10. [Testing Suite](#10-testing-suite)
11. [Assumptions & Design Constraints](#11-assumptions--design-constraints)
12. [Known Limitations](#12-known-limitations)
13. [Tools & Tech Stack](#13-tools--tech-stack)

---

## 1. System Architecture

```
                                  +------------------------------------------------+
                                  |            Client (Browser / API)              |
                                  | - Web UI: static/index.html                    |
                                  | - Headers: X-API-Key: <APP_API_KEY>           |
                                  +-----------------------+------------------------+
                                                          |
                                                          v
                                  +------------------------------------------------+
                                  |               FastAPI Application              |
                                  | - CORS Middleware (ALLOWED_ORIGINS)           |
                                  | - API Key Auth Dependency                      |
                                  | - IP Rate Limiter (SlowAPI / 20 req/min)       |
                                  +-----------------------+------------------------+
                                                          |
                     +------------------------------------+-----------------------------------+
                     |                                    |                                   |
                     v                                    v                                   v
             [GET /health]                 [POST /chat & /chat/voice]               [POST /end-session]
             Health probe                      Conversation Engine                   Analytics Extractor
                                                          |                                   |
                                                          v                                   v
                                           +-----------------------------+     +-----------------------------+
                                           |      Session Manager        |     |     Analytics Pipeline      |
                                           | - Redis (Primary)           |     | - Transcript extraction     |
                                           | - In-Memory Fallback        |     | - JSON schema validation    |
                                           | - Sliding TTL Refresh       |     | - Graceful failure flag     |
                                           +--------------+--------------+     +--------------+--------------+
                                                          |                                   |
                                                          v                                   v
                                           +-----------------------------+     +-----------------------------+
                                           |     Prompt & LLM Layer      |     |       OpenAI API / LLM      |
                                           | - Live IST Clock Injection  |     | - Chat Completion (GPT-4o)  |
                                           | - Facts & Anti-Hallucination|     | - Whisper Transcription     |
                                           | - Tenacity Exponential Retry|     | - TTS Audio Synthesis       |
                                           +-----------------------------+     +-----------------------------+
```

---

## 2. Key Features

- **Strict Grounding & Zero Hallucination**: Operates strictly within verified project facts (Northstar One, Sector 79 Gurugram; 2 BHK from ₹1.35 Cr, 3 BHK from ₹1.75 Cr). Any unverified details (RERA numbers, floor plans, discounts, possession dates) are acknowledged transparently without guessing and routed to human follow-up.
- **Multilingual & Hinglish Support**: Automatically detects the user's language (English, Hindi, or Hinglish) and adapts replies dynamically.
- **Single-Question Conversational Flow**: Asks at most one question per response to avoid overwhelming or interrogating the prospect.
- **Three-Stage Site-Visit Booking Protocol**: Collects prospect information sequentially: (1) Name $\rightarrow$ (2) Contact Number $\rightarrow$ (3) Preferred Date/Time. Ambiguous timestamps are clarified, and past or same-day dates are politely redirected to future slots.
- **Non-Commitment Language**: Strictly notes requests rather than falsely claiming calendar confirmations, since no live booking engine is integrated.
- **Voice In & Voice Out (Simulated & Synthesized)**:
  - **Voice Input (`POST /chat/voice`)**: Upload audio files (`.wav`, `.webm`, `.mp3`) for Whisper transcription and conversational processing.
  - **Voice Mode Formatting**: Adapts prompt output into spoken-style prose without markdown, bullet points, asterisks, or emojis, spelling numbers out in spoken vernacular.
  - **Optional TTS Synthesis**: Optionally returns base64-encoded MP3 audio generated via OpenAI TTS.
- **Resilient State Management**: Backed by Redis with 24-hour sliding TTLs and an automatic in-memory fallback with background cleanup sweeps.
- **Post-Call Structured Analytics**: Extracts lead qualification score, configuration interest, budget, timeline, objections, and next steps into structured JSON with fallback detection.

---

## 3. Quick Start & Local Setup

### Prerequisites

- **Python 3.10+** (Tested on Python 3.12)
- **OpenAI API Key** (or compatible endpoint)
- *(Optional)* **Redis Server** (if running Redis locally; defaults to in-memory fallback if unreachable)

### Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd huvo-northstar-agent

# 2. Create and activate a virtual environment
# Windows (PowerShell / CMD):
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux:
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
# Windows:
copy .env.example .env
# macOS / Linux:
cp .env.example .env
```

### Configure Credentials

Open `.env` and set your keys:

```ini
LLM_API_KEY=sk-proj-...your-openai-key...
APP_API_KEY=your-secure-app-secret-key
```

> [!IMPORTANT]
> The server will fail fast at startup if `LLM_API_KEY` or `APP_API_KEY` is missing or empty.

### Run the Application

```bash
# Start FastAPI with live reload
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### Accessing the Interfaces

- **Web Chat UI**: Open [http://127.0.0.1:8000/static/index.html](http://127.0.0.1:8000/static/index.html) in your browser.
  - Enter your `APP_API_KEY` into the API Key input at the top right (saved in browser `localStorage`).
- **Interactive Swagger Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Health Probe**: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

---

## 4. Project Structure

```
huvo-northstar-agent/
├── app/
│   ├── __init__.py
│   ├── analytics.py             # LLM post-session analytics extractor with retry layers
│   ├── config.py                # Settings dataclass & fail-fast env validation
│   ├── conversation_state.py    # Redis store + in-memory fallback & lifespan sweeper
│   ├── llm_service.py           # LLM client, prompt builder, Whisper STT, and TTS synthesis
│   ├── main.py                  # FastAPI application, routing, auth & rate limiting
│   ├── models.py                # Pydantic request and response schemas
│   ├── prompt.py                # System prompt, fact sheet, objection rules, mode templates
│   └── session_serialization.py # JSON serializer/deserializer preserving ISO timestamps
├── static/
│   └── index.html               # Clean, responsive single-page chat & voice test UI
├── tests/
│   ├── conftest.py              # Test fixtures, mock configurations & test clients
│   ├── test_backend_logic.py    # Routing, session closure, auth, and state isolation
│   ├── test_cases.py            # Live LLM behavioral evaluations (opt-in)
│   ├── test_chat_voice.py       # Audio upload, Whisper mocking, error response checks
│   ├── test_conversation_state.py # Serialization roundtrips, TTLs, and cleanup sweeps
│   ├── test_retry_behavior.py   # Tenacity backoff, transient recovery, and non-retry paths
│   └── test_voice_synthesis.py  # TTS gating, text fallback on audio failure, payload checks
├── .env.example                 # Example configuration template
├── pytest.ini                   # Pytest configuration
├── requirements.txt             # Python project dependencies
└── README.md                    # Project documentation
```

---

## 5. API Reference & Endpoints

All endpoints except `/health` and `/static/*` require the `X-API-Key` HTTP header.

### Summary Table

| Method | Endpoint | Auth Required | Description |
|---|---|:---:|---|
| `GET` | `/health` | No | Basic service liveness health check |
| `POST` | `/chat` | **Yes** | Send a text turn; receives agent response (and optional audio) |
| `POST` | `/chat/voice` | **Yes** | Upload an audio file; transcribes and returns reply + transcript |
| `POST` | `/end-session` | **Yes** | Closes conversation session & returns extracted lead analytics |

---

### 1. Health Check

```http
GET /health
```

**Response (200 OK):**
```json
{
  "status": "ok"
}
```

---

### 2. Text Conversation (`POST /chat`)

```http
POST /chat
X-API-Key: your_app_api_key_here
Content-Type: application/json

{
  "session_id": "session-101",
  "message": "Hi, what is the starting price for a 2 BHK?",
  "mode": "chat"
}
```

**Response (200 OK):**
```json
{
  "reply": "Hello! In Project Northstar One (Sector 79, Gurugram), our 2 BHK residences start from ₹1.35 crore onwards. Are you looking for a home for your family or as an investment?",
  "session_id": "session-101",
  "audio_base64": null,
  "audio_format": null
}
```

---

### 3. Voice Input (`POST /chat/voice`)

Accepts `multipart/form-data` with an audio clip (up to 25 MB).

```bash
curl -X POST http://127.0.0.1:8000/chat/voice \
  -H "X-API-Key: your_app_api_key_here" \
  -F "session_id=session-102" \
  -F "mode=voice" \
  -F "audio=@recording.wav;type=audio/wav"
```

**Response (200 OK):**
```json
{
  "transcription": "What is the price for a 3 BHK in Northstar One?",
  "reply": "Our three BHK homes start from one crore seventy-five lakh. Would you like to explore this configuration?",
  "session_id": "session-102",
  "audio_base64": "UklGRi...",
  "audio_format": "mp3"
}
```

---

### 4. End Session & Analytics (`POST /end-session`)

```http
POST /end-session
X-API-Key: your_app_api_key_here
Content-Type: application/json

{
  "session_id": "session-101"
}
```

**Response (200 OK):**
```json
{
  "lead_quality": "hot",
  "lead_score": 85,
  "customer_profile": {
    "name": "Vikram Malhotra",
    "contact_number": "9876543210",
    "preferred_configuration": "2 BHK",
    "budget_range": "Around 1.4 Cr",
    "timeline": "Immediate (within 2 months)"
  },
  "site_visit": {
    "requested": true,
    "preferred_date": "Tomorrow",
    "preferred_time": "3:00 PM",
    "status": "requested"
  },
  "objections_raised": [
    "Asked about payment plans and discounts"
  ],
  "conversation_summary": "Prospect Vikram inquired regarding 2 BHK pricing at Northstar One. Budget aligns well with starting rates. Scheduled a site-visit request for tomorrow at 3:00 PM.",
  "recommended_next_action": "Sales team to call and confirm the visit slot; provide brochure and floor plan details in person.",
  "extraction_failed": false
}
```

> [!NOTE]
> Once a session is closed with `/end-session`, any subsequent `/chat` or `/chat/voice` calls to the same `session_id` return `409 Conflict`.

---

## 6. Environment Variables

| Variable | Type | Default | Required | Description |
|---|:---:|:---:|:---:|---|
| `LLM_API_KEY` | String | *None* | **Yes** | OpenAI API key for completions, Whisper, and TTS |
| `LLM_MODEL` | String | `gpt-4o-mini` | No | Chat completion model identifier |
| `APP_API_KEY` | String | *None* | **Yes** | Secret key for HTTP `X-API-Key` authentication |
| `TRANSCRIPTION_MODEL` | String | `whisper-1` | No | Hosted Whisper model for audio transcription |
| `ENABLE_VOICE_SYNTHESIS` | Boolean | `false` | No | Set `true` to enable TTS MP3 audio responses |
| `TTS_MODEL` | String | `tts-1` | No | OpenAI Text-to-Speech model |
| `TTS_VOICE` | String | `alloy` | No | Voice profile (`alloy`, `echo`, `fable`, `onyx`, `nova`, `shimmer`) |
| `REDIS_URL` | String | `redis://localhost:6379/0` | No | Redis connection URI (falls back to memory if unreachable) |
| `SESSION_TTL_SECONDS` | Integer | `86400` (24h) | No | Conversation session expiration TTL |
| `SESSION_CLEANUP_INTERVAL_SECONDS` | Integer | `300` (5m) | No | Sweeper interval for in-memory session cleanup |
| `ALLOWED_ORIGINS` | String | `http://localhost:8000` | No | Comma-separated list of allowed CORS origins |
| `RATE_LIMIT_PER_MINUTE` | Integer | `20` | No | Max requests per minute per IP address across endpoints |

---

## 7. Voice & Speech Capabilities

### 1. Dual Voice Mode Support
- **Simulated Voice Mode (`mode="voice"`)**: The system prompt switches formatting rules:
  - Strips markdown, emojis, headings, and asterisks.
  - Generates short, conversational sentences suited for speech.
  - Spells out monetary figures phonetically (e.g., *"one crore thirty-five lakh"*).
- **Text-to-Speech Synthesis (`ENABLE_VOICE_SYNTHESIS=true`)**:
  - Automatically synthesizes voice-mode responses into MP3 audio.
  - Base64-encoded audio is returned in `audio_base64` alongside the reply text.
  - If synthesis fails due to rate limits or API issues, the endpoint falls back gracefully to text without failing the user's turn.

### 2. Whisper Audio Transcription
- The `/chat/voice` endpoint receives user audio recordings, streams them to OpenAI Whisper (`whisper-1`), and passes the transcribed text directly into the conversation history.
- The returned response includes the recognized `transcription` to give the client full visibility of what was processed.

---

## 8. Session Storage & State Management

```
             +-------------------------------------------------------------+
             |                 Conversation Store Initializer              |
             +------------------------------+------------------------------+
                                            |
                         Is REDIS_URL reachable at startup?
                                            |
                       +--------------------+--------------------+
                       | YES                                     | NO (Warning Logged)
                       v                                         v
         +----------------------------+            +----------------------------+
         |     Redis Session Store    |            |   In-Memory Session Store  |
         | - Key: session:<id>        |            | - Local Python dictionary  |
         | - Sliding 24h TTL refresh  |            | - Background lifespan task |
         | - Distributed / Multi-pod  |            | - Sweeps expired instances |
         +----------------------------+            +----------------------------+
```

1. **Redis Store (Production)**:
   - Sessions are JSON-serialized and stored with key pattern `session:<session_id>`.
   - Every write operation refreshes the key's TTL (`SESSION_TTL_SECONDS`), ensuring active conversations never drop out mid-chat.
2. **In-Memory Fallback (Local Dev / Offline)**:
   - If Redis is unavailable, the application logs a warning and stores sessions in a local dictionary.
   - An asynchronous lifespan task sweeps sessions older than the TTL every 5 minutes.
3. **Session Closure**:
   - Marking a session as closed sets `is_closed: True` and records an `ended_at` timestamp. Closed sessions cannot accept new messages.

---

## 9. Error Handling & Retry Resilience

All outbound LLM integrations are wrapped with exponential backoff retries via [Tenacity](https://github.com/jd/tenacity):

- **Chat Reply Generation (`llm_service.get_agent_reply`)**: Retries transient failures (HTTP 429, 500, 502, 503, timeouts) up to 3 times before degrading to a fallback customer support message.
- **Audio Transcription (`llm_service.transcribe_audio`)**: Retries transient network glitches up to 3 times before returning an HTTP 502.
- **Audio Synthesis (`llm_service.synthesize_speech`)**: Retries up to 3 times; if unresolvable, returns `None` so the text response still delivers uninterrupted.
- **Structured Analytics (`analytics.extract_analytics`)**: Employs a two-tier retry strategy:
  1. *Inner Tier*: Retries API transient connectivity errors (up to 2 times).
  2. *Outer Tier*: Retries JSON schema decoding/validation errors with schema reinforcement prompts (up to 2 iterations).
  3. Total worst-case API attempts are capped at 4. If all fail, returns a graceful fallback with `extraction_failed: true`.
- **Non-Retryable Errors**: Authentication errors (HTTP 401) and invalid requests (HTTP 400) fail fast immediately without wasteful retries.

---

## 10. Testing Suite

The project includes automated test coverage split across specific functional layers.

### Run Unit & Integration Tests

```bash
# Run all automated tests (no live API calls required)
pytest -v
```

### Test File Breakdown

| Test File | Focus Area | Notes |
|---|---|---|
| [`tests/test_backend_logic.py`](file:///d:/Job%20tak/Huvo%20AI%20Task/huvo-northstar-agent/tests/test_backend_logic.py) | Routing, session state, 401 auth, 409 closed sessions, mode switching | Fully mocked |
| [`tests/test_chat_voice.py`](file:///d:/Job%20tak/Huvo%20AI%20Task/huvo-northstar-agent/tests/test_chat_voice.py) | Audio file uploads, Whisper handling, 400 empty files, 502 failures | Fully mocked |
| [`tests/test_voice_synthesis.py`](file:///d:/Job%20tak/Huvo%20AI%20Task/huvo-northstar-agent/tests/test_voice_synthesis.py) | TTS flag gating, text fallback on audio failure, base64 MP3 generation | Fully mocked |
| [`tests/test_conversation_state.py`](file:///d:/Job%20tak/Huvo%20AI%20Task/huvo-northstar-agent/tests/test_conversation_state.py) | Datetime JSON serialization, Redis key TTLs (via `fakeredis`), in-memory sweeps | Fully mocked |
| [`tests/test_retry_behavior.py`](file:///d:/Job%20tak/Huvo%20AI%20Task/huvo-northstar-agent/tests/test_retry_behavior.py) | Tenacity retry/backoff, transient recovery, non-retryable 401s, analytics caps | Fully mocked |
| [`tests/test_cases.py`](file:///d:/Job%20tak/Huvo%20AI%20Task/huvo-northstar-agent/tests/test_cases.py) | Behavioral evaluation: pricing accuracy, Hinglish tone, anti-hallucination, booking flow | **Requires live LLM** (Skipped by default) |

### Running Live LLM Evaluation Scenarios

To execute the 14 live conversational prompt test scenarios against the OpenAI API:

```bash
# Set your API key and enable live tests
RUN_LIVE_LLM_TESTS=1 pytest tests/test_cases.py -v
```

---

## 11. Assumptions & Design Constraints

- **Simulated Voice Channel**: "Voice mode" enforces natural spoken phrasing without visual markup. When `ENABLE_VOICE_SYNTHESIS` is enabled, audio synthesis is layered on top.
- **Session-Scoped State**: Conversations are stored in Redis or memory with sliding TTLs; there is no permanent relational database or historical message migration pipeline.
- **Site Visit Protocol**: Site visits are conversational requests collected and recorded into analytics. The agent explicitly states that slots are subject to human confirmation rather than live calendar commitments.
- **Timezone**: The current time context injected into prompts is fixed to Indian Standard Time (`Asia/Kolkata`), reflecting the Gurugram project location.
- **Frontend Key Storage**: The web UI saves the `X-API-Key` in browser `localStorage` for testing convenience.

---

## 12. Known Limitations

- **Single Shared Secret**: Authentication uses a global `APP_API_KEY` rather than multi-tenant user accounts or OAuth tokens.
- **In-Memory Rate Limiting**: Rate limits are enforced per-worker using SlowAPI. In a multi-worker setup, rate limits are not synchronized across processes.
- **LLM-Driven Analytics**: Analytics extraction depends on model comprehension. Schema parse failures return `extraction_failed: true` rather than synthetic approximations.

---

## 13. Tools & Tech Stack

- **Core Framework**: [FastAPI](https://fastapi.tiangolo.com/) (Python 3.12)
- **Web Server**: [Uvicorn](https://www.uvicorn.org/)
- **LLM & Speech**: [OpenAI Python SDK](https://github.com/openai/openai-python) (`gpt-4o-mini`, `whisper-1`, `tts-1`)
- **State Storage**: [Redis](https://redis.io/) & [fakeredis](https://github.com/cunla/fakeredis-py)
- **Retry Resilience**: [Tenacity](https://github.com/jd/tenacity)
- **Rate Limiting**: [SlowAPI](https://github.com/laurents/slowapi)
- **Frontend**: Vanilla HTML5, Modern CSS Glassmorphism, Web Audio API / MediaRecorder