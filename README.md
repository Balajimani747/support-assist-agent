# Support Assist Agent

Customer-chat AI proof of concept for a fictional utility company (mock data only).

- **Hybrid-RAG chat**: ChromaDB vector search + keyword search, answers show which policies they came from
- **Live sentiment and emotion** for every customer message, with an agent alert
- **LLM-based guardrails**: the model classifies every message (prompt injection, model probing, harmful requests, abuse, safety emergencies, handover) and reviews every answer
- **Post-call summary**: summary, intent, next best action
- **Two front ends, one core**: a Streamlit demo and a FastAPI service

Stack: Python 3.11, Groq (Qwen or Llama), Hugging Face sentence-transformers, ChromaDB, LangSmith, Streamlit, FastAPI, uv, mise.

## 1. Run it

Install [mise](https://mise.jdx.dev) (Windows: `winget install jdx.mise`, macOS: `brew install mise`), then:

```bash
mise install            # installs Python 3.11 and uv
mise run setup          # creates .venv and installs everything
cp .env.example .env    # Windows: copy .env.example .env
```

`.env` is not included in the project because it holds your secrets. You create it from `.env.example`, which is the line above.
Open `.env` and set `GROQ_API_KEY`. Then pick one:

```bash
mise run ui             # Streamlit demo  -> http://localhost:8501
mise run api            # FastAPI service -> http://localhost:8080/docs
```

The first start downloads a ~90 MB embedding model. Without an API key the app still runs using a simple fallback.

**No mise?** Install [uv](https://docs.astral.sh/uv/) (Windows: `winget install astral-sh.uv`) and use:
`uv sync`, `uv run streamlit run app.py`, `uv run uvicorn support_assist.api.main:create_app --factory --port 8080`.

## 2. Folder layout

```
config/                 <- the files you edit (no code changes needed)
  prompts.yaml            chatbot, guardrail, sentiment, summary and simulated-customer prompts
  guardrails.yaml         guardrail categories (what the LLM looks for) and the reply for each
  scenarios.yaml          preset questions and demo customers
  knowledge_base.json     sample documents
src/support_assist/
  ui/                     Streamlit screens
  api/                    FastAPI routes and schemas
  services/               chat, sentiment, summary, simulated customer
  knowledge/              ChromaDB, keyword search, hybrid retrieval, ingestion
  guardrails.py  llm.py  prompts.py  observability.py  settings.py  container.py  cli.py
app.py                  Streamlit entry point
tests/                  offline tests
```

## 3. API

Stateless: send the conversation history with each call. Interactive docs: `/docs`.

| Method and path | Purpose |
|---|---|
| `POST /v1/chat` | One customer turn: answer, sources, guardrail, handover flag, sentiment, latency |
| `POST /v1/sentiment` | Sentiment and emotion for a text |
| `POST /v1/summary` | Post-call summary from a transcript |
| `POST /v1/knowledge/search` | Hybrid search only (no LLM) |
| `GET/POST /v1/knowledge/documents`, `DELETE /v1/knowledge/documents/{id}` | List, add or update, delete documents |
| `GET /v1/scenarios`, `POST /v1/simulate/customer-message` | Demo scenarios and the LLM-driven simulated customer |
| `GET /health`, `GET /ready` | Liveness and readiness probes |

```bash
curl -X POST http://localhost:8080/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the policy for a late payment?", "history": []}'
```

Set `API_KEY` in `.env` to require an `X-API-Key` header on all `/v1` calls.

## 4. Guardrails (LLM-based)

No regex rules. For every message the flow is:

1. **Mask secrets**: card numbers (Luhn-checked) and passwords are masked before any model sees the text. This one step is deterministic on purpose.
2. **LLM classifier**: reads the message and picks one category from `config/guardrails.yaml` (or `safe`). It judges meaning, so typos ("boomb"), slang and other languages are handled. It runs in parallel with retrieval and sentiment, so it adds little latency.
3. **Action**: each category has its own reply (`respond`) or an empathetic tone (`deescalate`), and can flag a human handover.
4. **Prompt guardrails**: the answering model is also constrained by `guardrails.instructions` in `config/prompts.yaml`.
5. **LLM output review**: a reviewer checks each drafted answer for prompt leaks, model disclosure, unsafe content, bad tone, sensitive data and unsupported claims, and replaces it if needed.

**If a guardrail model call fails**, the bot fails safe and answers using the knowledge text only, never free-form LLM output.

Add a guardrail by adding a category (description, examples, reply) to `guardrails.yaml`. To make it faster, set `GUARDRAIL_MODEL` to a smaller Groq model.

## 5. LangSmith tracing

Set these in `.env` (key from smith.langchain.com):

```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_key
LANGSMITH_PROJECT=support-assist-agent
```

Each chat turn then shows up as one trace with nested spans: `chat_turn` > `guardrail_classify`, `hybrid_retrieval`, `sentiment`, the LLM calls, and `guardrail_output_review`. Only masked text is traced. To send no message content at all, also set `LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true`. The sidebar and `/ready` show whether tracing is on.

## 6. ChromaDB and your own documents

Set `CHROMA_MODE` in `.env`:

| Mode | Use it for | Extra settings |
|---|---|---|
| `memory` | quick demos (default) | none |
| `persistent` | one machine, data kept on disk | `CHROMA_PATH` |
| `http` | a real Chroma server shared by the UI and API | `CHROMA_HOST`, `CHROMA_PORT`, `CHROMA_SSL`, `CHROMA_TOKEN` |

Load documents (`.json`, `.md`, `.txt`, or a whole folder; long text is split into chunks):

```bash
mise run ingest                       # sample documents from config/
uv run support-assist ingest ./my-docs           # your own folder
uv run support-assist ingest ./my-docs --reset   # replace everything
```

Try a local Chroma server: run `mise run chroma` in one terminal, set `CHROMA_MODE=http`, start the app in another.
If you change `EMBEDDING_MODEL`, use a new `CHROMA_COLLECTION` (the app stops with a clear message otherwise).

## 7. Docker

```bash
docker compose up --build     # Chroma server + API (8080) + Streamlit (8501)
```

The image is large because of PyTorch. The Docker files were written but not run in the authoring environment.

## 8. Tests

```bash
mise run test          # ~100 offline tests
mise run lint
mise run live-check    # real Groq model + real embeddings, needs GROQ_API_KEY and internet
```

## Known limits

- LLM guardrails add a model call per message and can occasionally misjudge. Tune the categories and examples, watch the traces, and keep the output review on.
- The keyword index is rebuilt in memory (fine for thousands of documents, not millions).
- No authentication beyond the optional API key, no rate limiting, and LangSmith is optional.
