# ReForge

**Live Demo:** https://reforge-taupe.vercel.app · **Repository:** https://github.com/Jyotirmoy-006/ReForge

ReForge is a local prototype for factory disruption recovery and human-in-the-loop schedule approval. When a machine breakdown or rush order disrupts a 5-day shop-floor schedule, ReForge generates candidate recovery schedules, validates every candidate with a deterministic code checker, compares trade-offs, and lets a human operator preview and approve a plan before committing it to the active schedule.

## Problem

Shop-floor disruptions (machine breakdowns and rush orders) invalidate active production schedules. Manually re-sequencing operations across machines, workers, material stock, and overtime limits is error-prone, while unconstrained LLM outputs cannot be trusted to satisfy hard scheduling constraints. ReForge separates candidate search from deterministic scheduling, constraint checking, and human approval.

## Features

- **Baseline Scheduling & Disruption Recovery**: Schedules 10 synthetic orders (26 operations) across 4 machines, 6 workers, and 3 materials over a 5-day horizon (`0..7199` minutes; regular hours `08:00-16:00`, overtime `16:00-20:00`).
- **Hybrid Multi-Agent Search**:
  - Deterministic grid of `RepairDirective` strategies: 12 strategies for machine breakdowns (`GRID-01`..`GRID-12`) and 24 strategies for rush orders (`GRID-01`..`GRID-24`).
  - Deterministic rule-based agents (`Delivery`, `Stability`, `Cost`) running in an independent pass (`RULE:<agent>`).
  - Optional LLM agents (`Delivery`, `Stability`, `Cost`) running in isolation from rule-pass plans (`LLM:<agent>`) with hard HTTP call caps (`MAX_HTTP_CALLS = 15`), fallback handling (`HYBRID`, `MIXED`, `RULE_BASED_FALLBACK`), and deterministic transcript replay (`REPLAY`).
- **Pareto Filtering & 20-Seed Random Baseline**: Filters accepted plans on `(unscheduled_ops, late_orders, late_penalty, overtime_cost, changed_assignments)` and compares `RULE`, `LLM`, and `COMBINED` groups against 20-seed random baselines (`seeds 0-19`).
- **Incident Intake (Machine Breakdowns Only)**: Optional single-call LLM parser (`POST /api/parse-incident`, 1000-character message limit) for English, Hindi, or Hinglish shop-floor messages with verbatim evidence quotes, deterministic validation, and an editable draft form requiring explicit user confirmation.
- **Interactive Dashboard & Approval Safety**: Gantt schedule viewer with committed downtime, before/after metric deltas, state-versioned approval (`HTTP 409` on stale or duplicate approvals), and baseline reset.

## Architecture

```
Disruption Event (Preset / Custom / Confirmed Intake Draft)
   │
   ├─► Deterministic Grid (12 breakdown / 24 rush-order strategies) ─► Code Scheduler + Code Checker
   │
   ├─► Rule Agents (Delivery, Stability, Cost; 0 LLM calls) ─► Code Scheduler + Code Checker
   │
   └─► LLM Agents (Delivery, Stability, Cost; isolated) ────► Code Scheduler + Code Checker
                                                                       │
                                                                       ▼
                                                        Combined Pareto Filter
                                                                       │
                                                                       ▼
                                                        Coordinator Pick + Code-Computed Comparison
                                                                       │
                                                                       ▼
                                                        Human Preview & Approval (POST /api/approve)
```

- **Where the LLM IS used**:
  - Proposing `RepairDirective` JSON objects and critiques in `LIVE`/`HYBRID` agent turns.
  - Selecting a `recommended_plan_id` from the combined final Pareto set in the Coordinator step (its explanation shown in the UI/CLI is computed purely in code).
  - Parsing a natural-language machine-breakdown message into an editable draft (`POST /api/parse-incident`, at most 1 HTTP call, no retry).
- **Where the LLM is NOT used**:
  - Operation placement, machine/worker/material allocation, and overtime calculation (`scheduler.py`, `repair.py`).
  - Hard constraint checking (`checker.py`) and metric calculation (`metrics.py`).
  - Pareto filtering, random baselines, code-computed coordinator comparisons, and `RULE_BASED` / `REPLAY` modes.
  - Approval commitment and downtime tracking (`api.py`).

## Project Structure

```text
Reforge/
├─ .env.example                 # Template for optional LLM configuration
├─ .gitignore
├─ README.md
├─ tools/
│  └─ prepush_check.ps1         # Pre-push secret & artifact check script
├─ backend/
│  ├─ pyproject.toml
│  ├─ data/
│  │  ├─ factory.json           # Synthetic 4-machine, 6-worker, 10-order factory
│  │  ├─ intake_dev.json        # 10 labelled intake dev cases
│  │  └─ events/                # Preset scenarios S1.json .. S4.json
│  ├─ reforge/
│  │  ├─ models.py              # Pydantic domain models and horizon constants
│  │  ├─ loader.py              # JSON loaders
│  │  ├─ scheduler.py           # Deterministic slot-search scheduler
│  │  ├─ metrics.py             # Lateness, overtime, and utilisation metrics
│  │  ├─ checker.py             # Hard constraint checker
│  │  ├─ recover.py             # Baseline recovery comparison helpers
│  │  ├─ repair.py              # RecoveryContext, RepairDirective, grid, Pareto filter
│  │  ├─ llm.py                 # Standard-library HTTP client (Gemini / OpenAI-compatible)
│  │  ├─ agents.py              # Rule/LLM/Hybrid orchestration, replay, CLI
│  │  ├─ intake.py              # Single-call breakdown intake parser & validator
│  │  ├─ api.py                 # FastAPI backend & session state
│  │  └─ cli.py                 # Baseline CLI runner
│  ├─ scripts/
│  │  ├─ eval_intake.py         # Explicit live intake evaluator
│  │  ├─ make_bundle.py         # Audit bundle generator
│  │  └─ stress.py              # Synthetic stress check script
│  └─ tests/                    # Pytest test suite (fake transports; no live LLM calls)
└─ frontend/
   ├─ index.html
   ├─ package.json
   ├─ vite.config.js            # Proxies /api to http://127.0.0.1:8000
   ├─ public/favicon.svg
   └─ src/
      ├─ main.jsx
      ├─ index.css
      └─ App.jsx                # Dashboard UI
```

## Windows Setup & Running

### Prerequisites

- **Python**: `>= 3.11` (per `backend/pyproject.toml`)
- **Node.js**: `^20.19.0 || >=22.12.0` (required by installed Vite `8.x` per `frontend/node_modules/vite/package.json` `engines.node`)

### 1. Environment Configuration (Optional for Rule Mode; Required for Live LLM / Intake)

Copy `.env.example` to `.env` in the repo root (or `backend/.env`) and fill in your credentials:

```powershell
Copy-Item .env.example .env
```

`.env` variables:
- `LLM_PROVIDER`: `gemini` or `openai_compatible`
- `LLM_API_KEY`: your provider API key
- `LLM_MODEL`: model ID (required when `LLM_API_KEY` is set)
- `LLM_BASE_URL`: optional custom endpoint base URL

### 2. Backend Setup & Run (PowerShell)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m uvicorn reforge.api:app --host 127.0.0.1 --port 8000
```

CLI usage (from `backend/`):

```powershell
.\.venv\Scripts\python.exe -m reforge.agents --scenario data/events/S1.json --mode rule
.\.venv\Scripts\python.exe -m reforge.agents --scenario data/events/S1.json --mode replay
```

### 3. Frontend Setup & Run (PowerShell)

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173/` in your browser.

## Tests & Checks

All automated tests use deterministic fake transports and make no live LLM calls:

```powershell
# Backend tests
cd backend
.\.venv\Scripts\python.exe -m pytest -q

# Frontend build & lint
cd ..\frontend
npm run build
npm run lint
```

## Security Notes

- **Local prototype only**: There is no authentication, authorization, or rate limiting. Do **not** expose the backend or frontend publicly.
- **CORS**: Restricted to `http://127.0.0.1:5173` and `http://localhost:5173` with `allow_credentials=False`.
- **Data sent to LLM provider**: When `Live LLM` mode or `Parse Incident` is triggered, factory schedules/order metadata and user-typed incident messages are sent to the configured LLM provider.
- **Secrets**: Never commit `.env` files or API keys. `LLM_API_KEY` values from `os.environ` and `.env` are redacted in `api.py` HTTP 500 server logs and HTTP 400 error responses (as well as `llm.py` HTTP error messages and `intake.py` error responses), and unexpected server failures return a generic HTTP 500 message.

## Limitations

- Uses synthetic data for one small 4-machine, 6-worker factory (`backend/data/factory.json`).
- No ERP, MES, or real machine/PLC integration (not built).
- The constraint checker validates only the coded rules in `checker.py` and `repair.py`.
- LLM-generated directives, coordinator choices, and incident intake drafts can be wrong or incomplete; every schedule is checked in code and requires human review and approval.
- Persistent database storage, multi-user sessions, and automated rush-order intake parsing are not built.

**Live Demo:** https://reforge-taupe.vercel.app · **Repository:** https://github.com/Jyotirmoy-006/ReForge
