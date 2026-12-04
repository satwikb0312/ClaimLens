# ClaimLens — Verifiable AI Policy & Invoice Adjudication Engine

**ClaimLens** is an AI-powered multi-domain document adjudication platform built for **Homingo Hack Days (Track C1: The $15-an-Hour Expert)**. It automates line-by-line auditing of hospital bills, corporate expense claims, vendor contracts, and custom policy documents—delivering deterministic payout calculations, verbatim policy clause citations, human-in-the-loop overrides, and instant formal dispute cover letters.

---

## Key Features

- **Multi-Domain Audit Modes:** Supports **Healthcare**, **Corporate Expense**, **Vendor Contract**, and **Custom** adjudication rulebooks out of the box.
- **Multimodal Document Ingestion:** Extracts itemized charges and policy clauses from digital PDFs (`PyMuPDF` + `pdfplumber`), scanned images/receipts (`PNG`/`JPG` via Multimodal Vision), and live public policy URLs (`Olostep API` + `BeautifulSoup` fallback).
- **Grounded Clause-Level Proof:** Every approved, partial, or flagged line item includes a **View Policy Proof** drawer displaying an exact verbatim quote verified directly against the source rulebook text.
- **Deterministic Math & Chain-of-Thought Adjudication:** Uses structured Pydantic schemas (`schemas.py`) with step-by-step reasoning and programmatic clamping (`_finite_nonnegative`) so approved amounts never exceed billed totals and unsupported claims cannot be hallucinated.
- **Resilient Dual-Provider AI Pipeline:** Automatically routes inference through **Google Gemini** (`gemini-2.5-flash-lite` $\rightarrow$ `gemini-2.5-flash` $\rightarrow$ `gemini-2.0-flash`) with seamless fallback to **Groq** (`openai/gpt-oss-120b` for text & `qwen/qwen3.8-27b` for vision) on rate limits or transient API errors.
- **Human Adjudicator Overrides & Live Cover Letters:** Reviewers can override any line item's status or approved amount inline, immediately recalculating summary metrics and regenerating a formal reimbursement/dispute cover letter (`.txt` download or one-click copy).
- **Zero-Login Isolated Local Profiles:** Full Material 3 (Gothic Black) web interface with multi-profile `localStorage` isolation, pinned default rulebooks, and searchable audit history—requiring zero database setup or sign-in friction.

---

## AI Tools, Models & Libraries Used

| Layer | Technologies & Models |
| :--- | :--- |
| **Primary LLM & Vision** | Google GenAI SDK (`google-genai`) — `gemini-2.5-flash-lite`, `gemini-2.5-flash`, `gemini-2.0-flash` |
| **Fallback LLM & Vision** | Groq Cloud API — `openai/gpt-oss-120b` (structured JSON), `qwen/qwen3.8-27b` (multimodal vision) |
| **Web Policy Extraction** | Olostep Web Scraping API (`https://api.olostep.com/v1/scrapes`) + `httpx` & `BeautifulSoup4` |
| **Retrieval & Parsing** | `ChromaDB` (in-memory vector index), `PyMuPDF` (`fitz`), `pdfplumber` |
| **Backend Framework** | `FastAPI`, `Uvicorn`, `Pydantic v2`, `python-dotenv`, `python-multipart` |
| **Frontend UI** | Single-file HTML5 / CSS3 / Vanilla JS built with **Material Design 3** tokens & Material Symbols |

---

## Project Structure

```text
ClaimLens/
├── backend/
│   ├── main.py              # FastAPI endpoints (/audit, /extract-policy-file, /fetch-policy-url, /health)
│   ├── auditor.py           # Multimodal extraction, Gemini/Groq fallback pipeline & verbatim verification
│   ├── rag_engine.py        # Dual-engine PDF parser (PyMuPDF + pdfplumber) & ChromaDB rulebook index
│   ├── schemas.py           # Strict Pydantic structured output contracts
│   ├── letter_gen.py        # Formal dispute & reimbursement cover-letter generator
│   ├── eval_benchmark.py    # Automated multi-domain accuracy & latency evaluation suite
│   └── requirements.txt     # Python dependencies
├── frontend/
│   └── index.html           # Complete single-file Material 3 web workspace
├── LICENSE                  # MIT License
└── README.md
```

---

## Installation & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com/satwikb0312/ClaimLens.git
cd ClaimLens
```

### 2. Install Backend Dependencies
```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file inside `ClaimLens/backend/` with your API keys (at least one of `GEMINI_API_KEY` or `GROQ_API_KEY` is required):

```env
GEMINI_API_KEY=your_google_ai_studio_api_key
GROQ_API_KEY=your_groq_api_key
OLOSTEP_API_KEY=your_olostep_api_key
```

### 4. Start the FastAPI Backend
From inside `ClaimLens/backend/`:
```bash
python -m uvicorn main:app --reload --port 8000
```
Verify the server is live at `http://127.0.0.1:8000/health` (`{"status": "ok"}`).

### 5. Launch the Frontend
Open `ClaimLens/frontend/index.html` directly in your browser (or serve it via VS Code Live Server / `python -m http.server 5500` inside `frontend/`). The frontend automatically connects to `http://127.0.0.1:8000` when running locally.

---

## Evaluation & Benchmark (`eval_benchmark.py`)

ClaimLens includes a standalone evaluation suite (`backend/eval_benchmark.py`) testing **10 gold-standard line items across 4 batched domain audits** (Healthcare, Corporate Expense, Vendor Contract, and Custom rules) for status accuracy, exact payout math, and verbatim policy citation faithfulness.

Run the benchmark locally:
```bash
cd backend
python eval_benchmark.py
```

### Sample Benchmark Output
```text
Metric                                             Result
----------------------------------------------------------
Status Match %                               10/10 (100.0%)
Exact Payout Math Match %                    10/10 (100.0%)
Verbatim Citation Faithfulness %             10/10 (100.0%)
Average Latency in seconds                         1.42 s
Evaluated 10 line items in 4 batched audits.
```
*(Tip: Replace the sample latency above with your exact terminal output after running `python eval_benchmark.py`.)*

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
