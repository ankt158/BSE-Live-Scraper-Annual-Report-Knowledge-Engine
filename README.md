# BSE Live Scraper & Annual Report Knowledge Engine

**Author:** Ankit Singh

Two modular Python web applications built strictly within the assignment constraints:

1. **Project 1 (`project1_bse_scraper`)**: Live BSE India Equity Top Gainers scraper powered by Playwright + BeautifulSoup and an interactive FastAPI web ledger.
2. **Project 2 (`project2_annual_report_qa`)**: Provider-agnostic Annual Report Knowledge Engine powered by local PyMuPDF (`fitz`) extraction, layout-aware financial table reconstruction, table-preserving chunking, official LLM SDKs (`google-genai`, `openai`, `anthropic`) with keyless free-tier fallback, and strict page/excerpt audit citations.

---

## Quick Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env
```

Edit `.env` to add your `GEMINI_API_KEY` (default) or another provider key. If you run the project **without any API key**, `AUTO_FREE_FALLBACK=true` automatically routes Project 2 through keyless free models (local Ollama → Pollinations keyless REST → offline local extractive fallback).

---

## Project 1: BSE India Live Data Scraper

### Running Project 1

```bash
uvicorn project1_bse_scraper.app:app --host 127.0.0.1 --port 8001 --reload
```

Open **http://127.0.0.1:8001** in your browser.
- **JSON API:** `GET /api/gainers` (pass `?refresh=true` to bypass the TTL cache)
- **Health Check:** `GET /health`

### Features & Engineering Highlights
- **Direct BSE DOM Scraping (No Wrapper Libraries):** Scrapes directly from `https://www.bseindia.com/markets/equity/EQReports/mktwatchR.html?filter=gainer*all$all$` using Playwright + BeautifulSoup (`lxml`) with zero third-party financial wrappers (`yfinance`, `bsescraper`, etc.).
- **Bot Evasion & CSP-Safe Hydration:** Launches Playwright full Chromium (`channel="chromium"`) with `--enable-automation` suppressed, `navigator.webdriver` masked, and `Accept-Language`/`Asia/Kolkata` context headers to avoid Akamai `403 Access Denied` blocks. Waits for Angular DOM hydration using CSP-safe Playwright Locators and HTML polling rather than `eval()`-based waits (which BSE's strict `'strict-dynamic'` CSP blocks).
- **Rich Field Extraction:** Parses dynamic table headers and extracts **Security Code / Symbol** (e.g., `543952 / NIITMTS`), full **Company Name** (resolved from cell `title` attributes, e.g., `NIIT Learning Systems Ltd`), **Current Price (LTP)**, and **Percentage Change**.
- **TTL Caching & Resilience:** Configurable in-memory cache (`BSE_CACHE_TTL_SECONDS`, default `60s`) with async lock deduplication and stale-if-error fallback (`data.stale`) if an upstream refresh fails.
- **Interactive Equity Ledger UI:**
  - **In-Place AJAX Refresh:** Updates table rows, session leader, peak gain, and IST timestamp without reloading the page.
  - **Client-Side Sorting:** Click any column header (`Security Code / Symbol`, `Company Name`, `LTP`, `Percentage Change`) for numeric/alphabetical asc/desc sorting.
  - **Search & Gain-Band Filters:** Instant keyword search (`/` shortcut) and percentage gain chips (`All`, `≥ 10%`, `5–10%`, `< 5%`).
  - **CSV Export:** One-click download of the currently filtered/sorted dataset (`bse_top_gainers.csv`).

### Project 1 Screenshot
![BSE India Live Top Gainers](docs/screenshots/project1_bse_gainers.png)

---

## Project 2: Provider-Agnostic Annual Report Knowledge Engine

### Running Project 2

```bash
uvicorn project2_annual_report_qa.app:app --host 127.0.0.1 --port 8002 --reload
```

Open **http://127.0.0.1:8002** in your browser.
- **Health Check:** `GET /health`

### Features & Engineering Highlights
- **Strict Local Extraction (PyMuPDF Only):** All PDFs are parsed 100% locally via `fitz` (`PyMuPDF`). Raw `.pdf` files are never uploaded to LLM file/document APIs—**the AI model interacts exclusively with locally extracted text/Markdown**.
- **Financial Table Integrity (Gridded + Borderless Tables):**
  - Runs `page.find_tables()` for bordered/gridded tables (ignoring 1-column decorative frames).
  - Applies a word-coordinate layout detector (`_extract_borderless_tables_from_words` via `page.get_text("words")`) to reconstruct horizontal-rule-only and borderless multi-column financial statements (Balance Sheet, Statement of Profit & Loss, Cash Flow) into aligned Markdown tables while guarding against multi-column prose/magazine pages.
  - Deduplicates overlapping text blocks (`_rect_overlap_ratio > 0.55`) and restores top-to-bottom reading order.
- **Table-Preserving Context Chunking:** `build_table_preserving_chunks` keeps every financial table intact as a single atomic chunk (never split across arbitrary token boundaries), attaches up to 2 preceding short title/unit captions, and tags every chunk with page number and inferred document section metadata.
- **Primary-Statement-Aware BM25 Retrieval:** Custom `BM25ChunkRetriever` normalizes Indian/international comma-formatted figures (`10,75,675` → `1075675`), prefers primary financial statements (`Consolidated Balance Sheet`, `Consolidated Statement of Profit and Loss`) over passing footnotes when financial metrics are queried, and caches the BM25 index per uploaded report.
- **Provider-Agnostic Architecture (`LLMProvider` ABC):**
  - Clean `LLMProvider` abstract base class in `project2_annual_report_qa/llm_provider.py` decouples `AnnualReportQAEngine` from specific SDKs (`google-genai`, `openai`, `anthropic`) and REST clients (`httpx`).
  - Switch providers via `.env` (`LLM_PROVIDER`, `LLM_MODEL`), `get_llm_provider(provider_override=..., model_override=...)`, or the web UI provider dropdown with zero core logic changes.
  - **Keyless Free Routing & Resilience:** Defaults to `gemini` (`gemini-3.5-flash-lite`) with automatic fallback across Gemini models on transient `429`/`503` errors, and automatic routing to `FreeFallbackProvider` (local Ollama → Pollinations keyless REST → offline `LocalExtractiveProvider`) when no API key is configured.
- **Strict Citation & Audit Trail Verification:**
  - Enforces JSON responses citing exact `page_number`, `section`, and verbatim `excerpt`.
  - `_verify_excerpt_in_chunks` checks verbatim containment (or high token overlap requiring **100% exact numeric figure match**) against retrieved chunks and rejects ungrounded citations.
  - Out-of-scope, missing, or ambiguous queries strictly return: `Information not found in the provided document`.
- **Interactive Analyst Workspace UI:**
  - Drag-and-drop PDF dropzone with file size preview, non-blocking async indexing (`asyncio.to_thread`), and page/table/chunk counters.
  - Clickable sample audit prompt chips and `Ctrl/Cmd + Enter` submission shortcut.
  - Formatted HTML table rendering for Markdown citation excerpts with **Raw Text / Table View** toggle and **Copy Excerpt** button.
  - Per-document `sessionStorage` Q&A history and distinct warning styling for unsupported (`Information not found...`) answers.

### Switching LLM Providers

Configure `.env` and restart the server (or choose a provider override in the UI):

```env
# Google Gemini (Default)
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_key

# OpenAI
LLM_PROVIDER=openai
OPENAI_API_KEY=your_openai_key

# Anthropic Claude
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your_anthropic_key

# Local Ollama (No API key required)
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2

# Free / Keyless Mode (Ollama -> Pollinations -> Local Extractive Fallback)
LLM_PROVIDER=free
```

Optionally override `LLM_MODEL` in `.env` for any provider (default Gemini model: `gemini-3.5-flash-lite`). Leaving all API keys blank with `AUTO_FREE_FALLBACK=true` lets anyone run Project 2 immediately without API keys.

---

### Project 2 Testing Screenshots (`AR_29285_RELIANCE_2025_2026_A_11007429_28052026133947.pdf`)

Tested end-to-end against Reliance Industries Limited's **187-page** Integrated Annual Report 2025–26 (`187` pages, `413` tables extracted, `1,379` chunks indexed locally with PyMuPDF):

1. **Local PyMuPDF Extraction & Indexing (187 Pages, 413 Tables, 1,379 Chunks)**
   ![Project 2 Reliance PDF Upload and Indexing](docs/screenshots/project2_reliance_upload.png)

2. **Consolidated Statement of Profit & Loss Query (Verified Page 140 Table Citation)**
   ![Project 2 Reliance P&L Revenue Citation](docs/screenshots/project2_reliance_pnl_qa.png)

3. **Consolidated Balance Sheet Query (Verified Page 139 Table Citation & Session History)**
   ![Project 2 Reliance Balance Sheet Citation](docs/screenshots/project2_reliance_bs_qa.png)

4. **Strict Refusal on Unmentioned Data (`Information not found in the provided document`)**
   ![Project 2 Strict Refusal](docs/screenshots/project2_reliance_not_found.png)

---

## Project Structure

```text
project-root/
├── .env.example
├── README.md
├── requirements.txt
├── docs/
│   └── screenshots/
│       ├── project1_bse_gainers.png
│       ├── project2_reliance_upload.png
│       ├── project2_reliance_pnl_qa.png
│       ├── project2_reliance_bs_qa.png
│       └── project2_reliance_not_found.png
├── project1_bse_scraper/
│   ├── __init__.py
│   ├── app.py              # FastAPI server & routes (/, /api/gainers, /health)
│   ├── scraper.py          # Playwright DOM scraper, CSP-safe wait, BS4 parser, TTL cache
│   └── templates/
│       └── index.html      # Interactive BSE ledger UI
└── project2_annual_report_qa/
    ├── __init__.py
    ├── app.py              # FastAPI server & routes (/, /upload, /ask, /health)
    ├── extractor.py        # Strict local PyMuPDF gridded + borderless table extractor
    ├── chunker.py          # Table-preserving chunker with page/section/caption metadata
    ├── llm_provider.py     # LLMProvider ABC + Gemini/OpenAI/Anthropic/Ollama/Free adapters
    ├── qa_engine.py        # BM25 retriever, grounded prompt, strict citation verifier
    └── templates/
        └── index.html      # Interactive Annual Report QA workspace UI
```
