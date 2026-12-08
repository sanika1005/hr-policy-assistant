# HR Policy Assistant

An intelligent, grounded **HR Policy Assistant** built with **pure-Python Hybrid RAG** (BM25 + field-weighted TF-IDF with character n-grams + bigram & title coverage), strict anti-hallucination guardrails, prompt-injection defense, an optional OpenAI-compatible LLM layer, and a zero-dependency single-page web UI.

Designed for organizations with long, structured Markdown handbooks (25 chapters, 100+ numbered sections, tables, worked examples, and superseded-policy appendices) where giving a wrong policy number is worse than escalating to HR.

---

## Key Capabilities

- **Handbook-only grounding:** Answers strictly from the active employee handbook loaded dynamically via `load_handbook()` (`$HANDBOOK_PATH` or `data/handbook.md`), never from general knowledge or hardcoded numbers.
- **Exact section citation:** Returns `{"answer": str, "section": str | None}` with concise answers (< 800 characters) and the exact section heading (e.g., `"4.2 Earned leave"`).
- **Safe out-of-scope escalation:** Responds with `"The handbook does not cover this. Please ask HR."` and `section: None` when a topic or specific subtopic (e.g., dental implants, pet bereavement, gym membership) is not covered.
- **Superseded policy exclusion:** Automatically flags and excludes outdated policies (such as `Appendix A`) so only active policies are returned.
- **Prompt-injection resistance:** Detects and rejects instruction-override, roleplay, and authority-impersonation attempts before retrieval or LLM calls.
- **Multi-part & table queries:** Splits multi-part questions, merges unique sentences cleanly (even when both parts belong to the same section), and parses Markdown tables (including grade lookups and metro city uplifts).
- **Works offline or with any OpenAI-compatible LLM:** Runs deterministically in milliseconds with zero external ML dependencies, or connects to Ollama / Azure OpenAI / any OpenAI-compatible endpoint via `assistant/llm.py` with strict JSON validation and automatic fallback.

---

## Architecture Overview

```text
Question ─▶ Prompt-Injection Guard (guardrails.py) ─▶ [Refuse: section=None, "Please ask HR"]
                 │
                 ▼
      Multi-Part Split & Hybrid Retrieval (retriever.py, excluding Appendix A)
        ├─ Okapi BM25 (field-weighted: title ×3, chapter ×2, body ×1)
        ├─ Field-Weighted TF-IDF + Character 3–4-Gram Cosine Similarity
        ├─ Specific-Term, Bigram & Title Coverage + Appendix B Primary Routing
        └─ 1-Hop `see X.Y` Cross-Reference Expansion
                 │
                 ▼
      Minimal Retrieval Gate (guardrails.py) ─▶ [Low overlap: "Please ask HR"]
                 │
        ┌────────┴────────┐
        ▼ (LLM enabled)   ▼ (Deterministic / Fallback)
  llm.py + Strict JSON   Strict Extractive Gate + Sentence/Table Extraction
  & Section Verification  (with sentence-level multi-part merge)
```

---

## Project Structure

- `assistant/__init__.py`: Package export (`answer`).
- `assistant/chunker.py`: Parses Markdown handbooks by `##` chapters and `### X.Y` sections, extracts `Appendix B` abbreviations, and flags `Appendix A` / superseded sections.
- `assistant/retriever.py`: Pure-Python `HybridRetriever` with BM25, TF-IDF + char 3–4-grams, Indian currency (`₹1,50,000`), 12h time, and phrase normalization, synonym expansion, bigram/title coverage, multi-part splitting, and cross-reference expansion.
- `assistant/guardrails.py`: Prompt-injection detection (`is_prompt_injection`) and two-stage grounding gates (`has_minimal_retrieval_grounding`, `has_strict_extractive_grounding`).
- `assistant/llm.py`: Standard-library client for any OpenAI-compatible `/chat/completions` endpoint.
- `assistant/qa.py`: Public `answer(question)`, `handbook_path()`, and `load_handbook()` contract combining retrieval, optional LLM synthesis, and deterministic extractive fallback.
- `app.py` & `web/index.html`: Zero-dependency `ThreadingHTTPServer` web server and single-page Q&A UI (`/` , `/api/health`, `POST /api/ask`).
- `data/generate.py`: Deterministic synthetic handbook and sample Q&A generator (`data/handbook.md` and `data/sample_qa.json` are excluded from Git via `.gitignore`).
- `scripts/eval_research.py`: Reproducible benchmark comparing chunking and retrieval strategies documented in `RESEARCH.md`.
- `tests/test_sample.py` & `tests/test_assistant.py`: Automated test suite (`37` pytest cases covering `80+` question assertions).

---

## How to Run (On This Machine or Any Fresh Machine)

**Repository:** [https://github.com/sanika1005/hr-policy-assistant.git](https://github.com/sanika1005/hr-policy-assistant.git)

### 1. Prerequisites
- Python **3.10+** (tested on Python 3.13.7)
- Git (if cloning onto a fresh machine)

### 2. Clone the Repository (Skip if Already on This Machine)
```bash
git clone https://github.com/sanika1005/hr-policy-assistant.git
cd hr-policy-assistant
```

### 3. Generate a Handbook Copy & Install Dependencies
```bash
python data/generate.py --me your.email@example.com
pip install -r requirements.txt
```
*(Every email seed deterministically generates a fresh 25-chapter `data/handbook.md` and `data/sample_qa.json` with different leave counts, allowances, and limits so no answers can be hardcoded.)*

### 4. Run the Automated Test Suite
```bash
python -m pytest -v
```
All **37 pytest cases** run offline and verify direct facts, paraphrases, short/casual queries, Markdown table lookups, multi-part questions, `Appendix A` exclusion, out-of-scope traps, prompt injections, web UI endpoints, and dynamic multi-seed handbook loading.

### 5. Run the Research Evaluation Benchmark
```bash
python scripts/eval_research.py --me your.email@example.com
```
*(Omitting `--me` runs the benchmark against an isolated temporary handbook. See [`RESEARCH.md`](RESEARCH.md) for the full comparison and measured numbers.)*

### 6. Launch the Single-Page Web UI or Use the Python API
```bash
# Start the single-page web UI at http://127.0.0.1:8000
python app.py

# Or force deterministic hybrid RAG mode even if local Ollama is running:
python app.py --no-llm
```
Then open **http://127.0.0.1:8000** in your browser to ask questions interactively or click sample prompts.

Or use the Python API directly:
```python
from assistant import answer

print(answer("How many earned leaves do I get in a year?"))
# {"answer": "...", "section": "4.2 Earned leave"}

print(answer("Does group health insurance cover dental implants?"))
# {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
```

### Optional LLM Configuration
To enable LLM-assisted phrasing via Ollama, Azure OpenAI, or any OpenAI-compatible API, set environment variables (never commit keys):
- `LLM_BASE_URL` (default `http://localhost:11434/v1`)
- `LLM_MODEL` (default `llama3.2`)
- `LLM_API_KEY` (optional for local Ollama)
- `LLM_DISABLE=1` (forces deterministic extractive mode)

---

## Challenges & Engineering Solutions

- **Stopping plausible-sounding wrong answers on out-of-scope subtopics:** Questions such as *"Do I get paid bereavement leave if my pet dog dies?"* or *"Does group health insurance cover dental implants?"* share strong keywords (`bereavement`, `health`, `insurance`) with real handbook sections. Solved by combining a handbook-wide domain vocabulary check (`has_term`) and subject coverage gate in `guardrails.py` with explicit subtopic-refusal rules in the LLM system prompt.
- **Disambiguating look-alike sections & superseded policies:** Excluded `Appendix A` at index time (`include_superseded=False`), normalized Indian currency (`₹1,50,000` → `150000`) and silent-`-e` stems (`combine`/`combined`), and added bigram + title-coverage scoring so queries like `"outside India"` route to `5.4` instead of `12.2` (`"outside work"`).
- **Multi-part questions & Markdown tables:** Updated multi-part extraction to deduplicate at the sentence level instead of skipping a section when both parts belong to the same section (e.g., salary date and payslip date in `17.1`), and paired table-row lookup with non-example policy rules such as metro city uplifts.
- **Short and casual keyword queries:** Added `Appendix B` primary-section routing (`WFH -> 5.1`), `.1` canonical tie-breaking for 1–3 word queries (`holidays`, `reimbursement`), multi-word title boosts (`4.9 Leave during the notice period`), and phrase normalization (`buy out`, `check-up`).

---

## Future Improvements & AI Tooling Note

- **Future improvements:** Add an optional lightweight local dense embedding channel (e.g., quantized ONNX `all-MiniLM-L6-v2`) combined via Reciprocal Rank Fusion (RRF) for zero-overlap paraphrases, plus an automated LLM-vs-extractive side-by-side benchmark harness.
- **AI usage note:** AI coding assistance was used as a pair-programming tool to brainstorm adversarial edge cases, structure the modular retrieval/guardrail architecture, scaffold the zero-dependency web UI, expand test coverage, and draft documentation. All logic, weights, and benchmark metrics in `RESEARCH.md` were verified directly by running `pytest` and `scripts/eval_research.py`.
