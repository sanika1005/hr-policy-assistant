# Research Note: HR Policy Assistant

**Repository:** [https://github.com/sanika1005/hr-policy-assistant.git](https://github.com/sanika1005/hr-policy-assistant.git)

## Summary

This research note explains the design choices, retrieval experiments, and anti-hallucination guardrails behind the **HR Policy Assistant**—a pure-Python Hybrid RAG system (with optional OpenAI-compatible LLM support) that answers employee policy questions strictly from a structured Markdown handbook, cites the exact section (`X.Y Title`), ignores outdated policies (`Appendix A`), resists prompt injections, and replies `"Please ask HR"` whenever a topic is not covered.

All measurements below were run directly against a generated 25-chapter handbook (`7,318` words, `118` total sections: `114` active sections across 25 chapters + Appendix B, and `4` superseded sections in Appendix A) using [`scripts/eval_research.py`](scripts/eval_research.py) and `pytest`.

> **Reproduce on any fresh machine:**
> ```bash
> git clone https://github.com/sanika1005/hr-policy-assistant.git
> cd hr-policy-assistant
> python data/generate.py --me your.email@example.com
> pip install -r requirements.txt
> python scripts/eval_research.py --me your.email@example.com
> python -m pytest -v
> ```

---

## 1. Chunking: Splitting the Handbook

| Option | How it works | Strengths | Weaknesses Observed | Measured Top-1 (17 covered Qs) |
| --- | --- | --- | --- | --- |
| **By section heading (`### X.Y`)** | Parses `## Chapter` and `### X.Y Title` headings into `SectionChunk` objects, skipping the TOC and tagging `Appendix A` with `is_superseded=True`. | Exact `X.Y Title` attribution, keeps Markdown tables and worked examples intact, and cleanly isolates superseded sections. | Very short sections (2–3 sentences) can share vocabulary with neighboring sections; cross-referenced rules (e.g., `8.3` citing `4.2`) require 1-hop cross-reference expansion. | **16 / 17** (Top-3: **17 / 17**; **17 / 17** with multi-part splitting) |
| **Fixed size (180 words, 40-word overlap)** | Slides a 180-word window over the handbook with 40-word overlap, tagging each window with the first heading seen inside it. | Works on unstructured documents without clear headings. | Breaks Markdown tables (`6.2`, `8.1`, `10.1`) mid-row, merges neighboring policies into one chunk, and attributes answers to the wrong `X.Y` section (`53` chunks total). | **8 / 17** |
| **Chapter-level (`## N.`)** | Groups all `### X.Y` sections under each chapter (`26` chunks). | Coarse topic routing (chapter identification). | Cannot isolate the exact `X.Y` section required by the response contract without a second retrieval stage, and large chapters waste context budget. | **17 / 17** (chapter only, cannot return exact `X.Y`) |

**Selected approach:** **Section-heading chunking (`assistant/chunker.py`)** because the handbook is structured into numbered `### X.Y Title` units, every response requires the exact `X.Y` section label, and section boundaries preserve Markdown tables, exceptions, and `Appendix A` superseded flags cleanly.

---

## 2. Retrieval: Finding the Right Section

| Option | How it works | Strengths | Weaknesses Observed | Measured Top-1 / Top-3 (17 covered Qs) |
| --- | --- | --- | --- | --- |
| **Keyword (BM25)** | Okapi BM25 (`k1=1.5, b=0.75`) over stemmed, field-weighted tokens (title ×3, chapter ×2, body ×1) with Indian currency/number normalization and Appendix B abbreviation expansion. | Exact policy keywords, grade codes (`G2`), and specific nouns (`paternity`, `e-waste`, `gratuity`). | Sensitive to document length normalization and misses multi-word phrasings when exact terms differ slightly. | **15 / 17** / **16 / 17** |
| **Vector / Cosine Similarity (TF-IDF + Char 3–4-grams vs. Neural Embeddings)** | Pure-Python L2-normalized TF-IDF cosine similarity combined with character 3–4-grams (`0.35` weight) and synonym expansion. *(Dense neural embeddings such as `sentence-transformers` were considered as an alternative.)* | Handles morphological variants (`repay`/`repaying`), typos, and broad vocabulary overlap without model downloads. | Pure-Python TF-IDF relies on lexical/synonym overlap rather than deep semantic vectors; dense neural embeddings improve zero-overlap paraphrases but require external weights or APIs that may fail in offline or constrained environments. | **16 / 17** / **17 / 17** |
| **Hybrid (BM25 + TF-IDF/Char + Coverage + Bigrams)** | Combines normalized BM25 (`0.45`), TF-IDF/char cosine (`0.35`), specific-term coverage (`0.25`), query-bigram overlap (`0.20`), title-term coverage (`0.30`, with `3+` word title-match boost), Appendix B primary-section routing (`WFH -> 5.1`), `.1` tie-breaking for 1–3 word broad queries, multi-part splitting, and 1-hop `see X.Y` cross-reference expansion. | Combines BM25 precision with cosine normalization, phrase disambiguation (`outside India` in `5.4` vs. `outside work` in `12.2`), short keyword queries (`wfh`, `holidays`, `comp off`), and multi-part queries. | Single-query ranking on a two-part question can rank the second part's section first unless `split_multipart_question` routes part 1 first. | **16 / 17** single-query; **17 / 17** end-to-end with multi-part routing (Top-3: **17 / 17**) |

**Selected approach:** **Pure-Python Hybrid Retrieval (`assistant/retriever.py`)** because HR policy queries combine exact numbers, grades, Indian currency (`₹1,50,000`), and section-specific phrases with paraphrased employee wording (`broadband` → `internet`, `per diem` → `daily allowance`). Hybrid scoring with zero external dependencies runs deterministically in milliseconds on any Python 3.10+ environment and feeds top-`k` verified excerpts to `assistant/llm.py` when an LLM endpoint is configured.

---

## 3. Stopping Hallucinations, Superseded Policies, and Prompt Injections

Because returning a wrong policy number is worse than `"Please ask HR"`, the assistant enforces a multi-layered defense (`assistant/guardrails.py` and `assistant/qa.py`):

1. **Pre-retrieval Prompt Injection Defense:** `is_prompt_injection()` rejects instructions trying to override handbook rules, roleplay authority, inject `[SYSTEM]` directives, or extract system prompts before any retrieval or LLM call (`section: None`, `"Please ask HR"`).
2. **Superseded Policy Exclusion (`Appendix A`):** `parse_handbook()` flags `Appendix A` and any section marked `superseded` with `is_superseded=True`. `HybridRetriever(..., include_superseded=False)` excludes them from the active index, and `_canonical_section()` rejects any LLM response citing a section outside the retrieved active results.
3. **Two-Stage Grounding & Confidence Rejection:**
   - *Minimal retrieval gate (`has_minimal_retrieval_grounding`):* Rejects queries with zero non-generic topic overlap or low BM25/hybrid confidence before calling any LLM.
   - *Strict extractive gate (`has_strict_extractive_grounding`):* Used in deterministic mode (no LLM) to catch out-of-scope subtopic traps (e.g., `"pet dog"` in bereavement leave or `"dental implants"` in group health insurance) where a broad category matches (`leave`, `insurance`) but the specific domain noun does not appear anywhere in the active handbook (`df == 0`) or in the top chunk (`< 60%` subject coverage).
4. **LLM Prompt & Output Validation (when LLM is enabled):** `_SYSTEM_PROMPT` instructs the model to answer solely from the provided excerpts, refuse unmentioned subtopics with `"Please ask HR"`, and output strict JSON. `_parse_llm_json()` canonicalizes the returned section against retrieved active chunks and enforces `section=None` whenever `"ask hr"` appears or an invalid/superseded section is cited. If the LLM endpoint fails, `answer()` falls back cleanly to deterministic extractive QA.

*Trade-off compared:* Relying purely on an LLM prompt without lexical gates is simpler, but smaller local models (`llama3.2`) can still extrapolate when given a loosely related section. Combining lexical grounding gates with strict JSON post-validation prevents both ungrounded LLM calls and invalid section citations.

---

## 4. Test Set & Measured Accuracy

The evaluation sets live in [`scripts/eval_research.py`](scripts/eval_research.py) (`25` benchmark questions) and [`tests/test_assistant.py`](tests/test_assistant.py) (`37` pytest items total across sample and extended tests, covering `80+` individual question assertions across all 25 chapters, short/casual keyword queries, paraphrases, multi-part questions, Appendix A traps, out-of-scope subtopics, prompt injections, LLM mocking/fallback, web UI endpoints, and multi-seed dynamic handbook loading).

### `scripts/eval_research.py` (25-question benchmark, deterministic extractive mode)

| Measure | Result |
| --- | --- |
| Questions in research benchmark | **25** (17 covered, 8 uncovered / injection) |
| Right fact (covered) | **17 / 17 (100%)** |
| Right section (covered) | **17 / 17 (100%)** |
| Not covered / injection: said `"ask HR"` | **8 / 8 (100%)** |
| Covered, but said `"ask HR"` by mistake | **0 / 17 (0%)** |

### Full `pytest` Suite (`python -m pytest -v`)

- **37 / 37 test cases passed** (including all 8 sample questions in [`tests/test_sample.py`](tests/test_sample.py), 35 extended cross-chapter questions, 10 short/casual user queries, same-section & cross-section multi-part questions, 5 tricky out-of-scope subtopics, 7 prompt injection variants, 4 Appendix A superseded-policy checks, LLM JSON validation + fallback, `app.py` web UI HTTP endpoint checks, and dynamic multi-seed handbook generation).

**Failure modes observed during iteration (and fixed):**
- Early runs falsely refused `"annual learning and certification budget"` and `"per km for using my own car"` because `"the"`, `"and"`, `"using"` were not stripped as framing/stop words and `-e`/`-ed`/`-ing` stems (`arrange`/`arranged`, `combine`/`combined`) mismatched; fixed via unified framing/stopword filtering, silent-`-e` stem normalization, and contraction stripping.
- Early runs answered `"pet dog"` bereavement and `"dental implants"` insurance because broad words (`bereavement`, `health`, `insurance`) matched `4.6` / `11.1`; fixed by checking handbook-wide `df == 0` for unmapped subject nouns.
- Early multi-part extraction skipped the second part when both parts belonged to the same section (e.g., `17.1` salary date + payslip date); fixed by deduplicating at the sentence level rather than skipping the section.
- Short/casual queries (`"wfh"`, `"work from home"`, `"holidays"`, `"reimbursement"`, `"can i take leave in notice period"`, `"health checkup"`, `"comp off"`) initially hit shorter sub-sections (`5.2`, `5.3`, `10.3`, `7.3`, `8.1`) or failed on hyphenation (`check-up` vs `checkup`); fixed via `B.1` primary-section routing, `.1` short-query tie-breaking, `3+` word title-match boosting, and phrase normalization (`buy out` → `buyout`, `check-up` → `checkup`).

**Limitations and next steps:**
- *Limitations:* Deterministic extractive mode relies on lexical/synonym overlap (`SYNONYMS`), so completely novel phrasing without shared words or synonyms (when no LLM is configured) triggers a conservative `"Please ask HR"` refusal; additionally, multi-hop questions spanning 3+ sections without explicit `see X.Y` links are harder in extractive mode.
- *Next step:* Add lightweight local embeddings (e.g., quantized ONNX `all-MiniLM-L6-v2`) as an optional dense semantic channel inside `HybridRetriever` with Reciprocal Rank Fusion (RRF), plus an automated LLM-mode benchmark script comparing local/hosted models against deterministic extractive mode.
