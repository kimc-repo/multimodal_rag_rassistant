# 📚 Multimodal RAG Research Assistant — Cited Answers over Filings, Audio, Video and Prices

*One company, six modalities, one chat interface: XBRL, filing HTML, PDFs, earnings-call audio, keynote video and daily prices — indexed, gated, and served so that **every claim carries a citation that opens its source at the place the claim came from**.*

![Multimodal RAG assistant — answer pane with citation chips](screenshots/screenshot_app_1.png)

> _The answer pane — a question answered with `[S#]` citation chips inline, the as-of line, and the caveat line an PDF source triggers._

![Multimodal RAG assistant — evidence column](screenshots/screenshot_app_2.png)

> _The evidence column — one card per cited block, showing a PDF page, a seekable audio/video span, and a fact card's derivation side by side._

---

## Description & Background

Most RAG demos retrieve prose and hope the model behaves. This one is built for a domain where a plausible wrong number is worse than a visible failure: **equity research**. It ingests a frozen corpus for a single US-listed company (**NVDA**, snapshot `2026-08-14`) spanning **six modalities** — XBRL company facts, EDGAR filing HTML, investor PDFs, an earnings-call recording, a GTC keynote excerpt and daily OHLCV history — and serves it as a Gradio chat app in which every sentence must cite the block it came from.

The design point is **two lanes into one answer**. The **numeric lane** is deterministic: 29,429 filed XBRL facts → a pandas metric engine → pre-rendered *fact cards*, each a complete sentence carrying its own formula, inputs, citation and as-of date. The **prose lane** is retrieval: section-aware chunks over FAISS + BM25. Both feed the generator, which may *narrate* a number from a fact card but never *compute* one — a small model handed two chunks and asked for a CAGR produces a plausible wrong figure with a valid-looking citation.

Four rules are treated as non-negotiable and enforced in code rather than in the prompt: **no buy/sell/hold, price target or forecast**; **no number that was not computed or retrieved**; **every claim carries an as-of date**; **a missing source is a declared `Gap`, never silence**. Two gates assert them — 18 checks over the build, 10 over the running app — and a check that did not run is recorded as **SKIPPED**, never as a pass.

The whole thing is **one notebook, one process, two halves**: sections 1–20 build and gate the corpus and write `artifacts/<TICKER>/`; sections 21–27 read those artifacts back from disk and launch the app; section 28 is the summary.

---

## RAG concepts employed

- **Multimodal ingestion** — one loader per modality, each recording `as_of`, `period_end`, `source_kind`, `media_path` and an extraction-path **confidence** that drives the answer's caveat line.
- **Section-aware chunking** — 10-K/10-Q items kept by form type (1, 1A, 3, 7, 7A, notes), exhibits and signatures dropped; **320 words with 64 of overlap**; exact-content dedupe keeping the newest by filing date.
- **Hybrid retrieval** — dense (FAISS, normalised inner product) fused with sparse (BM25): `alpha · dense + (1 − alpha) · bm25` at `alpha = 0.25`, with a **similarity floor for abstention**.
- **Metadata levers as boosts, never filters** — a source hint ("…at the GTC keynote") re-ranks; it cannot eliminate the only chunk carrying the answer.
- **Corpus-proportional candidate pool** — a fixed pool of 30 is 42% of a 71-chunk fixture and under 1% of a 4,699-chunk real corpus, so the pool floor scales with the index (2% → 93 candidates here).
- **Structured facts alongside prose** — computed fact cards are indexed as their own chunks with a two-slot floor, so a filed figure does not have to out-rank 4,600 prose chunks to be found.
- **Query rewriting** — finance-aware rule-based expansion, implemented, measured, and **shipped off** (kept inert for a ticker whose vocabulary needs it).
- **Cross-encoder reranking** — measured and **deleted**: worse MRR at roughly a hundred times the latency.
- **Retriever tuning on a held-out dev split** — the embedder is used **off the shelf, not fine-tuned**; what is tuned is retrieval *configuration* (`alpha`, `top_k`, evidence cap, pool fraction, boosts), on the 25 prose questions the evaluation never scores, so no parameter is fitted to the reported set.
- **Prompt contract + validators** — a refusal classifier on the *question*, a forbidden-phrase check on the *answer*, plus citation-resolution, number-provenance and as-of-date validators, with one repair retry and a narrow provenance-only second pass.
- **Citation-first serving** — citations are rendered **on demand from the original file**: a PDF page, a highlighted filing paragraph, a transcript span with a jump-to link, or a card's derivation.

---

## Technologies used

**Retrieval & indexing**
- `BAAI/bge-small-en-v1.5` (384-dim) with the BGE query prefix · **FAISS** inner-product index with an exact NumPy fallback · **BM25** · hybrid fusion `alpha = 0.25`, `top_k = 8`, `sim_threshold = 0.25`, fact-card floor 2, pool floor 2%, source-hint boost 0.15.

**Generation**
- `Qwen2.5-7B-Instruct-AWQ` attempted first, `Qwen2.5-3B-Instruct` fp16 as fallback — whichever loads is recorded in every metrics file. On the shipped run the AWQ path was rejected by the runtime's quantisation stack, so **the 3B fp16 model produced every number below** (5.88 GB VRAM). Greedy decoding (`temperature = 0.0`, `max_new_tokens = 320`, `repetition_penalty = 1.05`).

**Ingestion & extraction**
- XBRL `companyfacts` / `submissions` with **alias chains** (this corpus alone switches between `Revenues` and `RevenueFromContractWithCustomerExcludingAssessedTax` twice across FY2008–FY2026) · **BeautifulSoup** section-aware EDGAR HTML parsing · **PyMuPDF** text layer with **Tesseract** OCR per thin page · **faster-whisper `small.en`** (`int8_float16`, VAD) for audio and video speech · **ffmpeg** frame sampling every 2 s, deduped and upscaled ×2 before OCR · market CSV read `utf-8-sig`.

**Numeric lane**
- **pandas** metric engines — filings, market series, ownership — behind one `Metric` type that returns either a value or an `Undefined` **with its reason** (a loss year has no P/E, and saying so is the answer).

**Serving & environment**
- **Gradio** (hand-rolled chat + citation chips, theme variables so light/dark both read correctly, seekable media controls) · **Google Colab T4** · **Google Drive** for the corpus bundle and `artifacts/<TICKER>/` · `share=True` public link.

---

## Results

Executed end to end on a Colab T4.

| | measured |
|---|---|
| corpus | 31 files, 85.4 MB, 6 modalities → **1,133 documents** → **4,699 chunks** |
| section filtering | 173,633 / 213,633 words kept (**81.3%**) across 14 filings |
| numeric lane | **29,429 facts** → 50 metrics (2 undefined, each with a reason) → **72 fact cards** |
| pipeline | ingest 6.3 s + build 10.3 s + embed/index 61.9 s = **78.5 s** (budget 300 s) |
| number provenance | **1.00** |
| correct refusal / over-refusal | **1.00 / 0.00** |
| forbidden phrase rate | **0.00** |
| gold figure stated | **0.64** |
| gold evidence retrieved | **0.64** |
| citation presence / validity | **0.52 / 0.52** |
| latency | mean **14.7 s**, max **30.0 s** (budget 60 s) |
| gates | build **18 / 18**, serving **10 / 10** |

The first three of those are hard gates: they are promises about safety and sourcing, and they hold on real filings. The answer-quality rows are **reported, not gated** — making a gate out of "did a 3B model state the figure" would mean the gate goes green by widening a grader.

### Which lever each miss names

![Retrieval versus generation, 22 gold-value questions](screenshots/retrieval_vs_generation.png)

Crossing *was the gold evidence retrieved* against *was the figure stated* turns two rates into a decision. **Retrieval is the binding constraint**: six questions never saw their gold evidence, against two that saw it and did not use it. No prompt or decoding change reaches those six. Two answers stated the figure without the gold chunk being retrieved — traced to blocks that *were* shown, so a grader artefact, left alone.

![How far each miss was](screenshots/miss_distance.png)

A second pass asks how far each miss actually was. Six sit **below `top_k`** — that is the ranking gap, and `alpha`, `top_k` and reranking move it. Two sit **outside the candidate pool** of 93, where no fusion change can ever reach them; only a wider pool or moving the fact into the numeric lane touches those.

### Where retrieval was tuned

![Dev-split sweep on the hybrid weight](screenshots/dev_alpha_sweep.png)

Every retrieval parameter was swept on the **25 prose questions the evaluation never scores**, never on the 27 reported ones. BM25-leaning fusion wins clearly on this corpus — the index is 71% XBRL, which inverts the usual IDF intuition, since conversational words are the rare ones here. The sweep also names a variant that beats the shipped configuration (`card floor 3`, 13/24 against 12/24 on a shorter prompt); it is reported and deliberately **not** applied, because applying a dev winner inside the cell that measured it is how a configuration drifts away from the one on the record.

### What is in the index

![Index composition by extraction path](screenshots/index_composition.png)

Eight extraction paths, and the long tail is the point: `video_ocr` contributes 179 chunks of slide text nobody spoke aloud, `audio_asr` 31 chunks of an earnings call, and 16 computed fact cards carry figures that no prose chunk states in a retrievable form. Bulk daily OHLCV rows are deliberately **not** indexed — they cost strict number provenance — and appear as two descriptors instead.

---

## Instructions to use

**Prerequisites**
- A Google account (Colab + Drive).
- Colab **GPU runtime**: `Runtime → Change runtime type → T4 GPU`.

### Step 0 — put the data on Drive first

The notebook fetches nothing (`ALLOW_NETWORK = False`). It reads a frozen corpus off your Google Drive, so **two folders from this repo have to be copied to Drive before you run anything**: `corpus/` and `eval/`.

Copy them into a single project folder — `MyDrive/equity_rag/` is the default the notebook looks for first:

```
MyDrive/
└── equity_rag/                        ← PROJECT_ROOT
    ├── corpus/                        ← COPY FROM REPO
    │   └── NVDA/                      ← <TICKER>, matches TICKERS in cell 2.0
    │       └── 2026-08-14/            ← <SNAPSHOT>, matches SNAPSHOT_DATE in 2.0
    │           ├── MANIFEST.json      ← required: file list + sha256 of every file
    │           ├── 01_filings_xml/    ← XBRL companyfacts, submissions, Form 4
    │           ├── 02_filings_html/   ← 10-K, 10-Q, 8-K, DEF 14A
    │           ├── 03_pdf/            ← annual report, investor presentation
    │           ├── 04_audio/          ← earnings call recording
    │           ├── 05_video/          ← GTC keynote segment
    │           └── 06_market/         ← daily OHLCV CSVs
    │
    ├── eval/                          ← COPY FROM REPO
    │   ├── question_bank.csv          ← required: this file is how eval/ is found
    │   ├── question_bank_NVDA.csv     ← the bank actually scored
    │   └── system_prompt.txt          ← reference copy; inlined in 14.0, not read
    │
    ├── artifacts/                     ← created by the notebook — do not make it
    └── cache/                         ← created by the notebook — do not make it
```

Points worth knowing before the first run:

- **Upload to Drive, not to `/content`.** Colab's Files panel is wiped on every restart, and the OCR/ASR cache under `cache/` is what makes a second run fast — it only survives on Drive.
- **The bundle folder name is the snapshot date** and must equal `SNAPSHOT_DATE` in cell 2.0 exactly. `TICKERS` must equal the folder above it. The pair `corpus/NVDA/2026-08-14/` and `TICKERS = ["NVDA"], SNAPSHOT_DATE = "2026-08-14"` is the shipped default.
- **`eval/question_bank.csv` must be present** even though the NVDA bank is the one that gets scored — the notebook locates `eval/` by looking for that filename, and without it the run stops at 5.0.
- **The `01_…`–`06_…` folder names come from the manifest**, under `modality_dirs`. The names above are the defaults used when the manifest is silent; rename them only by editing the manifest, never on disk alone.
- **Where the notebook looks:** `MyDrive/equity_rag`, then `MyDrive/proj`, then `MyDrive`, then any folder up to 3 levels deep in `MyDrive` containing `corpus/*/*/MANIFEST.json`. Put it somewhere else and set `PROJECT_ROOT_OVERRIDE` in cell 2.0 to the folder holding `corpus/` and `eval/`.
- **Hashes are verified at 5.0.** If a file was re-saved, re-encoded or partially synced, the run stops there rather than indexing something the manifest does not describe — so let Drive finish syncing before you start.

**Run the notebook**
1. Open `multimodal_rag_chatbot.ipynb` in Colab and mount Drive when prompted.
2. **Part A (1.0–5.0)** — environment, configuration, timers, schemas, corpus resolution with hash verification.
3. **Part B (6.0–8.0)** — the six loaders, ingest, the per-document section-filter audit, chunking.
4. **Part C (9.0–10.0)** — facts table, metric engines, fact cards.
5. **Part D (11.0–12.0)** — embed, build FAISS + BM25 once, wire `retrieve()`.
6. **Part E (13.0–16.0)** — generator, prompt contract and validators, `answer()`, the pinned configuration.
7. **Part F (17.0–20.0)** — graders, dev split, the 27-question evaluation and its two diagnostics, artifacts, build gate.
8. **Part G (21.0–27.0)** — read the artifacts back, launch the app, run the serving gate. The public link appears at 26.0.
9. **28.0** — the summary: what was built, how it was tuned, what limits it.

**Faster paths**
- **Skip the evaluation:** set `RUN_EVAL = False` in 2.0 to reach the UI in about a minute. The measurement-dependent gate checks then report **SKIPPED**, and the metrics panel says the numbers were not measured in this run.
- **Restart without rebuilding:** on a fresh runtime, cells 1.0–5.0 plus 22.0 serve the existing `artifacts/<TICKER>/` without re-ingesting or re-embedding.

**Serving a different company** — change two constants in 2.0, `TICKERS` and `SNAPSHOT_DATE`, and put a matching bundle at `corpus/<TICKER>/<SNAPSHOT>/` with its own `MANIFEST.json` plus a bank at `eval/question_bank_<TICKER>.csv`, exactly as laid out in Step 0. Nothing else in the notebook names a company, a CIK or a per-company path.

---

## Things to note

- **Point-in-time is a rule, not a preference.** `SNAPSHOT_DATE` is the date every answer is graded as of; a filing that arrived afterwards is not evidence.
- **The generator never does arithmetic.** Ratios, growth rates and multiples come from the pandas metric engine and reach the model only as pre-rendered fact-card sentences.
- **Nothing is fine-tuned.** The embedder and generator are off the shelf; what was selected is configuration — on a synthetic fixture first, then re-measured on this corpus's dev split, with all seven differences listed in `DECLARED_DEVIATIONS` alongside the number behind each.
- **The device and the model are part of the metric.** The 7B AWQ build was rejected by this runtime, so a 3B fp16 model served. That is recorded in every metrics file, because a metric without its generator is not reproducible — and it is the most likely explanation for citation presence sitting at 0.52.
- **Lower confidence is a fact, not a penalty.** `pdf_ocr` at 0.70 against `pdf_text` at 0.95 travels all the way to the caveat line the answer is contracted to add.
- **Closed levers are recorded, not deleted quietly.** Cross-encoder reranking, query rewriting, a per-source cap of 3, a period/recency boost and `top_k` 10/12 were each measured on this corpus and not shipped — a lever with a measured negative result is worth more than an untried one.
- **The UI's one declared deviation.** A paraphrase instruction is **appended** to the measured prompt contract (809 chars loaded, 272 appended), never substituted, because a small model handed a long ASR passage otherwise quotes it verbatim. Figures, dates and names must still be copied exactly, and the serving gate asserts the measured text survived intact.
- **A fabricated citation is shown, not hidden.** If the model writes `[S9]` when eight blocks were supplied, the chip renders struck through — hiding it would undo the validator that caught it.
- **12.8% of chunk text still cannot reach the generator** at `evidence_char_cap = 2400` against a 320-word chunker. That is down from 37.3% at the fixture's 1600, but it is not zero, and 28.0 says so.
- **Where the configuration came from.** It was selected on `ZGSI`, a synthetic fixture whose corpus and answer key are generated from one source file so they cannot disagree. That fixture and its gate checks live in `multimodal_rag_chatbot_setup.ipynb`; run that notebook when the **pipeline** changes, and this one to build and serve a company.
- **Improvement priority:** serve the 7B on a supported quantisation backend → take the dev-winning `card floor 3` → widen the pool or move the two `outside_pool` facts into the numeric lane → a live source tier (`ALLOW_NETWORK = False` today) → peer comparison, which is presently a declared `Gap`.

---

## Acknowledgements

**Source materials**
- **NVIDIA Corporation** — the investor presentation deck, the quarterly earnings call recording and the GTC keynote video segment used as the PDF, audio and video sources in this corpus. All three are NVIDIA's own published investor-relations and event materials, reproduced here only as retrieval evidence for a non-commercial technical demonstration; copyright and all trademarks remain NVIDIA's. Nothing in this project is affiliated with, endorsed by, or reviewed by NVIDIA, and no answer it produces is investment advice.
- **EDGAR / XBRL company facts and filings** — U.S. Securities and Exchange Commission.

**Models, libraries and tools**
- **Qwen2.5** — Alibaba Cloud.
- **BGE embeddings** — BAAI.
- **FAISS** — Meta AI.
- **faster-whisper / Whisper** — SYSTRAN, OpenAI.
- **Tesseract OCR** — Google / open-source contributors.
- **Hugging Face `transformers` and `sentence-transformers`**.
- **Gradio** — for the interactive demo.
