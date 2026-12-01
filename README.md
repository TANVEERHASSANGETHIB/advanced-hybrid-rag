# Advanced Hybrid RAG (BM25 + Dense Retrieval + RRF + Re-ranking)

This project implements an **Advanced RAG** pipeline over a student handbook. Unlike naive RAG, which runs one vector search and passes the result straight to the LLM, this system improves the query before retrieval, combines keyword and semantic search, and filters the results before generation.

Author: Tanveer Hassan (MSDS 26022)

## Approach

```
                         +--> BM25 (sparse) ----+
question -> query  ------+                      +--> RRF fusion -> re-rank -> MMR -> top-k -> LLM -> answer
            expansion    +--> dense vectors ----+    (12 cands)  (cross-     (remove      with
            (3-4 queries)     (for every query)                  encoder)    duplicates)  citations
```

**Pre-retrieval: query expansion** (`rag/query.py`)
The question is rewritten into several search queries (the RAG-Fusion idea). When an API key is set, Claude writes 3 alternative queries using the formal terms a handbook would use ("kicked out" becomes "dismissal"). Without an LLM, two rule-based variants are made: a keyword-only query and one expanded with domain synonyms.

**Retrieval: hybrid search** (`rag/bm25.py`, `rag/embedder.py`)
Every query variant is searched in two indexes:
- **BM25** (Okapi BM25, k1 = 1.5, b = 0.75), implemented from scratch. Good for exact terms such as `NB-02`, `EX-7`, `PKR 12,000`, `C-104`.
- **Dense vectors** using the `all-MiniLM-L6-v2` sentence-transformers model. Good for paraphrased questions ("dorm" vs "hostel").

**Fusion: Reciprocal Rank Fusion** (`rag/fusion.py`)
All the ranked lists (2 per query variant) are merged with RRF: `score(d) = sum 1 / (60 + rank(d))`. RRF uses only ranks, so the BM25 and cosine scores don't need to be on the same scale. The top 12 fused chunks become candidates.

**Post-retrieval: re-ranking and MMR** (`rag/reranker.py`, `rag/fusion.py`)
- A **cross-encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reads the question and each candidate together and gives a relevance score. This is slower than a bi-encoder but much more accurate, so it is used only on the 12 candidates.
- **Maximal Marginal Relevance** (lambda = 0.75) then selects the final k chunks, balancing relevance against similarity to chunks already chosen, so overlapping chunks don't fill the context.

**Generation** (`rag/generator.py`)
The final chunks are numbered and given to Claude with instructions to answer only from them, include exact figures, and cite passages like `[1]`.

### Fallback mode

So the project can run with no extra installs:
- no `sentence-transformers`: TF-IDF vectors replace the dense embeddings and a lexical re-ranker (IDF-weighted term coverage + term proximity + phrase matching) replaces the cross-encoder
- no API key: rule-based query expansion and extractive answers are used

The full pipeline gives much better results with the real models.

## Document collection

`data/docs/` contains a handbook for **Northfield Institute of Technology**, a fictional university I created for this project. The handbook has 6 documents with many exact codes, fees, dates and rules, which is where keyword search helps:

| File | Content |
|------|---------|
| 01_admissions.md | eligibility, NAT/GRE, merit formula, dates, documents |
| 02_fees_scholarships.md | per credit hour fee, late fine, refund policy, MS-01 / NB-02 / SP-03 |
| 03_examinations_grading.md | marks breakdown, grading scale, probation, make-up exams, EX-7 recheck |
| 04_attendance_conduct.md | 80% attendance rule, leave, semester freeze, code of conduct |
| 05_library_it.md | borrowing rules, fines, Wi-Fi, printing, GPU lab |
| 06_hostel_transport.md | hostel fees and rules, buses, medical center |

`data/eval_questions.json` has 24 test questions, each with the text that the correct chunk must contain.

## Project structure

```
advanced-hybrid-rag/
  data/docs/               handbook documents
  data/eval_questions.json labelled questions for evaluation
  rag/
    loader.py              load and clean documents (.md, .txt, .pdf)
    chunker.py             heading-aware sliding window chunks
    bm25.py                BM25 sparse index
    embedder.py            sentence-transformers / TF-IDF embeddings
    vector_store.py        dense vector store
    query.py               multi-query expansion
    fusion.py              reciprocal rank fusion + MMR
    reranker.py            cross-encoder / lexical re-ranker
    llm.py                 Claude API wrapper
    generator.py           grounded answer generation
    pipeline.py            HybridRAG class
  ingest.py                build both indexes
  ask.py                   ask questions, --trace, --compare
  evaluate.py              Hit@1, Hit@k and MRR for every retrieval method
```

## Dependencies

- Python 3.9 or newer
- `sentence-transformers` (embedding model and cross-encoder, about 180 MB downloaded on first run)
- `anthropic` (Claude API for query rewriting and answers)
- `pypdf` (optional, for PDF documents)

## Setup

```bash
git clone https://github.com/TANVEERHASSANGETHIB/advanced-hybrid-rag.git
cd advanced-hybrid-rag

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
```

Set the API key:

```bash
$env:ANTHROPIC_API_KEY="your-key-here"     # Windows PowerShell
export ANTHROPIC_API_KEY=your-key-here     # Linux / macOS
```

The default model is `claude-opus-5-5`. Set `RAG_MODEL` to use a different one.

## How to run

**1. Build the indexes**

```bash
python ingest.py
```

**2. Ask a question**

```bash
python ask.py "What is the fine for returning a library book late?"
python ask.py "How much does a single room in the dorm cost?" --trace
python ask.py                    # interactive mode
```

`--trace` prints every stage: query variants, BM25 top-5, dense top-5, RRF result and re-ranked order.

**3. Compare the retrieval methods for a question**

```bash
python ask.py "How much of the tuition does NB-02 cover?" --compare
```

**4. Evaluate on the labelled questions**

```bash
python evaluate.py --verbose
python evaluate.py --use-llm     # with Claude query rewriting
```

Other options: `-k`, `--mode bm25|dense|hybrid|full`, `--generator auto|llm|extractive`, `--reranker auto|cross-encoder|lexical`.

## Example

```
> python ask.py "What is the fine for returning a library book late?" --trace

Query variants:
  - What is the fine for returning a library book late?
  - fine returning library book late
  - fine returning library book late penalty late fee
BM25 top-5 : ['05_library_it.md#1', '02_fees_scholarships.md#1', '05_library_it.md#0', ...]
Dense top-5: ['05_library_it.md#1', '02_fees_scholarships.md#1', '05_library_it.md#0', ...]
RRF fused  : ['05_library_it.md#1', '02_fees_scholarships.md#1', '05_library_it.md#0', ...]

Answer:
The fine is PKR 50 per day for each late book [1]. Lost books must be replaced or
paid at double the current price [1].
```

## Evaluation results

Results from `python evaluate.py` in fallback mode (TF-IDF vectors, lexical re-ranker, no LLM), k = 4:

| Method | Hit@1 | Hit@4 | MRR |
|--------|-------|-------|-----|
| BM25 only | 0.88 | 0.92 | 0.885 |
| Dense only | 0.88 | 0.92 | 0.885 |
| Hybrid (RRF) | 0.88 | 0.92 | 0.885 |
| Full pipeline | 0.88 | 0.96 | 0.899 |

In fallback mode the "dense" vectors are TF-IDF, so they behave almost the same as BM25. That is why the first three rows are equal. Query expansion is what lets the full pipeline find the Wi-Fi question ("campus internet" vs "Wi-Fi network"). Running the evaluation again with `sentence-transformers` installed and an API key set uses real semantic embeddings, the cross-encoder and LLM query rewriting, and the methods then separate more.

One question still fails in fallback mode: "Do I get my money back if I leave in the third week?" The answer chunk talks about "withdraws" and "refund", while the question uses "money back" and "leave". Matching by words alone cannot connect these, which shows why semantic embeddings and LLM query rewriting are needed.

## Naive RAG vs this project

| | Naive RAG | Advanced Hybrid RAG |
|--|-----------|---------------------|
| Query processing | none | multi-query expansion |
| Retrieval | dense only | BM25 + dense |
| Merging | - | reciprocal rank fusion |
| Post-processing | none | cross-encoder re-rank + MMR |
| Exact codes/numbers | often missed | handled by BM25 |
| Cost / latency | low | higher (extra LLM call + re-ranker) |
