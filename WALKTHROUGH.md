# From seven books to one answer

[Back to Harry RAG](README.md) · [Try the missing key mystery](demo.py)

Suppose you ask **“What does the Mirror of Erised show?”** A search for *Erised* is likely to land near the right scene. A reader asking *“What did the enchanted mirror reveal?”* may be after the same thing without using its name. The system follows both clues, then reads the strongest candidates together with the question.

## Part I · Build the library once

### 1. Give each PDF a place on the shelf

[extract.py](extract.py) sorts PDFs under `data/`. Each file becomes one UTF-8 file in `txt/` with the same stem. The default PyMuPDF path numbers pages from one, inserts markers such as `[Page 12]`, normalizes line endings and trims repeated blank lines.

**Why keep the text?** You can inspect a suspicious passage or adjust chunking without doing PDF extraction again. The markers record PDF page positions, which can differ from printed page numbers.

For a structured Markdown export, install `docling` separately and run `python extract.py --engine docling`. This path does not insert the same page markers. Scanned documents may need OCR first.

### 2. Choose how much text to show the detective

[chunk_store.py](chunk_store.py) collapses whitespace, takes a window of up to **1,000 characters**, and advances **800 characters**. It tries to end a non-final chunk at a space in the second half. Shortening a window changes the actual overlap, so 200 characters is a target.

```text
nominal offsets    0           800  1000           1800
chunk 0            [---------------)
chunk 1                        [----------------------)
```

A name can appear just before an explanation. Overlap gives the next passage a chance to keep both together. More overlap also creates near-duplicate candidates and costs more embedding work. The fixed stride can begin in the middle of a word.

### 3. Give every passage an ID

SQLite stores one row per chunk in `db/books.db`. The fields are `id`, `book`, `book_index`, `chunk_index` and `text`. The filename parser removes a leading number and space. The book index starts at one and the chunk index starts at zero. An index on `book` helps book lookups.

The row ID ties keyword results to Qdrant points. This lets two independent searches vote for the same passage. The original database had **7 books and 7,896 rows**. [verify.py](verify.py) prints counts and a preview. It assumes row 1 exists, so its preview can fail after SQLite assigns higher IDs on a rebuild.

### 4. Recover chapters and pages

[embed_index.py](embed_index.py) keeps a map from normalized character positions to the raw text. It looks for a spelled-out chapter number on a line followed by a title. It maps each heading back into the normalized text and assigns the latest preceding heading to each chunk start.

The payload records book, chapter, their indexes, chunk index, source row ID, text, character and word counts, page markers and a category. Category rules look for dedications, early contents pages, chapter text and a general body fallback.

**Why do this before embedding?** A vector can retrieve a scene but cannot supply its chapter title by itself. Keeping the title with the vector makes attribution cheap. Chapter recognition depends on the PDF layout. A chunk that contains no page marker may have missing page numbers, and one that crosses a chapter boundary can inherit its earlier heading. The categories describe content and do not automatically exclude front matter.

### 5. Turn text into a searchable vector index

`sentence-transformers/all-MiniLM-L6-v2` encodes passages in batches of 256. Each normalized vector has 384 dimensions. The local `harry_potter` collection in `db/qdrant/` uses cosine distance and stores each vector with its payload.

The embedding model is shared by name across indexing, question retrieval and the semantic cache. If you change it, rebuild the index and start a fresh cache. Matching dimensions alone do not make two models interchangeable.

## Part II · Follow one question

### 6. Check the front door

[app.py](app.py) maintains a per-IP queue of request times in memory. A client can make 20 requests in a rolling 60-second window. Additional requests receive HTTP 429. Empty questions receive HTTP 400.

[guardrails.py](guardrails.py) screens for empty or oversized queries, instruction overrides and prompt-extraction patterns. The query cap is 2,000 characters. Pure greetings, thanks and farewells receive canned replies. A normal question goes through pattern-based masking of email addresses, phone numbers, US Social Security numbers, card-like numbers and ZIP codes.

These short paths avoid loading models for a simple “hello”. Pattern checks have false positives and miss unfamiliar phrasing. In particular, some events log the original question before masking. Use non-sensitive inputs.

### 7. Check whether someone already asked

[semantic_cache.py](semantic_cache.py) encodes the question and compares it with stored float32 vectors using dot products. Because the vectors are normalized, this gives cosine similarity. A best score of **0.92 or higher** returns the saved answer, sources, matched question and similarity. [answer.py](answer.py) checks for the API key before this lookup.

Paraphrases can reuse an answer without spending another generation call. SQLite and a lock support the threaded chat app. The cache scans all entries and has no automatic expiry or corpus version. A near match can still ask for a different fact. Move the old cache aside after changing the books, models or prompt.

### 8. Send two searchers into the stacks

[retrieval.py](retrieval.py) has three modes. Try the comparison in `python retrieval.py` after indexing.

| Searcher | How it works | What it can miss |
| --- | --- | --- |
| Dense | Encode the question and query Qdrant for nearby vectors. | A similar scene may involve a different person. |
| Sparse | Lowercase, tokenize English words and numbers, then use BM25 over SQLite text. Discard nonpositive results. | A paraphrase may share almost no words with the passage. |
| Hybrid | Request up to 20 results per searcher, combine rankings and retain up to 20 candidates. | The reranker cannot recover a passage neither searcher retrieved. |

In the missing-key demo, *The Orchard* mentions a **key** and *The Night Shift* mentions a **blue teapot**. The methods disagree on the third candidate. You can inspect these notes directly in [demo.py](demo.py). This example illustrates the difference without claiming one method always wins.

### 9. Count votes without mixing score scales

BM25 scores and cosine similarities use different scales. Reciprocal rank fusion uses positions instead. For each passage ID, sum `1 / (60 + rank)` across lists, starting at rank 1. A missing vote contributes zero.

| Candidate | Dense rank | BM25 rank | Combined score |
| --- | --- | --- | --- |
| A | 1 | absent | 1/61 ≈ 0.0164 |
| B | 2 | 2 | 2/62 ≈ 0.0323 |
| C | absent | 1 | 1/61 ≈ 0.0164 |

B wins because both searchers ranked it highly. [test_pipeline.py](test_pipeline.py) checks this example.

### 10. Let the question and passage meet

The cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` scores each question–passage pair together. In hybrid mode, the default answer path narrows the fused shortlist to **five** passages. Dense-only and sparse-only modes initially request just the requested number of hits.

Pairwise scoring is more expensive than comparing precomputed vectors, so it runs on the shortlist. The resulting scores are model logits. If the best is below **−1.0**, or no passage survives, the app returns a low-confidence refusal. A high score only suggests relevance.

### 11. Ask the model for an answer with sources

[answer.py](answer.py) numbers the passages and attaches the book and chapter to each. The system prompt asks for a concise answer grounded in those passages, with references and an admission when evidence is insufficient.

The hosted request uses NVIDIA's chat completions endpoint, the configured `nvidia/nemotron-3.5-lightning-30b-a3b` model, temperature 0.2, a 4,096-token output limit and a 60-second request timeout. Check model access with your provider. The current parser falls back to the provider's `reasoning_content` field if the ordinary answer is empty. Treat this as a prototype limitation. The UI lists retrieved sources, which may include passages the model did not actually cite.

### 12. Handle a busy provider

The HTTP session retries eligible POST failures up to three times with backoff for 429, 500, 502, 503 and 504 responses. Three consecutive failed generation requests open a process-local circuit breaker for 30 seconds. A lock protects the shared counters. This avoids repeatedly waiting on a struggling service, though retries can increase latency. A successful request resets the counter.

### 13. Check the answer against the evidence

The output filter withholds replies matching a toxicity list and masks recognized personal information. [faithfulness.py](faithfulness.py) then checks up to 20 sentences against the first 6,000 characters of the joined evidence using `cross-encoder/nli-MiniLM2-L6-H768`.

The checker applies softmax to the model scores. A sentence counts as supported when its entailment probability is above 0.5 and at least as high as contradiction. The answer score is the supported fraction. At least half must pass. For example, one supported sentence out of three produces a warning. A warned answer is still displayed and cached.

This is a second model's estimate. A true statement can appear unsupported if the relevant evidence was truncated. The checker does not independently verify each citation.

## Part III · Inspect the result

### 14. Serve answers and monitor events

The Flask chat shows source labels and badges for fresh answers, cache hits, blocked inputs, low confidence and faithfulness. A retriever is loaded lazily under a lock. The JSON response includes book, chapter and score per source. [audit.py](audit.py) writes timestamped JSON lines to `db/audit.log`.

| Service | Endpoint | Purpose |
| --- | --- | --- |
| Chat, port 5000 | `GET /` | Browser interface |
| Chat | `POST /api/ask` | Accept a JSON question and return the answer, flags and sources |
| Monitor, port 5001 | `GET /` | Dashboard refreshed every five seconds |
| Monitor | `GET /api/stats` | Latest event counts, cache size and saved evaluation |
| Monitor | `GET /api/logs?limit=50` | Recent log records, newest first |
| Monitor | `POST /api/eval/run` | Start a background evaluation, returning 409 if already running |

[monitor.py](monitor.py) summarizes up to 500 recent events. One question can generate multiple events. Ordinary dashboard reads work alongside chat. For a fresh evaluation, stop chat first to free the Qdrant lock. The monitor stores the last successful report in `db/eval_results.json` and writes evaluation errors to `db/eval_error.txt`.

### 15. Measure whether the right book turned up

[eval_retrieval.py](eval_retrieval.py) pairs 12 questions with expected book-title fragments. Precision at k divides matching chunks by k. The code calls its second measure recall, but it is a **book-level hit rate**. It gives each question one point if any of the first k chunks comes from the expected book. Both measures are averaged across questions.

| k | Mean precision | Hit rate | Questions with a hit |
| --- | --- | --- | --- |
| 1 | 0.583 | 0.583 | 7/12 |
| 3 | 0.556 | 0.917 | 11/12 |
| 5 | 0.517 | 0.917 | 11/12 |

These are the saved results from the original local run. No novels are included for reproducing that run. Three results found the target book as often as five on these questions. That leaves an interesting experiment. Does adding two more passages improve the answer, or just add noise?

The labels are coarse and a fact can be discussed in several books. To judge the answers themselves, inspect the returned passage, the answer and the citation together. The included tiny mystery tests passage retrieval independently of hosted generation.
