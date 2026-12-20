# Harry RAG ⚡

**A book detective for people who ask “Wait, which chapter was that?”**

Ask a question about the Harry Potter novels. Harry RAG searches your own copies, ranks the passages, and asks a language model to answer with book and chapter references. If the best match looks too weak, it asks you to rephrase.

The local seven-book index contains **7,896 chunks**. This repository contains the code and a small original mystery. Bring your own PDFs for the full experience.

[Follow a question through the code](WALKTHROUGH.md) · [Try the mystery](demo.py) · [Inspect the tests](test_pipeline.py)

## 🫖 The case of the missing key

Mira hid a brass key. Five witnesses left notes. One mentions a different key, another mentions a brass bell, and two mention a blue teapot. Can the retriever separate the clue from the distractions?

Use Python 3.11. From a checkout, create a virtual environment and install the dependencies.

```sh
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in bash. Then run these commands.

```sh
python -m pip install -r requirements.txt
python demo.py
```

The first run downloads the embedding model and reranker. No books or NVIDIA key are required. The demo creates five small PDFs, builds a temporary SQLite database and Qdrant index, compares three search methods and checks the top result. It leaves your own index alone.

<details>
<summary>Reveal the clue and the observed rankings</summary>

**Where did Mira hide the brass key?** Inside the blue teapot in the observatory.

| Method | First | Second | Third |
| --- | --- | --- | --- |
| BM25 | The Lost Key | The Tower | The Orchard |
| Dense vectors | The Lost Key | The Tower | The Night Shift |
| Hybrid + reranking | The Lost Key | The Tower | The Orchard |

All three found the right note. They disagreed over the distractors. Try changing `QUESTION` inside [demo.py](demo.py) to a paraphrase and compare the lists. The final check expects the original hiding place.

</details>

## How a question travels

```mermaid
flowchart TD
    A[Question] --> B{Input checks}
    B -->|Blocked or small talk| C[Local reply]
    B -->|Masked question| D{Semantic cache}
    D -->|Hit| E[Saved answer and sources]
    D -->|Miss| F[MiniLM and Qdrant]
    D -->|Miss| G[BM25 keyword search]
    F --> H[Reciprocal rank fusion]
    G --> H
    H --> I[Cross-encoder reranking]
    I --> J{Enough evidence?}
    J -->|No| K[Ask for a rephrase]
    J -->|Yes| L[NVIDIA hosted generation]
    L --> M[Output filtering and NLI check]
    M --> N[Cache answer and return sources]
```

## 📚 Search your own shelf

1. Create a `data/` directory next to `extract.py`. Add PDFs you have permission to process. Number files in reading order, for example `1 Book Title.pdf`. The book-specific evaluation expects the original title fragments in [eval_retrieval.py](eval_retrieval.py).
2. Run the next commands in order. Extraction writes `txt/`. Chunking replaces the local chunk table. Indexing replaces the local Qdrant collection. Back up existing data before rebuilding.

```sh
python extract.py
python chunk_store.py
python verify.py
python embed_index.py
python retrieval.py
```

3. For generated answers, copy [.env.example](.env.example) to `.env` and set `NVIDIA_API_KEY` locally. In PowerShell use `Copy-Item .env.example .env` on a fresh clone. Keep the key private. The configured model and endpoint are in [answer.py](answer.py).
4. Run `python app.py` and open [the chat](http://127.0.0.1:5000). Try **What does the Mirror of Erised show?** Open a second terminal in the same environment, run `python monitor.py` and visit [the dashboard](http://127.0.0.1:5001).

**Data boundary.** Retrieval and reranking run locally. Generation sends the question after pattern-based masking and the selected passages to NVIDIA. The local cache includes source text. Audit logs can contain original queries and IP addresses. Keep the services local and use non-sensitive inputs. The application does not include authentication.

## Test the detective

| Command | What it checks |
| --- | --- |
| `python -m unittest -v test_pipeline` | 11 checks of splitting, fusion, scoring, safety, caching, refusal, HTTP responses and limits. Model-dependent paths use test doubles. |
| `python demo.py` | Real PDF extraction, embeddings, Qdrant, BM25, fusion and reranking on the five original notes. |
| `python test_search.py` | Dense retrieval over an existing book index. |
| `python eval_retrieval.py` | A 12-question book-level evaluation on your indexed collection. |

Stop the chat process before running another client against the same local Qdrant directory. The monitor can display saved results while chat runs. Its evaluation button needs exclusive index access.

## What did the seven-book run find?

The saved evaluation placed the expected book first on **7 of 12** questions and somewhere in the top three on **11 of 12**. At five results it still found the expected book on 11 questions. These figures measure book retrieval. A passage may come from the right book and still fail to answer the question.

[Read the implementation walkthrough](WALKTHROUGH.md) for the choices behind each step, thresholds, scoring math, trade-offs and troubleshooting.

*An unofficial fan project. No novels, extracted passages, private prompts, API credentials or prebuilt indexes are distributed here.*
