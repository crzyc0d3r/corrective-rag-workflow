# corrective-rag-workflow

A minimal, fully offline implementation of **Corrective RAG (CRAG)** as an
event-driven workflow: retrieve, *grade* every retrieved passage for
relevance, keep only what passes, and fall back to web search when the local
knowledge base can't answer — then generate from whichever context survived.

## What it does and why

Plain RAG stuffs whatever the vector store returns into the prompt. When the
question falls outside the indexed documents, retrieval still returns
*something*, and the generator confidently answers from marginally related
context. Corrective RAG inserts a self-assessment step:

1. **Retrieve** top-k passages from the vector index.
2. **Grade** each passage for relevance to the query.
3. **Route**: keep only relevant passages; if none survive, run a
   **corrective web search** instead.
4. **Synthesize** the final answer from the surviving context, with sources.

The pipeline is written as small handlers that consume one event and emit
the next (`QueryEvent -> RetrieveEvent -> GradeEvent -> ...`), the same
shape as [LlamaIndex Workflows](https://docs.llamaindex.ai/en/stable/module_guides/workflow/)
but with zero framework code, so the control flow is fully visible.

Everything is deterministic and key-free by default: the vector store is a
TF-IDF index (stand-in for [Milvus](https://github.com/milvus-io/milvus)),
the grader is a scoring heuristic (swap in an LLM judge via
`OPENAI_API_KEY`), the generator is extractive (swap in a local model via
[Ollama](https://github.com/ollama/ollama)), and web search is an offline
mock (swap in [Firecrawl](https://github.com/mendableai/firecrawl) search or
use the built-in `--live` DuckDuckGo mode). For tracing/evaluation in a real
deployment, see [Opik](https://github.com/comet-ml/opik).

Paper: [Corrective Retrieval Augmented Generation
(arXiv:2401.15884)](https://arxiv.org/abs/2401.15884).

## Code map

| File | Responsibility |
|---|---|
| `docs.py` | Demo data: the local knowledge base (`LOCAL_DOCS`) and canned web snippets (`WEB_SNIPPETS`) for the offline fallback. |
| `index.py` | `VectorIndex` — TF-IDF + cosine search, the vector-database stand-in. |
| `grader.py` | The corrective step: heuristic relevance grader (default) and an optional OpenAI-compatible LLM grader (env var `OPENAI_API_KEY`, placeholder only). |
| `websearch.py` | Fallback source: `MockWebSearch` (offline, default) and `DuckDuckGoSearch` (`--live`, keyless Instant Answer API). |
| `workflow.py` | Event dataclasses + `CorrectiveRagWorkflow`: the retrieve → grade → route → synthesize engine with a step-by-step trace. |
| `main.py` | CLI entry point (`--demo`, `--live`, `--grader llm`). |

## Architecture

```mermaid
flowchart TD
    Q[QueryEvent] --> R[retrieve<br/>TF-IDF vector index]
    D[(Local docs)] --> R
    R --> G[grade each passage<br/>relevant / irrelevant]
    G --> RT{any relevant<br/>context kept?}
    RT -->|yes| S[synthesize answer<br/>from local context]
    RT -->|no| W[corrective web search<br/>mock or DuckDuckGo]
    W --> S2[synthesize answer<br/>from web context]
    S --> A[StopEvent: answer + sources]
    S2 --> A
```

## Run it

```bash
pip install -r requirements.txt

python main.py --demo
# query 1 is answered from the indexed docs;
# query 2 ("Who won the 2022 FIFA World Cup?") is graded irrelevant against
# every retrieved passage and routes through the web-search fallback.

python main.py "Why use a reranker on retrieved passages?"
python main.py --live "Who won the 2022 FIFA World Cup?"   # real web fallback
OPENAI_API_KEY=sk-your-key-here python main.py --grader llm --demo  # LLM judge
```

`OPENAI_API_KEY` is only read from the environment and only for the optional
`--grader llm` path; nothing in this repo requires a real key.
