# RAG Application with Gemini

## Objective

Build a small RAG application that answers questions about foundational AI topics using Wikipedia articles as the knowledge base. The three sources cover RAG itself, Large Language Models, and the Transformer architecture — the concepts most likely to come up in questions about how modern AI systems work.

## Document Collection

| # | Title | URL |
|---|---|---|
| 1 | Retrieval-Augmented Generation | https://en.wikipedia.org/wiki/Retrieval-augmented_generation |
| 2 | Large Language Model | https://en.wikipedia.org/wiki/Large_language_model |
| 3 | Transformer Architecture | https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture) |

Wikipedia was chosen because the articles are freely licensed, stable, and detailed enough to answer technical questions without needing to scrape paywalled sources.

## Architecture

```
[Wikipedia URLs]
      |
      v
[WebBaseLoader] --> LangChain Documents (metadata: title, url, source_id)
      |
      v
[RecursiveCharacterTextSplitter] --> chunks (size=1000, overlap=150)
      |
      v
[models/gemini-embedding-001]
      |
      v
[Chroma] <-- persisted in chroma_db/
      |
      v
[Retriever (k=4)]
      |
      +-------------------+-------------------+
      |                                       |
      v                                       v
[RAG Chain]                             [RAG Agent]
retrieve → prompt → gemini-3.6-flash    ReAct: decides when to retrieve
```

## Models

- Chat: `gemini-3.6-flash`
- Embeddings: `models/gemini-embedding-001`

## Installation

```bash
git clone <repo-url>
cd Homework-Building-a-RAG-Application-with-Gemini-nicolas
pip install -r requirements.txt
cp .env.example .env
# add your GOOGLE_API_KEY to .env
jupyter notebook notebooks/rag_application.ipynb
```

## Environment Variables

| Variable | Description |
|---|---|
| `GOOGLE_API_KEY` | Gemini Developer API key |

## Design Decisions

**Chunk size 1000 / overlap 150** — keeps paragraph-level context together while the overlap prevents sentences from being cut at chunk boundaries.

**Top-k = 4** — enough chunks to cover multi-part questions without making the prompt too long.

**Grounding instruction** — the prompt explicitly tells the model to use only the retrieved context and to say when something is missing. This prevents the model from filling gaps with its own parametric knowledge.

## Evaluation

**Q1 — What problem does RAG solve?**  
Source: wiki_rag. The chunks had a direct answer. The model's response was accurate and fully grounded.

**Q2 — How does attention improve over RNNs?**  
Source: wiki_transformer. The article explains attention well but doesn't benchmark it against RNNs directly. The answer was partially grounded — correct on attention, incomplete on the comparison.

**Q3 — What is the exact training cost of GPT-4 in USD?**  
Source: none. No chunk contained this. The model said the information wasn't in the context, which is the right behavior.

Retrieval worked well for Q1. The failure in Q2 is a coverage problem — the source just doesn't have that comparison. Adding an article on RNNs or sequence models would fix it.

## Chain vs Agent

Both were run on Q1 and produced the same answer from the same chunks.

The chain always retrieves, builds the prompt, and calls the model — straightforward and predictable. The agent uses ReAct, so it reasons about whether to retrieve before doing it, and you can see those steps in the output.

For this use case the chain is the better choice. Every question here needs retrieval, so the agent's reasoning step doesn't change anything. The agent would be worth using if some questions could be answered without looking anything up, or if the task required multiple retrieval steps.

## Limitations

- Wikipedia articles are long and include a lot of noise (references, navigation text). Targeting specific sections would improve chunk quality.
- The current sources don't cover sequence models, so comparative questions about RNNs vs Transformers can't be fully answered.
- A reranker would help when multiple chunks are retrieved but only one or two are actually relevant.
