# RAG Application with Gemini

## Objective

This project builds a small RAG pipeline that answers questions about foundational AI topics. The knowledge base is three Wikipedia articles: one on RAG, one on LLMs, and one on the Transformer architecture.

## Sources

| # | Title | URL |
|---|---|---|
| 1 | Retrieval-Augmented Generation | https://en.wikipedia.org/wiki/Retrieval-augmented_generation |
| 2 | Large Language Model | https://en.wikipedia.org/wiki/Large_language_model |
| 3 | Transformer Architecture | https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture) |

Wikipedia articles are freely licensed and stable enough to use as a knowledge base without dealing with paywalls or scraping restrictions.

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
[Chroma] --> persisted in chroma_db/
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
git clone https://github.com/nicoparrado123/Homework-Building-a-RAG-Application-with-Gemini-nicolas.git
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

Chunk size is 1000 with 150 overlap. That size keeps most paragraphs together in a single chunk, and the overlap means a sentence cut at the end of one chunk will appear at the start of the next.

Top-k is 4. That's enough to cover questions that touch multiple concepts without making the prompt too long.

The prompt tells the model to answer only from the retrieved context and to say explicitly when something is missing. Without that instruction the model tends to fill gaps from its training data, which makes it harder to tell what actually came from the sources.

## Evaluation

**Q1 — What problem does RAG solve?**
Source: wiki_rag. The article had a direct answer and the retrieved chunks covered it well. The response was accurate and stayed within the context.

**Q2 — How does attention improve over RNNs?**
Source: wiki_transformer. The article explains how attention works but doesn't directly compare it to RNNs in any quantitative way. The model answered the attention part correctly but couldn't make the comparison because the source doesn't either.

**Q3 — What is the exact training cost of GPT-4 in USD?**
Source: none. The chunks had training cost figures for other models but not GPT-4. The model said the information wasn't there, which is the correct behavior.

Q1 worked well. Q2 is a source coverage issue, not a retrieval issue — adding an article on RNNs would fix it.

## Chain vs Agent

Both ran on Q1 and got the same answer from the same chunks.

The chain always retrieves, builds the prompt, and calls the model. The agent uses ReAct so it decides whether to retrieve before doing anything, and you can see that reasoning in the output.

For this use case the chain is the better option. Every question here needs retrieval anyway, so the agent's extra step doesn't change the result. The agent would make more sense if some questions could be answered without looking anything up.

## Limitations

- Wikipedia articles include a lot of noise — references, navigation text, disambiguation sections. Targeting specific sections would give cleaner chunks.
- The sources don't cover RNNs or sequence models, so comparative questions in that area can't be fully answered.
- With k=4 you sometimes get chunks that are topically close but not the most relevant. A reranker would help filter those out.
