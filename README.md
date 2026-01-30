# RAG Prototype (Hybrid Retrieval + Grounded Answers)

A small prototype that answers questions using a provided set of internal documents.

The flow is simple:
- chunk the documents into clean pieces
- retrieve the best chunks for a question (keyword + semantic)
- generate an answer using only the retrieved text
- return citations showing which doc chunks were used

---

## Problem Framing

You’re given:
- `data/documents.json` (internal docs)
- `data/questions.json` (user questions)

The goal is to build a retrieval + answer pipeline that:
- retrieves relevant content for each question
- generates an answer grounded in that content
- avoids hallucinations

---

## Approach

At a high level, the workflow looks like this:

1. **Chunking**
   - Convert each document into paragraph based chunks.
   - Save chunks with stable IDs so we can cite sources later.

2. **Retrieval (hybrid)**
   - TF-IDF (keyword search) finds exact matches.
   - OpenAI embeddings (semantic search) finds paraphrases.
   - RRF fusion combines both rankings into one final list.

3. **Answer generation**
   - The LLM only sees the retrieved parts.
   - If the answer is not clearly supported, it returns:
     `Not found in provided documents.`
   - Answers include citations like `[DOC_ID#CHUNK_ID]`.

---

## Why hybrid retrieval

So TF-IDF is strong when the question matches the document wording.
And Embeddings are strong when the question is phrased differently.

Instead of picking one, I run both and fuse results using Reciprocal Rank Fusion.
It’s simple and also stable.

---
## Repository structure

```
RAG_P/
├── cache/
│   └── chunk_embeddings.npz
├── data/
│   ├── documents.json                     # raw documents
│   ├── questions.json                     # questions
│   └── chunks.jsonl                    
├── results/
│   └── answers.jsonl
│   
├── src/
│   ├── __init__.py
│   ├── utils.py                           # Shared helpers
│   ├── chunking.py                        # Chunking
│   ├── sparse_tfidf.py                    # Keyword retrieval
│   ├── dense_openai.py                    # Semantic retrieval
│   ├── hybrid_retrival.py                 # Hybrid retrieval 
│   └── LLM_ans.py                         # Full pipeline
├── tests/
│   └── test_hybrid_retrival.py
├── requirements.txt
├── .gitignore
├── .env                                    # API key
└── README.md
```


## Scripts (what each one does)

src/utils.py
- Small helpers used across the repo
- read/write JSON and JSONL
- create directories when needed

src/chunking.py
- Builds data/chunks.jsonl from data/documents.json
- normalizes text formatting
- splits into paragraphs using blank lines
- splits oversized blocks with overlap
- packs paragraphs into chunks with metadata: doc_id, title, chunk_id, text

src/sparse_tfidf.py
- TF-IDF keyword retrieval over data/chunks.jsonl
- builds a TF-IDF matrix over chunk text
- retrieves top-k chunks by cosine similarity
- best for exact terms / policy wording / numbers

src/dense_openai.py
- OpenAI embeddings retrieval over data/chunks.jsonl with caching
- builds embeddings for each chunk and saves cache/chunk_embeddings.npz
- embeds the user query
- retrieves top-k chunks by cosine similarity
- best for paraphrases / semantic matches

src/hybrid_retrival.py
- Hybrid retrieval (TF-IDF + dense) + RRF fusion
- gets TF-IDF hits
- gets dense hits
- fuses using RRF into one final ranked list

src/LLM_ans.py
- Main end-to-end pipeline
- runs hybrid retrieval (TF-IDF + dense + RRF)
- builds a prompt using the top retrieved excerpts
- calls the chat model to answer with citations
- writes results to results/answers.jsonl

---

## How to run

1) Setup

python -m venv .venv
source .venv/bin/activate    # Mac/Linux
# .venv\Scripts\activate     # Windows
pip install -r requirements.txt


2) Add your API key
Create a file named .env in the project root.

Project root should look like:
```
RAG_P/
├── .env
├── README.md
├── requirements.txt
├── data/
├── src/
├── results/
├── cache/
└── tests/
```
Paste this into .env:
OPENAI_API_KEY=your_key_here

3) Chunk the documents (creates data/chunks.jsonl)
python -m src.chunking --docs data/documents.json --out data/chunks.jsonl

4) Generate answers for all questions (main deliverable)
python -m src.LLM_ans --questions data/questions.json --out results/answers.jsonl

Run a single question:
python -m src.LLM_ans --q "When is a receipt required for reimbursements?"

5) Optional: inspect retrieval only

TF-IDF only:
python -m src.sparse_tfidf --q "your question here"

Dense only:
python -m src.dense_openai --q "your question here"

Hybrid retrieval (TF-IDF + dense + RRF):
python -m src.hybrid_retrival --q "your question here"


---

## Tuning (commands)

Chunking (smaller chunks):
python -m src.chunking --max_chars 1200 --overlap_chars 120 --preview 8

Chunking (larger chunks):
python -m src.chunking --max_chars 2000 --overlap_chars 200 --preview 5

TF-IDF (more recall):
python -m src.sparse_tfidf --q "your question" --k 10 --min_score 0.01

TF-IDF (more precision):
python -m src.sparse_tfidf --q "your question" --k 5 --min_score 0.05

Dense (more recall):
python -m src.dense_openai --q "your question" --k 10 --min_score 0.35

Dense (more precision):
python -m src.dense_openai --q "your question" --k 5 --min_score 0.55

Full pipeline (more recall):
python -m src.LLM_ans --q "your question" --k_final 5 --k_kw 20 --k_vec 10 --cut_kw 0.01 --cut_vec 0.35 --rrf_k 55 --max_ctx_chars 4500

Full pipeline (more precision):
python -m src.LLM_ans --q "your question" --k_final 3 --k_kw 12 --k_vec 6 --cut_kw 0.04 --cut_vec 0.55 --rrf_k 55 --max_ctx_chars 3000

---

## Output files

data/chunks.jsonl
- generated by chunking
- one JSON object per chunk

cache/chunk_embeddings.npz
- generated by dense embedding build
- reused across runs

results/answers.jsonl
- generated by src/LLM_ans.py
- one JSON object per question: question, answer, sources

---

## Sample output

Answers are saved at results/answers.jsonl

Each line contains:
- the question
- the generated answer (grounded)
- the list of chunk citations used

Example (one line):
{"question":"When is a receipt required for reimbursements?","answer":"A receipt is required for any single expense over $25 for reimbursements [FIN2#0].","sources":["FIN2#0","FIN2#1","FIN1#0"]}

---

## Assumptions and limitations

Assumptions
- answers exist somewhere in the provided documents
- paragraph based chunking preserves meaning well enough for this doc set
- hybrid retrieval is more reliable than TF-IDF only or embeddings only

Limitations
- the grounding rule is prompt based, not a hard guarantee
- if retrieval misses the right chunk, the answer may be Not found or low quality
- chunk IDs restart at 0 per document

---

## What I’d improve with more time

- stronger grounding: extract exact supporting spans before answering
- better chunk IDs: stable hashing + globally unique IDs
- scaling: switch dense index to FAISS / LanceDB for larger corpora

---

## Cost and Latency

Dense embeddings are the main cost driver on first run (building the cache).
After the cache exists, runs are much cheaper and faster since embeddings are reused.
