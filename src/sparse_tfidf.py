import argparse
import time
import numpy as np
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.utils import read_json, read_jsonl


# TF-IDF index over chunk texts
def build_index(chunks):
    texts = [c.get("text", "") for c in chunks]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
    )
    X = vectorizer.fit_transform(texts)
    return vectorizer, X


# return top_k most similar chunks
def top_k(vectorizer, X, chunks, query, k, min_score):
    q_vec = vectorizer.transform([query])
    
    # sort indices by similarity
    sims = cosine_similarity(q_vec, X).flatten()
    idxs = sims.argsort()[::-1]

    hits = []
    for i in idxs:
        score = float(sims[i])
        
        # cutoff
        if score < min_score:
            break

        c = chunks[i]
        hits.append({
            "score": score,
            "doc_id": c.get("doc_id"),
            "chunk_id": c.get("chunk_id"),
            "title": c.get("title"),
            "text": c.get("text"),
        })

        if len(hits) >= k:
            break

    return hits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", default="data/chunks.jsonl")
    parser.add_argument("--questions", default="data/questions.json")
    parser.add_argument("--q", default="", help="Run a specific query")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--min_score", type=float, default=0.02)
    args = parser.parse_args()

    print(f"Loading {args.chunks}...")
    # load chunk data
    chunks = read_jsonl(args.chunks)
    if not chunks:
        raise ValueError("chunks.jsonl is empty")

    # timing is useful for index size checks
    t0 = time.time()
    vectorizer, X = build_index(chunks)
    print(f"Index built in {time.time() - t0:.2f}s ({X.shape[0]} chunks)")

    # determine queries to run
    queries = []
    if args.q.strip():
        queries.append(args.q.strip())
    else:
        # fallback to first few questions
        qs = read_json(args.questions)
        if qs:
            queries = qs[:3]
    
    if not queries:
        print("No queries found.")
        return

    # batch search
    for q in queries:
        print(f"\nQuery: {q}")
        hits = top_k(vectorizer, X, chunks, q, args.k, args.min_score)

        if not hits:
            print("  No matches.")
            continue

        for h in hits:
            txt = (h.get("text") or "").replace("\n", " ")
            print(
                f"  [{h['score']:.3f}] {h['doc_id']}#{h['chunk_id']} | {txt[:100]}..."
            )


if __name__ == "__main__":
    main()