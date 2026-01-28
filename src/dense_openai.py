import argparse
import os
import time
import numpy as np
from tqdm import tqdm
from dotenv import load_dotenv
from openai import OpenAI

from src.utils import read_json, read_jsonl, ensure_dir


load_dotenv()

# OpenAI embeddings API
def get_embeddings(client, texts, model):
    # striping newlines 
    clean_texts = [t.replace("\n", " ") for t in texts]
    
    resp = client.embeddings.create(
        model=model,
        input=clean_texts,
    )
    return [d.embedding for d in resp.data]


def normalize_rows(X):
    # l2 norm for cosine sim
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return X / norms


def load_or_build_index(client, chunks, model, cache_path, batch_size):
    # If cache exists and matches current chunk count then reuse it
    if os.path.exists(cache_path):
        data = np.load(cache_path, allow_pickle=False)
        embs = data["embeddings"]
        
        if embs.shape[0] == len(chunks):
            print(f"Loaded cache: {cache_path}")
            return embs
        # cache exists but stale
        print("Cache exists but chunk count is changed")

    texts = [c.get("text", "") for c in chunks]
    all_vecs = []

    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch = texts[i : i + batch_size]
        vecs = get_embeddings(client, batch, model)
        all_vecs.extend(vecs)

    embs = np.array(all_vecs, dtype=np.float32)

    ensure_dir(os.path.dirname(cache_path))
    np.savez(cache_path, embeddings=embs)
    
    return embs


def dense_search(index, query_vec, chunks, k, min_score):
    # assume index is pre normalized
    q = np.array(query_vec, dtype=np.float32)
    q_norm = q / (np.linalg.norm(q) + 1e-12)

    # fast dot product
    sims = index @ q_norm
    idxs = np.argsort(sims)[::-1]

    hits = []
    for i in idxs:
        score = float(sims[i])
        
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
    parser.add_argument("--q", default="", help="Single query override")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--min_score", type=float, default=0.45)
    parser.add_argument("--embed_model", default="text-embedding-3-small")
    parser.add_argument("--cache", default="cache/chunk_embeddings.npz")
    parser.add_argument("--batch_size", type=int, default=100)
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Missing OPENAI_API_KEY")

    print(f"Loading {args.chunks}...")
    chunks = read_jsonl(args.chunks)
    if not chunks:
        raise ValueError("chunks file is empty")

    client = OpenAI()

    # load raw embeddings
    raw_embs = load_or_build_index(
        client=client,
        chunks=chunks,
        model=args.embed_model,
        cache_path=args.cache,
        batch_size=args.batch_size,
    )
    
    # normalize 
    index = normalize_rows(raw_embs)
    print(f"Index ready: {index.shape}")

    queries = []
    if args.q.strip():
        queries.append(args.q.strip())
    else:
        qs = read_json(args.questions)
        if qs:
            queries = qs[:3]

    if not queries:
        print("No queries to run.")
        return

    # search loop
    for q_text in queries:
        print(f"\nQuery: {q_text}")
        
        t0 = time.time()
        # [0] because api returns list
        q_vec = get_embeddings(client, [q_text], args.embed_model)[0]
        hits = dense_search(index, q_vec, chunks, args.k, args.min_score)
        lat = (time.time() - t0) * 1000

        if not hits:
            print("  No matches.")
            continue

        for h in hits:
            txt = (h.get("text") or "").replace("\n", " ")
            print(
                f"  [{h['score']:.4f}] {h['doc_id']}#{h['chunk_id']} | {txt[:100]}..."
            )
        print(f"  (search took {lat:.0f}ms)")


if __name__ == "__main__":
    main()

