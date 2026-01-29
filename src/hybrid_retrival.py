import argparse
import os
import time

from dotenv import load_dotenv
from openai import OpenAI

from src.utils import read_json, read_jsonl
from src.sparse_tfidf import build_index, top_k
from src.dense_openai import load_or_build_index, normalize_rows, get_embeddings, dense_search


load_dotenv()

# fuse tfidf + dense using rrf
def mix_rrf(tfidf_hits, dense_hits, k_final, rrf_k):
    fused = {}

    def add(hits, name):
        for rank, h in enumerate(hits, start=1):
            key = (h.get("doc_id"), h.get("chunk_id"))

            if key not in fused:
                fused[key] = {
                    "doc_id": h.get("doc_id"),
                    "chunk_id": h.get("chunk_id"),
                    "title": h.get("title"),
                    "text": h.get("text"),
                    "rrf": 0.0,
                    "from": [],
                }

            fused[key]["rrf"] += 1.0 / (rrf_k + rank)

            if name not in fused[key]["from"]:
                fused[key]["from"].append(name)

    add(tfidf_hits, "tfidf")
    add(dense_hits, "dense")

    out = list(fused.values())
    out.sort(key=lambda x: x["rrf"], reverse=True)
    return out[:k_final]


def pick_queries(args):
    if args.q.strip():
        return [args.q.strip()]

    questions = read_json(args.questions)
    if not questions:
        return []

    return questions[: args.limit]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", default="data/chunks.jsonl")
    parser.add_argument("--questions", default="data/questions.json")
    parser.add_argument("--q", default="")

    parser.add_argument("--k_final", type=int, default=3)
    parser.add_argument("--k_tfidf", type=int, default=10)
    parser.add_argument("--k_dense", type=int, default=10)

    parser.add_argument("--min_tfidf", type=float, default=0.02)
    parser.add_argument("--min_dense", type=float, default=0.45)
    parser.add_argument("--rrf_k", type=int, default=60)

    parser.add_argument("--embed_model", default="text-embedding-3-small")
    parser.add_argument("--cache", default="cache/chunk_embeddings.npz")
    parser.add_argument("--batch_size", type=int, default=100)

    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--show", type=int, default=160)
    args = parser.parse_args()

    chunks = read_jsonl(args.chunks)
    if not chunks:
        raise ValueError("chunks.jsonl is empty")

    queries = pick_queries(args)
    if not queries:
        print("No queries found.")
        return
    
    # Build the keyword index
    t0 = time.time()
    vectorizer, X = build_index(chunks)
    print(f"TF-IDF ready in {time.time() - t0:.2f}s ({X.shape[0]} chunks)")

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Missing OPENAI_API_KEY.")

    client = OpenAI()
    
    # Reuse embeddings 
    t1 = time.time()
    raw = load_or_build_index(
        client=client,
        chunks=chunks,
        model=args.embed_model,
        cache_path=args.cache,
        batch_size=args.batch_size,
    )
    index = normalize_rows(raw)
    print(f"Dense ready in {time.time() - t1:.2f}s {index.shape}")

    for q in queries:
        print(f"\nQuery: {q}")
        t_start = time.time()

        tfidf_hits = top_k(
            vectorizer,
            X,
            chunks,
            q,
            k=args.k_tfidf,
            min_score=args.min_tfidf,
        )

        q_vec = get_embeddings(client, [q], args.embed_model)[0]
        dense_hits = dense_search(
            index,
            q_vec,
            chunks,
            k=args.k_dense,
            min_score=args.min_dense,
        )

        fused = mix_rrf(
            tfidf_hits=tfidf_hits,
            dense_hits=dense_hits,
            k_final=args.k_final,
            rrf_k=args.rrf_k,
        )

        ms = int((time.time() - t_start) * 1000)

        print("Top matches (hybrid):")
        if not fused:
            print("  No matches.")
            print(f"  (took {ms}ms)")
            continue

        for h in fused:
            txt = (h.get("text") or "").replace("\n", " ")
            src = ",".join(h.get("from") or [])
            print(f"- {h['doc_id']}#{h['chunk_id']} rrf={h['rrf']:.4f} from={src} | {txt[: args.show]}...")

        print(f"  (took {ms}ms)")


if __name__ == "__main__":
    main()
