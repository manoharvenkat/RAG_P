import argparse
import os
import time

from dotenv import load_dotenv
from openai import OpenAI

from src.utils import read_json, read_jsonl, ensure_dir, write_jsonl
from src.sparse_tfidf import build_index, top_k
from src.dense_openai import load_or_build_index, normalize_rows, get_embeddings, dense_search
from src.hybrid_retrieval import mix_rrf


load_dotenv()


def pick_questions(args):
    # allow single query run 
    if args.q.strip():
        return [args.q.strip()]

    data = read_json(args.questions)
    if not data:
        return []

    if isinstance(data, list):
        return data[: args.limit]

    if isinstance(data, dict) and "questions" in data:
        return data["questions"][: args.limit]

    return []


def pack_evidence(hits, max_chars):
    # keep prompt size under control
    blocks = []
    used = 0

    for h in hits:
        doc_id = h.get("doc_id")
        chunk_id = h.get("chunk_id")
        title = h.get("title") or ""
        text = (h.get("text") or "").strip()

        block = f"[{doc_id}#{chunk_id}] {title}\n{text}".strip()

        if used + len(block) > max_chars:
            break

        blocks.append(block)
        used += len(block) + 2

    return "\n\n".join(blocks)


def pull_context(client, question, chunks, vectorizer, X, dense_index, args):
    # keyword hits for the exact matches
    kw_hits = top_k(
        vectorizer,
        X,
        chunks,
        question,
        k=args.k_kw,
        min_score=args.cut_kw,
    )

    # semantic hits for paraphrases
    q_vec = get_embeddings(client, [question], args.embed_model)[0]
    vec_hits = dense_search(
        dense_index,
        q_vec,
        chunks,
        k=args.k_vec,
        min_score=args.cut_vec,
    )

    # small fusion for ranking
    fused = mix_rrf(
        tfidf_hits=kw_hits,
        dense_hits=vec_hits,
        k_final=args.k_final,
        rrf_k=args.rrf_k,
    )

    return fused

def ask_chat(client, model, question, evidence_text):
    if not evidence_text.strip():
        return "Not found in provided documents."

    system = (
        "Answer using only the excerpts.\n"
        "If it’s not clearly in the excerpts, say: Not found in provided documents.\n"
        "Add citations like [FIN2#0]. Keep it short."
    )

    user = (
        f"Question:\n{question}\n\n"
        f"Excerpts:\n{evidence_text}\n\n"
        "Answer (with citations):"
    )

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
    )

    return resp.choices[0].message.content.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", default="data/chunks.jsonl")
    parser.add_argument("--questions", default="data/questions.json")
    parser.add_argument("--out", default="results/answers.jsonl")
    parser.add_argument("--q", default="")

    parser.add_argument("--k_final", type=int, default=3)
    parser.add_argument("--k_kw", type=int, default=14)
    parser.add_argument("--k_vec", type=int, default=7)

    parser.add_argument("--cut_kw", type=float, default=0.02)
    parser.add_argument("--cut_vec", type=float, default=0.42)
    parser.add_argument("--rrf_k", type=int, default=55)

    parser.add_argument("--embed_model", default="text-embedding-3-small")
    parser.add_argument("--cache", default="cache/chunk_embeddings.npz")
    parser.add_argument("--batch_size", type=int, default=100)

    parser.add_argument("--chat_model", default="gpt-4o-mini")
    parser.add_argument("--max_ctx_chars", type=int, default=3800)

    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--show", type=int, default=140)
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Missing OPENAI_API_KEY. Put it in .env as OPENAI_API_KEY=...")

    print(f"Loading {args.chunks}...")
    chunks = read_jsonl(args.chunks)
    if not chunks:
        raise ValueError("chunks.jsonl is empty")

    questions = pick_questions(args)
    if not questions:
        print("No questions found.")
        return

    client = OpenAI()

    t0 = time.time()
    vectorizer, X = build_index(chunks)
    print(f"TF-IDF ready in {time.time() - t0:.2f}s ({X.shape[0]} chunks)")

    raw = load_or_build_index(
        client=client,
        chunks=chunks,
        model=args.embed_model,
        cache_path=args.cache,
        batch_size=args.batch_size,
    )
    dense_index = normalize_rows(raw)
    print(f"Dense ready {dense_index.shape}")

    out_rows = []
    for q in questions:
        print(f"\nQ: {q}")
        t1 = time.time()

        hits = pull_context(client, q, chunks, vectorizer, X, dense_index, args)
        ctx = pack_evidence(hits, max_chars=args.max_ctx_chars)
        ans = ask_chat(client, args.chat_model, q, ctx)

        ms = int((time.time() - t1) * 1000)
        sources = [f"{h.get('doc_id')}#{h.get('chunk_id')}" for h in hits]

        print(f"A: {ans}")
        if sources:
            print("Sources:", ", ".join(sources))

        if hits:
            top = hits[0]
            top_txt = (top.get("text") or "").replace("\n", " ")
            print(f"Top hit: {top.get('doc_id')}#{top.get('chunk_id')} | {top_txt[:args.show]}...")

        print(f"(took {ms}ms)")

        out_rows.append(
            {
                "question": q,
                "answer": ans,
                "sources": sources,
            }
        )

    ensure_dir(os.path.dirname(args.out))
    write_jsonl(args.out, out_rows)
    print(f"\nWrote answers -> {args.out}")


if __name__ == "__main__":
    main()