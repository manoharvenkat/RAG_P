import argparse
import re
import statistics
from tqdm import tqdm
from src.utils import read_json, write_jsonl

# regex for blank lines
_BLANK_RE = re.compile(r"\n\s*\n+")


def normalize_text(text):
    if not text:
        return ""
    text = text.replace("\r", "\n")
    lines = (ln.rstrip() for ln in text.split("\n"))
    return "\n".join(lines).strip()


def split_paragraphs(text):
    text = normalize_text(text)
    if not text:
        return []
    return [p.strip() for p in _BLANK_RE.split(text) if p.strip()]


# handles oversized blocks
def split_long_block(block, max_chars, overlap_chars):
    block = (block or "").strip()
    if not block:
        return []

    if len(block) <= max_chars:
        return [block]

    out = []
    start = 0
    n = len(block)

    while start < n:
        end = min(n, start + max_chars)
        
        # Sliding window chunking with overlap
        if end < n:
            window = block[start:end]
            
            # Tries to cut on newline,sentence or punctuations
            cut = -1
            for char in ["\n", ". ", "; ", ", "]:
                idx = window.rfind(char)
                if idx >= int(0.6 * len(window)):
                    cut = idx
                    break
            
            if cut != -1:
                end = start + cut + 1

        chunk = block[start:end].strip()
        if chunk:
            out.append(chunk)

        if end >= n:
            break

        start = max(0, end - overlap_chars)

    return out


# merges small paras
def pack_paragraphs(paragraphs, max_chars):
    chunks = []
    buf = []
    buf_len = 0

    for p in paragraphs:
        # +2 accounts for the double newline
        p_len = len(p)
        added_len = p_len + (2 if buf else 0)

        if buf and (buf_len + added_len > max_chars):
            chunks.append("\n\n".join(buf))
            buf = [p]
            buf_len = p_len
        else:
            buf.append(p)
            buf_len += added_len

    if buf:
        chunks.append("\n\n".join(buf))

    return chunks


def build_chunks(docs, max_chars, overlap_chars):
    all_chunks = []

    for doc in tqdm(docs, desc="Chunking"):
        doc_id = doc.get("id")
        title = doc.get("title") or ""
        content = doc.get("content") or ""

        text = normalize_text(content)
        if not text:
            continue

        paras = split_paragraphs(text)

        # 1. split oversized paragraphs
        expanded = []
        for p in paras:
            if len(p) > max_chars:
                expanded.extend(split_long_block(p, max_chars, overlap_chars))
            else:
                expanded.append(p)

        # 2. pack small pieces
        packed = pack_paragraphs(expanded, max_chars=max_chars)

        for i, chunk_text in enumerate(packed):
            all_chunks.append({
                "doc_id": doc_id,
                "title": title,
                "chunk_id": i,
                "text": chunk_text,
                "len": len(chunk_text)
            })

    return all_chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", default="data/documents.json")
    parser.add_argument("--out", default="data/chunks.jsonl")
    parser.add_argument("--max_chars", type=int, default=1800)
    parser.add_argument("--overlap_chars", type=int, default=200)
    parser.add_argument("--preview", type=int, default=5)
    args = parser.parse_args()

    print(f"Reading {args.docs}...")
    docs = read_json(args.docs)
    
    if not isinstance(docs, list):
        raise ValueError("documents.json should be a list")

    chunks = build_chunks(docs, args.max_chars, args.overlap_chars)
    write_jsonl(args.out, chunks)

    if chunks:
        lens = [c["len"] for c in chunks]
        avg_len = statistics.mean(lens)
        print(f"\nWrote {len(chunks)} chunks to {args.out}")
        print(f"Stats: Avg {avg_len:.0f} chars | Max {max(lens)} chars")

    if args.preview > 0:
        print("\n--- Preview ---")
        for c in chunks[: args.preview]:
            clean_txt = c["text"].replace("\n", " ")
            print(f"- {c['doc_id']}#{c['chunk_id']} | {clean_txt[:120]}...")


if __name__ == "__main__":
    main()