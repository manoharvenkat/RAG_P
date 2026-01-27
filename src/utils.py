import json
import os

# read json 
def read_json(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Missing file: {filepath}")

    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)
    
# Ensure a directory exist
def ensure_dir(path):
    if path and not os.path.exists(path):
        os.makedirs(path)


def write_jsonl(filepath, rows):
    parent = os.path.dirname(filepath)
    ensure_dir(parent)

    with open(filepath, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def read_jsonl(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Missing file: {filepath}")

    rows = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    return rows