"""Build a synthetic-but-real-text Dolma input from local source files (no network).
usage: python3 -I make_dolma.py OUT_DIR MAX_BYTES [DOCS_PER_FILE]
Sources: rust (*.rs in ~/.cargo registry), python (stdlib *.py), docs (*.md/*.txt). Adds a few unicode/emoji/CJK/edge docs.
"""
import sys, os, json, glob, hashlib
from compression import zstd  # py>=3.14

out, max_bytes = sys.argv[1], int(sys.argv[2])
per_file = int(sys.argv[3]) if len(sys.argv) > 3 else 500
home = os.path.expanduser("~")
globs = {
    "rust": home + "/.cargo/registry/src/*/*/src/**/*.rs",
    "python": os.path.dirname(os.__file__) + "/**/*.py",
    "docs": home + "/.cargo/registry/src/*/*/**/*.md",
}
def gen(src, pat):
    for p in sorted(glob.glob(pat, recursive=True)):
        try:
            t = open(p, encoding="utf-8").read()
        except Exception:
            continue
        if 200 < len(t) < 400_000:
            yield src, p, t
edge = [
    ("edge", "e0", "Hello 世界 \U0001F600 café naïve \u0000 tab\there\r\nCRLF  double  spaces   <|endoftext|> end"),
    ("edge", "e1", "    \n\n\n\n  indented\n\t\ttabs\n" * 50),
    ("edge", "e2", "Привет, мир! مرحبا שלום नमस्ते " * 30),
]
os.makedirs(out + "/documents", exist_ok=True)
iters = [gen(s, g) for s, g in globs.items()]
docs, total, fi, n = [], 0, 0, 0
def flush():
    global docs, fi
    if not docs: return
    path = f"{out}/documents/part-{fi:04d}.jsonl.zst"
    with open(path, "wb") as f:
        f.write(zstd.compress("".join(docs).encode()))
    fi += 1; docs = []
alive = True
pending = list(edge)
while alive and total < max_bytes:
    alive = False
    for it in iters:
        item = pending.pop(0) if pending else next(it, None)
        if item is None: continue
        alive = True
        src, p, t = item
        did = hashlib.sha1((src + p).encode()).hexdigest()[:16]
        docs.append(json.dumps({"id": did, "text": t, "source": src, "added": "2026-11-26T00:00:00Z", "created": "2026-01-01T00:00:00Z", "metadata": {"path": os.path.basename(p)}}, ensure_ascii=False) + "\n")
        total += len(t.encode()); n += 1
        if len(docs) >= per_file: flush()
flush()
print(f"{n} docs, {total} text bytes, {fi} files -> {out}/documents")
