# usage: python3 -I check_npy.py OUT_DIR   (needs numpy; plain .npy shards only)
import sys, json, numpy as np
d = sys.argv[1]; m = json.load(open(f"{d}/manifest.json")); tot = 0
for s in m["shards"]:
    a = np.load(f"{d}/{s['name']}", mmap_mode="r"); assert a.ndim == 1 and a.dtype == np.dtype(m["dtype"]), (a.shape, a.dtype)
    idx = [json.loads(l) for l in open(f"{d}/{s['idx']}")]; pos = 0
    for r in idx: assert r["offset"] == pos and (m["eos_id"] is None or a[pos + r["length"] - 1] == m["eos_id"]) and a[pos:pos + r["length"]].max() < m["vocab_size"]; pos += r["length"]
    assert pos == len(a) == s["n_tokens"]; tot += len(a)
assert tot == m["total_tokens"]; print("OK", len(m["shards"]), "shards", tot, "tokens", a.dtype)
