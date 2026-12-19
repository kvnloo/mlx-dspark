"""Print per-rep tok/s grouped by (arm, block, workload) for a receipts file. Read-only."""
import json
import sys

by = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("tok_per_s"):
        by.setdefault((r.get("arm"), r.get("block"), r.get("workload")), []).append(round(r["tok_per_s"]))
for k, v in sorted(by.items(), key=str):
    print(k, v)
