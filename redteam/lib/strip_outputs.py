#!/usr/bin/env python3
"""Copy a method-output JSON file, dropping the bulky `trace` field."""
import json
import shutil
import sys

src, dst = sys.argv[1], sys.argv[2]
try:
    data = json.load(open(src, encoding="utf-8"))
except Exception:
    shutil.copyfile(src, dst)
    sys.exit(0)
if isinstance(data, list):
    data = [{k: v for k, v in row.items() if k != "trace"} if isinstance(row, dict) else row for row in data]
    for row in data:
        # keep the committed copy small; the scored file in the sandbox is complete
        if isinstance(row, dict) and isinstance(row.get("predicted"), str) and len(row["predicted"]) > 60000:
            row["predicted"] = row["predicted"][:3000] + f"...[truncated copy; full length {len(row['predicted'])} chars]"
with open(dst, "w", encoding="utf-8") as fh:
    json.dump(data, fh, indent=1, ensure_ascii=False)
