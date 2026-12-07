#!/usr/bin/env bash
# Fetch the xECBS Two Robots trials and convert their two seven-joint vectors (degrees) to the
# flat start and goal configurations (radians) read by the two_arm_queries example.
#   scripts/fetch_two_arm_queries.sh [dir=data/xecbs]
set -euo pipefail
dir="${1:-data/xecbs}"
rev=9bb9e494c1827524129d3afcf6f540ce10079830
url="https://raw.githubusercontent.com/yoraish/xecbs_icaps24_experiments/$rev/scalability-2"
sum=79db4b4cfaea64339a1b590bc93fa7eb70fc97c0624636efd759ba9a55675e9d
mkdir -p "$dir"
tmp=$(mktemp -d "$dir/.fetch.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
curl -fsSL "$url/panda_two_circle_test_config.yaml" -o "$tmp/trials.yaml"
python3 - "$tmp" "$sum" <<'PY'
import hashlib
import json
import math
import sys
from pathlib import Path

tmp = Path(sys.argv[1])
data = (tmp / "trials.yaml").read_bytes()
if hashlib.sha256(data).hexdigest() != sys.argv[2]:
    sys.exit("xECBS query checksum mismatch")

# The pinned YAML uses one inline JSON array per arm, ordered panda0 then panda1.
arms = [json.loads(line.split(b":", 1)[1]) for line in data.splitlines()
        if line.lstrip().startswith((b"panda0:", b"panda1:"))]
queries = []
for i in range(0, len(arms), 4):
    a, b, c, d = arms[i:i + 4]
    queries.append({"start": list(map(math.radians, a + b)), "goal": list(map(math.radians, c + d))})
(tmp / "queries.json").write_text(json.dumps(queries) + "\n")
PY
mv "$tmp/queries.json" "$dir/queries.json"
echo "$dir/queries.json"
