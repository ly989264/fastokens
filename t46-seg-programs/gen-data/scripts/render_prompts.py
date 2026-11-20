#!/usr/bin/env python3
"""Render a kit/ workload jsonl into the strings the tokenizer receives.

  python render_prompts.py --workload ../kit/workload/seed0.jsonl \
      --out ../kit/workload/seed0.glm-5.2.prompts [--expect-sha256 HEX]

Each request's OpenAI messages are turned back into workload.py's message form
and rendered with kit/scripts/glm52_render.py: pure Python, no transformers, no
Jinja, and byte for byte the string GLM-5.2's real template produces (the top-down
loop's prompts come from the same function). Rendering happens once per machine,
here, so that a timed process only reads prompts and encodes them.

Replay order is the order of the output file: the warm-up request, then the
clients round-robin (each client's requests stay in order), as a server sees
them; examples/agent/bench.py's "server" scenario interleaves the same way.

Record format, repeated to the end of the file:
  <client> <key> <payload bytes>\\n<payload: the prompt in UTF-8>\\n
client -1 is the warm-up request. Standard library only.
"""
import argparse
import hashlib
import json
import os
import sys

# gen-data: glm52_render.py and vllm_tok_bench.py sit next to this file.
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from glm52_render import render_glm52  # noqa: E402
# Two file helpers only: vllm_tok_bench.py imports vLLM inside its server code, not at import time.
from vllm_tok_bench import read_line, scan_workload  # noqa: E402


def from_openai(msgs):
    """The inverse of vllm_tok_bench.to_openai, for what the renderer reads."""
    out = []
    for m in msgs:
        if m["role"] == "assistant" and m.get("tool_calls"):
            m = dict(m, tool_calls=[{"id": c["id"], "name": c["function"]["name"],
                                     "arguments": json.loads(c["function"]["arguments"])}
                                    for c in m["tool_calls"]])
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clients", type=int, default=16)
    ap.add_argument("--expect-sha256", help="exit 1 if the written file's sha256 differs")
    a = ap.parse_args()
    warm, per = scan_workload(a.workload, a.clients)
    h = hashlib.sha256()
    n = size = 0
    with open(a.workload, "rb") as src, open(a.out + ".tmp", "wb") as dst:
        def put(client, pos):
            nonlocal n, size
            key, body = read_line(src, pos)
            payload = render_glm52(from_openai(json.loads(body)["messages"])).encode("utf-8")
            rec = f"{client} {key} {len(payload)}\n".encode() + payload + b"\n"
            h.update(rec)
            dst.write(rec)
            n += 1
            size += len(rec)
        put(-1, warm)
        for i in range(max(map(len, per.values()))):
            for c in range(a.clients):
                if i < len(per[c]):
                    put(c, per[c][i])
    os.replace(a.out + ".tmp", a.out)
    digest = h.hexdigest()
    print(f"{a.out}: {n - 1} requests + 1 warm-up, {size / 1e9:.2f} GB")
    print(f"sha256 {digest}")
    if a.expect_sha256:
        ok = digest == a.expect_sha256
        print(f"expected {a.expect_sha256}: {'MATCH' if ok else 'MISMATCH'}")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
