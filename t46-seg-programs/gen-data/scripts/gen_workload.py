#!/usr/bin/env python3
"""Write the traffic that vllm_tok_bench.py --workload replays, as one jsonl.

The requests come from workload.py (unchanged, from fastokens main 41b9c47):
opencode-style sessions that re-send the whole history every step, drop old
reasoning in the template, auto-compact once the history passes --compact-at
characters (500,000 here, so that the prompt-length distribution is close to
the one measured on the user's own traffic; workload.py's and
vllm_tok_bench.py's default is 700,000, see the README). Each client
replays its own sessions one after another, exactly the session seeds
vllm_tok_bench.py's clients would use (client c: 1000*c + seed, then +1, +2 ...),
and every body is built the way vllm_tok_bench.py builds it.

One deviation from a cold start, so that a measurement window of any length sees
sessions at every stage of their compaction cycle, like a server that has been
running for a while: client c starts its first session at request
floor(c * L / clients), L being that session's request count. Nothing in
workload.py's random sequences changes; the skipped requests are just not sent.

Line format (gen order: the warm-up line, then client 0's lines, client 1's ...):
  {"client":C,"key":"SEED:I","body":{...OpenAI chat-completions request...}}
client -1 is the warm-up request every server sends to itself before timing
(vllm_tok_bench.py's own: request 29 of session 999, no "stream").

Needs only the Python standard library and git: the corpus is read from a git
repository that contains commit 66e634f3 (the kit's data/corpus-66e634f3.bundle).

  python3 gen_workload.py --corpus-repo DIR --seed 0 --out workload/seed0.jsonl
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import workload  # noqa: E402
from vllm_tok_bench import to_openai  # noqa: E402



def client_requests(c, a):
    """[(key, messages)] that client c sends, in order."""
    out = []
    for j in range(a.sessions):
        seed = 1000 * c + a.seed + j
        reqs = list(workload.session_requests(seed, compact_at=a.compact_at))
        start = (c * len(reqs)) // a.clients if j == 0 and a.stagger else 0
        out += [(f"{seed}:{i}", reqs[i]) for i in range(start, len(reqs))]
    return out


def write_workload(a):
    tools = [{"type": "function", "function": t} for t in workload.tools()]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    h = hashlib.sha256()
    counts, size = {}, 0
    with open(a.out + ".tmp", "wb") as f:
        def put(c, key, body):
            nonlocal size
            line = f'{{"client":{c},"key":"{key}","body":{body}}}\n'.encode()
            h.update(line)
            f.write(line)
            size += len(line)
        warm = list(workload.session_requests(999, max_requests=30))[-1]
        put(-1, "999:29", json.dumps({"model": "m", "messages": to_openai(warm), "tools": tools}))
        for c in range(a.clients):
            reqs = client_requests(c, a)
            for key, msgs in reqs:
                put(c, key, json.dumps({"model": "m", "messages": to_openai(msgs), "tools": tools, "stream": True},
                                       ensure_ascii=False))
            counts[c] = len(reqs)
            print(f"  client {c:2d}: {len(reqs)} requests", flush=True)
    os.replace(a.out + ".tmp", a.out)
    digest = h.hexdigest()
    meta = {"file": os.path.basename(a.out), "sha256": digest, "bytes": size, "seed": a.seed,
            "clients": a.clients, "sessions_per_client": a.sessions, "stagger": a.stagger,
            "compact_at": a.compact_at, "requests_per_client": counts, "corpus_commit": workload.CORPUS_COMMIT,
            "workload_py_sha256": hashlib.sha256(open(workload.__file__, "rb").read()).hexdigest()}
    with open(a.out + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{a.out}: {sum(counts.values())} requests + 1 warm-up, {size / 1e9:.2f} GB")
    print(f"sha256 {digest}")
    return digest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus-repo", required=True, help="git repository that contains commit 66e634f3")
    ap.add_argument("--seed", type=int, default=0, help="vllm_tok_bench.py --seed: client c's first session seed is 1000*c+seed")
    ap.add_argument("--clients", type=int, default=16)
    ap.add_argument("--sessions", type=int, default=4, help="sessions per client")
    ap.add_argument("--compact-at", type=int, default=500_000,
                    help="characters of history at which a session auto-compacts (workload.py's default: 700000)")
    ap.add_argument("--no-stagger", dest="stagger", action="store_false",
                    help="start every client at request 0 of its first session")
    ap.add_argument("--out", required=True, help="the jsonl to write")
    ap.add_argument("--expect-sha256", help="exit 1 if the written file's sha256 differs")
    a = ap.parse_args()
    workload.REPO = os.path.abspath(a.corpus_repo)  # where workload.corpus() runs git
    digest = write_workload(a)
    if a.expect_sha256:
        ok = digest == a.expect_sha256
        print(f"expected {a.expect_sha256}: {'MATCH' if ok else 'MISMATCH'}")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
