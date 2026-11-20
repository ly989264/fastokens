#!/usr/bin/env python3
"""gen-data: the three file helpers of the CPU kit's kit/scripts/vllm_tok_bench.py that the
traffic generator uses (to_openai, scan_workload, read_line), copied as they are; the rest
of that file (the vLLM replay) is not needed here. See COPY_LEDGER.zh-CN.md."""
import json
import sys


def to_openai(msgs):
    """workload's messages -> OpenAI chat-completions messages."""
    out = []
    for m in msgs:
        if m["role"] == "assistant":
            o = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("reasoning"):
                o["reasoning"] = m["reasoning"]
            if m.get("tool_calls"):
                o["tool_calls"] = [{"id": c["id"], "type": "function", "function": {
                    "name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                    for c in m["tool_calls"]]
            out.append(o)
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def scan_workload(path, clients):
    """kit: byte offsets of the warm-up line and of every client's lines.
    Lines look like {"client":C,"key":"SEED:I","body":{...}} (gen_workload.py)."""
    warm, per = None, {c: [] for c in range(clients)}
    with open(path, "rb") as f:
        pos = 0
        for line in f:
            head = line[:40]
            c = int(head[len(b'{"client":'):head.index(b",")])
            if c < 0:
                warm = pos
            elif c in per:
                per[c].append(pos)
            pos += len(line)
    missing = [c for c, v in per.items() if not v]
    if warm is None or missing:
        sys.exit(f"{path}: no warm-up line or no lines for clients {missing}; regenerate with enough clients")
    return warm, per


def read_line(f, pos):
    """kit: (key, body bytes) of the line at pos; the body is sent byte for byte."""
    f.seek(pos)
    line = f.readline()
    k0 = line.index(b'"key":"') + 7
    k1 = line.index(b'"', k0)
    b0 = line.index(b',"body":') + 8
    return line[k0:k1].decode(), line[b0:line.rindex(b"}")]
