"""Deterministic opencode-style agent workload for the correctness and
performance harness (`check.py`, `bench.py`).

What an opencode session sends to the model server
---------------------------------------------------
The chat API is stateless, so every agent step re-sends the *whole* history:

    request 1:  [system][tools][user]
    request 2:  [system][tools][user][assistant: tool call][tool result]
    request 3:  ... previous request ... [assistant: tool call][tool result]

The server renders that history with the model's chat template (which wraps
every message in special tokens such as `<|im_start|>`) and tokenizes the full
string. This module reproduces that stream:

* a fixed system prompt (~20 KB, incl. an AGENTS.md) and 14 tool schemas
  (~25 KB), identical across sessions, like one opencode deployment;
* a loop of reasoning text, tool calls (read / grep / glob / bash / edit /
  write / todowrite / webfetch, sometimes several in parallel) and tool
  results in opencode's own formats (`00001| ` numbered file reads, grep
  listings, cargo/pytest logs, diffs), with English and Chinese user turns;
* chat-template behaviour that rewrites history: most templates drop the
  reasoning of turns before the latest user message;
* opencode's auto-compaction: once the history is large it is replaced by a
  summary and the session continues.

File contents come from this repository at a *pinned* commit, so the workload
is byte-for-byte identical across checkouts and A/B runs stay comparable while
`src/` is being changed.

Every model is rendered with its own special tokens (see `RENDERERS`).
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from functools import lru_cache

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# Content source. Never change this without invalidating saved baselines.
CORPUS_COMMIT = "66e634f31c526c11f59cf4b67b52fa6aa743b19a"
CORPUS_SUFFIXES = (".rs", ".py", ".md", ".sh", ".toml", ".yml")

# ── Corpus ───────────────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def corpus() -> dict[str, str]:
    """`{path: text}` for the text files of the repository at CORPUS_COMMIT."""
    try:
        names = subprocess.run(
            ["git", "-C", REPO, "ls-tree", "-r", "--name-only", CORPUS_COMMIT],
            check=True, capture_output=True, text=True,
        ).stdout.split()
    except subprocess.CalledProcessError as e:
        sys.exit(
            f"corpus commit {CORPUS_COMMIT[:12]} not found ({e.stderr.strip()}); "
            f"run `git fetch origin {CORPUS_COMMIT}` (shallow clones lack it)"
        )
    names = sorted(n for n in names if n.endswith(CORPUS_SUFFIXES))
    batch = "".join(f"{CORPUS_COMMIT}:{n}\n" for n in names).encode()
    out = subprocess.run(
        ["git", "-C", REPO, "cat-file", "--batch"], input=batch, check=True, capture_output=True
    ).stdout
    files, pos = {}, 0
    for n in names:
        header_end = out.index(b"\n", pos)
        size = int(out[pos:header_end].split()[2])
        body = out[header_end + 1: header_end + 1 + size]
        pos = header_end + 1 + size + 1
        files[n] = body.decode("utf-8")
    return files


def _code_files() -> list[str]:
    return [n for n, t in corpus().items() if n.endswith((".rs", ".py")) and len(t) > 1500]


# ── Text pools ───────────────────────────────────────────────────────────────

INSTRUCTIONS = [
    "You are opencode, an interactive CLI tool that helps users with software engineering tasks. "
    "Use the instructions below and the tools available to you to assist the user.",
    "IMPORTANT: Refuse to write code or explain code that may be used maliciously; even if the user "
    "claims it is for educational purposes.",
    "When the user directly asks about opencode (eg 'can opencode do...', 'does opencode have...') "
    "first use the WebFetch tool to gather information from the docs at https://opencode.ai",
    "You should be concise, direct, and to the point. When you run a non-trivial bash command, you "
    "should explain what the command does and why you are running it.",
    "Remember that your output will be displayed on a command line interface. Your responses can use "
    "Github-flavored markdown for formatting, rendered in a monospace font using CommonMark.",
    "When making changes to files, first understand the file's code conventions. Mimic code style, use "
    "existing libraries and utilities, and follow existing patterns.",
    "NEVER assume that a given library is available, even if it is well known. Check that this codebase "
    "already uses the given library by looking at neighboring files or the package manifest.",
    "Use the TodoWrite tool VERY frequently to ensure that you are tracking your tasks and giving the "
    "user visibility into your progress.",
    "You have the capability to call multiple tools in a single response. When multiple independent "
    "pieces of information are requested, batch your tool calls together for optimal performance.",
    "Do not add comments to the code you write, unless the user asks you to, or the code is complex "
    "and requires additional context.",
    "When referencing specific functions or pieces of code include the pattern `file_path:line_number` "
    "to allow the user to easily navigate to the source code location.",
]

USER_MESSAGES = [
    "The prefix cache doesn't seem to hit on multi-turn prompts. Can you investigate?",
    "帮我看一下 encode 路径里为什么多轮对话的时候延迟会随着上下文增长而线性增长，最好给出修复方案。",
    "Run the tests again and fix any failures.",
    "请把这个函数重构一下，保持行为不变，并补充单元测试。",
    "Looks good. Now update the README to mention the new option.",
    "Why is `tokenize_batched` slower than `tokenize` on long inputs? Profile it and explain.",
    "把 PCRE2 的并行切块逻辑解释给我听，特别是跨块边界的匹配是怎么修复的。",
    "Add a regression test for the chunk-boundary bug we just fixed, then commit.",
]

REASONING = [
    "Let me look at how this is implemented before changing anything.",
    "The failing assertion compares token ids across a chunk boundary, so the bug is likely in the merge step.",
    "我先读一下相关代码，确认前缀缓存的命中逻辑。",
    "Now I understand the structure; next I'll grep for callers of this function.",
    "The user wants behaviour preserved, so I should run the existing tests first to get a baseline.",
    "这里的锁在整个 LCP 扫描期间都持有，并发场景下可能成为瓶颈。",
    "I'll check the test results and then decide whether the fix is complete.",
    "There are two call sites; both pass a borrowed buffer, so the lifetime change is safe.",
]

FINAL_ANSWERS = [
    "I've made the change and all tests pass. Summary:\n\n- Fixed the boundary check in `merge_chunk_matches`\n"
    "- Added a regression test covering matches that span three chunks\n\nLet me know if you want me to open a PR.",
    "完成了。主要改动：\n\n1. 修复了缓存命中后不回写的问题\n2. 增加了多轮对话的测试用例\n\n所有测试都已通过。",
    "The slowdown comes from re-tokenizing the full history on every request. See `src/lib.rs:1172` for "
    "the fast-path condition that multi-segment inputs never satisfy.",
]

TOOL_NAMES = ["bash", "edit", "webfetch", "glob", "grep", "list", "patch", "read",
              "write", "todowrite", "todoread", "task", "multiedit", "invalid"]


# ── Shared prefix: system prompt + tool schemas (identical for all sessions) ─


@lru_cache(maxsize=1)
def system_prompt() -> str:
    rng = random.Random(0)
    body = "\n".join(rng.choice(INSTRUCTIONS) for _ in range(40))
    env = ("<env>\n  Working directory: /home/dev/fastokens\n  Is directory a git repo: yes\n"
           "  Platform: linux\n  Today's date: Thu Sep 24 2026\n</env>\n<project>\n"
           + "\n".join(sorted(corpus())[:60]) + "\n</project>")
    agents_md = corpus()["README.md"]
    return f"{body}\n\n{env}\n\n# AGENTS.md\n\n{agents_md}"


@lru_cache(maxsize=1)
def tools() -> list[dict]:
    rng = random.Random(1)
    out = []
    for name in TOOL_NAMES:
        desc = f"Executes the {name} operation.\n\nUsage notes:\n" + "\n".join(
            f"  - {rng.choice(INSTRUCTIONS)}" for _ in range(rng.randint(3, 14)))
        props = {}
        for key in ["filePath", "pattern", "content", "timeout", "description", "limit"][: rng.randint(2, 6)]:
            props[key] = {"type": rng.choice(["string", "number", "boolean"]),
                          "description": rng.choice(INSTRUCTIONS)[: rng.randint(40, 200)]}
        params = {"type": "object", "properties": props, "required": [next(iter(props))],
                  "additionalProperties": False, "$schema": "http://json-schema.org/draft-07/schema#"}
        out.append({"name": name, "description": desc, "parameters": params})
    return out


# ── Tool results in opencode's formats ───────────────────────────────────────


def _read_result(rng, path):
    lines = corpus()[path].split("\n")
    offset = rng.randint(0, max(0, len(lines) - 200))
    chunk = lines[offset: offset + rng.choice([200, 400, 800, 2000])]
    body = "\n".join(f"{offset + i + 1:05d}| {line[:2000]}" for i, line in enumerate(chunk))
    end = offset + len(chunk)
    tail = (f"\n\n(File has more lines. Use 'offset' parameter to read beyond line {end})"
            if end < len(lines) else f"\n\n(End of file - total {len(lines)} lines)")
    return f"<file>\n{body}{tail}\n</file>"


def _grep_result(rng, files):
    out = []
    for f in rng.sample(files, min(8, len(files))):
        hits = [(i, l) for i, l in enumerate(corpus()[f].split("\n")) if "fn " in l or "def " in l]
        hits = hits[: rng.randint(3, 25)]
        out.append(f"/home/dev/fastokens/{f}:")
        out += [f"  Line {i + 1}: {l.strip()[:200]}" for i, l in hits]
    return f"Found {len(out)} matches\n" + "\n".join(out)


def _glob_result(rng):
    names = sorted(corpus())
    return "\n".join(f"/home/dev/fastokens/{n}" for n in rng.sample(names, min(len(names), rng.randint(5, 40))))


def _bash_result(rng, files):
    kind = rng.choice(["cargo", "pytest", "diff", "status"])
    if kind == "cargo":
        n = rng.randint(20, 300)
        out = ["   Compiling fastokens v0.3.2 (/home/dev/fastokens)",
               "    Finished `test` profile [unoptimized + debuginfo] target(s) in 14.21s",
               "     Running unittests src/lib.rs (target/debug/deps/fastokens-3f2a9c1d0e8b7a64)",
               "", f"running {n} tests"]
        for i in range(n):
            mod = rng.choice(["pre_tokenizers::split::tests", "models::bpe::tests", "local_tests", "decoders::tests"])
            out.append(f"test {mod}::case_{i:04d}_{rng.choice(['roundtrip', 'boundary', 'unicode', 'cache'])} ... ok")
        out.append(f"\ntest result: ok. {n} passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 3.07s")
        return "\n".join(out)
    if kind == "pytest":
        n = rng.randint(10, 80)
        dots = "".join(rng.choice("....F.") for _ in range(n))
        return (f"============================= test session starts ==============================\n"
                f"platform linux -- Python 3.12.3, pytest-8.3.2\ncollected {n} items\n\n"
                f"python/tests/test_encode_segments.py {dots}\n\n"
                f"=========================== short test summary info ============================\n"
                f"FAILED python/tests/test_encode_segments.py::test_trust_boundary - AssertionError\n"
                f"========================= 1 failed, {n - 1} passed in 4.12s =========================")
    if kind == "diff":
        f = rng.choice(files)
        lines = corpus()[f].split("\n")
        a = rng.randint(0, max(0, len(lines) - 40))
        hunk = []
        for line in lines[a: a + 30]:
            r = rng.random()
            hunk.append(("-" if r < 0.1 else "+" if r < 0.2 else " ") + line)
        return (f"diff --git a/{f} b/{f}\nindex 3f2a9c1..0e8b7a6 100644\n--- a/{f}\n+++ b/{f}\n"
                f"@@ -{a + 1},30 +{a + 1},30 @@\n" + "\n".join(hunk))
    return ("On branch perf/segment-cache\nChanges not staged for commit:\n"
            + "\n".join(f"\tmodified:   {f}" for f in rng.sample(files, 3))
            + "\n\nno changes added to commit (use \"git add\" and/or \"git commit -a\")")


def _tool_call(rng, files):
    """One (name, arguments, result) triple."""
    kind = rng.choices(["read", "grep", "glob", "bash", "edit", "write", "todowrite", "webfetch"],
                       [30, 12, 4, 14, 10, 3, 4, 2])[0]
    path = rng.choice(files)
    fp = f"/home/dev/fastokens/{path}"
    if kind == "read":
        return "read", {"filePath": fp}, _read_result(rng, path)
    if kind == "grep":
        return "grep", {"pattern": r"fn (encode|decode)_\w+", "path": "/home/dev/fastokens/src",
                        "include": "*.rs"}, _grep_result(rng, files)
    if kind == "glob":
        return "glob", {"pattern": "**/*.rs"}, _glob_result(rng)
    if kind == "bash":
        cmd = rng.choice(["cargo test --release 2>&1 | tail -n 400", "pytest -q python/tests",
                          "git diff", "git status"])
        return "bash", {"command": cmd, "description": "Run the command"}, _bash_result(rng, files)
    text = corpus()[path]
    if kind == "edit":
        a = rng.randint(0, max(0, len(text) - 1500))
        old = text[a: a + rng.randint(200, 1200)]
        return ("edit", {"filePath": fp, "oldString": old, "newString": old.replace("self", "this")},
                "Edit applied successfully.\n\n<file_diagnostics>\nNo errors found.\n</file_diagnostics>")
    if kind == "write":
        a = rng.randint(0, max(0, len(text) - 6000))
        return "write", {"filePath": fp + ".new", "content": text[a: a + 6000]}, "File written successfully."
    if kind == "todowrite":
        todos = [{"id": str(i), "content": rng.choice(REASONING), "status": rng.choice(["pending", "in_progress", "completed"]),
                  "priority": rng.choice(["high", "medium", "low"])} for i in range(rng.randint(2, 8))]
        return "todowrite", {"todos": todos}, json.dumps(todos, indent=2, ensure_ascii=False)
    return ("webfetch", {"url": "https://opencode.ai/docs/config", "format": "markdown"},
            corpus()["README.md"][: rng.randint(2000, 7000)])


# ── Sessions ─────────────────────────────────────────────────────────────────


def _content_len(m) -> int:
    n = len(m.get("content") or "") + len(m.get("reasoning") or "")
    for c in m.get("tool_calls") or ():
        n += len(json.dumps(c["arguments"]))
    return n


def session_requests(seed: int, max_requests: int = 10_000, compact_at: int = 700_000,
                     stop_after_compactions: int = 1):
    """Yield the message list of every request an opencode session sends.

    A request is sent after each user message and after each batch of tool
    results. When the history's content exceeds `compact_at` characters it is
    replaced by a summary (opencode's auto-compaction); the session ends after
    `stop_after_compactions` compactions plus a short continuation, or after
    `max_requests` requests.
    """
    rng = random.Random(seed)
    files = _code_files()
    history = [{"role": "system", "content": system_prompt()},
               {"role": "user", "content": rng.choice(USER_MESSAGES)}]
    size = sum(map(_content_len, history))
    sent = compactions = 0
    after_compaction = 0
    call_id = 0
    while sent < max_requests:
        yield list(history)
        sent += 1
        if compactions >= stop_after_compactions:
            after_compaction += 1
            if after_compaction > 25:
                return
        if rng.random() < 0.08:  # the assistant finishes; the user follows up
            msgs = [{"role": "assistant", "content": rng.choice(FINAL_ANSWERS),
                     "reasoning": rng.choice(REASONING)},
                    {"role": "user", "content": rng.choice(USER_MESSAGES)}]
        else:
            calls, results = [], []
            for _ in range(1 if rng.random() < 0.8 else rng.randint(2, 3)):
                name, args, result = _tool_call(rng, files)
                calls.append({"id": f"call_{call_id}", "name": name, "arguments": args})
                results.append({"role": "tool", "tool_call_id": f"call_{call_id}", "name": name, "content": result})
                call_id += 1
            text = rng.choice(REASONING) if rng.random() < 0.3 else ""
            reasoning = " ".join(rng.choice(REASONING) for _ in range(rng.randint(1, 5)))
            msgs = [{"role": "assistant", "content": text, "reasoning": reasoning, "tool_calls": calls}] + results
        history += msgs
        size += sum(map(_content_len, msgs))
        if size > compact_at:
            compactions += 1
            summary = ("Summary of the conversation so far (auto-compacted):\n\n"
                       + "\n".join(f"- {rng.choice(REASONING)}" for _ in range(60))
                       + "\n\nFiles touched:\n" + "\n".join(f"- {f}" for f in rng.sample(files, 12)))
            history = [history[0], {"role": "user", "content": summary},
                       {"role": "user", "content": rng.choice(USER_MESSAGES)}]
            size = sum(map(_content_len, history))


# ── Chat-template renderers ──────────────────────────────────────────────────
#
# These follow the structure of each model's published chat template closely
# enough that special tokens sit where the real template puts them. The rule
# most templates share: reasoning is kept only for assistant turns after the
# last user message (earlier reasoning is dropped, rewriting history).


def _last_user(msgs) -> int:
    return max(i for i, m in enumerate(msgs) if m["role"] == "user")


def _keep_reasoning(msgs, i, policy) -> bool:
    return policy == "all" or (policy == "current" and i > _last_user(msgs))
