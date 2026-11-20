#!/usr/bin/env python3
"""kit: the string GLM-5.2's chat_template.jinja produces, in pure Python.

A copy of workload.py's GLM-5.x renderer (_glm5) with one change, marked below:
workload.py puts a newline before every <tool_call>, the real template has none
there (its {{- ... }} strips the whitespace). workload.py itself stays as it is.

Everything in the package that renders prompts without the template goes through
this (gen_workload.py --loop-prompts, kit-tok's render_prompts.py), so the string
reaching the tokenizer is byte for byte the one vLLM's own rendering produces, and
kit-tok's token-ids digests can be checked against kit/'s. Standard library only.
"""
import json

import workload


def render_glm52(msgs, keep="current"):
    tj = "\n".join(json.dumps(t, ensure_ascii=False) for t in workload.tools())
    s = ("[gMASK]<sop><|system|>Reasoning Effort: Max<|system|>\n# Tools\n\n"
         "You may call one or more functions to assist with the user query.\n\n"
         f"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tj}\n</tools>\n\n"
         "For each function call, output the function name and arguments within the following XML format:\n"
         "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>"
         "<arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>"
         f"<|system|>{msgs[0]['content']}")
    prev = None
    for i, m in enumerate(msgs[1:], 1):
        r = m["role"]
        if r == "user":
            s += f"<|user|>{m['content']}"
        elif r == "assistant":
            think = m.get("reasoning", "") if workload._keep_reasoning(msgs, i, keep) else ""
            s += f"<|assistant|><think>{think}</think>{m['content'].strip()}"
            for c in m.get("tool_calls") or ():
                args = "".join(f"<arg_key>{k}</arg_key><arg_value>{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}</arg_value>"
                               for k, v in c["arguments"].items())
                s += f"<tool_call>{c['name']}{args}</tool_call>"  # kit: no "\n" in front (workload.py has one)
        else:
            if prev != "tool":
                s += "<|observation|>"
            s += f"<tool_response>{m['content']}</tool_response>"
        prev = r
    return s + "<|assistant|><think>"
