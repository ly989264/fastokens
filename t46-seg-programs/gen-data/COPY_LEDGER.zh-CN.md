# gen-data 拷贝清单

来源：CPU 测试包 `dist-034-cpu-kit`（交付于 2026-11-05，tar sha256 `cc0f8c77…`）的 `kit/scripts/` 与 `kit-tok/scripts/`。执行到的函数逐字拷贝；由本程序的用法决定、执行不到的部分不拷。

| 本包文件 | 来源 | 处理 | 原因 |
|---|---|---|---|
| `scripts/workload.py` | `kit/scripts/workload.py` 第 1–350 行 | 逐字 | 生成流量用到的常量、语料读取、系统提示、工具定义、工具结果、会话生成、`_last_user`、`_keep_reasoning` |
| （不拷） | `workload.py` 第 351–708 行 | 不拷 | 其他模型的渲染器（`_qwen3_coder`、`_glm`、`_glm5`、`_harmony`、`_minimax`、`_deepseek`、`_kimi`、`_zephyr`）、`MODELS`、`render`、`_hub`、`_kimi_specials`、`load_fastokens`、`Reference`、`common_prefix`、`describe`：生成和渲染 GLM-5.2 的流量时不执行。注意：`seed0.jsonl.meta.json` 里记录的 `workload_py_sha256` 因此与原包不同；这个文件不参与核对 |
| `scripts/gen_workload.py` | `kit/scripts/gen_workload.py` | 删 `write_loop_prompts`、`--loop-prompts` 等三个选项、对它们的判断、对应的 import 与用法说明一行；`--out` 改为必填 | `loop_prompts.json` 只给完整包的 top-down 循环用，四个程序不读 |
| `scripts/glm52_render.py` | `kit/scripts/glm52_render.py` | 逐字 | — |
| `scripts/render_prompts.py` | `kit-tok/scripts/render_prompts.py` | 改两行：`sys.path` 指向本目录（原来指向 `../kit/scripts`） | 依赖的两个文件就在同一目录 |
| `scripts/vllm_tok_bench.py` | `kit/scripts/vllm_tok_bench.py` 的 `to_openai`（第 107–124 行）、`scan_workload`（第 140–157 行）、`read_line`（第 160–167 行） | 三个函数逐字，另写文件头和两个 import | 该文件其余部分是 vLLM 回放，生成数据时不执行 |
| `gen_data.sh` | — | 新写 | 入口脚本；步骤与 `kit-tok/gen_workload.sh` 相同（不生成 `loop_prompts.json`），另加解压 `tokenizer.json` 并核对 |
| `data/corpus-66e634f3.bundle` | `kit/data/corpus-66e634f3.bundle` | 原样 | — |
| `data/tokenizer.json.gz` | GLM-5.2 的 `tokenizer.json`（sha256 `19e77364…`） | `gzip -9 -n` 压缩 | 随 gen-data 分发；与 Hugging Face `zai-org/GLM-5.2`（revision `cf457fa734ab149ffef225f80893eb38c6ff5cdc`）的 `tokenizer.json` 逐字节相同 |
| `data/EXPECTED_SHA256.txt` | `kit/data/EXPECTED_SHA256.txt`、`kit-tok/data/EXPECTED_SHA256.txt` 里的三个值，加 bundle 与 `tokenizer.json` 的 | 新写 | — |
