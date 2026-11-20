# gen-data：四个程序的测试数据

在要运行 b-split、d-tokenize、d-prod、f-main 的机器上运行一次，生成这四个程序直接运行时读的数据。

生成链来自 CPU 测试包 `dist-034-cpu-kit`（`kit/scripts`、`kit-tok/scripts`），逐字拷贝（见 `COPY_LEDGER.zh-CN.md`），参数与该包的 `kit-tok/gen_workload.sh` 相同：seed 0，16 个客户端，每个客户端 4 个会话，`compact_at` 500,000，起点错开。每个生成的文件都按该包已有的参考 sha256 核对，所以与 T21 用的数据逐字节相同。

## 运行

```bash
bash gen-data/gen_data.sh
```

默认写到 `gen-data` 旁边的 `t46-data/`。四个程序直接运行时默认就从那里读，所以五个包解在同一个目录下即可。也可以指定输出目录：`bash gen-data/gen_data.sh <目录>`，运行程序时再用 `--data <目录>`。已经存在、且 sha256 正确的文件不会重新生成。

需要：`python3`（3.9 及以上，只用标准库；`PYTHON=<解释器>` 可指定别的解释器）和 `git`（生成器用 git 读语料）。不联网。

## 输出

| 文件 | 内容 | 大小 | 参考 sha256 |
|---|---|---:|---|
| `seed0.jsonl` | 流量：16 个客户端的 OpenAI 格式请求，加 1 条预热请求，共 5502 条 | 1,474,337,077 字节 | `d0d59254…` |
| `seed0.glm-5.2.prompts` | 用 GLM-5.2 的对话模板渲染后的提示，即分词器收到的字符串 | 1,393,625,981 字节 | `95de6fed…` |
| `tokenizer.json` | GLM-5.2 的分词器（从包里的 `data/tokenizer.json.gz` 解压） | 20,217,442 字节 | `19e77364…` |
| `corpus.git` | 语料的 git 仓库（从 `data/corpus-66e634f3.bundle` 克隆），生成器读它 | — | 提交 `66e634f3` |

目标机上要留出约 3 GB 磁盘空间（本机生成后输出目录共 2.7 GB）。

四个程序取的是其中的真实流量子集 `prod`：按文件顺序，每个客户端取前 64 条，不含预热请求。共 1024 条请求、265,119,614 字节；`input.sha256` 为 `47d39237…`，逐条编码的 `ids_digest` 为 `2963ad02…`（T21 附加包 `CONTRACT.zh-CN.md` 第 7、8 节）。

## 核对

本机的 aarch64 容器里，用 CPython 3.11.18 和 3.9.25 各生成过一次，三个文件的 sha256 都与参考值相同。生成用时：流量约 16 秒，渲染约 17 秒。

## 文件

| 文件 | 内容 |
|---|---|
| `gen_data.sh` | 入口：克隆语料、生成流量、渲染、解压分词器、逐个核对 sha256（新写） |
| `scripts/workload.py`、`gen_workload.py`、`glm52_render.py`、`render_prompts.py`、`vllm_tok_bench.py` | 生成链的拷贝 |
| `data/corpus-66e634f3.bundle` | 语料（1,729,535 字节） |
| `data/tokenizer.json.gz` | GLM-5.2 的 `tokenizer.json`，gzip -9 压缩（2,993,466 字节） |
| `data/EXPECTED_SHA256.txt` | 参考 sha256 |
| `COPY_LEDGER.zh-CN.md` | 拷贝清单 |
