# fastokens 切段独立程序

fastokens 0.3.4 加 segment cache（上游 v0.3.4 依次拣选 PR #81、#83、#87，源码提交 `22979b9`），分词器 GLM-5.2。六个测量程序各在一个独立进程里只运行编码的一段或一组段，gen-data 生成它们的测试数据。代码从 fastokens 拷出，只保留 GLM-5.2 用到的路径，不依赖 fastokens 库。原理见讲义 [`fastokens-seg-programs.zh-CN.html`](fastokens-seg-programs.zh-CN.html)，各程序的运行选项与结果格式见各目录的 `README.zh-CN.md`。命令都在本目录下执行。

## 程序

| 程序 | 形式 | 目标段 | 测量窗口内的工作 |
|---|---|---|---|
| `b-split` | Rust 可执行文件 | B 附加 token 切分 | 对 1024 条请求各调用一次 `identity_segments` |
| `d-tokenize` | Rust 可执行文件 | D 未命中的分词 | 对全部文本段调用 `scan_text_segment` |
| `a-result` | Rust 可执行文件 | A 结果数组 | 对每条请求的 ids 用 `from_ids` 建两个全零结果数组，扫描后释放 |
| `c-hits` | Rust 可执行文件 | C 段缓存命中 | 全部文本段经 512 MiB 段缓存的 `SegmentCache::encode` 查找，全部命中 |
| `d-prod` | Python 驱动 + `_native.abi3.so` | A+B+D | 经 Python 对每条请求调用一次 `Tokenizer.encode` |
| `f-main` | Python 驱动 + `_native.abi3.so` | F 结果列表 | 对每个 `Encoding` 读取一次 `.ids` |
| `gen-data` | Shell + Python | — | 生成流量与分词器（约 2.7 GB） |

## 改代码

| 改什么 | 改哪里 |
|---|---|
| 库（A、B、D 段：`lib.rs`、`added_tokens.rs`、`pre_tokenizers/scan*.rs`、`models/bpe.rs`） | 只改 `core-master/src/`，再运行 `python3 scripts/sync_core.py` 重新生成六个程序的 `src/core/`（`--check` 只核对） |
| 只有 a-result、c-hits 用的库代码（A-result 钩子、段缓存 `segment_cache.rs`） | `core-extra/a-result/`、`core-extra/c-hits/`，同样再运行 `sync_core.py` |
| Python 绑定（A、F 段：`encode`、`from_processed`、`py_ids`、`u32_list`） | `d-prod/src/native/src/lib.rs`，改后复制到 `f-main/src/native/src/lib.rs`（两处必须相同） |
| 驱动 | `<prog>/src/bench/src/main.rs` 或 `<prog>/driver/*.py` |

删去代码后，可用 `scripts/dead_scan.py`、`dead_apply.py` 清理不再用到的条目；依赖减少时用 `build_prog.sh <prog> <arch> prune-lock` 裁剪 `Cargo.lock`，再用 `scripts/lock_check.py` 核对版本未变。`COPY_LEDGER.zh-CN.md`、`COPY_DIFF.txt` 记录交付版本相对 `22979b9` 的删改，不随改动更新。

## 编译

1. 编译镜像（manylinux_2_28 + Rust 1.98.1 + maturin 1.15.0，见 `scripts/Dockerfile`）：

   ```bash
   docker build --platform linux/arm64 --build-arg BASE=quay.io/pypa/manylinux_2_28_aarch64@sha256:a3e02308c822fb6ce0d12248b0c941817ba5e1a1bc9e7bb5929f29c50eaa40a9 -t t46-build:aarch64 scripts
   docker build --platform linux/amd64 --build-arg BASE=quay.io/pypa/manylinux_2_28_x86_64@sha256:7e41b1c7fd64dfc69703a1124b43c404382973ee06ec5d764b85c34d2221fded -t t46-build:x86_64 scripts
   ```

   已有同版本镜像时用 `export IMAGE_AARCH64=<镜像> IMAGE_X86_64=<镜像>` 指定。

2. 下载 crate（编译离线进行，只需一次）：`bash scripts/fetch_crates.sh`
3. 编六个程序、两种架构：

   ```bash
   for p in b-split d-tokenize a-result c-hits d-prod f-main; do for a in aarch64 x86_64; do bash scripts/build_prog.sh $p $a || break 2; done; done
   ```

   产物：`<prog>/bin/<arch>/<prog>` 或 `<prog>/lib/<arch>/_native.abi3.so`（abi3-py39），各带 `.sha256`、`BUILD_ID.txt`；以及 `<prog>/segcells/<arch>/segcells`，即测量包 `capture_cells.sh` 的入口（Python 程序为 sh 启动器，运行 `${T46_PYTHON:-python3.11}`，目标机没有 python3.11 时设 `T46_PYTHON`）。卷名可用 `CARGO_REGISTRY_VOLUME`、`TARGET_VOLUME_PREFIX` 修改，取绝对路径时改用宿主机目录。

## 出包与核对

```bash
bash gen-data/gen_data.sh      # 测试数据 → t46-data/，逐个核对 sha256
bash scripts/pack.sh           # 七个包 → dist/，每个包内有 MANIFEST.sha256
docker run --rm --platform linux/arm64 -v "$PWD/dist:/r:ro" -v "$PWD/scripts:/s:ro" "${IMAGE_AARCH64:-t46-build:aarch64}" bash /s/pack_check.sh /r
docker run --rm --platform linux/arm64 -v "$PWD/dist:/r:ro" -v "$PWD/scripts:/s:ro" -v "$PWD/t46-data:/data:ro" "${IMAGE_AARCH64:-t46-build:aarch64}" bash /s/e2e_check.sh /r /data
docker run --rm --platform linux/amd64 -v "$PWD/dist:/r:ro" -v "$PWD/scripts:/s:ro" -v "$PWD/t46-data:/data:ro" "${IMAGE_X86_64:-t46-build:x86_64}" bash /s/e2e_check.sh /r /data
```

`pack_check.sh` 核对 tar 的 sha256、`MANIFEST.sha256`、AppleDouble 条目和断开的链接。`e2e_check.sh` 只用七个包运行六个程序一遍，核对三项摘要与 `expected.json`（原程序的结果）一致：`input.sha256` `47d39237a8af…`、`ids_digest` `2963ad0289ff546fcd6404d55c0d2423`、每遍 71,349,531 个 token。

## 数据来源

- `gen-data/data/tokenizer.json.gz`：解压后与 Hugging Face [`zai-org/GLM-5.2`](https://huggingface.co/zai-org/GLM-5.2) revision `cf457fa734ab149ffef225f80893eb38c6ff5cdc` 的 `tokenizer.json` 相同，sha256 `19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d`。核对：`gzip -dc gen-data/data/tokenizer.json.gz | shasum -a 256`。
- `gen-data/data/corpus-66e634f3.bundle`：上游 fastokens 公开仓库到提交 `66e634f3` 为止的 75 个提交（git bundle），生成器从中读取语料。
