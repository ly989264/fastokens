# fastokens 切段独立程序

fastokens 0.3.4 加 segment cache（上游 v0.3.4 依次拣选 PR #81、#83、#87，源码提交 `22979b9`），分词器为 GLM-5.2。一次编码按代码职责划分为 A–H 八段。本目录的四个测量程序各在一个独立进程里只运行其中一段或一组段，第五个程序生成它们的测试数据。四个测量程序的代码从 fastokens 源码拷贝而来，只保留 GLM-5.2 用到的代码路径，不依赖 fastokens 库，彼此也不依赖。

原理和设计见讲义 [`fastokens-seg-programs.zh-CN.html`](fastokens-seg-programs.zh-CN.html)。各程序的测量内容、运行选项和结果格式见各自目录的 `README.zh-CN.md`。下面的命令都在本目录（`t46-seg-programs/`）下执行。

## 1. 目录

| 路径 | 内容 |
|---|---|
| `b-split/`、`d-tokenize/` | Rust 程序：`src/core/`（拷贝的库，crate 名 `fastokens`）、`src/bench/`（驱动）、`src/Cargo.lock`、`segcells/cells.tsv`、`expected.json` |
| `d-prod/`、`f-main/` | Python 程序：`src/core/`、`src/native/`（拷贝的 pyo3 绑定，crate 名 `_native`）、`driver/*.py`、`segcells/cells.tsv`、`expected.json` |
| `gen-data/` | 测试数据生成：`gen_data.sh`、`scripts/`、`data/`（语料 bundle、GLM-5.2 的 `tokenizer.json.gz`、参考 sha256） |
| `core-master/` | 母本：四个程序 `src/core/` 共同的来源 |
| `scripts/` | 编译、出包、核对和从母本重新生成用的脚本（第 6 节） |
| `*/COPY_LEDGER.zh-CN.md`、`*/COPY_DIFF.txt` | 拷贝清单：保留的每个条目的来源与改动原因，以及与原文的逐行差异 |

编译和出包的产物（`bin/`、`lib/`、`segcells/<arch>/`、`MANIFEST.sha256`、`dist/`、`.build/`、`t46-data/`）不进仓库，见 `.gitignore`。

## 2. 五个程序

| 程序 | 形式 | 目标段 | 测量窗口内的工作 |
|---|---|---|---|
| `b-split` | Rust 可执行文件 | B 附加 token 切分 | 对 1024 条请求各调用一次 `identity_segments` |
| `d-tokenize` | Rust 可执行文件 | D 未命中的分词 | 对全部文本段调用 `scan_text_segment`（扫描器 + BPE） |
| `d-prod` | Python 驱动 + 扩展模块 `_native.abi3.so` | A+B+D | 经 Python 对 1024 条请求各调用一次 `Tokenizer.encode` |
| `f-main` | Python 驱动 + 扩展模块 `_native.abi3.so` | F 结果列表 | 对 1024 个 `Encoding` 各读取一次 `.ids` |
| `gen-data` | Shell + Python 脚本 | — | 生成上述程序读取的流量与分词器（约 2.7 GB） |

每个测量程序有两种运行方式：`bench` 子命令直接运行并核对结果；`segcells/<arch>/segcells` 是按段 cell 测量包的 `capture_cells.sh` 启动它的入口（同仓库的 `t21-cell-kit/`）。四个程序固定单线程、segment cache 关。

## 3. 改代码

### 3.1 改在哪里

| 段 | 文件（`core-master/` 或程序目录下） | 主要函数 |
|---|---|---|
| A 入口与字符串 | `core-master/src/lib.rs`、`core-master/src/post_processors.rs`；绑定 `d-prod/src/native/src/lib.rs` | `encode_pipeline`、`ProcessedEncoding::from_ids`；`encode`、`utf8`、`single_encoding`、`from_processed` |
| B 附加 token 切分 | `core-master/src/added_tokens.rs`、`core-master/src/lib.rs` | `split_with_opt`、`identity_segments` |
| D 未命中的分词 | `core-master/src/pre_tokenizers/scan.rs`、`scan_simd.rs`、`core-master/src/models/bpe.rs` | `scan_text_segment`、`bulk_starts`、`probe_emit`、`merge_with_atoms` |
| F 结果列表 | 绑定 `d-prod/src/native/src/lib.rs` | `py_ids`、`u32_list` |
| 驱动 | `b-split/src/bench/src/main.rs`、`d-tokenize/src/bench/src/main.rs`、`d-prod/driver/d_prod.py`、`f-main/driver/f_main.py` | `bench`、`run`、`calibrate`、`list` 子命令 |

### 3.2 规则

- **库代码只改 `core-master/`，再重新生成四个程序的 `src/core/`。** 各程序的 `src/core/` 是母本去掉本程序用不到的基准钩子（`__bench_identity_segments`、`__bench_scan_text_segment`）得到的，直接改会在下次生成时被覆盖：

  ```bash
  python3 scripts/sync_core.py
  python3 scripts/sync_core.py --check
  ```

  第二条只核对，四个程序都应输出 `matches core-master`。
- **绑定**：`d-prod/src/` 与 `f-main/src/` 完全相同，改了 `d-prod/src/native/` 后同步到 `f-main/`：

  ```bash
  cp d-prod/src/native/src/lib.rs f-main/src/native/src/lib.rs && diff -r d-prod/src f-main/src && echo same
  ```

- **驱动**：直接改各程序的 `src/bench/src/main.rs` 或 `driver/*.py`。
- **删去代码后**：用 `dead_scan.py` 找出不再被公开接口用到的条目，`dead_apply.py` 删除（字段与枚举成员按编译器提示手工删）。依赖因此减少时，用 `prune-lock` 编一次，裁掉 `Cargo.lock` 中不用的条目，再核对版本没有变化：

  ```bash
  mkdir -p .build && python3 scripts/dead_scan.py > .build/dead.txt && python3 scripts/dead_apply.py .build/dead.txt && python3 scripts/sync_core.py
  git show HEAD:./d-prod/src/Cargo.lock > .build/ref.lock
  bash scripts/build_prog.sh d-prod aarch64 prune-lock && python3 scripts/lock_check.py .build/ref.lock d-prod/src/Cargo.lock
  ```

- 改动后，结果核对（第 5.3 节）的三项摘要应仍与 `expected.json` 一致；摘要变化说明编码结果变了。
- `COPY_LEDGER.zh-CN.md`、`COPY_DIFF.txt` 记录的是交付版本相对源码提交 `22979b9` 的删改，脚本不会随代码改动更新它们。

## 4. 编译

### 4.1 编译镜像

两种架构各用一个镜像：manylinux_2_28（按 digest 固定）加 Rust 1.98.1 与 maturin 1.15.0，见 `scripts/Dockerfile`。

```bash
docker build --platform linux/arm64 --build-arg BASE=quay.io/pypa/manylinux_2_28_aarch64@sha256:a3e02308c822fb6ce0d12248b0c941817ba5e1a1bc9e7bb5929f29c50eaa40a9 -t t46-build:aarch64 scripts
docker build --platform linux/amd64 --build-arg BASE=quay.io/pypa/manylinux_2_28_x86_64@sha256:7e41b1c7fd64dfc69703a1124b43c404382973ee06ec5d764b85c34d2221fded -t t46-build:x86_64 scripts
```

已有同样版本的镜像时不必重建，用环境变量指定：`export IMAGE_AARCH64=<镜像> IMAGE_X86_64=<镜像>`。在另一种架构的主机上，Docker 以模拟方式运行该架构的容器（x86_64 Linux 主机需要 binfmt/QEMU），编译和运行都较慢。

### 4.2 下载 crate

编译在容器里离线进行（`--network none`）。先把四个 `Cargo.lock` 用到的 crate 下载到 Docker 卷 `t46-cargo-registry`（只需一次，两种架构共用；网络中断时重新运行，已下载的 crate 会保留）：

```bash
bash scripts/fetch_crates.sh
```

### 4.3 编四个程序、两种架构

```bash
for p in b-split d-tokenize d-prod f-main; do for a in aarch64 x86_64; do bash scripts/build_prog.sh $p $a || break 2; done; done
```

每次编译生成：

- Rust 程序：`<prog>/bin/<arch>/<prog>`；Python 程序：`<prog>/lib/<arch>/_native.abi3.so`（从 maturin 编出的 abi3-py39 轮子中取出，CPython 3.9 及以上都能加载）。各带 `.sha256` 与 `BUILD_ID.txt`（镜像、工具链、源码 id、编译用时）。
- `<prog>/segcells/<arch>/segcells` 与 `.sha256`：Rust 程序为指向可执行文件的链接；Python 程序为 sh 启动器，执行 `${T46_PYTHON:-python3.11}` 运行驱动。目标机没有 `python3.11` 时设 `T46_PYTHON=<CPython 解释器路径>`。
- 编译日志：`.build/logs/build-<prog>-<arch>.log`。

编译选项与交付版本相同：release，`CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`，不 strip，不设 `RUSTFLAGS` 与 `target-cpu`；`src/.cargo/config.toml` 只设 `PCRE2_SYS_STATIC=1`。每个程序和架构用一个 cargo 目标卷 `t46-target-<prog>-<arch>`，重复编译是增量的。环境变量 `CARGO_REGISTRY_VOLUME`、`TARGET_VOLUME_PREFIX` 可改卷名；取值为绝对路径时改用宿主机目录，`docker volume prune` 不会清掉它们，例如：

```bash
export CARGO_REGISTRY_VOLUME=$PWD/.build/cargo-registry TARGET_VOLUME_PREFIX=$PWD/.build/target
```

## 5. 出包与核对

### 5.1 生成测试数据

```bash
bash gen-data/gen_data.sh
```

输出到 `t46-data/`（约 2.7 GB，需要 python3 3.9 及以上和 git，不联网），每个文件都与 `gen-data/data/EXPECTED_SHA256.txt` 比较，结尾一行为 `every file MATCHES the reference sha256`。

### 5.2 出五个包

两种架构的四个程序都编好后：

```bash
bash scripts/pack.sh
```

在 `dist/` 下写出 `b-split.tar.gz`、`d-tokenize.tar.gz`、`d-prod.tar.gz`、`f-main.tar.gz`、`gen-data.tar.gz` 和各自的 `.sha256`；每个包里有 `MANIFEST.sha256`，列出包内每个文件的 sha256。

### 5.3 核对

包的完整性（tar 的 sha256、`MANIFEST.sha256`、AppleDouble 条目、断开的链接）：

```bash
docker run --rm --platform linux/arm64 -v "$PWD/dist:/r:ro" -v "$PWD/scripts:/s:ro" "${IMAGE_AARCH64:-t46-build:aarch64}" bash /s/pack_check.sh /r
```

五行都应为 `tar sha ok, manifest ok, AppleDouble entries 0, broken symlinks 0`。

结果核对：在每种架构的容器里只用五个包解开、运行四个程序的 `bench` 一遍，比较 `input.sha256`、`ids_digest` 和 token 数与 `expected.json`（原程序的结果）：

```bash
docker run --rm --platform linux/arm64 -v "$PWD/dist:/r:ro" -v "$PWD/scripts:/s:ro" -v "$PWD/t46-data:/data:ro" "${IMAGE_AARCH64:-t46-build:aarch64}" bash /s/e2e_check.sh /r /data
docker run --rm --platform linux/amd64 -v "$PWD/dist:/r:ro" -v "$PWD/scripts:/s:ro" -v "$PWD/t46-data:/data:ro" "${IMAGE_X86_64:-t46-build:x86_64}" bash /s/e2e_check.sh /r /data
```

每个程序一行 `结果核对  ids_digest 2963ad0289ff…：一致；token 数：一致；input.sha256：一致`，最后一行为 `architecture <arch>: all four results match expected.json`。参考值：`input.sha256` `47d39237a8afae19af61b97b5e820885db4ab9a89840621fc8e53e9ffa03a40f`，`ids_digest` `2963ad0289ff546fcd6404d55c0d2423`，每遍 71,349,531 个 token。

## 6. 脚本

| 脚本 | 用途 |
|---|---|
| `Dockerfile` | 两种架构的编译镜像 |
| `fetch_crates.sh` | 下载 crate 到 Docker 卷，供离线编译 |
| `build_prog.sh` | 编一个程序的一种架构，生成 `segcells/<arch>/` 入口；`prune-lock` 裁剪 `Cargo.lock` |
| `pack.sh` | 写 `MANIFEST.sha256`，出五个包到 `dist/` |
| `pack_check.sh` | 在 Linux 容器里核对五个包 |
| `e2e_check.sh` | 在目标架构的容器里只用包运行四个程序，核对三项摘要 |
| `sync_core.py` | 从 `core-master/` 重新生成四个程序的 `src/core/` |
| `dead_scan.py`、`dead_apply.py` | 找出并删除母本中不再被公开接口用到的条目 |
| `rs_items.py` | 上面两类脚本共用的 Rust 源码条目定位 |
| `lock_check.py` | 核对裁剪后的 `Cargo.lock` 没有改变任何依赖的版本 |

## 7. 数据来源

- `gen-data/data/tokenizer.json.gz`：GLM-5.2 的公开分词器，解压后与 Hugging Face [`zai-org/GLM-5.2`](https://huggingface.co/zai-org/GLM-5.2) revision `cf457fa734ab149ffef225f80893eb38c6ff5cdc` 的 `tokenizer.json` 逐字节相同，sha256 `19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d`（该文件在 Hugging Face 上的 LFS 对象 id 即此值）。自行核对：

  ```bash
  curl -sL https://huggingface.co/zai-org/GLM-5.2/resolve/cf457fa734ab149ffef225f80893eb38c6ff5cdc/tokenizer.json | shasum -a 256
  gzip -dc gen-data/data/tokenizer.json.gz | shasum -a 256
  ```

- `gen-data/data/corpus-66e634f3.bundle`：生成器读取的语料，是上游 fastokens 公开仓库到提交 `66e634f3` 为止的 75 个提交（git bundle）。
