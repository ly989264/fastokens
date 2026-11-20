# segcells：二进制 cell 的源码与构建

`segcells` 是 fastokens 的一个 cargo example（feature `bench-cells`），cell 包里的二进制 cell 由它运行。每个 cell 在测量窗口里只调用 encode 中的一段原函数。各 cell 的说明见 `README_segcells.zh-CN.md`，它随二进制进入 cell 包。

## 组成

| 路径 | 内容 |
|---|---|
| `crate/` | 编译所需的 fastokens 源码（基线加 `patches/` 之后），含 `LICENSE`、`NOTICES.txt` |
| `patches/` | 相对基线的 6 个补丁（`git format-patch`） |
| `SOURCE_COMMIT` | 最后一个补丁的提交号，编译时写入二进制 |
| `docker/Dockerfile.<arch>` | 构建镜像：manylinux_2_28 加 Rust 1.98.1，基础镜像按 digest 固定 |
| `build_segcells.sh` | 构建脚本 |
| `cells.tsv`、`cells.optional.tsv` | 默认清单与可选清单，与 cell 包 `kit/segcells/` 下的同名文件内容相同 |
| `README_segcells.zh-CN.md` | 随二进制进入 cell 包的说明 |

基线是上游 fastokens v0.3.4 加上游 #81、#83、#87 三个提交。补丁新增的代码都在 `#[cfg(feature = "bench-cells")]` 之下，默认构建不受影响。从基线重建 `crate/`：

```bash
git clone https://github.com/crusoecloud/fastokens.git && cd fastokens
git checkout v0.3.4
git cherry-pick -x 17109a2 f012429 22003db
git am <本目录>/patches/*.patch
```

## 怎么改

- cell 表、各模式的输入准备和测量循环：`crate/examples/segcells.rs`。
- 钩子：`crate/src/segment_cache.rs`、`crate/src/lib.rs`、`crate/src/post_processors.rs` 中 `bench-cells` 的部分。
- 增删 cell 时同时改 `cells.tsv` 或 `cells.optional.tsv`，第一列与 `segcells list --all` 的输出一致。
- 改动要相对基线保存时，在基线仓库中提交，再用 `git format-patch` 更新 `patches/`，并把 `SOURCE_COMMIT` 改成新的提交号。

## 怎么编

先建镜像（每种架构一次）：

```bash
docker build --platform linux/arm64 -f docker/Dockerfile.aarch64 -t segcells-build:aarch64-rust1.98.1 docker
```

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.x86_64 -t segcells-build:x86_64-rust1.98.1 docker
```

再编译：

```bash
./build_segcells.sh aarch64
```

```bash
./build_segcells.sh x86_64
```

- 脚本先用 `cargo fetch --locked` 把 `Cargo.lock` 中的 crate 下载到 Docker 卷 `segcells-cargo-registry`（需要网络），再在 `--network none` 的容器里执行 `cargo build --release --locked --offline --example segcells --features bench-cells`。
- 卷里已有这些 crate 时用 `FETCH=0` 跳过下载。镜像名、registry 卷、target 卷可用 `IMAGE`、`REGISTRY_VOLUME`、`TARGET_VOLUME` 改，全部参数见脚本开头的注释。
- 在 Apple Silicon 的 Mac 上，x86_64 的容器由 Docker Desktop 模拟运行，编译较慢。

## 产物放在哪里

不给第二个参数时写到 `dist/`（不进仓库）：

```
dist/README_segcells.zh-CN.md
dist/<arch>/segcells   dist/<arch>/segcells.sha256   dist/<arch>/BUILD_ID.txt   dist/<arch>/build.log
```

cell 包的打包脚本从这个目录（环境变量 `SEGCELLS_DIR`，默认 `t21-cell-kit/segcells/dist`）取 `segcells`、`segcells.sha256`、`BUILD_ID.txt` 和 `README_segcells.zh-CN.md`，放进包的 `segcells/`。外层脚本运行 bin cell 前用 `sha256sum -c segcells.sha256` 核对二进制。
