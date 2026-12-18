# UCI ISOLET Dataset / UCI ISOLET 数据集说明

The raw ISOLET `.data` files (~38.7 MB) are not tracked in Git. Please download them from the official UCI Machine Learning Repository before running the experiment scripts.

原始 ISOLET `.data` 数据文件（约 38.7 MB）未纳入 Git 版本控制。运行实验脚本前，请先从 UCI 官方仓库获取数据。

## Source / 数据来源

- **Dataset**: ISOLET (Isolated Letter Speech Recognition), UCI ML Repository #54
- **Authors**: Ron Cole, Mark Fanty (1991)
- **URL**: <https://archive.ics.uci.edu/dataset/54/isolet>
- **DOI**: <https://doi.org/10.24432/C51G69>
- **License**: CC BY 4.0

## Automatic Download / 自动下载

Run from the repository root / 在仓库根目录运行：

```bash
python scripts/download_data.py
```

## Manual Placement / 手动放置

Place the following two uncompressed files directly in this directory (`experiments/isolet/`):

将以下两个解压后的文件直接放入本目录（`experiments/isolet/`）：

| File | Rows (Samples) | Columns (617 features + 1 label) | Description |
|---|---:|---:|---|
| `isolet1+2+3+4.data` | 6,238 | 618 | Official training set (120 speakers × 26 letters × 2 reps, minus 2 missing) |
| `isolet5.data` | 1,559 | 618 | Official test set (30 disjoint speakers × 26 letters × 2 reps, minus 1 missing) |

## Quick Integrity Check / 完整性校验

```bash
python -c "import os; p='experiments/isolet'; print([(f, sum(1 for _ in open(os.path.join(p, f)))) for f in ['isolet1+2+3+4.data', 'isolet5.data']])"
```

Expected output / 期望输出：

```text
[('isolet1+2+3+4.data', 6238), ('isolet5.data', 1559)]
```
