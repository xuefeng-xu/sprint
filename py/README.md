## Balanced Hierarchical Tree Indexing

### Reproduction

To reproduce results for the `cifar60k` dataset:

```bash
python reproduce.py --dataset cifar60k
```

Plots are saved in `../img/{dataset}/*.pdf`

| Parameter | Description | Values |
|---|---|---|
| `dataset` | Dataset name | String (e.g., `cifar60k`) |

---

### Build Tree Index

```bash
python index.py --dataset cifar60k --n0 100 --branch 2
```

Indices are saved in `../dataset/{dataset}/indices/n0_{n0}_branch_{branch}.json`

| Parameter | Description | Values |
|---|---|---|
| `dataset` | Dataset name | String (e.g., `cifar60k`) |
| `n0` | Number of the root node | Integer (e.g., `100`) |
| `branch` | Tree branching factor | Integer (e.g., `2`) |

---

### SPRINT Search Simulation

```bash
python search.py --dataset cifar60k --beamwidth 3
```

Results are saved in `../result/{dataset}/recall.jsonl`

| Parameter | Description | Values |
|---|---|---|
| `dataset` | Dataset name | String (e.g., `cifar60k`) |
| `n0` | Number of the root node | Integer (e.g., `100`) |
| `branch` | Tree branching factor | Integer (e.g., `2`) |
| `beamw` | Beam width for search | Integer (e.g., `1`) |
| `cached` | Cached index depth | Integer (e.g., `1`) |

---

### Tiptoe Search Simulation

```bash
python tiptoe.py --dataset cifar60k
```

Indices are saved in `../dataset/{dataset}/indices/tiptoe.json`

Results are saved in `../result/{dataset}/tiptoe.jsonl`

| Parameter | Description | Values |
|---|---|---|
| `dataset` | Dataset name | String (e.g., `cifar60k`) |
| `beamw` | Beam width for search | Integer (e.g., `1`) |
