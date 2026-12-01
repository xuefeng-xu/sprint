## Private Vector Retrieval

### Reproduction

To reproduce results for the `cifar60k` dataset:

```bash
sh reproduce.sh cifar60k
```

Plots are saved in `../img/{dataset}/{time,batch_*}.pdf`

| Parameter | Description | Values |
|---|---|---|
| `dataset` | Dataset name | String (e.g., `cifar60k`) |

---

### SPRINT Search with PIR

```bash
go run search.go -dataset cifar60k
```

Results are saved in `../result/{dataset}/pir.jsonl`

| Parameter | Description | Values |
|---|---|---|
| `dataset` | Dataset name | String (e.g., `cifar60k`) |
| `n0` | Number of the root node | Integer (e.g., `100`) |
| `branch` | Tree branching factor | Integer (e.g., `2`) |
| `beamw` | Beam width for search | Integer (e.g., `1`) |
| `cached` | Cached index depth | Integer (e.g., `1`) |
| `pack` | Pack sibling vectors | `1` (default, on) or `0` (off) |
| `serdes` | Serialize/deserialize messages | `0` (default, off) or `1` (on) |

---

### Batch Search with PIR

```bash
go run batch/main.go -dataset cifar60k -batchsize 10
```

Results are saved in `../result/{dataset}/batch.jsonl`

| Parameter | Description | Values |
|---|---|---|
| `dataset` | Dataset name | String (e.g., `cifar60k`) |
| `n0` | Number of the root node | Integer (e.g., `100`) |
| `branch` | Tree branching factor | Integer (e.g., `2`) |
| `beamw` | Beam width for search | Integer (e.g., `1`) |
| `cached` | Cached index depth | Integer (e.g., `1`) |
| `batchsize` | Batch size for retrieval | Integer (e.g., `10`) |
| `pack` | Pack sibling vectors | `1` (default, on) or `0` (off) |
| `serdes` | Serialize/deserialize messages | `0` (default, off) or `1` (on) |

---

### Time vs Branching Factor (Figure 6)

```bash
sh branch.sh cifar60k 4
```

Plots are saved in `../img/{dataset}/branch_beamw_{beamw}.pdf`

| Parameter | Description | Values |
|---|---|---|
| `dataset` | Dataset name | String (e.g., `cifar60k`) |
| `beamw` | Beam width for search | Integer (e.g., `4`) |

---

### Vector Preprocessing

We use Inner Product as the similarity metric. However, [Pacmann](https://github.com/wuwuz/Pacmann) uses Euclidean distance, therefore we need to preprocess the vectors before running Pacmann.

```bash
python preprocess.py --dataset cifar60k
```

Preprocessed vectors are saved as `ip_{dataset}_base.fvecs` and `ip_{dataset}_query.fvecs` in `../dataset/{dataset}/`
