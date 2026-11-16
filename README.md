# PathBSR

Implementation of **Path Reasoning with BM25-based Similarity Retrieval for
Sparse Knowledge Graph Completion**, a master's thesis at National Tsing Hua
University (2026).

PathBSR is a retrieval-based method for sparse knowledge graph completion. It
retrieves structurally similar proxy entities with BM25 and combines graph-derived
evidence to rank candidate answers, without iterative gradient-based parameter
training.

## Method

![Overview of PathBSR: offline preparation and online inference](assets/pathbsr_framework.png)

*Overview of the PathBSR framework: offline preparation and online inference.*

1. **Offline preparation:** construct entity structural features and mine a Global
   Path List from the training graph.
2. **Evidence generation:** retrieve proxy entities with BM25 and collect Proxy
   Evidence, Path Evidence, and Frequency Evidence.
3. **Candidate ranking:** combine the evidence through Candidate Scoring and
   apply Path Verification to the top-ranked candidates.

## Installation

Use a Python 3.10 environment and install the dependencies:

```bash
git clone https://github.com/marksu1104/PathBSR.git
cd PathBSR
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Datasets

The main experiments use **FB15K-237-10, FB15K-237-20, FB15K-237-50, NELL23K,
and WD-singer**. WN18RR is included as a supplementary comparison.

The dataset splits are available in the companion
[SparseKGC repository](https://github.com/marksu1104/SparseKGC/tree/main/datasets).
Copy the required dataset directories into `datasets/`:

```text
datasets/
  NELL23K/
    train.txt
    valid.txt
    test.txt
```

Each file contains tab-separated triples in **head, tail, relation** order, with
no header. Prepare all three splits before evaluation. Reverse edges are added
automatically by PathBSR.

WD-singer uses its official split, which contains duplicate facts and overlap
between splits.

## Evaluation

Evaluate the five main benchmarks and supplementary WN18RR dataset with the
default configuration:

```bash
python scripts/run_pathbsr.py \
  --dataset FB15K-237-10 \
  --dataset FB15K-237-20 \
  --dataset FB15K-237-50 \
  --dataset NELL23K \
  --dataset WD-singer \
  --dataset WN18RR \
  --split test \
  --output results/runs/pathbsr_best_model_test.csv
```

To evaluate a single benchmark, keep only its `--dataset` option. Use
`--split valid` for validation. Run `python scripts/run_pathbsr.py --help` for
available options.

The thesis reports MRR and Hits@3 under two evaluation protocols:

| Protocol | Prediction direction | Tie handling |
| --- | --- | --- |
| Main | Head and tail | Average rank |
| SOTA comparison | Tail only | Optimistic rank |

Both use filtered ranking over the full entity set. Each run saves the Main
Protocol metrics and the tail-only optimistic metrics in the output CSV.

## Additional Experiments

Generate the Path Count and Relation Cardinality analyses, followed by the
PathBSR ablations and structural analyses:

```bash
python scripts/structural_analysis.py
python scripts/pathbsr_experiments.py
```

Comparisons with other methods require their prediction exports under
`external_predictions/`. Baseline implementations are maintained in
[SparseKGC](https://github.com/marksu1104/SparseKGC).
Interactive examples are available in [notebooks/](notebooks/).

## Citation

```bibtex
@mastersthesis{su2026pathbsr,
  author = {Su, Chin},
  title = {Path Reasoning with {BM25}-based Similarity Retrieval for Sparse Knowledge Graph Completion},
  school = {National Tsing Hua University},
  year = {2026}
}
```

## License

The original code in this repository is released under the [MIT License](LICENSE).
Datasets, external predictions, third-party software, and the thesis are not
covered by this license and retain their respective terms.
