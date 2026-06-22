# h5ad summarizer

Small CLI to print a quick summary of an AnnData `.h5ad` file and optionally
dump a JSON summary.

Usage
```
python scripts/describe_h5ad.py data/cell_atlases/h_sapiens.h5ad --json summary.json
```

Dependencies
- anndata

Install with:
```bash
pip install anndata
# optionally: pip install scanpy  # for extra utilities
```

What it prints
- shape (n_obs, n_vars)
- lists of `obs` and `var` columns
- `obsm`, `varm`, `layers`, `uns` keys
- small preview of categorical `obs` columns

## Label-agnostic SATURN benchmark

Run the labeled baseline and the five fixed label-free trials in the `saturn`
environment with a system GPU:

```bash
conda run -n saturn bash scripts/run_label_agnostic_benchmark.sh
```

Results are written under `out/label_agnostic_benchmark/`. The shared pretraining
checkpoint, label-free teacher graph, and evaluation-only triplets are kept in
separate files under `shared/`. Each run contains its full configuration, model,
loss history, evaluation history, AnnData outputs, and UMAP figure. The executed
comparison notebook is `notebooks/label_agnostic_benchmark.ipynb`.

The runner refuses to overwrite completed runs. Set `FORCE=1` only when a clean
rerun is intended. A dependency-free CPU verification is available with:

```bash
conda run -n saturn python tests/test_label_free_utils.py
conda run -n saturn python scripts/run_label_free_cpu_smoke.py
```
