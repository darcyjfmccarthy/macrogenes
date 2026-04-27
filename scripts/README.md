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
