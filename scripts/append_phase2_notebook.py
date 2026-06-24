#!/usr/bin/env python3
"""Execute phase-2 report cells separately and append them to the phase-1 notebook."""

import argparse
import hashlib
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def cell_hash(cell):
    return hashlib.sha256(
        json.dumps(cell, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def code_cells(phase1_root, phase2_root):
    setup = f"""import json
from pathlib import Path
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import umap
from IPython.display import Markdown, display

_sklearn_check_array = umap.umap_.check_array
def _phase2_compatible_check_array(*args, **kwargs):
    if 'ensure_all_finite' in kwargs:
        kwargs['force_all_finite'] = kwargs.pop('ensure_all_finite')
    return _sklearn_check_array(*args, **kwargs)
umap.umap_.check_array = _phase2_compatible_check_array

PHASE1_ROOT = Path({str(phase1_root)!r})
PHASE2_ROOT = Path({str(phase2_root)!r})
PHASE2_RUNS = ['bridge_frozen', 'bridge_mmd', 'low_mass_ot', 'fused_gw', 'anchor_curriculum']
sns.set_theme(style='whitegrid', context='notebook')
display(Markdown('# Phase 2: Logged Preservation and Alignment Study'))
display(pd.read_csv(PHASE2_ROOT / 'experiment_matrix.csv'))"""

    logging = """audit_rows = []
for run in PHASE2_RUNS:
    results = PHASE2_ROOT / run / 'saturn_results'
    manifest = json.loads((results / 'run_manifest.json').read_text())
    batch = pd.read_csv(results / 'batch_history.csv.gz')
    epoch = pd.read_csv(results / 'epoch_history.csv')
    gradient = pd.read_csv(results / 'gradient_history.csv')
    audit_rows.append({
        'run': run,
        'batches_logged': len(batch),
        'epochs_logged': len(epoch),
        'gradient_epochs': len(gradient),
        'checkpoint_hash': manifest['pretrain_checkpoint_sha256'],
        'causal_contrast': manifest['causal_contrast'],
        'completed': 'completed_at' in manifest,
    })
display(Markdown('## Logging and reproducibility audit'))
display(pd.DataFrame(audit_rows))"""

    details = """phase2_final_rows = []
for run in PHASE2_RUNS:
    results = PHASE2_ROOT / run / 'saturn_results'
    epoch = pd.read_csv(results / 'epoch_history.csv')
    evaluation = pd.read_csv(results / 'evaluation_history.csv')
    gradient = pd.read_csv(results / 'gradient_history.csv')
    transport_path = results / 'transport_history.csv'
    anchor_path = results / 'anchor_history.csv'
    transport = pd.read_csv(transport_path) if transport_path.stat().st_size else pd.DataFrame()
    anchor = pd.read_csv(anchor_path) if anchor_path.stat().st_size else pd.DataFrame()
    phase2_final_rows.append(evaluation.loc[evaluation.epoch.idxmax()].copy())

    display(Markdown(f'## Phase 2 run: {run}'))
    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    axes[0].plot(epoch.epoch, epoch.total_loss_mean, label='total')
    axes[0].plot(epoch.epoch, epoch.alignment_loss_mean, label='alignment')
    axes[0].plot(epoch.epoch, epoch.weighted_preservation_loss_mean, label='weighted preservation')
    axes[0].set(title='Loss decomposition', xlabel='epoch'); axes[0].legend()
    axes[1].plot(epoch.epoch, epoch.teacher_top15_recall_at_50, label='recall@50')
    axes[1].axhline(.70, color='black', linestyle='--', label='constraint')
    axes[1].plot(epoch.epoch, epoch.top15_overlap, label='exact top-15 overlap')
    axes[1].set(title='Preservation constraint', xlabel='epoch'); axes[1].legend()
    axes[2].plot(gradient.epoch, gradient.gradient_cosine_similarity, label='gradient cosine')
    axes[2].plot(gradient.epoch, gradient.weighted_gradient_ratio, label='weighted norm ratio')
    axes[2].axhline(0, color='black', linewidth=.8)
    axes[2].set(title='Gradient interaction', xlabel='epoch'); axes[2].legend()
    plt.tight_layout(); plt.show()
    display(evaluation.set_index('epoch'))
    if not transport.empty:
        display(Markdown('### Transport diagnostics'))
        display(transport.groupby(['epoch', 'species_a', 'species_b']).mean(numeric_only=True).reset_index())
    if not anchor.empty:
        display(Markdown('### Anchor diagnostics'))
        display(anchor.groupby('epoch').mean(numeric_only=True).reset_index())

    adata = ad.read_h5ad(results / 'final_adata.h5ad')
    coordinates = umap.UMAP(n_neighbors=15, metric='cosine', random_state=0).fit_transform(np.asarray(adata.X))
    adata.obsm['X_umap'] = coordinates
    species = adata.obs.species.astype(str).to_numpy()
    labels = adata.obs.labels2.astype(str).to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for value, color in zip(sorted(set(species)), sns.color_palette('tab10', len(set(species)))):
        mask = species == value
        axes[0].scatter(coordinates[mask, 0], coordinates[mask, 1], s=3, alpha=.7, color=color, label=value, rasterized=True)
    axes[0].legend(markerscale=4, frameon=False); axes[0].set_title(f'{run}: species')
    label_order = sorted(set(labels)); palette = dict(zip(label_order, sns.color_palette('husl', len(label_order))))
    for value in label_order:
        mask = labels == value
        axes[1].scatter(coordinates[mask, 0], coordinates[mask, 1], s=3, alpha=.7, color=palette[value], rasterized=True)
    axes[1].set_title(f'{run}: labels2 ({len(label_order)} labels)')
    for axis in axes: axis.set(xticks=[], yticks=[], xlabel='UMAP1', ylabel='UMAP2')
    plt.tight_layout(); fig.savefig(results / 'final_umap.png', dpi=180, bbox_inches='tight'); plt.show()"""

    comparison = """display(Markdown('## Cross-phase bridge comparisons'))
matrix = pd.read_csv(PHASE2_ROOT / 'experiment_matrix.csv')
diagnostics = pd.read_csv(PHASE2_ROOT / 'cross_phase_diagnostics.csv')
effects = []
for child, parent in [('bridge_frozen', 'frozen_neighbors'), ('bridge_mmd', 'mmd')]:
    child_eval = pd.read_csv(PHASE2_ROOT / child / 'saturn_results/evaluation_history.csv')
    parent_eval = pd.read_csv(PHASE1_ROOT / parent / 'saturn_results/evaluation_history.csv')
    merged = child_eval.merge(parent_eval, on='epoch', suffixes=('_phase2', '_phase1'))
    for metric in ['species_mixing_fraction', 'label_same_neighbor_fraction', 'eval_triplet_margin_loss']:
        merged[f'{metric}_effect'] = merged[f'{metric}_phase2'] - merged[f'{metric}_phase1']
    merged['contrast'] = f'{child} vs {parent}'
    effects.append(merged)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for axis, metric in zip(axes, ['species_mixing_fraction', 'label_same_neighbor_fraction', 'eval_triplet_margin_loss']):
        axis.plot(merged.epoch, merged[f'{metric}_phase1'], marker='o', label=parent)
        axis.plot(merged.epoch, merged[f'{metric}_phase2'], marker='o', label=child)
        axis.set(title=metric, xlabel='epoch'); axis.legend()
    plt.tight_layout(); plt.show()
paired_effects = pd.concat(effects, ignore_index=True)
paired_effects.to_csv(PHASE2_ROOT / 'paired_effects.csv', index=False)
display(paired_effects)

display(Markdown('### Preservation replay across both phases'))
display(diagnostics.groupby(['phase', 'run']).tail(1).sort_values(['phase', 'run']))"""

    final = """phase2_summary = pd.DataFrame(phase2_final_rows).reset_index(drop=True)
phase2_summary.to_csv(PHASE2_ROOT / 'summary_phase2.csv', index=False)
phase1_summary = pd.read_csv(PHASE1_ROOT / 'summary.csv')
phase1_summary['phase'] = 'phase1'
phase2_summary['phase'] = 'phase2'
summary_all = pd.concat([phase1_summary, phase2_summary], ignore_index=True, sort=False)
final_topology = diagnostics.sort_values('epoch').groupby(['phase', 'run']).tail(1)
topology_columns = ['phase', 'run', 'teacher_top15_recall_at_50', 'top5_overlap', 'top15_overlap', 'top50_overlap', 'replay_old_top15_kl', 'embedding_effective_rank']
summary_all = summary_all.merge(final_topology[topology_columns], on=['phase', 'run'], how='left')
gradient_summaries = []
for run in PHASE2_RUNS:
    gradients = pd.read_csv(PHASE2_ROOT / run / 'saturn_results/gradient_history.csv')
    gradient_summaries.append({
        'run': run,
        'gradient_cosine_mean': gradients.gradient_cosine_similarity.mean(),
        'gradient_conflict_fraction': (gradients.gradient_cosine_similarity < 0).mean(),
        'weighted_gradient_ratio_mean': gradients.weighted_gradient_ratio.mean(),
    })
summary_all = summary_all.merge(pd.DataFrame(gradient_summaries), on='run', how='left')
baseline = phase1_summary.loc[phase1_summary.run == 'baseline'].iloc[0]
for metric in ['species_mixing_fraction', 'label_same_neighbor_fraction', 'eval_triplet_margin_loss']:
    summary_all[f'{metric}_baseline_ratio'] = summary_all[metric] / baseline[metric]
parent_by_run = dict(zip(matrix.run, matrix.phase1_parent))
for metric in ['species_mixing_fraction', 'label_same_neighbor_fraction', 'eval_triplet_margin_loss']:
    parent_values = dict(zip(phase1_summary.run, phase1_summary[metric]))
    summary_all[f'{metric}_parent_delta'] = [
        row[metric] - parent_values[parent_by_run[row.run]]
        if row.phase == 'phase2' and pd.notna(parent_by_run.get(row.run)) else np.nan
        for _, row in summary_all.iterrows()
    ]

def _dominated(row, table):
    no_worse = (table.species_mixing_fraction >= row.species_mixing_fraction) & (table.label_same_neighbor_fraction >= row.label_same_neighbor_fraction) & (table.eval_triplet_margin_loss <= row.eval_triplet_margin_loss)
    strictly = (table.species_mixing_fraction > row.species_mixing_fraction) | (table.label_same_neighbor_fraction > row.label_same_neighbor_fraction) | (table.eval_triplet_margin_loss < row.eval_triplet_margin_loss)
    return bool((no_worse & strictly).any())
summary_all['pareto_nondominated_all'] = [not _dominated(row, summary_all) for _, row in summary_all.iterrows()]
summary_all.loc[summary_all.phase == 'phase2'].to_csv(PHASE2_ROOT / 'summary_phase2.csv', index=False)
summary_all.to_csv(PHASE2_ROOT / 'summary_all.csv', index=False)
display(Markdown('## Combined phase-1 and phase-2 comparison'))
display(summary_all.set_index(['phase', 'run']))
fig, ax = plt.subplots(figsize=(9, 7))
points = ax.scatter(summary_all.species_mixing_fraction, summary_all.label_same_neighbor_fraction, c=summary_all.eval_triplet_margin_loss, s=np.where(summary_all.pareto_nondominated_all, 150, 65), cmap='viridis_r')
for _, row in summary_all.iterrows(): ax.annotate(row.run, (row.species_mixing_fraction, row.label_same_neighbor_fraction), xytext=(4, 3), textcoords='offset points', fontsize=8)
ax.set(xlabel='species mixing fraction', ylabel='label same-neighbor fraction', title='Combined Pareto comparison')
fig.colorbar(points, ax=ax, label='fixed evaluation loss'); plt.tight_layout(); plt.show()

conclusions = matrix[['run', 'phase1_parent', 'causal_contrast', 'changed_factors']].copy()
conclusions['interpretation_class'] = np.where(conclusions.causal_contrast, 'paired preservation effect', 'descriptive multi-factor/novel method')
conclusions = conclusions.merge(
    summary_all.loc[summary_all.phase == 'phase2', ['run', 'species_mixing_fraction', 'label_same_neighbor_fraction', 'eval_triplet_margin_loss', 'pareto_nondominated_all']],
    on='run', how='left'
)
display(Markdown('## Write-up interpretation classes'))
display(conclusions)"""
    return [
        nbformat.v4.new_markdown_cell("# Phase 2", id="phase2-heading"),
        nbformat.v4.new_code_cell(setup, id="phase2-setup"),
        nbformat.v4.new_code_cell(logging, id="phase2-logging-audit"),
        nbformat.v4.new_code_cell(details, id="phase2-run-details"),
        nbformat.v4.new_code_cell(comparison, id="phase2-bridge-comparison"),
        nbformat.v4.new_code_cell(final, id="phase2-combined-summary"),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--notebook", required=True)
    parser.add_argument("--phase1-root", required=True)
    parser.add_argument("--phase2-root", required=True)
    parser.add_argument("--audit-output", required=True)
    args = parser.parse_args()

    notebook_path = Path(args.notebook).resolve()
    phase1_root = Path(args.phase1_root).resolve()
    phase2_root = Path(args.phase2_root).resolve()
    notebook = nbformat.read(notebook_path, as_version=4)
    if any(str(cell.get("id", "")).startswith("phase2-") for cell in notebook.cells):
        raise RuntimeError("Phase-2 cells already exist; refusing to modify existing cells")
    original_hashes = [cell_hash(cell) for cell in notebook.cells]
    original_count = len(notebook.cells)

    temporary = nbformat.v4.new_notebook(
        cells=code_cells(phase1_root, phase2_root),
        metadata=notebook.metadata,
    )
    executed = NotebookClient(
        temporary,
        timeout=-1,
        kernel_name="python3",
        resources={"metadata": {"path": str(notebook_path.parent.parent)}},
    ).execute()
    notebook.cells.extend(executed.cells)
    if [cell_hash(cell) for cell in notebook.cells[:original_count]] != original_hashes:
        raise RuntimeError("Existing notebook cells changed before write")
    nbformat.write(notebook, notebook_path)

    reloaded = nbformat.read(notebook_path, as_version=4)
    final_original_hashes = [cell_hash(cell) for cell in reloaded.cells[:original_count]]
    if final_original_hashes != original_hashes:
        raise RuntimeError("Existing notebook cells changed during write")
    audit = {
        "original_cell_count": original_count,
        "appended_cell_count": len(reloaded.cells) - original_count,
        "original_cell_hashes": original_hashes,
        "post_write_original_cell_hashes": final_original_hashes,
        "existing_cells_unchanged": True,
        "preserved": True,
    }
    Path(args.audit_output).write_text(json.dumps(audit, indent=2, sort_keys=True))
    print(json.dumps(audit, sort_keys=True))


if __name__ == "__main__":
    main()
