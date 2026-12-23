from __future__ import annotations
import json
import re
from datetime import datetime, timezone
from pathlib import Path
import GEOparse
import numpy as np
import pandas as pd
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / 'data' / 'raw'
PROC_DIR = PROJECT_ROOT / 'data' / 'processed'
JSON_DIR = PROJECT_ROOT / 'results' / 'json'
SIGNATURES: dict[str, list[str]] = {'nfkb': ['NFKB1', 'RELA', 'NFKBIA', 'NFKB2', 'REL'], 'cytokine': ['TNF', 'IL6', 'IL1B', 'CXCL1', 'CXCL2', 'CCL2'], 'damage': ['MMP9', 'MMP2', 'S100A8', 'S100A9', 'LCN2'], 'repair': ['TGFB1', 'EGF', 'VEGFA', 'FGF7', 'PTGS2'], 'epithelial': ['CDH1', 'CLDN3', 'CLDN4', 'TJP1', 'VIL1']}
SIG_NAMES = list(SIGNATURES.keys())
MIN_GENES_PER_SIG = 2

def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    print(f'[{ts}] {msg}', flush=True)

def load_gse(accession: str) -> GEOparse.GEOTypes.GSE:
    _log(f'Loading {accession} from cache ({RAW_DIR}) ...')
    gse = GEOparse.get_GEO(geo=accession, destdir=str(RAW_DIR), silent=True)
    if len(gse.gsms) == 0:
        raise RuntimeError(f'{accession} loaded 0 samples from cache. Delete the cached SOFT file and rerun download.py.')
    _log(f'  {accession}: {len(gse.gsms)} samples, {len(gse.gpls)} platforms in object')
    return gse

def get_gpl(gse: GEOparse.GEOTypes.GSE, gpl_acc: str) -> GEOparse.GEOTypes.GPL:
    if gpl_acc in gse.gpls:
        gpl = gse.gpls[gpl_acc]
        if gpl.table is not None and len(gpl.table) > 100:
            _log(f'  {gpl_acc}: {len(gpl.table):,} probes (embedded in GSE SOFT)')
            return gpl
    _log(f'  {gpl_acc}: not embedded or empty, downloading separately ...')
    gpl = GEOparse.get_GEO(geo=gpl_acc, destdir=str(RAW_DIR), silent=True)
    if gpl.table is None or len(gpl.table) == 0:
        raise RuntimeError(f'GPL download for {gpl_acc} returned an empty annotation table.')
    _log(f'  {gpl_acc}: {len(gpl.table):,} probes (downloaded separately)')
    return gpl

def _pick_gene_column(table: pd.DataFrame, candidates: list[str], platform: str) -> str:
    for col in candidates:
        if col in table.columns:
            _log(f"  Using annotation column '{col}' for {platform}")
            return col
    raise ValueError(f'Cannot find a gene-symbol column in {platform}. Tried {candidates}. Available columns: {list(table.columns)[:30]}')

def build_probe_gene_map_affymetrix(gpl_table: pd.DataFrame) -> dict[str, list[str]]:
    gene_col = _pick_gene_column(gpl_table, candidates=['gene_assignment', 'Gene Symbol', 'GENE_SYMBOL'], platform='GPL6246')
    probe_gene: dict[str, list[str]] = {}
    for probe_id, raw_value in zip(gpl_table.index, gpl_table[gene_col]):
        if pd.isna(raw_value):
            continue
        value = str(raw_value).strip()
        if value in ('', '---', 'NA'):
            continue
        genes: list[str] = []
        if gene_col == 'gene_assignment':
            for block in value.split('///'):
                parts = [p.strip() for p in block.split('//')]
                if len(parts) >= 2:
                    sym = parts[1].strip().upper()
                    if sym and sym not in ('---', 'NA'):
                        genes.append(sym)
        else:
            for sym in re.split('[;,\\s]+', value):
                sym = sym.strip().upper()
                if sym and sym not in ('---', 'NA'):
                    genes.append(sym)
        if genes:
            probe_gene[str(probe_id)] = list(dict.fromkeys(genes))
    n_mapped = sum((1 for genes in probe_gene.values() if genes))
    _log(f'  Affymetrix probe-gene map: {n_mapped:,} probes with >=1 gene annotation')
    return probe_gene

def build_probe_gene_map_illumina(gpl_table: pd.DataFrame) -> dict[str, list[str]]:
    gene_col = _pick_gene_column(gpl_table, candidates=['Symbol', 'SYMBOL', 'ILMN_Gene', 'gene_symbol', 'Gene Symbol'], platform='GPL6885')
    probe_gene: dict[str, list[str]] = {}
    for probe_id, raw_value in zip(gpl_table.index, gpl_table[gene_col]):
        if pd.isna(raw_value):
            continue
        sym = str(raw_value).strip().upper()
        if sym and sym not in ('', '---', 'NA'):
            probe_gene[str(probe_id)] = [sym]
    _log(f'  Illumina probe-gene map: {len(probe_gene):,} probes with gene annotation')
    return probe_gene

def build_expression_matrix(gse: GEOparse.GEOTypes.GSE, sample_meta: pd.DataFrame) -> pd.DataFrame:
    gsm_names = sample_meta['gsm'].tolist()
    cols: dict[str, pd.Series] = {}
    for gsm_name in gsm_names:
        gsm = gse.gsms.get(gsm_name)
        if gsm is None or gsm.table is None or len(gsm.table) == 0:
            raise RuntimeError(f'Expression table missing for {gsm_name}.')
        tbl = gsm.table
        if 'ID_REF' in tbl.columns:
            tbl = tbl.set_index('ID_REF')
            tbl.index = tbl.index.astype(str)
        if 'VALUE' not in tbl.columns:
            raise RuntimeError(f"{gsm_name}: expression column 'VALUE' not found.")
        cols[gsm_name] = pd.to_numeric(tbl['VALUE'], errors='coerce')
    matrix = pd.DataFrame(cols)
    n_na = int(matrix.isna().sum().sum())
    if n_na > 0:
        _log(f'  {n_na:,} NaN values in expression matrix; imputing with probe mean')
        row_means = matrix.mean(axis=1)
        for col in matrix.columns:
            mask = matrix[col].isna()
            matrix.loc[mask, col] = row_means[mask]
    _log(f'  Expression matrix: {matrix.shape[0]:,} probes x {matrix.shape[1]} samples')
    return matrix

def probes_to_genes(expr_matrix: pd.DataFrame, probe_gene_map: dict[str, list[str]]) -> pd.DataFrame:
    gene_accumulator: dict[str, list[np.ndarray]] = {}
    for probe_id, genes in probe_gene_map.items():
        if probe_id not in expr_matrix.index:
            continue
        values = expr_matrix.loc[probe_id].values.astype(float)
        for gene in genes:
            gene_accumulator.setdefault(gene, []).append(values)
    if not gene_accumulator:
        raise RuntimeError('Zero probes matched between expression matrix and annotation map.')
    gene_expr = pd.DataFrame({gene: np.mean(rows, axis=0) for gene, rows in gene_accumulator.items()}, index=expr_matrix.columns).T
    _log(f'  Gene expression matrix: {gene_expr.shape[0]:,} genes x {gene_expr.shape[1]} samples')
    return gene_expr

def compute_signature_scores(gene_expr: pd.DataFrame, accession: str) -> tuple[pd.DataFrame, dict]:
    gene_expr_up = gene_expr.copy()
    gene_expr_up.index = gene_expr_up.index.str.upper()
    available = set(gene_expr_up.index)
    mu = gene_expr_up.mean(axis=1)
    std = gene_expr_up.std(axis=1)
    std[std < 1e-10] = 1.0
    gene_z = gene_expr_up.sub(mu, axis=0).div(std, axis=0)
    coverage: dict[str, dict] = {}
    score_cols: dict[str, pd.Series] = {}
    for sig_name, sig_genes in SIGNATURES.items():
        upper_genes = [g.upper() for g in sig_genes]
        found = [g for g in upper_genes if g in available]
        missing = [g for g in upper_genes if g not in available]
        if missing:
            _log(f'  {accession} {sig_name:12s}: {len(missing)} genes not on platform -> {missing}')
        assert len(found) >= MIN_GENES_PER_SIG, f"{accession} signature '{sig_name}' has only {len(found)} mapped gene(s): {found}"
        coverage[sig_name] = {'found': found, 'missing': missing, 'n_found': len(found), 'n_total': len(upper_genes), 'coverage_pct': round(100.0 * len(found) / len(upper_genes), 1)}
        score_cols[sig_name] = gene_z.loc[found].mean(axis=0)
    return (pd.DataFrame(score_cols, index=gene_z.columns), coverage)

def timecourse_normalize(raw_scores: pd.DataFrame, meta: pd.DataFrame, accession: str) -> pd.DataFrame:
    norm = raw_scores.copy().astype(float)
    day_series = meta.set_index('gsm').loc[norm.index, 'day']
    for col in norm.columns:
        tp_means = norm[col].groupby(day_series).mean().sort_index()
        baseline = float(tp_means.iloc[0])
        if col == 'epithelial':
            anchor = float(tp_means.min())
            scale = baseline - anchor
            assert scale > 1e-06, f"{accession} signature '{col}' has near-zero time-course variance."
            norm[col] = (norm[col] - anchor) / scale
        else:
            anchor = float(tp_means.max())
            scale = anchor - baseline
            assert scale > 1e-06, f"{accession} signature '{col}' has near-zero time-course variance."
            norm[col] = (norm[col] - baseline) / scale
    norm = norm.clip(0.0, 1.0)
    vmin = float(norm.min().min())
    vmax = float(norm.max().max())
    assert vmin >= -1e-09, f'Normalization produced value below 0: {vmin:.6f}'
    assert vmax <= 1.0 + 1e-09, f'Normalization produced value above 1: {vmax:.6f}'
    _log(f'  {accession}: control-anchored time-course normalisation complete')
    return norm

def aggregate_by_timepoint(scores_norm: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    df = scores_norm.copy()
    df.index = meta['gsm'].values
    df['day'] = meta.set_index('gsm').loc[df.index, 'day'].values
    agg = df.groupby('day')[SIG_NAMES].agg(['mean', 'std'])
    agg.columns = [f'{sig}_{stat}' for sig, stat in agg.columns]
    agg.index.name = 'day'
    return agg.sort_index()

def save_outputs(accession: str, scores_norm: pd.DataFrame, scores_by_tp: pd.DataFrame, coverage: dict, meta: pd.DataFrame) -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    JSON_DIR.mkdir(parents=True, exist_ok=True)
    out = scores_norm.copy()
    out.index = meta['gsm'].values
    out.index.name = 'gsm'
    out = out.reset_index()
    out.insert(1, 'day', meta.set_index('gsm').loc[out['gsm'].values, 'day'].values)
    path_samples = PROC_DIR / f'{accession.lower()}_signature_scores.csv'
    out.to_csv(path_samples, index=False)
    path_tp = PROC_DIR / f'{accession.lower()}_signature_scores_by_timepoint.csv'
    scores_by_tp.to_csv(path_tp)
    path_cov = JSON_DIR / f'{accession.lower()}_gene_coverage.json'
    path_cov.write_text(json.dumps({'accession': accession, 'generated_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), 'signatures': coverage}, indent=2))
    _log(f'  Saved: {path_samples.name}')
    _log(f'  Saved: {path_tp.name}')
    _log(f'  Saved: {path_cov.name}')

def main() -> dict:
    results: dict = {}
    _log('=' * 60)
    _log('GSE42768 - Affymetrix Mouse Gene 2.0 ST (GPL6246)')
    _log('=' * 60)
    meta42768 = pd.read_csv(PROC_DIR / 'gse42768_sample_metadata.csv')
    gse42768 = load_gse('GSE42768')
    gpl6246 = get_gpl(gse42768, 'GPL6246')
    gpl6246_tbl = gpl6246.table.set_index('ID') if 'ID' in gpl6246.table.columns else gpl6246.table
    probe_map_affy = build_probe_gene_map_affymetrix(gpl6246_tbl)
    expr42768 = build_expression_matrix(gse42768, meta42768)
    gene_expr42768 = probes_to_genes(expr42768, probe_map_affy)
    raw42768, cov42768 = compute_signature_scores(gene_expr42768, 'GSE42768')
    sc42768 = timecourse_normalize(raw42768, meta42768, 'GSE42768')
    tp42768 = aggregate_by_timepoint(sc42768, meta42768)
    save_outputs('GSE42768', sc42768, tp42768, cov42768, meta42768)
    results['scores_42768'] = sc42768
    results['tp_42768'] = tp42768
    results['coverage_42768'] = cov42768
    _log('=' * 60)
    _log('GSE35609 - Illumina MouseRef-8 v2.0 (GPL6885)')
    _log('=' * 60)
    meta35609 = pd.read_csv(PROC_DIR / 'gse35609_sample_metadata.csv')
    gse35609 = load_gse('GSE35609')
    gpl6885 = get_gpl(gse35609, 'GPL6885')
    gpl6885_tbl = gpl6885.table.set_index('ID') if 'ID' in gpl6885.table.columns else gpl6885.table
    probe_map_illum = build_probe_gene_map_illumina(gpl6885_tbl)
    expr35609 = build_expression_matrix(gse35609, meta35609)
    gene_expr35609 = probes_to_genes(expr35609, probe_map_illum)
    raw35609, cov35609 = compute_signature_scores(gene_expr35609, 'GSE35609')
    sc35609 = timecourse_normalize(raw35609, meta35609, 'GSE35609')
    tp35609 = aggregate_by_timepoint(sc35609, meta35609)
    save_outputs('GSE35609', sc35609, tp35609, cov35609, meta35609)
    results['scores_35609'] = sc35609
    results['tp_35609'] = tp35609
    results['coverage_35609'] = cov35609
    _log('=' * 60)
    _log('Preprocessing complete.')
    for acc, key in [('GSE42768', 'scores_42768'), ('GSE35609', 'scores_35609')]:
        sc = results[key]
        _log(f'  {acc}: {sc.shape[0]} samples x {sc.shape[1]} signatures  range=[{sc.min().min():.4f}, {sc.max().max():.4f}]')
    return results
if __name__ == '__main__':
    main()
