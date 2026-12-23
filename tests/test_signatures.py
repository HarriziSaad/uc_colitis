import numpy as np
import pandas as pd
import pytest
from src.data.preprocess import MIN_GENES_PER_SIG, SIGNATURES, SIG_NAMES, aggregate_by_timepoint, build_probe_gene_map_affymetrix, build_probe_gene_map_illumina, compute_signature_scores, timecourse_normalize, probes_to_genes

def _make_gpl_affymetrix(symbols: list[str]) -> pd.DataFrame:
    records = []
    for i, sym in enumerate(symbols):
        records.append({'ID': f'1000{i:04d}_at', 'gene_assignment': f'NM_{i:06d} // {sym} // description // chr1 // ///'})
    df = pd.DataFrame(records).set_index('ID')
    return df

def _make_gpl_illumina(symbols: list[str]) -> pd.DataFrame:
    records = [{'ID': f'ILMN_{i:07d}', 'Symbol': sym} for i, sym in enumerate(symbols)]
    df = pd.DataFrame(records).set_index('ID')
    return df

def _make_expr_matrix(probe_ids: list[str], n_samples: int=10, seed: int=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    gsms = [f'GSM{1000 + i}' for i in range(n_samples)]
    data = rng.uniform(3.0, 12.0, size=(len(probe_ids), n_samples))
    return pd.DataFrame(data, index=probe_ids, columns=gsms)

def _make_sample_meta(n: int=10, days: list[int] | None=None) -> pd.DataFrame:
    if days is None:
        days = [i % 5 for i in range(n)]
    gsms = [f'GSM{1000 + i}' for i in range(n)]
    return pd.DataFrame({'gsm': gsms, 'day': days})

def test_affy_map_parses_gene_symbols():
    symbols = ['Nfkb1', 'Tnf', 'Mmp9']
    gpl_df = _make_gpl_affymetrix(symbols)
    pgmap = build_probe_gene_map_affymetrix(gpl_df)
    mapped = {gene for genes in pgmap.values() for gene in genes}
    for sym in symbols:
        assert sym.upper() in mapped, f'{sym} not found in mapping'

def test_affy_map_skips_empty_fields():
    records = [{'ID': 'probe_1', 'gene_assignment': '---'}, {'ID': 'probe_2', 'gene_assignment': 'NM_001 // Gfap // desc // chr // ///'}]
    gpl_df = pd.DataFrame(records).set_index('ID')
    pgmap = build_probe_gene_map_affymetrix(gpl_df)
    assert 'probe_1' not in pgmap
    assert 'probe_2' in pgmap

def test_affy_map_deduplicates_genes():
    records = [{'ID': 'p1', 'gene_assignment': 'NM_1 // Gfap // d // c /// NM_2 // Gfap // d // c'}]
    gpl_df = pd.DataFrame(records).set_index('ID')
    pgmap = build_probe_gene_map_affymetrix(gpl_df)
    assert pgmap['p1'].count('GFAP') == 1

def test_illumina_map_parses_symbols():
    symbols = ['Tgfb1', 'Egf', 'Cdh1']
    gpl_df = _make_gpl_illumina(symbols)
    pgmap = build_probe_gene_map_illumina(gpl_df)
    mapped = {gene for genes in pgmap.values() for gene in genes}
    for sym in symbols:
        assert sym.upper() in mapped

def test_illumina_map_skips_na():
    records = [{'ID': 'ILMN_1', 'Symbol': '---'}, {'ID': 'ILMN_2', 'Symbol': 'Vim'}]
    gpl_df = pd.DataFrame(records).set_index('ID')
    pgmap = build_probe_gene_map_illumina(gpl_df)
    assert 'ILMN_1' not in pgmap
    assert 'ILMN_2' in pgmap

def test_probes_to_genes_averages_multi_probe():
    probes = ['p1', 'p2', 'p3']
    expr = _make_expr_matrix(probes, n_samples=4)
    pgmap = {'p1': ['GENE_A'], 'p2': ['GENE_A'], 'p3': ['GENE_B']}
    result = probes_to_genes(expr, pgmap)
    expected = (expr.loc['p1'] + expr.loc['p2']) / 2.0
    np.testing.assert_allclose(result.loc['GENE_A'].values, expected.values, rtol=1e-05)

def test_probes_to_genes_missing_probes_ignored():
    probes = ['p1', 'p2']
    expr = _make_expr_matrix(probes, n_samples=4)
    pgmap = {'p1': ['GENE_A'], 'p_missing': ['GENE_B']}
    result = probes_to_genes(expr, pgmap)
    assert 'GENE_A' in result.index
    assert 'GENE_B' not in result.index

def test_probes_to_genes_no_overlap_raises():
    probes = ['p1', 'p2']
    expr = _make_expr_matrix(probes)
    pgmap = {'q1': ['GENE_A']}
    with pytest.raises(RuntimeError, match='Zero probes'):
        probes_to_genes(expr, pgmap)

def _make_gene_expr_with_sigs(n_samples: int=20, seed: int=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    genes = list({g for gs in SIGNATURES.values() for g in gs})
    data = rng.uniform(3.0, 12.0, size=(len(genes), n_samples))
    gsms = [f'GSM{2000 + i}' for i in range(n_samples)]
    return pd.DataFrame(data, index=genes, columns=gsms)

def test_compute_scores_has_five_columns():
    gene_expr = _make_gene_expr_with_sigs()
    raw, cov = compute_signature_scores(gene_expr, 'TEST')
    assert set(raw.columns) == set(SIG_NAMES)

def test_compute_scores_correct_row_count():
    n = 15
    gene_expr = _make_gene_expr_with_sigs(n_samples=n)
    raw, _ = compute_signature_scores(gene_expr, 'TEST')
    assert len(raw) == n

def test_compute_scores_coverage_logged():
    gene_expr = _make_gene_expr_with_sigs()
    _, cov = compute_signature_scores(gene_expr, 'TEST')
    for sig in SIG_NAMES:
        assert sig in cov
        assert cov[sig]['n_found'] >= MIN_GENES_PER_SIG

def test_compute_scores_fails_below_min_genes():
    rng = np.random.default_rng(0)
    genes = ['NFKB1']
    data = rng.uniform(0, 1, size=(1, 5))
    gene_expr = pd.DataFrame(data, index=genes, columns=[f'GSM{i}' for i in range(5)])
    with pytest.raises(AssertionError):
        compute_signature_scores(gene_expr, 'TEST')

def _make_tc_data(n_per_day: int=5, seed: int=7) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    days = [0, 3, 7, 14, 21, 28]
    gsms, day_col = ([], [])
    for d in days:
        for i in range(n_per_day):
            gsms.append(f'GSM{d:03d}{i}')
            day_col.append(d)
    n = len(gsms)
    meta = pd.DataFrame({'gsm': gsms, 'day': day_col})
    data: dict[str, np.ndarray] = {}
    for sig in SIG_NAMES:
        vals = np.empty(n)
        for j, d in enumerate(day_col):
            phase = days.index(d) / (len(days) - 1)
            if sig == 'epithelial':
                vals[j] = 0.9 - 0.6 * phase + rng.normal(0, 0.05)
            else:
                vals[j] = 0.1 + 0.7 * phase + rng.normal(0, 0.05)
        data[sig] = vals
    raw = pd.DataFrame(data, index=gsms)
    return (raw, meta)

def test_timecourse_normalize_all_in_unit_interval():
    raw, meta = _make_tc_data()
    norm = timecourse_normalize(raw, meta, 'TEST')
    assert norm.min().min() >= 0.0 - 1e-09
    assert norm.max().max() <= 1.0 + 1e-09

def test_timecourse_normalize_pathology_baseline_near_zero():
    raw, meta = _make_tc_data()
    norm = timecourse_normalize(raw, meta, 'TEST')
    day_col = meta.set_index('gsm')['day']
    for sig in SIG_NAMES:
        if sig == 'epithelial':
            continue
        day0_mean = float(norm[sig][day_col == 0].mean())
        assert day0_mean == pytest.approx(0.0, abs=0.15)

def test_timecourse_normalize_constant_column_raises():
    days = [0, 3, 7, 14, 21, 28]
    gsms = [f'GSM{d}{i}' for d in days for i in range(3)]
    day_col = [d for d in days for _ in range(3)]
    meta = pd.DataFrame({'gsm': gsms, 'day': day_col})
    raw = pd.DataFrame({sig: np.ones(len(gsms)) for sig in SIG_NAMES}, index=gsms)
    with pytest.raises(AssertionError):
        timecourse_normalize(raw, meta, 'TEST')

def test_aggregate_has_correct_timepoints():
    n = 30
    rng = np.random.default_rng(0)
    days = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7]
    meta = _make_sample_meta(n=n, days=days)
    norm = pd.DataFrame(rng.uniform(0, 1, size=(n, 5)), columns=SIG_NAMES)
    agg = aggregate_by_timepoint(norm, meta)
    assert set(agg.index) == {0, 1, 2, 3, 4, 5, 7}

def test_aggregate_mean_columns_present():
    n = 14
    rng = np.random.default_rng(0)
    meta = _make_sample_meta(n=n, days=[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 7, 7])
    norm = pd.DataFrame(rng.uniform(0, 1, size=(n, 5)), columns=SIG_NAMES)
    agg = aggregate_by_timepoint(norm, meta)
    for sig in SIG_NAMES:
        assert f'{sig}_mean' in agg.columns
        assert f'{sig}_std' in agg.columns
