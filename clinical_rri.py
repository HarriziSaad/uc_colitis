import json
from datetime import datetime, timezone
from pathlib import Path
import GEOparse
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score
from src.data.preprocess import build_probe_gene_map_affymetrix, build_expression_matrix, probes_to_genes, get_gpl, SIGNATURES
ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data' / 'raw'
CSV = ROOT / 'results' / 'csv'
JSON = ROOT / 'results' / 'json'
FIG = ROOT / 'results' / 'figures'
FIT_SIGS = ['epithelial', 'nfkb', 'damage', 'repair']

def parse_meta(gsm) -> dict:
    d = {}
    for ch in gsm.metadata.get('characteristics_ch1', []):
        if ':' in ch:
            k, v = ch.split(':', 1)
            d[k.strip().lower()] = v.strip()
    return d

def analyse(gse, disease: str) -> dict:
    rows = []
    for name, gsm in gse.gsms.items():
        m = parse_meta(gsm)
        if m.get('disease') == disease and 'Before' in m.get('before or after first infliximab treatment', '') and (m.get('response to infliximab') in ('Yes', 'No')):
            rows.append({'gsm': name, 'response': m['response to infliximab'], 'tissue': m.get('tissue', '')})
    meta = pd.DataFrame(rows)
    n_r = int((meta['response'] == 'Yes').sum())
    n_n = int((meta['response'] == 'No').sum())
    print(f'\n=== {disease}: {len(meta)} baseline samples  (responders={n_r}, non-responders={n_n}) ===')
    if n_r < 3 or n_n < 3:
        print('  too few per group; skipping.')
        return {}
    gpl = get_gpl(gse, 'GPL570')
    gpl_tbl = gpl.table.set_index('ID') if 'ID' in gpl.table.columns else gpl.table
    pmap = build_probe_gene_map_affymetrix(gpl_tbl)
    expr = build_expression_matrix(gse, meta)
    gene_expr = probes_to_genes(expr, pmap)
    gu = gene_expr.copy()
    gu.index = gu.index.str.upper()
    mu = gu.mean(axis=1)
    sd = gu.std(axis=1)
    sd[sd < 1e-09] = 1.0
    z = gu.sub(mu, axis=0).div(sd, axis=0)
    sig = {}
    for s in FIT_SIGS:
        genes = [g.upper() for g in SIGNATURES[s]]
        found = [g for g in genes if g in z.index]
        sig[s] = z.loc[found].mean(axis=0)
        print(f'  {s:11s}: {len(found)}/{len(genes)} genes mapped')
    S = pd.DataFrame(sig)
    rri = S['repair'] - 0.5 * (S['nfkb'] + S['damage'])
    df = meta.set_index('gsm').join(rri.rename('rRI')).join(S)
    df['responder'] = (df['response'] == 'Yes').astype(int)
    r = df.loc[df.responder == 1, 'rRI'].to_numpy()
    n = df.loc[df.responder == 0, 'rRI'].to_numpy()
    U, p = mannwhitneyu(r, n, alternative='two-sided')
    auc = float(roc_auc_score(df['responder'], df['rRI']))
    auc_dir = auc if auc >= 0.5 else 1 - auc
    direction = 'higher rRI -> responder' if auc >= 0.5 else 'higher rRI -> non-responder'
    print(f'  rRI median: responders={np.median(r):.3f}  non={np.median(n):.3f}')
    print(f'  Mann-Whitney U p = {p:.4f}')
    print(f'  ROC-AUC = {auc:.3f}  ({direction};  discriminative AUC = {auc_dir:.3f})')
    CSV.mkdir(parents=True, exist_ok=True)
    df.reset_index().to_csv(CSV / f'clinical_rri_{disease.lower()}.csv', index=False)
    return {'disease': disease, 'n': len(df), 'n_responder': n_r, 'n_nonresponder': n_n, 'rri_median_responder': float(np.median(r)), 'rri_median_nonresponder': float(np.median(n)), 'mannwhitney_p': float(p), 'roc_auc': auc, 'discriminative_auc': float(auc_dir), 'direction': direction}

def main():
    gse = GEOparse.get_GEO('GSE16879', destdir=str(RAW), silent=True)
    results = {}
    for disease in ['UC', 'CD']:
        res = analyse(gse, disease)
        if res:
            results[disease] = res
    JSON.mkdir(parents=True, exist_ok=True)
    out = {'generated_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), 'dataset': 'GSE16879 (Arijs 2009, infliximab response)', 'index': 'rRI = z_repair - 0.5*(z_nfkb + z_damage)', 'hypothesis': 'responders have higher baseline rRI', 'results': results}
    (JSON / 'clinical_rri_summary.json').write_text(json.dumps(out, indent=2))
    print('\nSaved: results/json/clinical_rri_summary.json, results/csv/clinical_rri_*.csv')
if __name__ == '__main__':
    main()
