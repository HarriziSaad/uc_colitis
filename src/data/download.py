from __future__ import annotations
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import GEOparse
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / 'data' / 'raw'
PROC_DIR = PROJECT_ROOT / 'data' / 'processed'
JSON_DIR = PROJECT_ROOT / 'results' / 'json'
GSE42768_ACC = 'GSE42768'
GSE42768_N_SAMPLES = 30
GSE42768_DAYS = frozenset({0, 3, 7, 14, 21, 28})
GSE42768_MIN_REPS = 4
GSE42768_MAX_REPS = 6
_COLITIS_GROUP_MAP: dict[str, int] = {'control': 0, 'acute colitis': 3, '1 cycle dss': 7, '1 cycle': 7, '2 cycles dss': 14, '2 cycles': 14, '3 cycles dss': 21, '3 cycles': 21, '2 cycles dss with additional recovery period': 28, '2 cycles dss with recovery': 28}
GSE35609_ACC = 'GSE35609'
GSE35609_DAYS = frozenset({0, 9, 14, 16, 21, 23, 28})
_DISEASE_STATUS_MAP: dict[str, int] = {'healthy control': 0, 'healthy': 0, 'control': 0, 'naive': 0}
_TP_PATTERNS: list[re.Pattern] = [re.compile('time[^:]*:\\s*day\\s+(\\d+)', re.IGNORECASE), re.compile('time[^:]*:\\s*(\\d+)\\s*day', re.IGNORECASE), re.compile('time\\s+point[^:]*:\\s*(\\d+)', re.IGNORECASE), re.compile('day[^:]*:\\s*(\\d+)', re.IGNORECASE), re.compile('\\bday[_\\s]?(\\d+)\\b', re.IGNORECASE), re.compile('\\b(\\d+)\\s*day', re.IGNORECASE)]

def _now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

def _log(msg: str) -> None:
    print(f'[{_now()}] {msg}', flush=True)

def _parse_timepoint(gsm_name: str, characteristics: list[str]) -> int:
    for field in characteristics:
        m = re.match('colitis\\s+group\\s*:\\s*(.+)', field.strip(), re.IGNORECASE)
        if m:
            group_val = m.group(1).strip().lower()
            if group_val in _COLITIS_GROUP_MAP:
                return _COLITIS_GROUP_MAP[group_val]
            for key, day in _COLITIS_GROUP_MAP.items():
                if group_val.startswith(key) or key.startswith(group_val):
                    return day
            raise ValueError(f"Sample {gsm_name!r}: 'colitis group' field not in mapping.\n  Value: {group_val!r}\n  Known groups: {list(_COLITIS_GROUP_MAP.keys())}\n  Action: add the new group string to _COLITIS_GROUP_MAP.")
    for field in characteristics:
        m = re.match('disease\\s+status\\s*:\\s*(.+)', field.strip(), re.IGNORECASE)
        if m:
            status_val = m.group(1).strip().lower()
            if status_val in _DISEASE_STATUS_MAP:
                return _DISEASE_STATUS_MAP[status_val]
            for key, day in _DISEASE_STATUS_MAP.items():
                if status_val.startswith(key) or key.startswith(status_val):
                    return day
    for field in characteristics:
        for pat in _TP_PATTERNS:
            m = pat.search(field)
            if m:
                return int(m.group(1))
    raise ValueError(f'Cannot parse time point from sample {gsm_name!r}.\n  characteristics_ch1 = {characteristics!r}\n  Action: add a new regex to _TP_PATTERNS in download.py that matches this format.')

def download_gse(accession: str) -> GEOparse.GEOTypes.GSE:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    _log(f'Downloading {accession} → {RAW_DIR}')
    gse = GEOparse.get_GEO(geo=accession, destdir=str(RAW_DIR), silent=False)
    n = len(gse.gsms)
    _log(f'{accession}: {n} GSM objects loaded from SOFT file.')
    if n == 0:
        raise RuntimeError(f'{accession} returned 0 samples after parsing.\n  Possible causes: incomplete download, NCBI outage, wrong accession.\n  The raw SOFT file is in data/raw/ — inspect it manually.')
    return gse

def extract_sample_metadata(gse: GEOparse.GEOTypes.GSE, expected_days: frozenset[int], strict_n: int | None=None) -> pd.DataFrame:
    records: list[dict] = []
    for gsm_name, gsm in gse.gsms.items():
        chars = gsm.metadata.get('characteristics_ch1', [])
        day = _parse_timepoint(gsm_name, chars)
        records.append({'gsm': gsm_name, 'day': day, 'title': gsm.metadata.get('title', [''])[0], 'source': gsm.metadata.get('source_name_ch1', [''])[0]})
    df = pd.DataFrame(records).sort_values(['day', 'gsm']).reset_index(drop=True)
    if strict_n is not None:
        n = len(df)
        assert n == strict_n, f'{gse.name}: expected exactly {strict_n} samples, got {n}.\n  The GEO record may have been updated. Re-check the NCBI page and update GSE42768_N_SAMPLES if needed.'
    observed = frozenset((int(d) for d in df['day'].unique()))
    missing = expected_days - observed
    assert not missing, f'{gse.name}: missing expected time points: {sorted(missing)}.\n  Observed days: {sorted(observed)}.\n  Inspect sample characteristics_ch1 fields for annotation errors.'
    extra = observed - expected_days
    if extra:
        _log(f'WARNING: {gse.name} has unexpected time points {sorted(extra)} not in the expected set. They will be included in downstream analysis.')
    return df

def validate_gse42768_replicates(df: pd.DataFrame) -> None:
    counts = Counter((int(d) for d in df['day']))
    for day in sorted(GSE42768_DAYS):
        n = counts[day]
        assert GSE42768_MIN_REPS <= n <= GSE42768_MAX_REPS, f'GSE42768 day {day}: {n} replicates (expected {GSE42768_MIN_REPS}–{GSE42768_MAX_REPS}).\n  Either the GEO record changed or a sample is misannotated.'
    dist_str = ' | '.join((f'day{d}=n{counts[d]}' for d in sorted(GSE42768_DAYS)))
    _log(f'GSE42768 replicate distribution: {dist_str}')

def save_sample_metadata(df: pd.DataFrame, accession: str) -> Path:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    out = PROC_DIR / f'{accession.lower()}_sample_metadata.csv'
    df.to_csv(out, index=False)
    _log(f'Sample metadata → {out}  ({len(df)} rows)')
    return out

def save_manifest(meta42768: pd.DataFrame, meta35609: pd.DataFrame) -> Path:
    JSON_DIR.mkdir(parents=True, exist_ok=True)

    def _summarise(df: pd.DataFrame, acc: str) -> dict:
        counts = Counter((int(d) for d in df['day']))
        return {'accession': acc, 'n_samples': len(df), 'time_points_days': sorted(set((int(d) for d in df['day']))), 'replicates_per_timepoint': {str(k): v for k, v in sorted(counts.items())}}
    manifest = {'generated_at': _now(), 'python_argv': sys.argv, 'GSE42768': _summarise(meta42768, GSE42768_ACC), 'GSE35609': _summarise(meta35609, GSE35609_ACC)}
    out = JSON_DIR / 'download_manifest.json'
    out.write_text(json.dumps(manifest, indent=2))
    _log(f'Manifest → {out}')
    return out

def main() -> dict:
    gse42768 = download_gse(GSE42768_ACC)
    meta42768 = extract_sample_metadata(gse42768, expected_days=GSE42768_DAYS, strict_n=GSE42768_N_SAMPLES)
    validate_gse42768_replicates(meta42768)
    save_sample_metadata(meta42768, GSE42768_ACC)
    gse35609 = download_gse(GSE35609_ACC)
    meta35609 = extract_sample_metadata(gse35609, expected_days=GSE35609_DAYS)
    save_sample_metadata(meta35609, GSE35609_ACC)
    save_manifest(meta42768, meta35609)
    _log('✓ All downloads validated.')
    _log(f"  GSE42768 : {len(meta42768)} samples across {len(meta42768['day'].unique())} time points")
    _log(f"  GSE35609 : {len(meta35609)} samples across {len(meta35609['day'].unique())} time points")
    return {'gse42768': gse42768, 'gse35609': gse35609, 'meta42768': meta42768, 'meta35609': meta35609}
if __name__ == '__main__':
    main()
