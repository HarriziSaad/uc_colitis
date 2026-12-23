from __future__ import annotations
import time
from dataclasses import dataclass
from typing import ClassVar
import numpy as np
from scipy.integrate import solve_ivp
from src.model.ode import IDX_E, IDX_I, IDX_D, IDX_M, IDX_R, IDX_P, SIG_TO_STATE, STATE_NAMES, STATE_TO_IDX
SOLVE_TIMEOUT_S: float = 4.0
DSS_DAYS: float = 7.0
CYCLE_DAYS: float = 21.0
T_END: float = 63.0
T_BRANCH: float = 42.0
ARMS: dict[str, list[tuple[float, float]]] = {'main': [(0.0, 7.0), (21.0, 28.0), (42.0, 49.0)], 'no3rd': [(0.0, 7.0), (21.0, 28.0)]}
OBS_GROUPS: list[dict] = [{'group': 'control', 'arm': 'main', 'day': 0.0, 'pseudo_day': 0}, {'group': 'acute', 'arm': 'main', 'day': 7.0, 'pseudo_day': 3}, {'group': '1cycle', 'arm': 'main', 'day': 21.0, 'pseudo_day': 7}, {'group': '2cycles', 'arm': 'main', 'day': 42.0, 'pseudo_day': 14}, {'group': '3cycles', 'arm': 'main', 'day': 63.0, 'pseudo_day': 21}, {'group': '2cycles_recov', 'arm': 'no3rd', 'day': 63.0, 'pseudo_day': 28}]
N_OBS: int = len(OBS_GROUPS)
PARAM_SPEC: list[tuple[str, float, float, float]] = [('k_inflam', 0.01, 10.0, 0.3), ('k_epi', 0.01, 10.0, 0.5), ('k_nfkb', 0.01, 10.0, 1.0), ('alpha', 0.01, 5.0, 0.5), ('k_resolve', 0.01, 10.0, 0.5), ('beta_R', 0.01, 5.0, 0.3), ('k_damage', 0.01, 10.0, 0.5), ('k_repair', 0.01, 10.0, 0.5), ('k_r', 0.01, 10.0, 1.0), ('k_d', 0.01, 10.0, 0.4), ('K_D', 0.01, 5.0, 0.5), ('tau', 0.5, 7.0, 2.0), ('h', 1.0, 4.0, 2.0), ('alpha_R', 0.01, 5.0, 0.5), ('k_inj', 0.1, 5.0, 1.0), ('k_P', 0.01, 4.0, 1.0), ('k_Pd', 0.01, 4.0, 0.5)]
PARAM_NAMES: list[str] = [p[0] for p in PARAM_SPEC]
PARAM_BOUNDS: list[tuple[float, float]] = [(p[1], p[2]) for p in PARAM_SPEC]
PARAM_DEFAULTS: np.ndarray = np.array([p[3] for p in PARAM_SPEC])
N_PARAMS: int = len(PARAM_SPEC)

@dataclass
class DSSParams:
    k_inflam: float
    k_epi: float
    k_nfkb: float
    alpha: float
    k_resolve: float
    beta_R: float
    k_damage: float
    k_repair: float
    k_r: float
    k_d: float
    K_D: float
    tau: float
    h: float
    alpha_R: float
    k_inj: float
    k_P: float
    k_Pd: float
    NAMES: ClassVar[list[str]] = PARAM_NAMES

    def to_array(self) -> np.ndarray:
        return np.array([getattr(self, n) for n in PARAM_NAMES])

def array_to_params(arr: np.ndarray) -> DSSParams:
    arr = np.asarray(arr, dtype=float)
    if arr.shape != (N_PARAMS,):
        raise ValueError(f'Expected {N_PARAMS} parameters, got {arr.shape}.')
    return DSSParams(**dict(zip(PARAM_NAMES, arr)))

def ode_rhs(t: float, y: np.ndarray, p: DSSParams, dss_on: float) -> np.ndarray:
    E, I, D, M, R, P = y
    S = p.k_inj * dss_on
    M_pos = max(float(M), 0.0)
    M_h = M_pos ** p.h
    repair_drive = M_h / (p.K_D ** p.h + M_h + 1e-12)
    inflam_brake = 1.0 / (1.0 + p.alpha_R * max(float(I), 0.0) ** 1.5)
    dE = -p.k_damage * D * E - 0.5 * p.k_inflam * I * E + p.k_epi * R * (1.0 - E)
    dI = p.k_nfkb * (S + p.alpha * D) * (1.0 - I) - p.k_resolve * I - p.beta_R * R * I
    dD = p.k_damage * I * (1.0 - D) - p.k_repair * R * D
    dM = (D - M) / p.tau
    dR = p.k_r * repair_drive * inflam_brake * (1.0 - R) - p.k_d * R
    dP = p.k_P * dss_on * (1.0 - P) - p.k_Pd * P
    return np.array([dE, dI, dD, dM, dR, dP])

def stimulus(t: np.ndarray, p: DSSParams, arm: str='main') -> np.ndarray:
    t = np.asarray(t, dtype=float)
    on = np.zeros_like(t)
    for a, b in ARMS[arm]:
        on[(t >= a) & (t < b)] = 1.0
    return p.k_inj * on

def _segments(arm: str, t0: float, t1: float) -> list[tuple[float, float, float]]:
    cuts = {t0, t1}
    for a, b in ARMS[arm]:
        cuts.update((c for c in (a, b) if t0 < c < t1))
    edges = sorted(cuts)
    segs = []
    for a, b in zip(edges[:-1], edges[1:]):
        mid = 0.5 * (a + b)
        on = any((lo <= mid < hi for lo, hi in ARMS[arm]))
        segs.append((a, b, 1.0 if on else 0.0))
    return segs

def _integrate(p: DSSParams, y0: np.ndarray, arm: str, t0: float, t1: float, t_eval: np.ndarray, method: str, rtol: float, atol: float, t_start: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y0, dtype=float).copy()
    t_parts, y_parts = ([], [])
    for a, b, on in _segments(arm, t0, t1):
        last = b == t1
        mask = (t_eval >= a) & (t_eval <= b if last else t_eval < b)
        te = t_eval[mask]

        def rhs(t, yy, _on=on):
            if time.perf_counter() - t_start > SOLVE_TIMEOUT_S:
                raise RuntimeError('ODE solve exceeded wall-clock budget')
            return ode_rhs(t, yy, p, _on)
        sol = solve_ivp(rhs, (a, b), y, method=method, rtol=rtol, atol=atol, t_eval=np.append(te, b) if te.size == 0 or te[-1] < b else te)
        if not sol.success or not np.all(np.isfinite(sol.y)):
            raise RuntimeError(f'ODE integration failed: {sol.message}')
        n_keep = te.size
        if n_keep:
            t_parts.append(sol.t[:n_keep])
            y_parts.append(sol.y[:, :n_keep])
        y = sol.y[:, -1].copy()
    t_out = np.concatenate(t_parts) if t_parts else np.empty(0)
    y_out = np.concatenate(y_parts, axis=1) if y_parts else np.empty((6, 0))
    return (t_out, y_out, y)

def expand_y0(y0: np.ndarray) -> np.ndarray:
    y0 = np.asarray(y0, dtype=float)
    if y0.shape[0] == 4:
        E0, I0, D0, P0 = y0
        return np.array([E0, I0, D0, D0, 0.0, P0])
    if y0.shape[0] != 6:
        raise ValueError(f'y0 must have 4 or 6 elements; got {y0.shape[0]}.')
    return y0

def simulate(p: DSSParams, y0: np.ndarray, t_eval: np.ndarray | None=None, method: str='LSODA', rtol: float=1e-06, atol: float=1e-08) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if t_eval is None:
        t_eval = np.linspace(0.0, T_END, 6301)
    t_eval = np.asarray(t_eval, dtype=float)
    t_start = time.perf_counter()
    y0 = expand_y0(y0)
    trunk_t = t_eval[t_eval <= T_BRANCH]
    tt, yt, y_branch = _integrate(p, y0, 'main', 0.0, T_BRANCH, trunk_t, method, rtol, atol, t_start)
    tail_t = t_eval[t_eval > T_BRANCH]
    out = {}
    for arm in ARMS:
        ta, ya, _ = _integrate(p, y_branch, arm, T_BRANCH, T_END, np.concatenate([[T_BRANCH], tail_t]), method, rtol, atol, t_start)
        out[arm] = (np.concatenate([tt, ta[1:]]), np.concatenate([yt, ya[:, 1:]], axis=1))
    return out

def predict_obs(p: DSSParams, y0: np.ndarray, method: str='LSODA', rtol: float=1e-06, atol: float=1e-08, groups: list[dict]=OBS_GROUPS) -> np.ndarray:
    days = np.unique([g['day'] for g in groups])
    sims = simulate(p, y0, t_eval=days, method=method, rtol=rtol, atol=atol)
    cols = []
    for g in groups:
        t, y = sims[g['arm']]
        cols.append(y[:, int(np.argmin(np.abs(t - g['day'])))])
    return np.stack(cols, axis=1)
