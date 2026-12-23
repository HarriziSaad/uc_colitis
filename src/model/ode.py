from __future__ import annotations
import time
import warnings
from dataclasses import dataclass
from typing import ClassVar
import numpy as np
from scipy.integrate import solve_ivp
SOLVE_TIMEOUT_S: float = 8.0
IDX_E, IDX_I, IDX_D, IDX_M, IDX_R, IDX_P = (0, 1, 2, 3, 4, 5)
STATE_NAMES = ['E', 'I', 'D', 'M', 'R', 'P']
Y0: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
T_SPAN: tuple[float, float] = (0.0, 35.0)
T_EVAL_DENSE: np.ndarray = np.linspace(0.0, 35.0, 3501)
T_OBS_42768: np.ndarray = np.array([0.0, 3.0, 7.0, 14.0, 21.0, 28.0])
SIG_TO_STATE: dict[str, str] = {'epithelial': 'E', 'nfkb': 'I', 'damage': 'D', 'repair': 'P'}
STATE_TO_IDX: dict[str, int] = {s: i for i, s in enumerate(STATE_NAMES)}
PARAM_SPEC: list[tuple[str, float, float, float]] = [('k_inflam', 0.01, 10.0, 0.3), ('k_epi', 0.01, 10.0, 0.5), ('k_nfkb', 0.01, 10.0, 1.0), ('alpha', 0.01, 5.0, 0.5), ('k_resolve', 0.01, 10.0, 0.5), ('beta_R', 0.01, 5.0, 0.3), ('k_damage', 0.01, 10.0, 0.5), ('k_repair', 0.01, 10.0, 0.5), ('k_r', 0.01, 10.0, 1.0), ('k_d', 0.01, 10.0, 0.4), ('K_D', 0.01, 5.0, 0.5), ('tau', 0.5, 7.0, 2.0), ('h', 1.0, 4.0, 2.0), ('alpha_R', 0.01, 5.0, 0.5), ('k_inj', 0.1, 5.0, 1.0), ('tau_peak', 0.5, 6.0, 2.0), ('sigma', 0.1, 3.0, 1.0), ('k_P', 0.01, 4.0, 1.0), ('k_Pd', 0.01, 4.0, 0.5)]
PARAM_NAMES: list[str] = [p[0] for p in PARAM_SPEC]
PARAM_BOUNDS: list[tuple[float, float]] = [(p[1], p[2]) for p in PARAM_SPEC]
PARAM_DEFAULTS: np.ndarray = np.array([p[3] for p in PARAM_SPEC])
N_PARAMS: int = len(PARAM_SPEC)

@dataclass
class ODEParams:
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
    tau_peak: float
    sigma: float
    k_P: float
    k_Pd: float
    NAMES: ClassVar[list[str]] = PARAM_NAMES
    BOUNDS: ClassVar[list[tuple[float, float]]] = PARAM_BOUNDS
    DEFAULTS: ClassVar[np.ndarray] = PARAM_DEFAULTS

    def to_array(self) -> np.ndarray:
        return np.array([getattr(self, n) for n in PARAM_NAMES])

    def validate(self) -> None:
        for name, (lo, hi), val in zip(PARAM_NAMES, PARAM_BOUNDS, self.to_array()):
            if not lo <= val <= hi:
                raise ValueError(f'Parameter {name}={val:.4f} is outside bounds [{lo}, {hi}].')

def array_to_params(arr: np.ndarray) -> ODEParams:
    arr = np.asarray(arr, dtype=float)
    if arr.shape != (N_PARAMS,):
        raise ValueError(f'Expected parameter array of length {N_PARAMS}, got {arr.shape}.')
    return ODEParams(**dict(zip(PARAM_NAMES, arr)))

def params_to_array(p: ODEParams) -> np.ndarray:
    return p.to_array()

def y0_from_observed(observed: dict[str, np.ndarray]) -> np.ndarray:
    E0 = float(observed['epithelial'][0])
    I0 = float(observed['nfkb'][0])
    D0 = float(observed['damage'][0])
    P0 = float(observed['repair'][0])
    return np.array([E0, I0, D0, D0, 0.0, P0], dtype=float)

def compute_S(t: float | np.ndarray, params: ODEParams) -> float | np.ndarray:
    return params.k_inj * np.exp(-0.5 * ((t - params.tau_peak) / params.sigma) ** 2)

def ode_rhs(t: float, y: np.ndarray, params: ODEParams) -> np.ndarray:
    E, I, D, M, R, P = y
    S = compute_S(t, params)
    M_pos = max(float(M), 0.0)
    M_h = M_pos ** params.h
    K_h = params.K_D ** params.h
    repair_drive = M_h / (K_h + M_h + 1e-12)
    inflam_brake = 1.0 / (1.0 + params.alpha_R * max(float(I), 0.0) ** 1.5)
    dE = -params.k_damage * D * E - 0.5 * params.k_inflam * I * E + params.k_epi * R * (1.0 - E)
    dI = +params.k_nfkb * (S + params.alpha * D) * (1.0 - I) - params.k_resolve * I - params.beta_R * R * I
    dD = +params.k_damage * I * (1.0 - D) - params.k_repair * R * D
    dM = (D - M) / params.tau
    dR = +params.k_r * repair_drive * inflam_brake * (1.0 - R) - params.k_d * R
    S_hat = np.exp(-0.5 * ((t - params.tau_peak) / params.sigma) ** 2)
    dP = +params.k_P * S_hat * (1.0 - P) - params.k_Pd * P
    return np.array([dE, dI, dD, dM, dR, dP])

def solve_ode(params: ODEParams, t_eval: np.ndarray | None=None, t_span: tuple[float, float]=T_SPAN, method: str='Radau', rtol: float=1e-06, atol: float=1e-08, y0: np.ndarray | None=None) -> tuple[np.ndarray, np.ndarray]:
    if t_eval is None:
        t_eval = T_EVAL_DENSE
    t_eval = np.asarray(t_eval, dtype=float)
    if t_eval[0] < t_span[0] or t_eval[-1] > t_span[1]:
        raise ValueError(f't_eval range [{t_eval[0]}, {t_eval[-1]}] outside t_span {t_span}.')
    if y0 is None:
        _y0 = Y0.copy()
    else:
        _y0 = np.asarray(y0, dtype=float)
        if _y0.shape[0] == 4:
            E0, I0, D0, P0 = _y0
            _y0 = np.array([E0, I0, D0, D0, 0.0, P0], dtype=float)
        elif _y0.shape[0] != 6:
            raise ValueError(f'y0 must have 4 or 6 elements; got {_y0.shape[0]}.')
    _t_start = time.perf_counter()

    def _rhs_guarded(t, y):
        if time.perf_counter() - _t_start > SOLVE_TIMEOUT_S:
            raise RuntimeError(f'ODE solve exceeded {SOLVE_TIMEOUT_S}s wall-clock budget ({method}); parameter set is too stiff — rejecting.')
        return ode_rhs(t, y, params)
    try:
        sol = solve_ivp(fun=_rhs_guarded, t_span=t_span, y0=_y0.copy(), method=method, t_eval=t_eval, rtol=rtol, atol=atol, dense_output=False, vectorized=False)
    except ValueError as exc:
        raise RuntimeError(f'ODE solver raised ValueError ({method}): {exc}') from exc
    if not sol.success or not np.all(np.isfinite(sol.y)):
        raise RuntimeError(f"ODE integration failed or produced non-finite values: {sol.message}\n  Parameters: {params}\n  Try switching method to 'LSODA'.")
    y_min = float(sol.y.min())
    y_max = float(sol.y.max())
    if y_min < -0.05 or y_max > 1.05:
        warnings.warn(f'ODE solution outside [0,1]: min={y_min:.4f}, max={y_max:.4f}. Parameter set may be physiologically implausible. k_inj={params.k_inj:.3f}, k_inflam={params.k_inflam:.3f}', RuntimeWarning, stacklevel=2)
    return (sol.t, sol.y)

def trajectory_at_obs(params: ODEParams, t_obs: np.ndarray=T_OBS_42768, y0: np.ndarray | None=None, **solve_kwargs) -> np.ndarray:
    _, y = solve_ode(params, t_eval=t_obs, y0=y0, **solve_kwargs)
    return y

def scalar_outputs(params: ODEParams, t_eval: np.ndarray | None=None) -> dict[str, float]:
    t, y = solve_ode(params, t_eval=t_eval)
    E, I, D, M, R, P = y
    return {'E_final': float(E[-1]), 'D_max': float(D.max()), 'I_auc': float(np.trapz(I, t)), 'R_auc': float(np.trapz(R, t))}
