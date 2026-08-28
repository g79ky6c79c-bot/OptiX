"""
Calibration SABR, tranche par tranche.

    dF = alpha F^beta dW,   d(alpha) = nu alpha dZ,   <dW, dZ> = rho

On utilise la formule asymptotique de Hagan et al. (2002) qui donne
directement la vol implicite de Black, ce qui rend la calibration tres
rapide (pas de pricing a inverser).

Convention de calibration
-------------------------
beta n'est PAS calibre : il est fixe (0,5 ou 1 typiquement) car il est
quasi indistinguable de rho sur des donnees d'indice. On calibre ensuite
(alpha, rho, nu), et alpha est en pratique determine par le niveau ATM :
on l'initialise en resolvant la relation ATM de Hagan.

Interpretation
--------------
* alpha : niveau de vol ;
* rho   : pente du skew ;
* nu    : convexite du smile (vol de la vol).

SABR est le standard de marche pour interpoler UNE tranche. Il n'impose
rien entre maturites : c'est sa difference avec Heston, qui est un vrai
modele dynamique.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, brentq

from ..engine import core


@dataclass
class SABRSlice:
    T: float
    alpha: float
    beta: float
    rho: float
    nu: float
    forward: float = np.nan
    expiry: Optional[str] = None
    rmse_vol: float = np.nan
    n_points: int = 0

    def iv(self, strikes):
        strikes = np.atleast_1d(np.asarray(strikes, float))
        return np.asarray(core.sabr_iv_vec(float(self.forward), strikes,
                                           float(self.T), self.alpha, self.beta,
                                           self.rho, self.nu), float)

    def iv_from_k(self, k):
        return self.iv(self.forward * np.exp(np.asarray(k, float)))

    def to_dict(self) -> dict:
        return asdict(self)


def alpha_from_atm(atm_vol: float, F: float, T: float, beta: float,
                   rho: float, nu: float) -> float:
    """Resout la relation ATM de Hagan en alpha (racine reelle positive).

    sigma_ATM = alpha / F^(1-beta) * [1 + ( ... ) T]
    """
    one_b = 1.0 - beta

    def f(a):
        return core.sabr_iv(F, F, T, a, beta, rho, nu) - atm_vol

    lo, hi = 1e-6, max(5.0, atm_vol * F ** one_b * 20)
    try:
        if f(lo) * f(hi) < 0:
            return float(brentq(f, lo, hi, xtol=1e-12, maxiter=200))
    except Exception:
        pass
    return float(atm_vol * F ** one_b)     # approximation d'ordre zero


def calibrate_slice(strikes, ivs, F: float, T: float, beta: float = 0.5,
                    weights=None, expiry: Optional[str] = None) -> Optional[SABRSlice]:
    strikes = np.asarray(strikes, float)
    ivs = np.asarray(ivs, float)
    ok = np.isfinite(strikes) & np.isfinite(ivs) & (ivs > 0) & (strikes > 0)
    strikes, ivs = strikes[ok], ivs[ok]
    if len(strikes) < 4:
        return None
    w = np.ones_like(strikes) if weights is None else np.asarray(weights, float)[ok]
    w = np.where(np.isfinite(w) & (w > 0), w, 1e-6)
    w = w / w.max()

    order = np.argsort(strikes)
    atm_vol = float(np.interp(F, strikes[order], ivs[order]))

    def resid(p):
        rho, nu = p
        rho = np.clip(rho, -0.9999, 0.9999)
        nu = max(nu, 1e-6)
        a = alpha_from_atm(atm_vol, F, T, beta, rho, nu)
        model = np.asarray(core.sabr_iv_vec(F, strikes, T, a, beta, rho, nu), float)
        model = np.where(np.isfinite(model), model, 10.0)
        return w * (model - ivs)

    best, best_cost = None, np.inf
    for rho0 in (-0.8, -0.5, -0.2, 0.1):
        for nu0 in (0.3, 0.8, 1.5, 2.5):
            try:
                r = least_squares(resid, [rho0, nu0],
                                  bounds=([-0.9999, 1e-4], [0.9999, 8.0]),
                                  max_nfev=400, xtol=1e-12, ftol=1e-12)
            except Exception:
                continue
            if r.cost < best_cost:
                best_cost, best = r.cost, r.x
    if best is None:
        return None
    rho, nu = float(best[0]), float(best[1])
    alpha = alpha_from_atm(atm_vol, F, T, beta, rho, nu)
    model = np.asarray(core.sabr_iv_vec(F, strikes, T, alpha, beta, rho, nu), float)
    return SABRSlice(T=float(T), alpha=float(alpha), beta=float(beta),
                     rho=rho, nu=nu, forward=float(F), expiry=expiry,
                     rmse_vol=float(np.sqrt(np.nanmean((model - ivs) ** 2))),
                     n_points=int(len(strikes)))


class SABRSurface:
    def __init__(self, slices: List[SABRSlice]):
        self.slices = sorted([s for s in slices if s], key=lambda s: s.T)
        self.Ts = np.array([s.T for s in self.slices])

    def __len__(self):
        return len(self.slices)

    def iv(self, k, T):
        """Interpolation en variance totale entre les tranches SABR encadrantes."""
        k = np.atleast_1d(np.asarray(k, float))
        if not self.slices:
            return np.full_like(k, np.nan)
        if len(self.slices) == 1 or T <= self.Ts[0]:
            return self.slices[0].iv_from_k(k)
        if T >= self.Ts[-1]:
            return self.slices[-1].iv_from_k(k)
        j = int(np.searchsorted(self.Ts, T))
        s0, s1 = self.slices[j - 1], self.slices[j]
        w0 = s0.iv_from_k(k) ** 2 * s0.T
        w1 = s1.iv_from_k(k) ** 2 * s1.T
        lam = (T - s0.T) / (s1.T - s0.T)
        return np.sqrt(np.maximum((1 - lam) * w0 + lam * w1, 1e-12) / T)

    def report(self) -> pd.DataFrame:
        return pd.DataFrame([s.to_dict() for s in self.slices])


def calibrate_surface(surface: pd.DataFrame, beta: float = 0.5,
                      weight_col: str = "vega") -> SABRSurface:
    out = []
    for (exp, T), g in surface.groupby(["expiry", "T"]):
        g = g.dropna(subset=["iv", "strike"]).sort_values("strike")
        if len(g) < 4:
            continue
        F = float(g["forward"].iloc[0]) if "forward" in g.columns else float(g["strike"].median())
        w = g[weight_col].to_numpy() if weight_col in g.columns else None
        sl = calibrate_slice(g["strike"].to_numpy(), g["iv"].to_numpy(), F,
                             float(T), beta=beta, weights=w,
                             expiry=str(pd.Timestamp(exp).date()))
        if sl:
            out.append(sl)
    return SABRSurface(out)
