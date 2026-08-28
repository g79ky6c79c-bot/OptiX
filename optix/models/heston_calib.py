"""
Calibration du modele de Heston sur la surface de marche.

    dS_t = (r - q) S_t dt + sqrt(v_t) S_t dW1
    dv_t = kappa (theta - v_t) dt + xi sqrt(v_t) dW2,   <dW1, dW2> = rho dt

Cinq parametres : v0 (variance instantanee), kappa (vitesse de retour a la
moyenne), theta (variance de long terme), xi (vol de la vol), rho
(correlation spot/vol, negative sur les indices actions).

Lecture economique
------------------
* rho  pilote l'ASYMETRIE du smile (le skew). Tres negatif sur les indices.
* xi   pilote la CONVEXITE (le sourire). Plus xi est grand, plus les ailes
       se relevent.
* kappa et theta pilotent la STRUCTURE PAR TERME de la vol ATM.
* sqrt(v0) est proche de la vol ATM la plus courte.

L'objectif minimise est l'ecart en points de VOLATILITE, pas en prix : un
euro d'ecart sur une option a 5 EUR et sur une option a 500 EUR n'ont pas
la meme signification. On pondere ensuite par le vega et par la liquidite.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, differential_evolution

from ..engine import core


@dataclass
class HestonFit:
    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float
    rmse_vol: float = np.nan      # RMSE en points de vol (0.01 = 1 pt)
    mae_vol: float = np.nan
    max_err_vol: float = np.nan
    n_points: int = 0
    feller: bool = False
    feller_ratio: float = np.nan
    n_eval: int = 0
    success: bool = False
    message: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["vol_long_terme"] = float(np.sqrt(max(self.theta, 0.0)))
        d["vol_instantanee"] = float(np.sqrt(max(self.v0, 0.0)))
        d["demi_vie_variance_jours"] = (float(np.log(2) / self.kappa * 365.0)
                                        if self.kappa > 0 else np.nan)
        return d

    def price(self, S, K, T, r, q, cp="call"):
        return core.heston_price(S, K, T, r, q, self.v0, self.kappa, self.theta,
                                 self.xi, self.rho, cp)

    def greeks(self, S, K, T, r, q, cp="call"):
        return dict(core.heston_greeks(S, K, T, r, q, self.v0, self.kappa,
                                       self.theta, self.xi, self.rho, cp))

    def implied_vol(self, S, K, T, r, q):
        """Vol implicite de Black-Scholes correspondant au prix Heston."""
        p = self.price(S, K, T, r, q, "call")
        F = S * np.exp((r - q) * T)
        return core.implied_vol(F, K, T, float(np.exp(-r * T)), p, "call")

    def iv_slice(self, S, T, r, q, strikes):
        """Smile Heston complet pour une maturite (un seul passage sur la CF)."""
        strikes = np.atleast_1d(np.asarray(strikes, float))
        px = np.asarray(core.heston_call_ladder(S, T, r, q, self.v0, self.kappa,
                                                self.theta, self.xi, self.rho,
                                                list(map(float, strikes))), float)
        F = S * np.exp((r - q) * T)
        df = float(np.exp(-r * T))
        return np.asarray(core.implied_vol_vec(
            np.full_like(strikes, F), strikes, np.full_like(strikes, T),
            np.full_like(strikes, df), px,
            np.ones_like(strikes, dtype=np.int32)), float)


# Bornes de recherche. Larges mais economiquement sensees.
BOUNDS = dict(
    v0=(1e-4, 1.2),
    kappa=(0.05, 20.0),
    theta=(1e-4, 1.2),
    xi=(0.02, 5.0),
    rho=(-0.995, 0.5),
)
_ORDER = ["v0", "kappa", "theta", "xi", "rho"]


def _prepare(surface: pd.DataFrame, spot: float, max_points: int,
             min_T: float, max_T: float, k_span: float):
    """Selectionne un sous-ensemble representatif et pondere de la surface."""
    d = surface.dropna(subset=["iv", "k", "T", "strike"]).copy()
    d = d[(d["T"] >= min_T) & (d["T"] <= max_T) & (d["k"].abs() <= k_span)]
    if not len(d):
        return d
    if "vega" in d.columns:
        w = d["vega"].fillna(0).clip(lower=0)
    else:
        w = pd.Series(1.0, index=d.index)
    liq = np.log1p(d.get("volume", pd.Series(0, index=d.index)).fillna(0)
                   + d.get("open_interest", pd.Series(0, index=d.index)).fillna(0))
    d["_w"] = (w / (w.max() or 1.0)) * (0.35 + 0.65 * liq / (liq.max() or 1.0))
    d["_w"] = d["_w"].replace(0, 1e-4)
    if len(d) > max_points:
        # echantillonnage stratifie : on garde les points les plus informatifs
        # de chaque maturite plutot qu'un tirage uniforme
        per = max(6, max_points // max(d["T"].nunique(), 1))
        d = (d.sort_values("_w", ascending=False)
               .groupby("T", group_keys=False).head(per))
        if len(d) > max_points:
            d = d.sort_values("_w", ascending=False).head(max_points)
    return d.sort_values(["T", "k"])


def calibrate(surface: pd.DataFrame, spot: float,
              r: Optional[float] = None, q: Optional[float] = None,
              x0: Optional[dict] = None,
              max_points: int = 200,
              min_T: float = 0.02, max_T: float = 3.0, k_span: float = 0.45,
              global_search: bool = True,
              enforce_feller: bool = False,
              seed: int = 3) -> HestonFit:
    """Calibre Heston sur la surface de vol implicite."""
    d = _prepare(surface, spot, max_points, min_T, max_T, k_span)
    if len(d) < 8:
        return HestonFit(0.04, 1.5, 0.04, 0.5, -0.7, message="pas assez de points")

    Ts = np.array(sorted(d["T"].unique()))
    groups = [(T, d[d["T"] == T]) for T in Ts]
    iv_mkt = np.concatenate([g["iv"].to_numpy(float) for _, g in groups])
    wts = np.concatenate([g["_w"].to_numpy(float) for _, g in groups])
    wts = wts / wts.mean()

    rr = [float(g["r_implied"].iloc[0]) if "r_implied" in g.columns else float(r or 0.03)
          for _, g in groups]
    qq = [float(g["q_implied"].iloc[0]) if "q_implied" in g.columns else float(q or 0.0)
          for _, g in groups]

    n_eval = {"n": 0}

    def model_iv(p):
        n_eval["n"] += 1
        v0, kappa, theta, xi, rho = p
        out = []
        for (T, g), ri, qi in zip(groups, rr, qq):
            Ks = g["strike"].to_numpy(float)
            px = np.asarray(core.heston_call_ladder(
                spot, float(T), ri, qi, v0, kappa, theta, xi, rho,
                list(map(float, Ks))), float)
            F = spot * np.exp((ri - qi) * T)
            df = float(np.exp(-ri * T))
            iv = np.asarray(core.implied_vol_vec(
                np.full_like(Ks, F), Ks, np.full_like(Ks, T),
                np.full_like(Ks, df), px, np.ones_like(Ks, dtype=np.int32)), float)
            out.append(iv)
        return np.concatenate(out)

    def resid(p):
        iv = model_iv(p)
        bad = ~np.isfinite(iv)
        iv = np.where(bad, 0.0, iv)
        rres = wts * (iv - iv_mkt)
        rres = np.where(bad, 1.0, rres)      # penalise les echecs d'inversion
        if enforce_feller:
            v0, kappa, theta, xi, rho = p
            pen = max(0.0, xi * xi - 2.0 * kappa * theta)
            rres = np.concatenate([rres, [10.0 * pen]])
        return rres

    lb = np.array([BOUNDS[k][0] for k in _ORDER])
    ub = np.array([BOUNDS[k][1] for k in _ORDER])

    # --- point de depart informe par la surface ---
    atm = d.loc[d["k"].abs().idxmin()]
    iv_short = float(d[d["T"] == Ts[0]]["iv"].median())
    iv_long = float(d[d["T"] == Ts[-1]]["iv"].median())
    guess = np.array([max(iv_short ** 2, 1e-4), 2.0, max(iv_long ** 2, 1e-4),
                      0.8, -0.7])
    if x0:
        guess = np.array([float(x0.get(k, guess[i])) for i, k in enumerate(_ORDER)])
    guess = np.clip(guess, lb + 1e-9, ub - 1e-9)

    best = guess
    if global_search:
        try:
            de = differential_evolution(
                lambda p: float(np.sum(resid(p) ** 2)),
                bounds=list(zip(lb, ub)), seed=seed, maxiter=22, popsize=10,
                tol=1e-6, mutation=(0.4, 1.0), recombination=0.85, polish=False,
                init="sobol", x0=guess)
            best = de.x
        except Exception:
            best = guess

    res = least_squares(resid, np.clip(best, lb + 1e-9, ub - 1e-9),
                        bounds=(lb, ub), max_nfev=600, xtol=1e-10, ftol=1e-10,
                        diff_step=1e-4)
    p = res.x
    iv_mod = model_iv(p)
    err = iv_mod - iv_mkt
    err = err[np.isfinite(err)]
    fit = HestonFit(*map(float, p),
                    rmse_vol=float(np.sqrt(np.mean(err ** 2))) if len(err) else np.nan,
                    mae_vol=float(np.mean(np.abs(err))) if len(err) else np.nan,
                    max_err_vol=float(np.max(np.abs(err))) if len(err) else np.nan,
                    n_points=int(len(d)), n_eval=int(n_eval["n"]),
                    success=bool(res.success), message=str(res.message))
    fit.feller = bool(2 * fit.kappa * fit.theta > fit.xi ** 2)
    fit.feller_ratio = float(2 * fit.kappa * fit.theta / max(fit.xi ** 2, 1e-12))
    return fit


def surface_grid(fit: HestonFit, spot: float, r: float, q: float,
                 Ts: np.ndarray, ks: np.ndarray) -> np.ndarray:
    """Grille de vol implicite Heston sur (T, k) pour l'affichage 3D."""
    out = np.zeros((len(Ts), len(ks)))
    for i, T in enumerate(Ts):
        F = spot * np.exp((r - q) * float(T))
        Ks = F * np.exp(ks)
        out[i, :] = fit.iv_slice(spot, float(T), r, q, Ks)
    return out
