"""
Parametrisation SVI (Stochastic Volatility Inspired, Gatheral 2004).

Variance totale d'une tranche de maturite :

    w(k) = a + b [ rho (k - m) + sqrt((k - m)^2 + sigma^2) ]

avec k = ln(K / F_T). C'est la parametrisation "raw". Elle a trois vertus
pour notre usage : cinq parametres seulement, des derivees analytiques
(indispensables pour Dupire), et des conditions de non-arbitrage
explicites.

Contraintes imposees a la calibration
-------------------------------------
* b >= 0, |rho| < 1, sigma > 0        (forme du smile)
* a + b sigma sqrt(1 - rho^2) >= 0    (variance positive partout)
* b (1 + |rho|) <= 4 / T              (condition de Lee sur les ailes)
* g(k) >= 0 (condition de Durrleman)  (absence d'arbitrage papillon)

La calibration minimise l'ecart en variance totale, pondere par le vega :
un point de vol sur une option a fort vega coute beaucoup plus cher qu'un
point de vol sur une aile illiquide.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize


@dataclass
class SVISlice:
    T: float
    a: float
    b: float
    rho: float
    m: float
    sigma: float
    expiry: Optional[str] = None
    rmse_vol: float = np.nan          # en points de vol
    n_points: int = 0
    butterfly_free: bool = True
    min_durrleman: float = np.nan
    forward: float = np.nan
    k_min: float = np.nan     # borne inferieure des strikes reellement cotes
    k_max: float = np.nan     # borne superieure : au-dela, SVI extrapole
    calendar_shift: float = 0.0   # translation appliquee pour recoller les maturites

    # ---------------------------------------------------------------- w(k)
    def w(self, k):
        k = np.asarray(k, float)
        km = k - self.m
        return self.a + self.b * (self.rho * km + np.sqrt(km * km + self.sigma ** 2))

    def dw_dk(self, k):
        k = np.asarray(k, float)
        km = k - self.m
        return self.b * (self.rho + km / np.sqrt(km * km + self.sigma ** 2))

    def d2w_dk2(self, k):
        k = np.asarray(k, float)
        km = k - self.m
        return self.b * self.sigma ** 2 / np.power(km * km + self.sigma ** 2, 1.5)

    def iv(self, k):
        return np.sqrt(np.maximum(self.w(k), 1e-12) / max(self.T, 1e-12))

    def durrleman(self, k):
        """g(k) >= 0 <=> densite risque-neutre positive (pas d'arbitrage papillon)."""
        k = np.asarray(k, float)
        w = np.maximum(self.w(k), 1e-12)
        wp = self.dw_dk(k)
        wpp = self.d2w_dk2(k)
        return ((1.0 - k * wp / (2.0 * w)) ** 2
                - (wp ** 2 / 4.0) * (1.0 / w + 0.25) + wpp / 2.0)

    def density(self, k):
        """Densite risque-neutre du log-forward implicite par la tranche."""
        k = np.asarray(k, float)
        w = np.maximum(self.w(k), 1e-12)
        g = self.durrleman(k)
        dmin = -k / np.sqrt(w) - np.sqrt(w) / 2.0
        return g / np.sqrt(2.0 * np.pi * w) * np.exp(-0.5 * dmin ** 2)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["T"] = float(self.T)
        return d


# --------------------------------------------------------------------------
def _residuals(p, k, w_obs, weights, T):
    a, b, rho, m, sig = p
    km = k - m
    w = a + b * (rho * km + np.sqrt(km * km + sig * sig))
    return weights * (w - w_obs)


def _jacobian(p, k, w_obs, weights, T):
    """Jacobien ANALYTIQUE des residus.

    Sans lui, scipy differencie numeriquement : cinq evaluations par
    iteration et une convergence poussive sur un probleme aussi plat.
    Avec, la calibration d'une surface complete passe de ~30 s a ~1 s.
    """
    a, b, rho, m, sig = p
    km = k - m
    root = np.sqrt(km * km + sig * sig)
    J = np.empty((k.size, 5))
    J[:, 0] = 1.0                                   # d/da
    J[:, 1] = rho * km + root                       # d/db
    J[:, 2] = b * km                                # d/drho
    J[:, 3] = b * (-rho - km / root)                # d/dm
    J[:, 4] = b * sig / root                        # d/dsigma
    return J * weights[:, None]


def calibrate_slice(k, iv, T, weights=None, n_starts: int = 4,
                    expiry: Optional[str] = None,
                    forward: float = np.nan,
                    enforce_butterfly: bool = True) -> Optional[SVISlice]:
    """Calibre une tranche SVI sur un smile (k, iv)."""
    k = np.asarray(k, float)
    iv = np.asarray(iv, float)
    ok = np.isfinite(k) & np.isfinite(iv) & (iv > 0)
    k, iv = k[ok], iv[ok]
    if len(k) < 5:
        return None
    w_obs = iv ** 2 * T
    if weights is None:
        weights = np.ones_like(k)
    else:
        weights = np.asarray(weights, float)[ok]
    weights = np.where(np.isfinite(weights) & (weights > 0), weights, 1e-6)
    weights = weights / weights.max()

    w_atm = float(np.interp(0.0, k, w_obs)) if len(k) > 1 else float(w_obs.mean())
    kmin, kmax = float(k.min()), float(k.max())
    span = max(kmax - kmin, 1e-3)

    # bornes : b positif et borne par Lee, |rho|<1, sigma>0
    b_max = min(4.0 / max(T, 1e-4), 50.0)
    lb = np.array([-max(w_atm, 1e-6) * 5.0, 1e-8, -0.999, kmin - span, 1e-4])
    ub = np.array([max(w_atm, 1e-6) * 5.0 + 1e-4, b_max, 0.999, kmax + span, 5.0])

    best, best_cost = None, np.inf
    rng = np.random.default_rng(7)
    starts = [np.array([w_atm * 0.5, min(0.1, b_max * 0.5), -0.6, 0.0,
                        max(0.1, 0.3 * span)])]
    for _ in range(n_starts - 1):
        starts.append(np.array([
            w_atm * rng.uniform(0.1, 0.9),
            min(b_max * rng.uniform(0.05, 0.6), b_max),
            rng.uniform(-0.95, 0.2),
            rng.uniform(kmin, kmax) * 0.4,
            max(1e-3, rng.uniform(0.05, 1.0) * span)]))

    for p0 in starts:
        p0 = np.clip(p0, lb + 1e-9, ub - 1e-9)
        try:
            res = least_squares(_residuals, p0, jac=_jacobian, bounds=(lb, ub),
                                args=(k, w_obs, weights, T),
                                max_nfev=600, xtol=1e-11, ftol=1e-11,
                                gtol=1e-11)
        except Exception:
            continue
        if res.cost < best_cost:
            best_cost, best = res.cost, res.x
    if best is None:
        return None

    a, b, rho, m, sig = best
    sl = SVISlice(T=float(T), a=float(a), b=float(b), rho=float(rho),
                  m=float(m), sigma=float(sig), expiry=expiry,
                  n_points=int(len(k)), forward=float(forward),
                  k_min=kmin, k_max=kmax)

    # --------- reparation eventuelle de l'arbitrage papillon ---------
    kgrid = np.linspace(kmin - 0.5 * span, kmax + 0.5 * span, 200)
    if enforce_butterfly and float(np.min(sl.durrleman(kgrid))) < 0:
        sl = _repair_butterfly(sl, k, w_obs, weights, lb, ub, kgrid) or sl

    sl.min_durrleman = float(np.min(sl.durrleman(kgrid)))
    sl.butterfly_free = bool(sl.min_durrleman >= -1e-6)
    sl.rmse_vol = float(np.sqrt(np.mean((sl.iv(k) - iv) ** 2)))
    return sl


def _repair_butterfly(sl: SVISlice, k, w_obs, weights, lb, ub, kgrid):
    """Re-optimise sous contrainte g(k) >= 0 (penalisation + SLSQP)."""
    T = sl.T

    def unpack(p):
        return SVISlice(T=T, a=p[0], b=p[1], rho=p[2], m=p[3], sigma=p[4])

    def obj(p):
        s = unpack(p)
        return float(np.sum((weights * (s.w(k) - w_obs)) ** 2))

    cons = [
        {"type": "ineq", "fun": lambda p: unpack(p).durrleman(kgrid)},
        # variance positive : a + b sigma sqrt(1-rho^2) >= 0
        {"type": "ineq",
         "fun": lambda p: p[0] + p[1] * p[4] * np.sqrt(max(1 - p[2] ** 2, 0.0))},
        # condition de Lee sur les ailes
        {"type": "ineq", "fun": lambda p: 4.0 / max(T, 1e-4) - p[1] * (1 + abs(p[2]))},
    ]
    p0 = np.array([sl.a, sl.b, sl.rho, sl.m, sl.sigma])
    try:
        r = minimize(obj, p0, method="SLSQP", bounds=list(zip(lb, ub)),
                     constraints=cons, options={"maxiter": 400, "ftol": 1e-12})
        if r.success or np.isfinite(r.fun):
            s = unpack(r.x)
            s.expiry, s.n_points, s.forward = sl.expiry, sl.n_points, sl.forward
            s.k_min, s.k_max = sl.k_min, sl.k_max
            return s
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------
class SVISurface:
    """Collection de tranches SVI + interpolation en maturite."""

    def __init__(self, slices: List[SVISlice]):
        self.slices = sorted([s for s in slices if s is not None], key=lambda s: s.T)
        self.Ts = np.array([s.T for s in self.slices])

    # -------------------------------------------------------------- acces
    def __len__(self):
        return len(self.slices)

    def total_variance(self, k, T):
        """w(k, T) : interpolation LINEAIRE EN VARIANCE TOTALE entre tranches.

        C'est le bon interpolateur : il preserve automatiquement l'absence
        d'arbitrage calendaire si les tranches encadrantes sont ordonnees.
        """
        k = np.asarray(k, float)
        if len(self.slices) == 0:
            return np.full_like(k, np.nan)
        if len(self.slices) == 1:
            s = self.slices[0]
            return np.maximum(s.w(k) * (T / s.T), 1e-12)
        T = float(T)
        if T <= self.Ts[0]:
            return np.maximum(self.slices[0].w(k) * (T / self.Ts[0]), 1e-12)
        if T >= self.Ts[-1]:
            # extrapolation plate en vol au-dela de la derniere maturite
            return np.maximum(self.slices[-1].w(k) * (T / self.Ts[-1]), 1e-12)
        j = int(np.searchsorted(self.Ts, T))
        s0, s1 = self.slices[j - 1], self.slices[j]
        lam = (T - s0.T) / (s1.T - s0.T)
        return np.maximum((1 - lam) * s0.w(k) + lam * s1.w(k), 1e-12)

    def iv(self, k, T):
        return np.sqrt(self.total_variance(k, T) / max(T, 1e-12))

    def dw_dT(self, k, T):
        """dw/dT EXACTE de l'interpolateur.

        w est affine en T entre deux tranches : la derivee est donc la pente
        du segment courant, calculee analytiquement. Une difference finie
        centree qui enjamberait un noeud de maturite melangerait deux pentes
        et biaiserait la vol locale (l'ecart se voit directement sur le
        repricing). D'ou cette version exacte.
        """
        k = np.asarray(k, float)
        if len(self.slices) == 0:
            return np.full_like(k, np.nan)
        if len(self.slices) == 1:
            s = self.slices[0]
            return s.w(k) / s.T
        T = float(T)
        if T <= self.Ts[0]:
            return self.slices[0].w(k) / self.Ts[0]
        if T >= self.Ts[-1]:
            return self.slices[-1].w(k) / self.Ts[-1]
        j = int(np.searchsorted(self.Ts, T, side="right"))
        j = int(np.clip(j, 1, len(self.slices) - 1))
        s0, s1 = self.slices[j - 1], self.slices[j]
        return (s1.w(k) - s0.w(k)) / (s1.T - s0.T)

    def dw_dk(self, k, T):
        """Derivees en k : analytiques dans chaque tranche, melangees en T."""
        k = np.asarray(k, float)
        if len(self.slices) == 1 or T <= self.Ts[0]:
            s = self.slices[0]
            return s.dw_dk(k) * (min(T, s.T) / s.T if T <= s.T else 1.0)
        if T >= self.Ts[-1]:
            return self.slices[-1].dw_dk(k) * (T / self.Ts[-1])
        j = int(np.searchsorted(self.Ts, T))
        s0, s1 = self.slices[j - 1], self.slices[j]
        lam = (T - s0.T) / (s1.T - s0.T)
        return (1 - lam) * s0.dw_dk(k) + lam * s1.dw_dk(k)

    def d2w_dk2(self, k, T):
        k = np.asarray(k, float)
        if len(self.slices) == 1 or T <= self.Ts[0]:
            s = self.slices[0]
            return s.d2w_dk2(k) * (min(T, s.T) / s.T if T <= s.T else 1.0)
        if T >= self.Ts[-1]:
            return self.slices[-1].d2w_dk2(k) * (T / self.Ts[-1])
        j = int(np.searchsorted(self.Ts, T))
        s0, s1 = self.slices[j - 1], self.slices[j]
        lam = (T - s0.T) / (s1.T - s0.T)
        return (1 - lam) * s0.d2w_dk2(k) + lam * s1.d2w_dk2(k)

    # ------------------------------------------------------------ rapport
    def calendar_arbitrage(self, k_grid=None, observed_only: bool = True) -> dict:
        """Verifie w(k, T1) <= w(k, T2).

        Par defaut on ne teste que la zone ou les DEUX tranches sont cotees :
        au-dela, SVI extrapole et un croisement n'a pas de sens economique
        (aucune option n'y est negociable). Passer observed_only=False pour
        auditer aussi l'extrapolation.
        """
        viol = []
        for i in range(len(self.slices) - 1):
            s0, s1 = self.slices[i], self.slices[i + 1]
            if k_grid is not None:
                kg = np.asarray(k_grid, float)
            elif observed_only and np.isfinite(s0.k_min) and np.isfinite(s1.k_min):
                lo = max(s0.k_min, s1.k_min)
                hi = min(s0.k_max, s1.k_max)
                if hi <= lo:
                    continue
                kg = np.linspace(lo, hi, 150)
            else:
                kg = np.linspace(-0.6, 0.4, 150)
            d = s1.w(kg) - s0.w(kg)
            bad = d < -1e-8
            if bad.any():
                viol.append(dict(T1=float(s0.T), T2=float(s1.T),
                                 n_k=int(bad.sum()), worst=float(d.min()),
                                 k_worst=float(kg[int(np.argmin(d))])))
        return {"n_violations": len(viol), "detail": viol}

    def report(self) -> pd.DataFrame:
        return pd.DataFrame([s.to_dict() for s in self.slices])


def _repair_calendar(sl: SVISlice, prev: SVISlice, k, w_obs, weights,
                     kgrid) -> Optional[SVISlice]:
    """Re-calibre une tranche sous la contrainte w_i(k) >= w_{i-1}(k)."""
    T = sl.T

    def unpack(p):
        return SVISlice(T=T, a=p[0], b=p[1], rho=p[2], m=p[3], sigma=p[4])

    def obj(p):
        return float(np.sum((weights * (unpack(p).w(k) - w_obs)) ** 2))

    w_prev = prev.w(kgrid)
    cons = [
        {"type": "ineq", "fun": lambda p: unpack(p).w(kgrid) - w_prev},
        {"type": "ineq", "fun": lambda p: unpack(p).durrleman(kgrid)},
        {"type": "ineq",
         "fun": lambda p: p[0] + p[1] * p[4] * np.sqrt(max(1 - p[2] ** 2, 0.0))},
        {"type": "ineq", "fun": lambda p: 4.0 / max(T, 1e-4) - p[1] * (1 + abs(p[2]))},
    ]
    span = float(kgrid.max() - kgrid.min())
    lb = np.array([-5.0, 1e-8, -0.999, kgrid.min() - span, 1e-4])
    ub = np.array([5.0, min(4.0 / max(T, 1e-4), 50.0), 0.999,
                   kgrid.max() + span, 5.0])
    p0 = np.clip(np.array([sl.a, sl.b, sl.rho, sl.m, sl.sigma]),
                 lb + 1e-9, ub - 1e-9)
    try:
        r = minimize(obj, p0, method="SLSQP", bounds=list(zip(lb, ub)),
                     constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
        if np.isfinite(r.fun):
            out = unpack(r.x)
            out.expiry, out.n_points, out.forward = sl.expiry, sl.n_points, sl.forward
            out.k_min, out.k_max = sl.k_min, sl.k_max
            return out
    except Exception:
        pass
    return None


def calibrate_surface(surface_df: pd.DataFrame, weight_col: str = "vega",
                      enforce_butterfly: bool = True,
                      enforce_calendar: bool = True) -> SVISurface:
    """Calibre une tranche SVI par maturite, puis recolle les tranches.

    Deux passes :
      1. calibration independante de chaque smile (sans arbitrage papillon) ;
      2. passe croissante en maturite imposant w_i(k) >= w_{i-1}(k), ce qui
         elimine l'arbitrage calendaire residuel.
    """
    fitted = []
    for (exp, T), g in surface_df.groupby(["expiry", "T"]):
        g = g.dropna(subset=["k", "iv"]).sort_values("k")
        if len(g) < 5:
            continue
        w = g[weight_col].to_numpy() if weight_col in g.columns else None
        sl = calibrate_slice(g["k"].to_numpy(), g["iv"].to_numpy(), float(T),
                             weights=w, expiry=str(pd.Timestamp(exp).date()),
                             forward=float(g["forward"].iloc[0])
                             if "forward" in g.columns else np.nan,
                             enforce_butterfly=enforce_butterfly)
        if sl is not None:
            fitted.append((sl, g, w))
    fitted.sort(key=lambda t: t[0].T)

    if enforce_calendar and len(fitted) > 1:
        for i in range(1, len(fitted)):
            sl, g, wts = fitted[i]
            prev = fitted[i - 1][0]
            kk = g["k"].to_numpy()
            kprev = fitted[i - 1][1]["k"].to_numpy()
            # on n'impose la dominance que la ou les DEUX tranches sont
            # reellement observees : ailleurs SVI extrapole et la contrainte
            # deviendrait arbitraire.
            lo = max(kk.min(), kprev.min())
            hi = min(kk.max(), kprev.max())
            if hi <= lo:
                continue
            # meme grille que le diagnostic calendar_arbitrage(), sinon un
            # croisement peut passer entre les mailles de la reparation et
            # ressortir dans le rapport.
            kgrid = np.linspace(lo, hi, 150)
            worst = float(np.min(sl.w(kgrid) - prev.w(kgrid)))
            if worst >= 0.0:
                continue
            w_obs = g["iv"].to_numpy() ** 2 * sl.T
            ww = np.ones_like(kk) if wts is None else np.asarray(wts, float)
            ww = np.where(np.isfinite(ww) & (ww > 0), ww, 1e-6)
            ww = ww / ww.max()
            rep = _repair_calendar(sl, prev, kk, w_obs, ww, kgrid)
            accepted = False
            if rep is not None:
                rmse = float(np.sqrt(np.mean((rep.iv(kk) - g["iv"].to_numpy()) ** 2)))
                new_worst = float(np.min(rep.w(kgrid) - prev.w(kgrid)))
                # on n'accepte la reparation que si elle ameliore vraiment
                # l'arbitrage sans degrader l'ajustement de plus d'un point
                # de volatilite.
                if new_worst > -1e-9 and rmse < sl.rmse_vol + 0.010:
                    kfull = np.linspace(kk.min(), kk.max(), 200)
                    rep.min_durrleman = float(np.min(rep.durrleman(kfull)))
                    rep.butterfly_free = bool(rep.min_durrleman >= -1e-6)
                    rep.rmse_vol = rmse
                    fitted[i] = (rep, g, wts)
                    accepted = True

            if not accepted:
                # Repli garanti : on translate la tranche vers le haut du
                # deficit exact. Ajouter une constante a "a" decale w sans
                # toucher a la forme du smile, donc sans creer d'arbitrage
                # papillon (les derivees en k sont inchangees), et supprime
                # le croisement de maturites par construction.
                #
                # Ce n'est pas cosmetique : la ou w decroit en maturite, la
                # derivee dw/dT de Dupire devient negative et la volatilite
                # locale s'effondre sur son plancher. Le repricing par EDP
                # decroche alors de plusieurs pourcents. Corriger ici, c'est
                # corriger la vol locale en aval.
                shift = float(np.max(prev.w(kgrid) - sl.w(kgrid))) + 1e-10
                if shift > 0:
                    sl2 = SVISlice(T=sl.T, a=sl.a + shift, b=sl.b, rho=sl.rho,
                                   m=sl.m, sigma=sl.sigma, expiry=sl.expiry,
                                   n_points=sl.n_points, forward=sl.forward,
                                   k_min=sl.k_min, k_max=sl.k_max)
                    kfull = np.linspace(kk.min(), kk.max(), 200)
                    sl2.min_durrleman = float(np.min(sl2.durrleman(kfull)))
                    sl2.butterfly_free = bool(sl2.min_durrleman >= -1e-6)
                    sl2.rmse_vol = float(np.sqrt(np.mean(
                        (sl2.iv(kk) - g["iv"].to_numpy()) ** 2)))
                    sl2.calendar_shift = shift
                    fitted[i] = (sl2, g, wts)

    return SVISurface([f[0] for f in fitted])
