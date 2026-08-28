"""
Volatilite locale de Dupire.

Formule de Gatheral, exprimee en variance totale implicite w(k, T) avec
k = ln(K / F_T) :

                              dw/dT
  sigma_loc^2(k,T) = ---------------------------------------------------
                      1 - (k/w) dw/dk
                        + (1/4)(-1/4 - 1/w + k^2/w^2)(dw/dk)^2
                        + (1/2) d2w/dk2

C'est la version numeriquement stable de la formule originale de Dupire
(1994) qui, elle, fait apparaitre des derivees secondes du PRIX en strike :
sur des donnees de marche bruitees, ces derivees explosent. En passant par
une surface SVI lissee, les derivees en k sont analytiques et seule la
derivee en maturite reste numerique.

Le denominateur doit rester positif : s'il devient negatif, la surface
implicite viole l'absence d'arbitrage papillon. On le signale plutot que
de le masquer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .svi import SVISurface


@dataclass
class LocalVolSurface:
    """Vol locale tabulee sur une grille (T, x) avec x = ln(S / S0)."""
    ts: np.ndarray            # maturites, croissantes
    xs: np.ndarray            # log-spot relatif au spot du jour
    vals: np.ndarray          # shape (len(ts), len(xs)), en vol annualisee
    S0: float
    r: float
    q: float
    denom_min: float = np.nan
    n_clipped: int = 0
    arbitrage_flag: bool = False

    def at(self, t: float, S: float) -> float:
        x = float(np.log(max(S, 1e-12) / self.S0))
        ti = float(np.clip(t, self.ts[0], self.ts[-1]))
        xi = float(np.clip(x, self.xs[0], self.xs[-1]))
        i = int(np.clip(np.searchsorted(self.ts, ti), 1, len(self.ts) - 1))
        j = int(np.clip(np.searchsorted(self.xs, xi), 1, len(self.xs) - 1))
        t0, t1 = self.ts[i - 1], self.ts[i]
        x0, x1 = self.xs[j - 1], self.xs[j]
        wt = 0.0 if t1 == t0 else (ti - t0) / (t1 - t0)
        wx = 0.0 if x1 == x0 else (xi - x0) / (x1 - x0)
        v = ((1 - wt) * (1 - wx) * self.vals[i-1, j-1]
             + (1 - wt) * wx * self.vals[i-1, j]
             + wt * (1 - wx) * self.vals[i, j-1]
             + wt * wx * self.vals[i, j])
        return float(v)

    def as_core_grid(self) -> Tuple[list, list, np.ndarray]:
        """Format attendu par le moteur C++ (ts, xs, matrice)."""
        return list(map(float, self.ts)), list(map(float, self.xs)), \
            np.ascontiguousarray(self.vals, dtype=float)

    def to_frame(self) -> pd.DataFrame:
        """Format long, pratique pour tracer la surface."""
        T, X = np.meshgrid(self.ts, self.xs, indexing="ij")
        return pd.DataFrame({
            "T": T.ravel(), "x": X.ravel(),
            "S": self.S0 * np.exp(X.ravel()),
            "moneyness": np.exp(X.ravel()),
            "local_vol": self.vals.ravel()})


def local_vol_from_svi(surf: SVISurface, k, T, dT: Optional[float] = None,
                       floor: float = 0.01, cap: float = 3.0):
    """sigma_loc(k, T) pour k = ln(K / F_T). Renvoie (vol, denominateur)."""
    k = np.atleast_1d(np.asarray(k, float))
    T = float(max(T, 1e-6))

    w = surf.total_variance(k, T)
    w = np.maximum(w, 1e-10)
    wp = surf.dw_dk(k, T)
    wpp = surf.d2w_dk2(k, T)

    dwdT = np.maximum(surf.dw_dT(k, T), 1e-10)   # w croissant en T

    denom = (1.0
             - k * wp / w
             + 0.25 * (-0.25 - 1.0 / w + k * k / (w * w)) * wp * wp
             + 0.5 * wpp)
    safe = np.where(denom > 1e-6, denom, np.nan)
    var_loc = dwdT / safe
    vol = np.sqrt(np.maximum(var_loc, 0.0))
    # la ou le denominateur est degenere, on retombe sur la vol implicite
    fallback = np.sqrt(w / T)
    vol = np.where(np.isfinite(vol) & (vol > 0), vol, fallback)
    return np.clip(vol, floor, cap), denom


def build_grid(surf: SVISurface, S0: float, r: float, q: float,
               t_min: float = 1.0 / 365, t_max: Optional[float] = None,
               n_t: int = 60, x_span: float = 0.55, n_x: int = 101,
               floor: float = 0.01, cap: float = 3.0) -> LocalVolSurface:
    """Tabule la vol locale sur une grille (maturite, log-spot).

    Attention a la conversion de repere : Dupire donne sigma_loc en fonction
    de k = ln(K/F_T) alors que la simulation avance en S. A la date t et au
    niveau S, on evalue donc k = ln(S / F_t) = x - (r - q) t.
    """
    if t_max is None:
        t_max = float(surf.Ts[-1]) if len(surf) else 1.0
    t_min = max(t_min, 1e-4)
    t_max = max(t_max, t_min + 1e-3)
    # Grille en racine du temps : la vol locale bouge beaucoup plus vite sur
    # les premieres semaines que sur la deuxieme annee.
    ts = np.linspace(np.sqrt(t_min), np.sqrt(t_max), max(n_t, 8)) ** 2
    # La vol locale est DISCONTINUE aux maturites cotees (w est affine par
    # morceaux en T, sa derivee saute). On double donc chaque noeud pour que
    # l'interpolation lineaire du simulateur ne lisse pas la marche d'escalier.
    extra = []
    for Ti in surf.Ts:
        if t_min < Ti < t_max:
            extra += [Ti * (1 - 1e-3), Ti * (1 + 1e-3)]
    ts = np.unique(np.clip(np.concatenate([ts, np.array(extra)]), t_min, t_max))
    n_t = len(ts)
    xs = np.linspace(-x_span, x_span, n_x)
    vals = np.zeros((n_t, n_x))
    denom_min = np.inf
    n_clip = 0
    for i, t in enumerate(ts):
        k = xs - (r - q) * t                   # passage log-spot -> log-forward
        v, denom = local_vol_from_svi(surf, k, t, floor=floor, cap=cap)
        vals[i, :] = v
        denom_min = min(denom_min, float(np.nanmin(denom)))
        n_clip += int(np.sum((v <= floor + 1e-12) | (v >= cap - 1e-12)))
    return LocalVolSurface(ts=ts, xs=xs, vals=vals, S0=float(S0),
                           r=float(r), q=float(q),
                           denom_min=float(denom_min), n_clipped=n_clip,
                           arbitrage_flag=bool(denom_min <= 0))


# --------------------------------------------------------------------------
def local_vol_raw(call_prices: pd.DataFrame, S0: float, r: float, q: float,
                  smooth: int = 2) -> pd.DataFrame:
    """Dupire "brut", directement sur les prix de calls (pour comparaison).

        sigma_loc^2 = 2 (dC/dT + (r-q) K dC/dK + q C) / (K^2 d2C/dK2)

    Cette version illustre pourquoi on passe par SVI en pratique : les
    derivees secondes sur donnees brutes sont tres bruitees. On applique un
    lissage par moyenne mobile avant de deriver, sans quoi le resultat est
    inexploitable.

    ``call_prices`` : colonnes T, strike, price (calls uniquement).
    """
    piv = call_prices.pivot_table(index="strike", columns="T", values="price",
                                  aggfunc="mean").sort_index()
    piv = piv.interpolate(axis=0, limit_area="inside")
    if smooth and smooth > 0:
        piv = piv.rolling(2 * smooth + 1, center=True, min_periods=1).mean()
    K = piv.index.to_numpy(float)
    Ts = piv.columns.to_numpy(float)
    C = piv.to_numpy(float)

    dCdT = np.gradient(C, Ts, axis=1)
    dCdK = np.gradient(C, K, axis=0)
    d2CdK2 = np.gradient(dCdK, K, axis=0)

    num = 2.0 * (dCdT + (r - q) * K[:, None] * dCdK + q * C)
    den = (K[:, None] ** 2) * d2CdK2
    with np.errstate(divide="ignore", invalid="ignore"):
        var = np.where(np.abs(den) > 1e-10, num / den, np.nan)
    vol = np.sqrt(np.clip(var, 1e-4, 9.0))

    out = []
    for j, T in enumerate(Ts):
        for i, k in enumerate(K):
            if np.isfinite(vol[i, j]):
                out.append(dict(T=float(T), strike=float(k),
                                moneyness=float(k / S0),
                                local_vol=float(vol[i, j])))
    return pd.DataFrame(out)
