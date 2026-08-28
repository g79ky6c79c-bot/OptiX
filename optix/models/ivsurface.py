"""
Construction de la surface de volatilite implicite de MARCHE.

Chaine de traitement, maturite par maturite :

1. **Forward implicite** par regression sur la parite call-put
   ``C(K) - P(K) = df (F - K)``. On en deduit d'un coup le forward F et le
   facteur d'actualisation df, donc le taux sans risque implicite r et le
   rendement de dividende implicite q. C'est nettement plus fiable que
   d'imposer un q de catalogue, en particulier sur le CAC 40 ou l'Euro
   Stoxx 50 dont les dividendes sont eleves et saisonniers.

2. **Selection OTM** : sous le forward on garde les puts, au-dessus les
   calls. Ce sont les options liquides ; les ITM ont une valeur temps
   faible devant leur fourchette, leur vol implicite est bruitee.

3. **Inversion de Black-Scholes** en convention forward (F, df), donc sans
   hypothese sur le partage entre taux et dividende.

4. Filtres de qualite et diagnostics d'arbitrage statique.

Tout est en points d'indice ; la devise ne sert qu'a l'affichage.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ..engine import core
from ..data.schema import ChainSet
from ..data.indices import get_index, default_rate


def implied_forwards(cs: ChainSet, min_pairs: int = 4,
                     atm_window: float = 0.15) -> pd.DataFrame:
    """Forward, df, r et q implicites pour chaque maturite."""
    spec = get_index(cs.index_code)
    rows = []
    for exp, g in cs.data.groupby("expiry"):
        T = float(g["T"].iloc[0])
        if T <= 0:
            continue
        piv = g.pivot_table(index="strike", columns="cp", values="mid",
                            aggfunc="first")
        if "C" not in piv.columns or "P" not in piv.columns:
            continue
        piv = piv.dropna()
        # on ne regresse que pres de la monnaie : la parite y est la plus propre
        near = piv[np.abs(np.log(piv.index / cs.spot)) <= atm_window]
        used = near if len(near) >= min_pairs else piv
        fit = {"forward": np.nan, "df": np.nan, "r_implied": np.nan,
               "n_used": 0, "r2": np.nan}
        if len(used) >= 2:
            fit = dict(core.implied_forward(list(map(float, used.index)),
                                            list(map(float, used["C"])),
                                            list(map(float, used["P"])), T))
        F = fit.get("forward", np.nan)
        df_ = fit.get("df", np.nan)
        ok = (np.isfinite(F) and F > 0 and np.isfinite(df_) and 0.5 < df_ <= 1.02
              and fit.get("n_used", 0) >= min_pairs
              and 0.5 < F / cs.spot < 2.0)
        if not ok:
            # repli : taux de catalogue + dividende typique de l'indice
            r_fb = default_rate(spec.currency)
            q_fb = spec.typical_div_yield
            F = cs.spot * np.exp((r_fb - q_fb) * T)
            df_ = float(np.exp(-r_fb * T))
            r_imp, q_imp, method = r_fb, q_fb, "catalogue"
        else:
            r_imp = float(-np.log(df_) / T)
            q_imp = float(r_imp - np.log(F / cs.spot) / T)
            method = "parite call-put"
        rows.append(dict(expiry=exp, T=T, dte=float(g["dte"].iloc[0]),
                         forward=float(F), df=float(df_),
                         r_implied=float(r_imp), q_implied=float(q_imp),
                         basis_pct=float(F / cs.spot - 1.0),
                         n_pairs=int(fit.get("n_used", 0)),
                         fit_r2=float(fit.get("r2", np.nan)),
                         method=method))
    out = pd.DataFrame(rows).sort_values("T").reset_index(drop=True)
    return out


def build(cs: ChainSet, otm_only: bool = True,
          min_price_ticks: float = 1.0,
          max_spread_pct: float = 0.60,
          min_vol_oi: float = 0.0,
          iv_bounds: tuple = (0.02, 2.5)) -> pd.DataFrame:
    """Renvoie la table des options enrichie de la vol implicite de marche."""
    spec = get_index(cs.index_code)
    fw = implied_forwards(cs).set_index("expiry")
    d = cs.data.copy()

    d["forward"] = d["expiry"].map(fw["forward"])
    d["df"] = d["expiry"].map(fw["df"])
    d["r_implied"] = d["expiry"].map(fw["r_implied"])
    d["q_implied"] = d["expiry"].map(fw["q_implied"])
    d = d[d["forward"].notna()].copy()

    d["k"] = np.log(d["strike"] / d["forward"])          # log-moneyness / forward
    d["is_otm"] = np.where(d["cp"] == "C", d["strike"] >= d["forward"],
                           d["strike"] <= d["forward"])

    # valeur intrinseque actualisee et valeur temps
    intr = np.where(d["cp"] == "C",
                    np.maximum(d["forward"] - d["strike"], 0.0),
                    np.maximum(d["strike"] - d["forward"], 0.0)) * d["df"]
    d["intrinsic"] = intr
    d["time_value"] = d["mid"] - intr

    # ------------------------------------------------------------------ IV
    mask = (d["mid"] > 0) & (d["T"] > 0)
    if otm_only:
        mask &= d["is_otm"]
    mask &= d["mid"] >= min_price_ticks * spec.tick_size
    if max_spread_pct is not None:
        mask &= (d["spread_pct"].isna() | (d["spread_pct"] <= max_spread_pct))
    if min_vol_oi > 0:
        mask &= (d["volume"].fillna(0) + d["open_interest"].fillna(0)) >= min_vol_oi

    d["iv"] = np.nan
    sub = d[mask]
    if len(sub):
        ivs = core.implied_vol_vec(
            np.asarray(sub["forward"], float), np.asarray(sub["strike"], float),
            np.asarray(sub["T"], float), np.asarray(sub["df"], float),
            np.asarray(sub["mid"], float), np.asarray(sub["is_call"], np.int32))
        d.loc[sub.index, "iv"] = np.asarray(ivs, float)

    bad = (~np.isfinite(d["iv"])) | (d["iv"] < iv_bounds[0]) | (d["iv"] > iv_bounds[1])
    d.loc[bad, "iv"] = np.nan

    # vol implicite des bornes bid / ask : donne la largeur du marche EN VOL,
    # c'est le vrai seuil de decision pour un signal de trading.
    for side in ("bid", "ask"):
        d[f"iv_{side}"] = np.nan
        s = d[mask & (d[side] > 0)]
        if len(s):
            v = core.implied_vol_vec(
                np.asarray(s["forward"], float), np.asarray(s["strike"], float),
                np.asarray(s["T"], float), np.asarray(s["df"], float),
                np.asarray(s[side], float), np.asarray(s["is_call"], np.int32))
            d.loc[s.index, f"iv_{side}"] = np.asarray(v, float)
    d["iv_spread"] = d["iv_ask"] - d["iv_bid"]

    # variance totale, la variable naturelle pour SVI et Dupire
    d["w"] = d["iv"] ** 2 * d["T"]

    # grecques de marche (Black-Scholes evalue a la vol implicite)
    d["delta"] = np.nan
    ok = d["iv"].notna()
    if ok.any():
        s = d[ok]
        g = core.bs_greeks_vec(cs.spot, np.asarray(s["strike"], float),
                               np.asarray(s["T"], float),
                               np.asarray(s["r_implied"], float),
                               np.asarray(s["q_implied"], float),
                               np.asarray(s["iv"], float),
                               np.asarray(s["is_call"], np.int32))
        g = np.asarray(g)
        for i, name in enumerate(["bs_mkt_price", "delta", "gamma", "vega",
                                  "theta", "rho", "vanna", "volga", "charm"]):
            d.loc[s.index, name] = g[i]
    return d


def market_surface(iv_table: pd.DataFrame, min_points: int = 5) -> pd.DataFrame:
    """Nuage (T, k, iv) propre, une ligne par point de surface exploitable."""
    d = iv_table[iv_table["iv"].notna()].copy()
    counts = d.groupby("expiry")["iv"].transform("size")
    d = d[counts >= min_points]
    cols = ["expiry", "dte", "T", "strike", "k", "cp", "iv", "iv_bid", "iv_ask",
            "iv_spread", "w", "forward", "df", "r_implied", "q_implied",
            "mid", "bid", "ask", "volume", "open_interest", "vega", "delta"]
    return d[[c for c in cols if c in d.columns]].sort_values(["T", "k"]).reset_index(drop=True)


def atm_term_structure(surface: pd.DataFrame) -> pd.DataFrame:
    """Vol ATM (k=0) par maturite, par interpolation locale du smile."""
    rows = []
    for (exp, T), g in surface.groupby(["expiry", "T"]):
        g = g.sort_values("k")
        if len(g) < 3:
            continue
        atm = float(np.interp(0.0, g["k"], g["iv"]))
        # pente du skew : d(iv)/dk autour de la monnaie (convention 'skew 25 delta'
        # approchee par la pente centrale)
        near = g[np.abs(g["k"]) <= 0.12]
        slope = np.nan
        if len(near) >= 3:
            slope = float(np.polyfit(near["k"], near["iv"], 1)[0])
        curv = np.nan
        near2 = g[np.abs(g["k"]) <= 0.25]
        if len(near2) >= 4:
            curv = float(np.polyfit(near2["k"], near2["iv"], 2)[0])
        rows.append(dict(expiry=exp, T=T, dte=T * 365.0, atm_iv=atm,
                         skew=slope, convexity=curv,
                         n_points=int(len(g)),
                         iv_min=float(g["iv"].min()), iv_max=float(g["iv"].max())))
    return pd.DataFrame(rows).sort_values("T").reset_index(drop=True)


def arbitrage_checks(surface: pd.DataFrame) -> dict:
    """Diagnostics d'arbitrage statique sur les prix (pas sur le modele)."""
    out = {"butterfly": [], "calendar": [], "parity": []}

    # 1) papillon : la convexite du prix en strike doit etre positive
    for (exp, cp), g in surface.groupby(["expiry", "cp"]):
        g = g.sort_values("strike")
        if len(g) < 3:
            continue
        K = g["strike"].to_numpy()
        P = g["mid"].to_numpy()
        for i in range(1, len(K) - 1):
            h1, h2 = K[i] - K[i-1], K[i+1] - K[i]
            if h1 <= 0 or h2 <= 0:
                continue
            # papillon non uniforme : ponderation par les ecarts de strike
            fly = (P[i-1] * h2 + P[i+1] * h1) / (h1 + h2) - P[i]
            if fly < -1e-8:
                out["butterfly"].append(dict(
                    expiry=str(pd.Timestamp(exp).date()), cp=cp,
                    K_low=float(K[i-1]), K_mid=float(K[i]), K_high=float(K[i+1]),
                    value=float(fly)))

    # 2) calendaire : la variance totale doit croitre avec la maturite
    piv = surface.pivot_table(index="k", columns="T", values="w", aggfunc="mean")
    piv = piv.reindex(sorted(piv.columns), axis=1).interpolate(axis=0, limit_area="inside")
    Ts = list(piv.columns)
    for i in range(len(Ts) - 1):
        a, b = piv[Ts[i]], piv[Ts[i+1]]
        bad = (a - b).dropna()
        bad = bad[bad > 1e-6]
        for k, v in bad.items():
            out["calendar"].append(dict(T1=float(Ts[i]), T2=float(Ts[i+1]),
                                        k=float(k), dw=float(-v)))
    out["n_butterfly"] = len(out["butterfly"])
    out["n_calendar"] = len(out["calendar"])
    out["butterfly"] = out["butterfly"][:40]
    out["calendar"] = out["calendar"][:40]
    return out
