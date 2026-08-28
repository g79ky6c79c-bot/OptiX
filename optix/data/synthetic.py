"""
Generateur de marche synthetique.

Sert a deux choses :
  * faire tourner l'outil sans aucune donnee externe (mode demonstration) ;
  * couvrir les indices que OptionsDX ne distribue pas (CAC 40, Nikkei, DAX...)
    tant qu'aucun fichier reel n'a ete depose.

La surface generee n'est pas un bruit arbitraire : elle suit une
parametrisation SVI par maturite, avec un skew qui s'aplatit en racine du
temps et une structure par terme en contango, ce qui reproduit les
proprietes qualitatives d'une vraie surface d'indice (smile asymetrique,
skew plus raide sur les courtes maturites).

Les prix sont ensuite generes en Black-Scholes sur cette surface, avec des
fourchettes bid/ask, des volumes et des positions ouvertes realistes.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ..engine import core
from .indices import get_index, default_rate
from .schema import ChainSet, normalize

# Niveaux de spot et de vol de reference par indice (ordres de grandeur 2026)
_REFERENCE = {
    "SPX":      dict(spot=6180.0,   atm_vol=0.145, skew=0.85, vov=0.95),
    "NDX":      dict(spot=22800.0,  atm_vol=0.185, skew=0.75, vov=1.05),
    "RUT":      dict(spot=2450.0,   atm_vol=0.205, skew=0.70, vov=0.95),
    "CAC40":    dict(spot=8120.0,   atm_vol=0.165, skew=0.90, vov=0.90),
    "DAX":      dict(spot=24100.0,  atm_vol=0.170, skew=0.85, vov=0.95),
    "ESTX50":   dict(spot=5480.0,   atm_vol=0.160, skew=0.88, vov=0.90),
    "NIKKEI":   dict(spot=42500.0,  atm_vol=0.200, skew=0.65, vov=1.00),
    "FTSE100":  dict(spot=9350.0,   atm_vol=0.140, skew=0.80, vov=0.85),
    "SMI":      dict(spot=12600.0,  atm_vol=0.135, skew=0.78, vov=0.85),
    "IBEX":     dict(spot=13400.0,  atm_vol=0.175, skew=0.82, vov=0.90),
    "AEX":      dict(spot=960.0,    atm_vol=0.155, skew=0.85, vov=0.90),
    "HSI":      dict(spot=25800.0,  atm_vol=0.235, skew=0.55, vov=1.10),
    "KOSPI200": dict(spot=470.0,    atm_vol=0.215, skew=0.60, vov=1.05),
    "SPY":      dict(spot=616.0,    atm_vol=0.145, skew=0.85, vov=0.95),
    "QQQ":      dict(spot=555.0,    atm_vol=0.185, skew=0.75, vov=1.05),
}

DEFAULT_DTES = (2, 7, 14, 30, 60, 91, 121, 182, 273, 365, 547, 730)


def _svi_total_variance(k: np.ndarray, a, b, rho, m, sigma) -> np.ndarray:
    """Variance totale w(k) = a + b [ rho (k-m) + sqrt((k-m)^2 + sigma^2) ]."""
    km = k - m
    return a + b * (rho * km + np.sqrt(km * km + sigma * sigma))


def build_surface_params(atm_vol: float, skew: float, vov: float,
                         T: float) -> dict:
    """Parametres SVI d'une tranche de maturite T, coherents entre maturites."""
    # variance totale ATM : legere pente en racine du temps (contango)
    w_atm = (atm_vol ** 2) * T * (1.0 + 0.10 * np.sqrt(max(T, 1e-6)))
    # le skew s'aplatit en 1/sqrt(T) : propriete empirique des indices
    b = 0.11 * skew * w_atm / max(np.sqrt(T), 0.05) * 4.0
    b = float(np.clip(b, 0.02, 1.2 * max(w_atm, 1e-4) / 0.10))
    rho = float(np.clip(-0.72 - 0.05 * np.log(max(T, 0.02)), -0.92, -0.35))
    sigma = float(np.clip(0.28 * np.sqrt(max(T, 0.02)) * vov, 0.03, 0.9))
    m = float(-0.015 * np.sqrt(max(T, 0.02)))
    # on cale "a" pour que w(0) = w_atm exactement
    a = w_atm - b * (rho * (0.0 - m) + np.sqrt(m * m + sigma * sigma))
    return dict(a=float(a), b=b, rho=rho, m=m, sigma=sigma, w_atm=float(w_atm))


def generate(index_code: str = "SPX",
             quote_date: Optional[str] = None,
             dtes: Sequence[int] = DEFAULT_DTES,
             n_strikes: int = 41,
             strike_span: float = 0.30,
             spot: Optional[float] = None,
             r: Optional[float] = None,
             q: Optional[float] = None,
             seed: int = 20260820,
             inject_mispricing: bool = True,
             n_mispriced: int = 14,
             spread_bps: float = 35.0) -> ChainSet:
    """Fabrique une chaine d'options complete pour l'indice demande."""
    spec = get_index(index_code)
    ref = _REFERENCE.get(spec.code, dict(spot=1000.0, atm_vol=0.18, skew=0.8, vov=1.0))
    rng = np.random.default_rng(seed)

    S = float(spot if spot else ref["spot"])
    r = float(r if r is not None else default_rate(spec.currency))
    q = float(q if q is not None else spec.typical_div_yield)
    qd = pd.to_datetime(quote_date) if quote_date else pd.Timestamp(datetime.utcnow().date())

    rows = []
    truth = []
    for dte in dtes:
        T = dte / 365.0
        F = S * np.exp((r - q) * T)
        p = build_surface_params(ref["atm_vol"], ref["skew"], ref["vov"], T)

        # grille de strikes : plus large sur les longues maturites
        span = strike_span * (0.45 + 0.75 * np.sqrt(T))
        ks = np.linspace(-span, span, n_strikes)          # log-moneyness vs forward
        strikes = F * np.exp(ks)
        # arrondi au pas de cotation de l'indice
        step = _strike_step(S)
        strikes = np.round(strikes / step) * step
        strikes = np.unique(strikes[strikes > 0])
        ks = np.log(strikes / F)

        w = _svi_total_variance(ks, p["a"], p["b"], p["rho"], p["m"], p["sigma"])
        w = np.maximum(w, 1e-6)
        iv = np.sqrt(w / T)

        for K, sig, k in zip(strikes, iv, ks):
            for cp in ("C", "P"):
                theo = core.bs_price(S, float(K), T, r, q, float(sig),
                                     "call" if cp == "C" else "put")
                # fourchette : plus large loin de la monnaie et sur les longues
                rel = spread_bps / 10000.0 * S
                width = rel * (0.5 + 2.5 * abs(k)) * (0.6 + 0.8 * np.sqrt(T))
                width = max(width, 2.0 * spec.tick_size)
                mid = theo
                bid = max(0.0, mid - width / 2.0)
                ask = mid + width / 2.0
                # liquidite : cloche autour de la monnaie, decroissante en maturite
                liq = np.exp(-((k / 0.14) ** 2)) / (1.0 + 2.2 * T)
                vol_ = max(0.0, rng.poisson(max(1.0, 9000 * liq)))
                oi = max(0.0, rng.poisson(max(1.0, 26000 * liq)) + 40)
                rows.append(dict(
                    quote_date=qd, expiry=qd + pd.Timedelta(days=int(dte)),
                    dte=float(dte), strike=float(K), cp=cp,
                    bid=round(bid / spec.tick_size) * spec.tick_size,
                    ask=round(ask / spec.tick_size) * spec.tick_size,
                    last=round(mid / spec.tick_size) * spec.tick_size,
                    volume=float(vol_), open_interest=float(oi),
                    iv_provider=float(sig)))
                truth.append(float(sig))

    df = pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Injection de mauvais prix : on decale la fourchette de quelques
    # dixiemes de point de vol sur des lignes liquides. C'est ce que le
    # module de signaux doit retrouver.
    # ------------------------------------------------------------------
    mispriced = []
    if inject_mispricing and n_mispriced > 0 and len(df):
        F_approx = S * np.exp((r - q) * (df["dte"] / 365.0))
        otm = np.where(df["cp"] == "C", df["strike"] >= F_approx,
                       df["strike"] <= F_approx)
        cand = df[(df["dte"].between(14, 200))
                  & (df["strike"] / S).between(0.88, 1.12)
                  & otm
                  & (df["volume"] > 300)].index.to_numpy()
        if len(cand):
            pick = rng.choice(cand, size=min(n_mispriced, len(cand)), replace=False)
            for i in pick:
                # decalage de 12 a 28 % de vol relative, soit ~2 a 4 points
                # de vol : assez pour survivre a la fourchette, pas assez
                # pour etre visible a l'oeil nu dans la chaine.
                shock = rng.uniform(0.12, 0.28) * rng.choice([-1.0, 1.0])
                sig0 = df.at[i, "iv_provider"]
                sig1 = max(0.02, sig0 * (1.0 + shock))
                T = df.at[i, "dte"] / 365.0
                new = core.bs_price(S, float(df.at[i, "strike"]), T, r, q, sig1,
                                    "call" if df.at[i, "cp"] == "C" else "put")
                # les lignes mal cotees restent des lignes liquides :
                # on garde une fourchette resserree
                half = (df.at[i, "ask"] - df.at[i, "bid"]) / 2.0 * 0.6
                df.at[i, "bid"] = max(0.0, new - half)
                df.at[i, "ask"] = new + half
                df.at[i, "last"] = new
                mispriced.append(dict(
                    strike=float(df.at[i, "strike"]), cp=df.at[i, "cp"],
                    dte=float(df.at[i, "dte"]),
                    iv_fair=float(sig0), iv_quoted=float(sig1),
                    direction="sous-valorise" if shock < 0 else "sur-valorise"))

    cs = normalize(df, spot=S, quote_date=qd, index_code=spec.code,
                   currency=spec.currency, source="synthetique",
                   meta={"r_used": r, "q_used": q,
                         "atm_vol_ref": ref["atm_vol"],
                         "n_mispriced_injected": len(mispriced),
                         "mispriced_truth": mispriced,
                         "warning": "Donnees simulees : a ne pas utiliser pour trader."})
    return cs


def _strike_step(spot: float) -> float:
    """Pas de strike typique en fonction du niveau de l'indice."""
    if spot >= 20000:
        return 250.0
    if spot >= 5000:
        return 50.0
    if spot >= 1500:
        return 25.0
    if spot >= 500:
        return 5.0
    if spot >= 100:
        return 2.5
    return 1.0


def to_optionsdx_csv(cs: ChainSet, path: str) -> str:
    """Reecrit une chaine au format large OptionsDX (utile pour tester le parseur)."""
    d = cs.data
    keys = ["expiry", "strike"]
    cols = ["bid", "ask", "last", "volume", "open_interest", "iv_provider"]
    calls = d[d["cp"] == "C"][keys + cols].rename(columns={c: "C_" + c for c in cols})
    puts = d[d["cp"] == "P"][keys + cols].rename(columns={c: "P_" + c for c in cols})
    out = calls.merge(puts, on=keys, how="outer").sort_values(keys)

    qd = pd.Timestamp(cs.quote_date)
    res = pd.DataFrame(index=range(len(out)))
    res["[QUOTE_UNIXTIME]"] = int(qd.timestamp())
    res["[QUOTE_READTIME]"] = qd.strftime("%Y-%m-%d 16:00")
    res["[QUOTE_DATE]"] = qd.strftime("%Y-%m-%d")
    res["[QUOTE_TIME_HOURS]"] = 16.0
    res["[UNDERLYING_LAST]"] = cs.spot
    exp = pd.to_datetime(out["expiry"]).reset_index(drop=True)
    res["[EXPIRE_DATE]"] = exp.dt.strftime("%Y-%m-%d")
    res["[EXPIRE_UNIX]"] = exp.astype("int64") // 10 ** 9
    res["[DTE]"] = (exp - qd).dt.days
    for pref in ("C", "P"):
        for tag, key in (("BID", "bid"), ("ASK", "ask"), ("LAST", "last"),
                         ("VOLUME", "volume"), ("IV", "iv_provider")):
            res[f"[{pref}_{tag}]"] = out[f"{pref}_{key}"].to_numpy()
        oi = pd.to_numeric(out[f"{pref}_open_interest"], errors="coerce").fillna(0)
        res[f"[{pref}_SIZE]"] = oi.astype(int).astype(str).to_numpy() + " x 0"
        for gk in ("DELTA", "GAMMA", "VEGA", "THETA", "RHO"):
            res[f"[{pref}_{gk}]"] = np.nan
    res["[STRIKE]"] = out["strike"].to_numpy()
    res["[STRIKE_DISTANCE]"] = np.abs(out["strike"].to_numpy() - cs.spot)
    res["[STRIKE_DISTANCE_PCT]"] = np.abs(out["strike"].to_numpy() / cs.spot - 1.0)
    res.to_csv(path, index=False)
    return path
