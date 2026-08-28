"""
Valorisation d'une chaine complete par tous les modeles, et comparaison au marche.

Un point de methode important
-----------------------------
Comparer un prix de modele au MID du marche donne une jolie colonne mais un
mauvais signal : on n'execute jamais au mid. Ici, chaque modele produit un
prix theorique, et la decision se prend contre le prix REELLEMENT executable
(l'ask si on achete, le bid si on vend). C'est ce qui distingue un ecart
exploitable d'un ecart qui n'est que la largeur de la fourchette.

Modeles evalues
---------------
* ``bs_flat``    Black-Scholes a vol ATM constante -> montre l'effet du smile
* ``bs_svi``     Black-Scholes a la vol lissee SVI -> "juste valeur de marche"
* ``sabr``       SABR calibre par maturite
* ``heston``     Heston calibre sur toute la surface (semi-analytique)
* ``localvol``   Vol locale de Dupire, Monte Carlo par echelle de strikes
* ``binomial``   Arbre (americain si le contrat l'est)
* ``mc``         Monte Carlo GBM a la vol implicite du point
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..engine import core
from ..data.indices import get_index

ALL_MODELS = ["bs_flat", "bs_svi", "sabr", "heston", "localvol", "binomial", "mc"]


def _iv_from_price(F, K, T, df, px, is_call):
    return np.asarray(core.implied_vol_vec(
        np.asarray(F, float), np.asarray(K, float), np.asarray(T, float),
        np.asarray(df, float), np.asarray(px, float),
        np.asarray(is_call, np.int32)), float)


def _call_to_put(call_px, F, K, df):
    """Parite call-put : P = C - df (F - K)."""
    return call_px - df * (np.asarray(F, float) - np.asarray(K, float))


def compute(iv_table: pd.DataFrame, spot: float, index_code: str,
            svi_surface=None, sabr_surface=None, heston_fit=None,
            lv_surface=None, models: Optional[List[str]] = None,
            atm_vol: Optional[float] = None,
            binomial_steps: int = 401, mc_paths: int = 120000,
            lv_paths: int = 80000, lv_steps_per_year: int = 160,
            progress: Optional[callable] = None) -> pd.DataFrame:
    """Ajoute une colonne de prix par modele + les ecarts au marche."""
    models = models or ["bs_svi", "sabr", "heston", "localvol"]
    spec = get_index(index_code)
    d = iv_table.copy()
    d = d[d["forward"].notna() & (d["T"] > 0)].copy()
    if not len(d):
        return d

    is_call = d["is_call"].to_numpy(np.int32)
    K = d["strike"].to_numpy(float)
    T = d["T"].to_numpy(float)
    F = d["forward"].to_numpy(float)
    DF = d["df"].to_numpy(float)
    R = d["r_implied"].to_numpy(float)
    Q = d["q_implied"].to_numpy(float)
    timings: Dict[str, float] = {}

    # ---------------------------------------------------------- bs_flat
    if "bs_flat" in models:
        t0 = time.time()
        v = float(atm_vol if atm_vol else np.nanmedian(d["iv"]))
        d["px_bs_flat"] = np.asarray(core.bs_price_vec(
            spot, K, T, R, Q, np.full_like(K, v), is_call), float)
        d["iv_bs_flat"] = v
        timings["bs_flat"] = time.time() - t0

    # ---------------------------------------------------------- bs_svi
    if "bs_svi" in models and svi_surface is not None and len(svi_surface):
        t0 = time.time()
        sig = np.empty_like(K)
        for i, (kk, tt) in enumerate(zip(d["k"].to_numpy(float), T)):
            sig[i] = float(svi_surface.iv(np.array([kk]), float(tt))[0])
        d["iv_svi"] = sig
        d["px_bs_svi"] = np.asarray(core.bs_price_vec(
            spot, K, T, R, Q, sig, is_call), float)
        timings["bs_svi"] = time.time() - t0

    # ---------------------------------------------------------- sabr
    if "sabr" in models and sabr_surface is not None and len(sabr_surface):
        t0 = time.time()
        sig = np.empty_like(K)
        for i, (kk, tt) in enumerate(zip(d["k"].to_numpy(float), T)):
            sig[i] = float(sabr_surface.iv(np.array([kk]), float(tt))[0])
        sig = np.where(np.isfinite(sig) & (sig > 0), sig, np.nan)
        d["iv_sabr"] = sig
        ok = np.isfinite(sig)
        px = np.full_like(K, np.nan)
        if ok.any():
            px[ok] = np.asarray(core.bs_price_vec(
                spot, K[ok], T[ok], R[ok], Q[ok], sig[ok], is_call[ok]), float)
        d["px_sabr"] = px
        timings["sabr"] = time.time() - t0

    # ---------------------------------------------------------- heston
    if "heston" in models and heston_fit is not None:
        t0 = time.time()
        px = np.full_like(K, np.nan)
        for T_val, idx in d.groupby("T").groups.items():
            pos = d.index.get_indexer(idx)
            Ks = K[pos]
            ri, qi = float(R[pos][0]), float(Q[pos][0])
            calls = np.asarray(core.heston_call_ladder(
                spot, float(T_val), ri, qi, heston_fit.v0, heston_fit.kappa,
                heston_fit.theta, heston_fit.xi, heston_fit.rho,
                list(map(float, Ks))), float)
            puts = _call_to_put(calls, F[pos], Ks, DF[pos])
            px[pos] = np.where(is_call[pos] == 1, calls, puts)
        d["px_heston"] = px
        d["iv_heston"] = _iv_from_price(F, K, T, DF, px, is_call)
        timings["heston"] = time.time() - t0

    # ---------------------------------------------------------- vol locale
    if "localvol" in models and lv_surface is not None:
        t0 = time.time()
        ts, xs, vals = lv_surface.as_core_grid()
        px = np.full_like(K, np.nan)
        se = np.full_like(K, np.nan)
        t_max_grid = float(ts[-1])
        for j, (T_val, idx) in enumerate(d.groupby("T").groups.items()):
            if progress:
                progress(f"vol locale : maturite {j + 1}", None)
            pos = d.index.get_indexer(idx)
            if float(T_val) > t_max_grid * 1.02:
                continue                     # hors du domaine calibre
            Ks = np.unique(K[pos])
            n_steps = max(24, int(lv_steps_per_year * float(T_val)))
            res = core.mc_localvol_ladder(
                ts, xs, vals, spot, list(map(float, Ks)), float(T_val),
                float(R[pos][0]), float(Q[pos][0]), lv_paths, n_steps, 12345)
            calls = dict(zip(Ks, np.asarray(res["price"], float)))
            errs = dict(zip(Ks, np.asarray(res["std_err"], float)))
            c = np.array([calls[k] for k in K[pos]])
            e = np.array([errs[k] for k in K[pos]])
            p = _call_to_put(c, F[pos], K[pos], DF[pos])
            px[pos] = np.where(is_call[pos] == 1, c, p)
            se[pos] = e
        d["px_localvol"] = px
        d["se_localvol"] = se
        d["iv_localvol"] = _iv_from_price(F, K, T, DF, px, is_call)
        timings["localvol"] = time.time() - t0

    # ---------------------------------------------------------- binomial
    if "binomial" in models:
        t0 = time.time()
        ex = "american" if spec.exercise == "american" else "european"
        base_iv = d["iv_svi"] if "iv_svi" in d.columns else d["iv"]
        sig = base_iv.to_numpy(float)
        px = np.full_like(K, np.nan)
        for i in range(len(K)):
            if not np.isfinite(sig[i]) or sig[i] <= 0:
                continue
            px[i] = core.binomial_price(
                spot, float(K[i]), float(T[i]), float(R[i]), float(Q[i]),
                float(sig[i]), binomial_steps,
                "call" if is_call[i] else "put", ex, "lr")
        d["px_binomial"] = px
        d["binomial_exercise"] = ex
        # prime d'exercice anticipe : ce que vaut le droit d'exercer avant terme
        if ex == "american" and "px_bs_svi" in d.columns:
            d["early_exercise_premium"] = d["px_binomial"] - d["px_bs_svi"]
        timings["binomial"] = time.time() - t0

    # ---------------------------------------------------------- MC GBM
    if "mc" in models:
        t0 = time.time()
        base_iv = d["iv_svi"] if "iv_svi" in d.columns else d["iv"]
        px = np.full_like(K, np.nan)
        se = np.full_like(K, np.nan)
        for T_val, idx in d.groupby("T").groups.items():
            pos = d.index.get_indexer(idx)
            v = float(np.nanmedian(base_iv.to_numpy(float)[pos]))
            if not np.isfinite(v) or v <= 0:
                continue
            Ks = np.unique(K[pos])
            res = core.mc_gbm_ladder(spot, list(map(float, Ks)), float(T_val),
                                     float(R[pos][0]), float(Q[pos][0]), v,
                                     mc_paths, 777)
            calls = dict(zip(Ks, np.asarray(res["price"], float)))
            errs = dict(zip(Ks, np.asarray(res["std_err"], float)))
            c = np.array([calls[k] for k in K[pos]])
            p = _call_to_put(c, F[pos], K[pos], DF[pos])
            px[pos] = np.where(is_call[pos] == 1, c, p)
            se[pos] = np.array([errs[k] for k in K[pos]])
        d["px_mc"] = px
        d["se_mc"] = se
        timings["mc"] = time.time() - t0

    # ------------------------------------------------------------------
    # Ecarts au marche, en points d'indice ET en points de volatilite.
    # ------------------------------------------------------------------
    for m in models:
        col = f"px_{m}"
        if col not in d.columns:
            continue
        d[f"edge_{m}"] = d[col] - d["mid"]
        d[f"edge_pct_{m}"] = np.where(d["mid"] > 0, d[f"edge_{m}"] / d["mid"], np.nan)
        ivc = f"iv_{m}"
        if ivc not in d.columns:
            d[ivc] = _iv_from_price(F, K, T, DF, d[col].to_numpy(float), is_call)
        d[f"edge_vol_{m}"] = d[ivc] - d["iv"]
        # valeur d'un contrat, dans la devise de l'indice
        d[f"edge_ccy_{m}"] = d[f"edge_{m}"] * spec.multiplier

    # dispersion inter-modeles : mesure de la confiance qu'on peut accorder
    px_cols = [f"px_{m}" for m in models if f"px_{m}" in d.columns]
    if len(px_cols) >= 2:
        d["model_mean"] = d[px_cols].mean(axis=1)
        d["model_std"] = d[px_cols].std(axis=1)
        d["model_dispersion_pct"] = np.where(d["model_mean"] > 0,
                                             d["model_std"] / d["model_mean"], np.nan)
    d.attrs["timings"] = timings
    d.attrs["models"] = models
    return d


def single_option(S: float, K: float, T: float, r: float, q: float,
                  sigma: float, cp: str = "call", index_code: str = "SPX",
                  exercise: Optional[str] = None,
                  n_steps_tree: int = 1001, mc_paths: int = 400000,
                  heston: Optional[dict] = None,
                  lv_surface=None) -> dict:
    """Fiche complete d'une option : tous les modeles, toutes les grecques.

    Utilise par l'onglet Pricer. Les montants sont en points d'indice ; la
    valeur en devise s'obtient en multipliant par le multiplicateur du contrat.
    """
    spec = get_index(index_code)
    ex = exercise or spec.exercise
    out: Dict[str, dict] = {}

    g = dict(core.bs_greeks(S, K, T, r, q, sigma, cp))
    out["black_scholes"] = {**g, "note": "formule fermee, exercice europeen"}

    for meth, label in (("crr", "CRR"), ("jr", "Jarrow-Rudd"), ("tian", "Tian"),
                        ("lr", "Leisen-Reimer"), ("trinomial", "Trinomial")):
        n = n_steps_tree if meth != "trinomial" else max(201, n_steps_tree // 3)
        tg = dict(core.tree_greeks(S, K, T, r, q, sigma, min(n, 601), cp, ex, meth))
        out[f"arbre_{meth}"] = {**tg, "note": f"{label}, {min(n, 601)} pas, {ex}"}

    if ex == "american":
        out["arbre_richardson"] = {
            "price": core.binomial_richardson(S, K, T, r, q, sigma,
                                              n_steps_tree, cp, ex, "lr"),
            "note": "Leisen-Reimer + extrapolation de Richardson"}
        out["bjerksund_stensland"] = {
            "price": core.american_bs2002(S, K, T, r, q, sigma, cp),
            "note": "approximation analytique (2002)"}
        lsm = dict(core.mc_american_lsm(S, K, T, r, q, sigma, cp,
                                        min(mc_paths, 150000), 60, 42))
        out["monte_carlo_lsm"] = {**lsm, "note": "Longstaff-Schwartz (borne basse)"}

    mc = dict(core.mc_gbm(S, K, T, r, q, sigma, cp, mc_paths, 42, True, True, True))
    out["monte_carlo"] = {**mc, "note": "GBM, antithetique + variable de controle + stratification"}

    pdev = dict(core.pde_price(S, K, T, r, q, sigma, cp, ex, 600, 600))
    out["edp_crank_nicolson"] = {**pdev, "note": f"differences finies, {ex}"}

    if heston:
        hp = dict(core.heston_greeks(S, K, T, r, q, heston["v0"], heston["kappa"],
                                     heston["theta"], heston["xi"], heston["rho"], cp))
        hmc = dict(core.mc_heston(S, K, T, r, q, heston["v0"], heston["kappa"],
                                  heston["theta"], heston["xi"], heston["rho"],
                                  cp, 120000, max(40, int(200 * T)), 42))
        out["heston"] = {**hp, "note": "Lewis (integrale unique)"}
        out["heston_mc"] = {**hmc, "note": "schema QE d'Andersen"}

    if lv_surface is not None:
        ts, xs, vals = lv_surface.as_core_grid()
        if T <= float(ts[-1]) * 1.02:
            lvp = dict(core.pde_localvol(ts, xs, vals, S, K, T, r, q, cp, ex, 500, 500))
            out["vol_locale_edp"] = {**lvp, "note": "Dupire, Crank-Nicolson"}
            lvm = dict(core.mc_localvol(ts, xs, vals, S, K, T, r, q, cp,
                                        120000, max(40, int(160 * T)), 42))
            out["vol_locale_mc"] = {**lvm, "note": "Dupire, Monte Carlo"}

    # Les estimateurs Monte Carlo par trajectoires ne calculent pas de
    # sensibilites : afficher 0 laisserait croire a un delta nul.
    for name in ("heston_mc", "vol_locale_mc", "monte_carlo_lsm"):
        if name in out:
            for g in ("delta", "gamma", "vega", "theta", "rho", "epsilon"):
                out[name].pop(g, None)

    for v in out.values():
        v["contract_value"] = float(v.get("price", np.nan)) * spec.multiplier
    return {"models": out, "currency": spec.currency, "multiplier": spec.multiplier,
            "exercise": ex, "index": spec.code}


def convergence_study(S, K, T, r, q, sigma, cp="call", exercise="european",
                      max_steps: int = 800) -> pd.DataFrame:
    """Convergence des arbres et du Monte Carlo vers la reference."""
    ref = (core.bs_price(S, K, T, r, q, sigma, cp) if exercise == "european"
           else core.pde_price(S, K, T, r, q, sigma, cp, exercise, 2000, 2000)["price"])
    ns = [n for n in [5, 10, 20, 40, 80, 160, 320, 640, 1280] if n <= max_steps * 2]
    rows = []
    for meth in ("crr", "jr", "tian", "lr"):
        px = core.binomial_convergence(S, K, T, r, q, sigma, ns, cp, exercise, meth)
        for n, p in zip(ns, px):
            rows.append(dict(methode=meth.upper(), n=n, prix=float(p),
                             erreur=float(p) - ref))
    for n_paths in [1000, 5000, 20000, 80000, 320000, 1280000]:
        m = core.mc_gbm(S, K, T, r, q, sigma, cp, n_paths, 42, True, True, False)
        rows.append(dict(methode="Monte Carlo", n=n_paths, prix=float(m["price"]),
                         erreur=float(m["price"]) - ref,
                         ci_low=float(m["ci_low"]), ci_high=float(m["ci_high"])))
    df = pd.DataFrame(rows)
    df.attrs["reference"] = ref
    return df
