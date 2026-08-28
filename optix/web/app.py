"""
Dashboard OptiX (Flask).

Lancement :
    python -m optix.web.app
    ou
    python run.py

Architecture : le serveur ne rend qu'une page ; tout le reste passe par une
API JSON. Les calculs lourds (calibrations) tournent dans un thread de fond
et la page interroge /api/job/<id> pour afficher l'avancement.
"""
from __future__ import annotations

import io
import json
import os
import threading
import traceback
import uuid
from datetime import datetime
from typing import Any, Dict

import numpy as np
import pandas as pd
from flask import (Flask, jsonify, render_template, request, send_file,
                   Response)

from ..pipeline import Analysis, RunSettings
from ..data.indices import list_indices, get_index, DEFAULT_RATES
from ..data.loaders import data_status, OPTIONSDX_DIR
from ..data import optionsdx as odx
from ..analytics import signals as sig_mod, valuation
from ..engine import core, backend_info

app = Flask(__name__, template_folder="templates", static_folder="static")
app.json.sort_keys = False

JOBS: Dict[str, dict] = {}
_JOB_LOCK = threading.Lock()


# --------------------------------------------------------------------------
#  Utilitaires
# --------------------------------------------------------------------------
def clean(obj: Any):
    """Rend une structure serialisable en JSON (NaN -> None, numpy -> python)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not np.isfinite(f) else f
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return pd.Timestamp(obj).strftime("%Y-%m-%d")
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if obj is pd.NaT or (isinstance(obj, float) and np.isnan(obj)):
        return None
    return obj


def frame_to_records(df: pd.DataFrame, limit: int = 5000) -> list:
    if df is None or not len(df):
        return []
    d = df.head(limit).copy()
    for c in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[c]):
            d[c] = d[c].dt.strftime("%Y-%m-%d")
        elif isinstance(d[c].dtype, pd.CategoricalDtype):
            d[c] = d[c].astype(str)
    return clean(d.replace({np.nan: None}).to_dict(orient="records"))


def settings_from_request(src: dict) -> RunSettings:
    st = RunSettings()
    for k in st.__dict__:
        if k in src and src[k] is not None:
            cur = getattr(st, k)
            v = src[k]
            try:
                if isinstance(cur, bool):
                    v = str(v).lower() in ("1", "true", "yes", "on")
                elif isinstance(cur, int) and not isinstance(cur, bool):
                    v = int(v)
                elif isinstance(cur, float):
                    v = float(v)
                setattr(st, k, v)
            except (TypeError, ValueError):
                pass
    return st


def get_analysis(args) -> Analysis:
    idx = args.get("index", "SPX")
    source = args.get("source", "auto")
    qd = args.get("quote_date") or None
    st = settings_from_request(args if isinstance(args, dict) else args.to_dict())
    kw = {}
    if args.get("path"):
        kw["path"] = args.get("path")
    a = Analysis.get(idx, source, qd, st, **kw)
    if not a.ready:
        a.run()
    return a


# --------------------------------------------------------------------------
#  Pages
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html",
                           indices=list_indices(),
                           backend=backend_info(),
                           rates=DEFAULT_RATES)


# --------------------------------------------------------------------------
#  Etat general
# --------------------------------------------------------------------------
@app.get("/api/indices")
def api_indices():
    return jsonify(clean(list_indices()))


@app.get("/api/status")
def api_status():
    return jsonify(clean({
        "backend": backend_info(),
        "data": data_status(),
        "jobs": {k: {kk: vv for kk, vv in v.items() if kk != "analysis"}
                 for k, v in JOBS.items()},
        "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }))


# --------------------------------------------------------------------------
#  Lancement d'une analyse en tache de fond
# --------------------------------------------------------------------------
@app.post("/api/analyze")
def api_analyze():
    body = request.get_json(force=True, silent=True) or {}
    idx = body.get("index", "SPX")
    source = body.get("source", "auto")
    qd = body.get("quote_date") or None
    st = settings_from_request(body)
    force = bool(body.get("force"))
    kw = {}
    if body.get("path"):
        kw["path"] = body["path"]

    job_id = uuid.uuid4().hex[:10]
    a = Analysis.get(idx, source, qd, st, force=force, **kw)
    with _JOB_LOCK:
        JOBS[job_id] = {"state": "running", "index": get_index(idx).code,
                        "progress": "demarrage", "started": datetime.now().isoformat()}

    def worker():
        try:
            a.run(force=force)
            with _JOB_LOCK:
                JOBS[job_id].update(state="done" if a.ready else "error",
                                    progress=a.progress_msg,
                                    timings=a.timings, errors=a.errors)
        except Exception as exc:
            traceback.print_exc()
            with _JOB_LOCK:
                JOBS[job_id].update(state="error", progress=str(exc))

    def poll():
        while True:
            with _JOB_LOCK:
                j = JOBS.get(job_id)
                if not j or j["state"] != "running":
                    return
                j["progress"] = a.progress_msg
            threading.Event().wait(0.3)

    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=poll, daemon=True).start()
    return jsonify({"job": job_id, "index": get_index(idx).code})


@app.get("/api/job/<job_id>")
def api_job(job_id):
    with _JOB_LOCK:
        j = JOBS.get(job_id)
    if not j:
        return jsonify({"error": "job inconnu"}), 404
    return jsonify(clean(j))


@app.get("/api/summary")
def api_summary():
    a = get_analysis(request.args)
    return jsonify(clean(a.status()))


# --------------------------------------------------------------------------
#  Onglet Marche
# --------------------------------------------------------------------------
@app.get("/api/chain")
def api_chain():
    a = get_analysis(request.args)
    d = a.valued if a.valued is not None else a.iv_table
    exp = request.args.get("expiry")
    if exp:
        d = d[d["expiry"] == pd.Timestamp(exp)]
    cp = request.args.get("cp")
    if cp in ("C", "P"):
        d = d[d["cp"] == cp]
    if request.args.get("otm_only") == "1" and "is_otm" in d.columns:
        d = d[d["is_otm"]]
    cols = [c for c in [
        "expiry", "dte", "strike", "cp", "moneyness", "bid", "ask", "mid",
        "spread", "spread_pct", "last", "volume", "open_interest",
        "iv", "iv_bid", "iv_ask", "iv_spread", "iv_provider",
        "delta", "gamma", "vega", "theta", "rho",
        "forward", "df", "r_implied", "q_implied", "k", "is_otm",
        "px_bs_flat", "px_bs_svi", "px_sabr", "px_heston", "px_localvol",
        "px_binomial", "px_mc",
        "edge_bs_svi", "edge_vol_bs_svi", "edge_heston", "edge_vol_heston",
        "edge_localvol", "edge_vol_localvol", "edge_sabr", "edge_vol_sabr",
        "model_dispersion_pct"] if c in d.columns]
    return jsonify({
        "rows": frame_to_records(d[cols].sort_values(["expiry", "strike", "cp"])),
        "expiries": [pd.Timestamp(e).strftime("%Y-%m-%d") for e in a.chain.expiries],
        "spot": float(a.chain.spot),
        "currency": a.spec.currency,
        "multiplier": a.spec.multiplier,
        "tick_size": a.spec.tick_size,
    })


@app.get("/api/maturities")
def api_maturities():
    a = get_analysis(request.args)
    fw = a.forwards.copy()
    mt = a.chain.maturities()
    m = fw.merge(mt[["expiry", "n_options", "n_strikes", "volume", "open_interest"]],
                 on="expiry", how="left")
    if a.term is not None and len(a.term):
        m = m.merge(a.term[["expiry", "atm_iv", "skew", "convexity", "n_points"]],
                    on="expiry", how="left")
    return jsonify({"rows": frame_to_records(m), "spot": float(a.chain.spot),
                    "currency": a.spec.currency})


@app.get("/api/term")
def api_term():
    a = get_analysis(request.args)
    out = {"market": frame_to_records(a.term) if a.term is not None else []}
    # structure par terme des modeles a la monnaie
    Ts = np.array(sorted(a.surface["T"].unique()))
    if a.svi is not None and len(a.svi):
        out["svi"] = [{"T": float(t), "atm_iv": float(a.svi.iv(np.array([0.0]), float(t))[0])}
                      for t in Ts]
    if a.sabr is not None and len(a.sabr):
        out["sabr"] = [{"T": float(t), "atm_iv": float(a.sabr.iv(np.array([0.0]), float(t))[0])}
                       for t in Ts]
    if a.heston is not None:
        rows = []
        for t in Ts:
            F = a.chain.spot * np.exp((a.r - a.q) * float(t))
            v = a.heston.iv_slice(a.chain.spot, float(t), a.r, a.q, [F])[0]
            rows.append({"T": float(t), "atm_iv": float(v)})
        out["heston"] = rows
    return jsonify(clean(out))


# --------------------------------------------------------------------------
#  Onglet Surfaces
# --------------------------------------------------------------------------
@app.get("/api/surface")
def api_surface():
    a = get_analysis(request.args)
    model = request.args.get("model", "marche")
    n_t = int(request.args.get("n_t", 34))
    n_k = int(request.args.get("n_k", 61))
    t_max = request.args.get("t_max")
    return jsonify(clean(a.surface_grid(model, n_t=n_t, n_k=n_k,
                                        t_max=float(t_max) if t_max else None)))


@app.get("/api/surface_points")
def api_surface_points():
    a = get_analysis(request.args)
    ks = request.args.get("k_span")
    tm = request.args.get("t_max")
    return jsonify(clean(a.surface_points(float(ks) if ks else None,
                                          float(tm) if tm else None)))


@app.get("/api/smile")
def api_smile():
    """Smile d'une maturite : marche + tous les modeles calibres."""
    a = get_analysis(request.args)
    exp = request.args.get("expiry")
    s = a.surface
    if exp:
        s = s[s["expiry"] == pd.Timestamp(exp)]
    else:
        target = s["T"].unique()
        s = s[s["T"] == sorted(target)[min(3, len(target) - 1)]]
    if not len(s):
        return jsonify({"error": "maturite introuvable"})
    T = float(s["T"].iloc[0])
    F = float(s["forward"].iloc[0])
    ks = np.linspace(float(s["k"].min()) * 1.05, float(s["k"].max()) * 1.05, 140)
    out = {
        "expiry": pd.Timestamp(s["expiry"].iloc[0]).strftime("%Y-%m-%d"),
        "T": T, "dte": float(s["dte"].iloc[0]), "forward": F,
        "spot": float(a.chain.spot), "currency": a.spec.currency,
        "k_grid": [float(x) for x in ks],
        "strike_grid": [float(F * np.exp(x)) for x in ks],
        "market_points": [{
            "k": float(r.k), "strike": float(r.strike), "iv": float(r.iv) * 100,
            "iv_bid": None if not np.isfinite(r.iv_bid) else float(r.iv_bid) * 100,
            "iv_ask": None if not np.isfinite(r.iv_ask) else float(r.iv_ask) * 100,
            "cp": r.cp, "volume": float(r.volume or 0),
        } for r in s.itertuples()],
    }
    if a.svi is not None and len(a.svi):
        out["svi"] = [float(v) * 100 for v in a.svi.iv(ks, T)]
        sl = min(a.svi.slices, key=lambda x: abs(x.T - T))
        out["svi_params"] = sl.to_dict()
        out["svi_density"] = [float(v) for v in sl.density(ks)]
    if a.sabr is not None and len(a.sabr):
        out["sabr"] = [None if not np.isfinite(v) else float(v) * 100
                       for v in a.sabr.iv(ks, T)]
        sl = min(a.sabr.slices, key=lambda x: abs(x.T - T))
        out["sabr_params"] = sl.to_dict()
    if a.heston is not None:
        Ks = F * np.exp(ks)
        out["heston"] = [None if not np.isfinite(v) else float(v) * 100
                         for v in a.heston.iv_slice(a.chain.spot, T, a.r, a.q, Ks)]
    if a.localvol is not None:
        out["localvol"] = [float(a.localvol.at(T, a.chain.spot * np.exp(x + (a.r - a.q) * T))) * 100
                           for x in ks]
    return jsonify(clean(out))


# --------------------------------------------------------------------------
#  Onglet Signaux
# --------------------------------------------------------------------------
@app.post("/api/signals")
def api_signals():
    body = request.get_json(force=True, silent=True) or {}
    a = get_analysis(body)
    cfg = sig_mod.SignalConfig()
    for k in cfg.__dict__:
        if k in body and body[k] is not None:
            cur = getattr(cfg, k)
            v = body[k]
            try:
                if isinstance(cur, bool):
                    v = str(v).lower() in ("1", "true", "yes", "on")
                elif isinstance(cur, list):
                    v = list(v)
                elif isinstance(cur, int) and not isinstance(cur, bool):
                    v = int(v)
                elif isinstance(cur, float):
                    v = float(v)
                setattr(cfg, k, v)
            except (TypeError, ValueError):
                pass
    sig = a.signals(cfg)
    return jsonify(clean({
        "rows": frame_to_records(sig, 500),
        "summary": sig_mod.summarize(sig, a.index_code),
        "config": cfg.to_dict(),
        "spot": float(a.chain.spot),
        "currency": a.spec.currency,
        "multiplier": a.spec.multiplier,
        "available_models": [m for m in valuation.ALL_MODELS
                             if f"px_{m}" in (a.valued.columns if a.valued is not None else [])],
        "model_labels": sig_mod.LABELS,
    }))


@app.get("/api/arbitrage")
def api_arbitrage():
    a = get_analysis(request.args)
    arb = a.arbitrage(
        min_gain_ticks=float(request.args.get("min_gain_ticks", 2.0)),
        min_volume=float(request.args.get("min_volume", 10.0)))
    return jsonify(clean({
        "rows": frame_to_records(arb, 300),
        "n": int(len(arb)),
        "currency": a.spec.currency,
        "by_type": (arb.groupby("type")["gain_points"]
                    .agg(["count", "sum", "max"]).reset_index()
                    .to_dict(orient="records") if len(arb) else []),
    }))


# --------------------------------------------------------------------------
#  Onglet Pricer
# --------------------------------------------------------------------------
@app.post("/api/price")
def api_price():
    b = request.get_json(force=True, silent=True) or {}
    idx = b.get("index", "SPX")
    spec = get_index(idx)
    S = float(b.get("S", 6000))
    K = float(b.get("K", 6000))
    T = float(b.get("T", 0.25))
    r = float(b.get("r", DEFAULT_RATES.get(spec.currency, 0.03)))
    q = float(b.get("q", spec.typical_div_yield))
    sigma = float(b.get("sigma", 0.18))
    cp = b.get("cp", "call")
    ex = b.get("exercise") or spec.exercise
    heston = b.get("heston")
    lv = None
    if b.get("use_calibrated"):
        try:
            a = get_analysis(b)
            lv = a.localvol
            if heston is None and a.heston is not None:
                heston = {"v0": a.heston.v0, "kappa": a.heston.kappa,
                          "theta": a.heston.theta, "xi": a.heston.xi,
                          "rho": a.heston.rho}
        except Exception:
            pass
    out = valuation.single_option(
        S, K, T, r, q, sigma, cp, idx, ex,
        n_steps_tree=int(b.get("tree_steps", 1001)),
        mc_paths=int(b.get("mc_paths", 300000)),
        heston=heston, lv_surface=lv)
    out["inputs"] = dict(S=S, K=K, T=T, r=r, q=q, sigma=sigma, cp=cp,
                         exercise=ex, index=spec.code,
                         forward=S * np.exp((r - q) * T),
                         dte=T * 365.0)
    return jsonify(clean(out))


@app.post("/api/convergence")
def api_convergence():
    b = request.get_json(force=True, silent=True) or {}
    df = valuation.convergence_study(
        float(b.get("S", 6000)), float(b.get("K", 6000)), float(b.get("T", 0.25)),
        float(b.get("r", 0.04)), float(b.get("q", 0.015)),
        float(b.get("sigma", 0.18)), b.get("cp", "call"),
        b.get("exercise", "european"), int(b.get("max_steps", 800)))
    return jsonify(clean({"rows": frame_to_records(df),
                          "reference": float(df.attrs["reference"])}))


@app.post("/api/greeks_profile")
def api_greeks_profile():
    """Profil des grecques en fonction du spot (et du temps)."""
    b = request.get_json(force=True, silent=True) or {}
    S0 = float(b.get("S", 6000)); K = float(b.get("K", 6000))
    T = float(b.get("T", 0.25)); r = float(b.get("r", 0.04))
    q = float(b.get("q", 0.015)); sigma = float(b.get("sigma", 0.18))
    cp = b.get("cp", "call")
    span = float(b.get("span", 0.25))
    n = int(b.get("n", 121))
    Ss = np.linspace(S0 * (1 - span), S0 * (1 + span), n)
    rows = []
    for S in Ss:
        g = dict(core.bs_greeks(float(S), K, T, r, q, sigma, cp))
        g["S"] = float(S)
        g["moneyness"] = float(S / K)
        rows.append(g)
    # profil dans le temps a spot constant
    Tgrid = np.linspace(max(T, 1 / 365), 1 / 365, 60)
    decay = []
    for t in Tgrid:
        g = dict(core.bs_greeks(S0, K, float(t), r, q, sigma, cp))
        g["T"] = float(t); g["dte"] = float(t * 365)
        decay.append(g)
    return jsonify(clean({"spot_profile": rows, "time_decay": decay}))


@app.post("/api/scenario")
def api_scenario():
    """Matrice de P&L d'une position : spot x volatilite (et temps)."""
    b = request.get_json(force=True, silent=True) or {}
    spec = get_index(b.get("index", "SPX"))
    legs = b.get("legs") or []
    if not legs:
        return jsonify({"error": "aucune jambe"})
    S0 = float(b.get("S", 6000))
    spot_span = float(b.get("spot_span", 0.12))
    vol_span = float(b.get("vol_span", 0.30))
    n_s = int(b.get("n_s", 41)); n_v = int(b.get("n_v", 21))
    days = float(b.get("days_forward", 0))

    Ss = np.linspace(S0 * (1 - spot_span), S0 * (1 + spot_span), n_s)
    vmults = np.linspace(1 - vol_span, 1 + vol_span, n_v)

    def value(S, vm, dt_days):
        tot = 0.0
        for lg in legs:
            T = max(float(lg["T"]) - dt_days / 365.0, 1e-5)
            px = core.bs_price(float(S), float(lg["K"]), T, float(lg.get("r", 0.04)),
                               float(lg.get("q", 0.015)),
                               max(float(lg["sigma"]) * vm, 1e-4),
                               lg.get("cp", "call"))
            tot += float(lg.get("qty", 1)) * px * spec.multiplier
        return tot

    entry = value(S0, 1.0, 0.0)
    cost = sum(float(lg.get("qty", 1)) * float(lg.get("entry_price", 0))
               * spec.multiplier for lg in legs)
    base = cost if cost else entry
    z = [[value(S, vm, days) - base for S in Ss] for vm in vmults]
    # payoff a l'echeance
    payoff = []
    for S in Ss:
        tot = 0.0
        for lg in legs:
            intr = max((S - float(lg["K"])) if lg.get("cp", "call") == "call"
                       else (float(lg["K"]) - S), 0.0)
            tot += float(lg.get("qty", 1)) * intr * spec.multiplier
        payoff.append(tot - base)
    return jsonify(clean({
        "S": [float(x) for x in Ss],
        "vol_mult": [float(x) for x in vmults],
        "pnl": z, "payoff": payoff,
        "entry_value": entry, "cost_basis": base,
        "currency": spec.currency, "multiplier": spec.multiplier,
        "spot": S0, "days_forward": days,
    }))


@app.post("/api/exotic")
def api_exotic():
    b = request.get_json(force=True, silent=True) or {}
    res = dict(core.mc_exotic(
        float(b.get("S", 6000)), float(b.get("K", 6000)), float(b.get("T", 0.5)),
        float(b.get("r", 0.04)), float(b.get("q", 0.015)),
        float(b.get("sigma", 0.18)), b.get("cp", "call"),
        b.get("kind", "asian_arithmetic"), float(b.get("barrier", 0)),
        int(b.get("n_paths", 200000)), int(b.get("n_steps", 120)), 42))
    return jsonify(clean(res))


# --------------------------------------------------------------------------
#  Onglet Donnees
# --------------------------------------------------------------------------
@app.get("/api/data/status")
def api_data_status():
    return jsonify(clean(data_status()))


@app.post("/api/data/optionsdx/list")
def api_odx_list():
    b = request.get_json(force=True, silent=True) or {}
    try:
        cli = odx.OptionsDXClient(b.get("username"), b.get("password"))
        cli.login()
        return jsonify(clean({"ok": True, "files": cli.list_downloads()}))
    except Exception as exc:
        return jsonify({"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}), 200


@app.post("/api/data/optionsdx/download")
def api_odx_download():
    b = request.get_json(force=True, silent=True) or {}
    try:
        cli = odx.OptionsDXClient(b.get("username"), b.get("password"))
        cli.login()
        paths = cli.download_all(OPTIONSDX_DIR, contains=b.get("contains"),
                                 limit=int(b.get("limit", 5)))
        Analysis.clear_cache()
        return jsonify(clean({"ok": True, "downloaded": paths,
                              "status": data_status()}))
    except Exception as exc:
        return jsonify({"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}), 200


@app.post("/api/data/refresh")
def api_data_refresh():
    Analysis.clear_cache()
    return jsonify(clean({"ok": True, "status": data_status()}))


@app.post("/api/data/upload")
def api_upload():
    f = request.files.get("file")
    if not f:
        return jsonify({"ok": False, "error": "aucun fichier"}), 400
    os.makedirs(OPTIONSDX_DIR, exist_ok=True)
    dest = os.path.join(OPTIONSDX_DIR, os.path.basename(f.filename))
    f.save(dest)
    Analysis.clear_cache()
    return jsonify(clean({"ok": True, "path": dest, "status": data_status()}))


# --------------------------------------------------------------------------
#  Exports
# --------------------------------------------------------------------------
@app.get("/api/export/<what>")
def api_export(what):
    a = get_analysis(request.args)
    fmt = request.args.get("fmt", "csv")
    if what == "chain":
        df = a.valued if a.valued is not None else a.iv_table
    elif what == "surface":
        df = a.surface
    elif what == "signals":
        df = a.signals()
    elif what == "arbitrage":
        df = a.arbitrage()
    elif what == "maturities":
        df = a.forwards
    elif what == "svi":
        df = a.svi.report() if a.svi else pd.DataFrame()
    elif what == "sabr":
        df = a.sabr.report() if a.sabr else pd.DataFrame()
    else:
        return jsonify({"error": "export inconnu"}), 404

    name = f"optix_{a.index_code}_{what}_{datetime.now():%Y%m%d_%H%M}"
    if fmt == "xlsx":
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            df.to_excel(w, sheet_name=what[:30], index=False)
        buf.seek(0)
        return send_file(buf, as_attachment=True, download_name=f"{name}.xlsx",
                         mimetype="application/vnd.openxmlformats-officedocument."
                                  "spreadsheetml.sheet")
    csv = df.to_csv(index=False)
    return Response(csv, mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={name}.csv"})


@app.errorhandler(500)
def on_500(e):
    return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


def main():
    host = os.environ.get("OPTIX_HOST", "127.0.0.1")
    port = int(os.environ.get("OPTIX_PORT", 5000))
    print("=" * 66)
    print("  OptiX - pricing et analyse d'options sur indices")
    print(f"  Moteur de calcul : {backend_info()['detail']}")
    print(f"  Dashboard        : http://{host}:{port}")
    print("=" * 66)
    app.run(host=host, port=port, debug=bool(os.environ.get("OPTIX_DEBUG")),
            threaded=True)


if __name__ == "__main__":
    main()
