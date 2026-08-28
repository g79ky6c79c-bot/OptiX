"""
Orchestration : de la donnee brute aux signaux.

Une seule classe, ``Analysis``, enchaine les etapes et met en cache les
resultats couteux (calibration Heston, vol locale) : le dashboard peut
ainsi changer d'onglet sans tout recalculer.

    a = Analysis.get("SPX", source="auto")
    a.run()                 # calibre tout
    a.signals()             # signaux de trading
    a.surfaces()            # grilles 3D pour l'affichage
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .data.loaders import load
from .data.indices import get_index
from .data.schema import ChainSet
from .models import ivsurface as ivs, svi, dupire, heston_calib as hc, sabr_calib as sc
from .analytics import valuation, signals as sig_mod
from .engine import core, backend_info


@dataclass
class RunSettings:
    otm_only: bool = True
    max_spread_pct: float = 0.60
    min_price_ticks: float = 1.0
    svi_enforce_butterfly: bool = True
    svi_enforce_calendar: bool = True
    sabr_beta: float = 0.5
    heston_enabled: bool = True
    heston_global_search: bool = True
    heston_max_points: int = 200
    heston_min_T: float = 0.02
    localvol_enabled: bool = True
    localvol_paths: int = 80000
    models: List[str] = field(default_factory=lambda: [
        "bs_flat", "bs_svi", "sabr", "heston", "localvol"])

    def key(self) -> str:
        return hashlib.md5(json.dumps(self.__dict__, sort_keys=True,
                                      default=str).encode()).hexdigest()[:12]


_CACHE: Dict[str, "Analysis"] = {}
_LOCK = threading.Lock()


class Analysis:
    """Etat complet d'une analyse pour un indice donne."""

    def __init__(self, index_code: str, source: str = "auto",
                 quote_date: Optional[str] = None,
                 settings: Optional[RunSettings] = None, **load_kw):
        self.spec = get_index(index_code)
        self.index_code = self.spec.code
        self.source = source
        self.quote_date = quote_date
        self.settings = settings or RunSettings()
        self.load_kw = load_kw

        self.chain: Optional[ChainSet] = None
        self.log: List[str] = []
        self.iv_table: Optional[pd.DataFrame] = None
        self.surface: Optional[pd.DataFrame] = None
        self.forwards: Optional[pd.DataFrame] = None
        self.term: Optional[pd.DataFrame] = None
        self.svi = None
        self.sabr = None
        self.heston = None
        self.localvol = None
        self.valued: Optional[pd.DataFrame] = None
        self.timings: Dict[str, float] = {}
        self.errors: Dict[str, str] = {}
        self.r = 0.0
        self.q = 0.0
        self.ready = False
        self.progress_msg = "en attente"
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    @classmethod
    def cache_key(cls, index_code: str, source: str, quote_date, settings) -> str:
        return f"{get_index(index_code).code}|{source}|{quote_date}|{settings.key()}"

    @classmethod
    def get(cls, index_code: str, source: str = "auto",
            quote_date: Optional[str] = None,
            settings: Optional[RunSettings] = None, force: bool = False,
            **load_kw) -> "Analysis":
        settings = settings or RunSettings()
        key = cls.cache_key(index_code, source, quote_date, settings)
        with _LOCK:
            if force:
                _CACHE.pop(key, None)
            if key in _CACHE:
                return _CACHE[key]
            a = cls(index_code, source, quote_date, settings, **load_kw)
            _CACHE[key] = a
            return a

    @classmethod
    def clear_cache(cls):
        with _LOCK:
            _CACHE.clear()

    # ------------------------------------------------------------------
    def _step(self, name: str, fn):
        t0 = time.time()
        self.progress_msg = name
        try:
            out = fn()
            self.timings[name] = round(time.time() - t0, 3)
            return out
        except Exception as exc:
            self.errors[name] = f"{exc.__class__.__name__}: {exc}"
            self.timings[name] = round(time.time() - t0, 3)
            traceback.print_exc()
            return None

    def run(self, force: bool = False) -> "Analysis":
        with self._lock:
            if self.ready and not force:
                return self
            st = self.settings
            self.errors.clear()

            self.chain, self.log = self._step(
                "chargement",
                lambda: load(self.index_code, self.source, self.quote_date,
                             **self.load_kw)) or (None, ["echec"])
            if self.chain is None:
                self.ready = False
                return self

            self.iv_table = self._step("vol implicite", lambda: ivs.build(
                self.chain, otm_only=st.otm_only,
                min_price_ticks=st.min_price_ticks,
                max_spread_pct=st.max_spread_pct))
            self.surface = self._step("nuage de surface",
                                      lambda: ivs.market_surface(self.iv_table))
            self.forwards = self._step("forwards implicites",
                                       lambda: ivs.implied_forwards(self.chain))
            self.term = self._step("structure par terme",
                                   lambda: ivs.atm_term_structure(self.surface))

            if self.forwards is not None and len(self.forwards):
                self.r = float(np.nanmedian(self.forwards["r_implied"]))
                self.q = float(np.nanmedian(self.forwards["q_implied"]))

            self.svi = self._step("calibration SVI", lambda: svi.calibrate_surface(
                self.surface, enforce_butterfly=st.svi_enforce_butterfly,
                enforce_calendar=st.svi_enforce_calendar))
            self.sabr = self._step("calibration SABR", lambda: sc.calibrate_surface(
                self.surface, beta=st.sabr_beta))
            if st.heston_enabled:
                self.heston = self._step("calibration Heston", lambda: hc.calibrate(
                    self.surface, self.chain.spot,
                    global_search=st.heston_global_search,
                    max_points=st.heston_max_points, min_T=st.heston_min_T))
            if st.localvol_enabled and self.svi is not None and len(self.svi):
                # on ne tabule la vol locale que la ou des options sont cotees
                # (+ 20 % de marge) : au-dela, SVI extrapole et le
                # denominateur de Dupire peut devenir negatif sans qu'aucune
                # option ne soit concernee.
                k_obs = float(np.nanpercentile(np.abs(self.surface["k"]), 98))
                span = float(np.clip(k_obs * 1.2, 0.15, 0.9))
                self.localvol = self._step("vol locale (Dupire)", lambda: dupire.build_grid(
                    self.svi, self.chain.spot, self.r, self.q,
                    t_max=float(self.surface["T"].max()), x_span=span))
                self.lv_span = span

            models = [m for m in st.models
                      if not (m == "heston" and self.heston is None)
                      and not (m == "localvol" and self.localvol is None)]
            self.valued = self._step("valorisation", lambda: valuation.compute(
                self.iv_table, self.chain.spot, self.index_code,
                svi_surface=self.svi, sabr_surface=self.sabr,
                heston_fit=self.heston, lv_surface=self.localvol,
                models=models, lv_paths=st.localvol_paths))

            self.ready = self.valued is not None
            self.progress_msg = "termine" if self.ready else "erreur"
            return self

    # ------------------------------------------------------------------
    def signals(self, cfg: Optional[sig_mod.SignalConfig] = None) -> pd.DataFrame:
        if not self.ready:
            self.run()
        return sig_mod.generate(self.valued, self.chain.spot, self.index_code,
                                cfg or sig_mod.SignalConfig())

    def arbitrage(self, **kw) -> pd.DataFrame:
        if not self.ready:
            self.run()
        return sig_mod.static_arbitrage(self.iv_table, self.chain.spot,
                                        self.index_code, **kw)

    # ------------------------------------------------------------------
    def _quoted_bounds(self):
        """Bornes de log-moneyness reellement cotees, maturite par maturite."""
        g = (self.surface.groupby("T")["k"]
             .agg(["min", "max", "size"]).reset_index().sort_values("T"))
        return (g["T"].to_numpy(float), g["min"].to_numpy(float),
                g["max"].to_numpy(float))

    def surface_grid(self, model: str = "marche", n_t: int = 34, n_k: int = 61,
                     k_span: Optional[float] = None,
                     t_max: Optional[float] = None,
                     mask_extrapolation: bool = True,
                     mask_margin: float = 0.15) -> dict:
        """Grille (T, k) -> vol, prete a tracer en 3D.

        Les points situes au-dela des strikes reellement cotes pour la
        maturite consideree sont laisses VIDES plutot qu'extrapoles. Sans ce
        masque, la tranche a deux jours (qui ne cote qu'une poignee de
        strikes) projetterait ses ailes SVI jusqu'aux bords de la grille et
        produirait des pics de volatilite a 70 % qui n'existent nulle part
        dans le marche.
        """
        if not self.ready:
            self.run()
        s = self.surface
        if s is None or not len(s):
            return {"error": "surface indisponible"}
        k_span = k_span or float(min(0.5, max(0.12,
                                              np.nanpercentile(np.abs(s["k"]), 88))))
        t_min = float(max(s["T"].min(), 1.0 / 365))
        t_max = float(t_max or s["T"].max())
        Ts = np.linspace(np.sqrt(t_min), np.sqrt(t_max), n_t) ** 2
        ks = np.linspace(-k_span, k_span, n_k)
        S0 = self.chain.spot

        Z = np.full((n_t, n_k), np.nan)
        label = model
        if model in ("marche", "market"):
            label = "Marche (vol implicite cotee)"
            pts = s.dropna(subset=["iv", "k", "T"])
            from scipy.interpolate import griddata
            gT, gK = np.meshgrid(Ts, ks, indexing="ij")
            # interpolation lineaire SEULE : hors de l'enveloppe convexe des
            # points cotes, on ne remplit pas.
            w = griddata((pts["T"], pts["k"]), pts["iv"] ** 2 * pts["T"],
                         (gT, gK), method="linear")
            Z = np.sqrt(np.maximum(w, 1e-10) / gT)
            Z = np.where(np.isfinite(w), Z, np.nan)
        elif model == "svi" and self.svi is not None and len(self.svi):
            label = "SVI (surface lissee sans arbitrage)"
            for i, T in enumerate(Ts):
                Z[i, :] = self.svi.iv(ks, float(T))
        elif model == "sabr" and self.sabr is not None and len(self.sabr):
            label = "SABR"
            for i, T in enumerate(Ts):
                Z[i, :] = self.sabr.iv(ks, float(T))
        elif model == "heston" and self.heston is not None:
            label = "Heston calibre"
            Z = hc.surface_grid(self.heston, S0, self.r, self.q, Ts, ks)
        elif model in ("localvol", "dupire") and self.localvol is not None:
            label = "Volatilite locale de Dupire"
            for i, T in enumerate(Ts):
                for j, k in enumerate(ks):
                    S = S0 * np.exp(k + (self.r - self.q) * float(T))
                    Z[i, j] = self.localvol.at(float(T), float(S))
        else:
            return {"error": f"modele inconnu ou non calibre : {model}"}

        n_masked = 0
        if mask_extrapolation:
            tq, klo, khi = self._quoted_bounds()
            lo = np.interp(Ts, tq, klo) * (1.0 + mask_margin)
            hi = np.interp(Ts, tq, khi) * (1.0 + mask_margin)
            outside = (ks[None, :] < lo[:, None]) | (ks[None, :] > hi[:, None])
            n_masked = int(outside.sum())
            Z = np.where(outside, np.nan, Z)

        F = S0 * np.exp((self.r - self.q) * Ts)
        return {
            "model": model, "label": label,
            "T": [float(x) for x in Ts],
            "dte": [float(x * 365) for x in Ts],
            "k": [float(x) for x in ks],
            "moneyness": [float(np.exp(x)) for x in ks],
            "strikes_atm": [float(x) for x in F],
            "z": [[None if not np.isfinite(v) else round(float(v) * 100, 4)
                   for v in row] for row in Z],
            "spot": float(S0), "currency": self.spec.currency,
            "k_span": k_span, "n_masked": n_masked,
            "masked": bool(mask_extrapolation),
        }

    def surface_points(self, k_span: Optional[float] = None,
                       t_max: Optional[float] = None) -> dict:
        """Nuage des points cotes, pour superposer au maillage du modele.

        On restreint au meme domaine que la surface tracee, sinon les points
        des ailes lointaines s'eparpillent hors du maillage et donnent
        l'impression que le modele ne couvre rien.
        """
        if not self.ready:
            self.run()
        s = self.surface.dropna(subset=["iv"])
        if k_span:
            s = s[s["k"].abs() <= float(k_span) * 1.05]
        if t_max:
            s = s[s["T"] <= float(t_max) * 1.02]
        return {
            "T": [float(x) for x in s["T"]],
            "k": [float(x) for x in s["k"]],
            "iv": [round(float(x) * 100, 4) for x in s["iv"]],
            "strike": [float(x) for x in s["strike"]],
            "cp": list(s["cp"]),
            "dte": [float(x) for x in s["dte"]],
        }

    # ------------------------------------------------------------------
    def status(self) -> dict:
        out = {
            "index": self.spec.code,
            "index_name": self.spec.name,
            "currency": self.spec.currency,
            "multiplier": self.spec.multiplier,
            "exercise": self.spec.exercise,
            "exchange": self.spec.exchange,
            "option_root": self.spec.option_root,
            "notes": self.spec.notes,
            "ready": self.ready,
            "progress": self.progress_msg,
            "log": self.log,
            "timings": self.timings,
            "errors": self.errors,
            "backend": backend_info(),
            "r_implied": self.r,
            "q_implied": self.q,
        }
        if self.chain is not None:
            out["chain"] = self.chain.summary()
        if self.surface is not None:
            out["n_surface_points"] = int(len(self.surface))
        if self.svi is not None and len(self.svi):
            rep = self.svi.report()
            out["svi"] = {
                "n_slices": int(len(rep)),
                "rmse_vol_moyen": float(rep["rmse_vol"].mean()),
                "rmse_vol_max": float(rep["rmse_vol"].max()),
                "butterfly_free": bool(rep["butterfly_free"].all()),
                "calendar": self.svi.calendar_arbitrage(),
            }
        if self.sabr is not None and len(self.sabr):
            rep = self.sabr.report()
            out["sabr"] = {"n_slices": int(len(rep)),
                           "beta": float(rep["beta"].iloc[0]),
                           "rmse_vol_moyen": float(rep["rmse_vol"].mean())}
        if self.heston is not None:
            out["heston"] = self.heston.to_dict()
        if self.localvol is not None:
            out["localvol"] = {
                "n_t": int(len(self.localvol.ts)),
                "n_x": int(len(self.localvol.xs)),
                "denom_min": float(self.localvol.denom_min),
                "n_clipped": int(self.localvol.n_clipped),
                "arbitrage_flag": bool(self.localvol.arbitrage_flag),
                "t_max": float(self.localvol.ts[-1]),
            }
        return out
