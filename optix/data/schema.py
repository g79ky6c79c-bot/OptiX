"""
Schema normalise d'une chaine d'options.

Toutes les sources (OptionsDX, Yahoo, CSV generique, generateur synthetique)
sont converties vers ce format unique, en format long : une ligne = une
option (un strike, une maturite, un sens).

Colonnes obligatoires
---------------------
quote_date   datetime  date de la photo de marche
expiry       datetime  date d'echeance
dte          float     jours calendaires restants
T            float     maturite en annees (dte / 365)
strike       float     prix d'exercice, en points d'indice
cp           str       "C" ou "P"
bid, ask     float     meilleures limites, en points d'indice
mid          float     (bid+ask)/2, ou last si le carnet est vide
last         float     dernier prix traite
volume       float     volume du jour
open_interest float    position ouverte
iv_provider  float     vol implicite fournie par la source (peut etre NaN)

Colonnes ajoutees par l'outil
-----------------------------
spread, spread_pct, forward, df, r_impl, q_impl, iv, moneyness, log_m,
delta, gamma, vega, theta, ... puis les prix modeles et les ecarts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

REQUIRED = ["quote_date", "expiry", "dte", "T", "strike", "cp",
            "bid", "ask", "mid", "last", "volume", "open_interest", "iv_provider"]


@dataclass
class ChainSet:
    """Une photo de marche complete pour un sous-jacent."""
    index_code: str
    currency: str
    spot: float
    quote_date: datetime
    data: pd.DataFrame                  # format long, schema ci-dessus
    source: str = "unknown"
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    @property
    def expiries(self) -> list:
        return sorted(pd.to_datetime(self.data["expiry"].unique()).tolist())

    def maturities(self) -> pd.DataFrame:
        """Resume par maturite : nb de strikes, volume, bornes de strike."""
        g = self.data.groupby("expiry")
        out = pd.DataFrame({
            "n_options": g.size(),
            "n_strikes": g["strike"].nunique(),
            "dte": g["dte"].first(),
            "T": g["T"].first(),
            "strike_min": g["strike"].min(),
            "strike_max": g["strike"].max(),
            "volume": g["volume"].sum(),
            "open_interest": g["open_interest"].sum(),
        }).reset_index().sort_values("dte")
        return out

    def slice(self, expiry) -> pd.DataFrame:
        e = pd.to_datetime(expiry)
        return self.data[self.data["expiry"] == e].copy()

    def filtered(self, min_dte: float = 1, max_dte: float = 1500,
                 min_bid: float = 0.0, max_spread_pct: float = 10.0,
                 min_volume: float = 0.0, min_oi: float = 0.0,
                 moneyness_range: tuple = (0.5, 1.5)) -> "ChainSet":
        d = self.data
        m = ((d["dte"] >= min_dte) & (d["dte"] <= max_dte)
             & (d["bid"] >= min_bid)
             & (d["volume"].fillna(0) >= min_volume)
             & (d["open_interest"].fillna(0) >= min_oi)
             & (d["strike"] / self.spot >= moneyness_range[0])
             & (d["strike"] / self.spot <= moneyness_range[1]))
        if "spread_pct" in d.columns and max_spread_pct is not None:
            m &= (d["spread_pct"].fillna(0) <= max_spread_pct)
        return ChainSet(self.index_code, self.currency, self.spot,
                        self.quote_date, d[m].copy(), self.source, dict(self.meta))

    def summary(self) -> dict:
        d = self.data
        return {
            "index": self.index_code,
            "currency": self.currency,
            "spot": float(self.spot),
            "quote_date": pd.Timestamp(self.quote_date).strftime("%Y-%m-%d"),
            "source": self.source,
            "n_options": int(len(d)),
            "n_expiries": int(d["expiry"].nunique()),
            "n_strikes": int(d["strike"].nunique()),
            "dte_min": float(d["dte"].min()) if len(d) else 0.0,
            "dte_max": float(d["dte"].max()) if len(d) else 0.0,
            "strike_min": float(d["strike"].min()) if len(d) else 0.0,
            "strike_max": float(d["strike"].max()) if len(d) else 0.0,
            "total_volume": float(d["volume"].fillna(0).sum()),
            "total_oi": float(d["open_interest"].fillna(0).sum()),
            **self.meta,
        }


def normalize(df: pd.DataFrame, spot: float, quote_date, index_code: str,
              currency: str, source: str, meta: Optional[dict] = None) -> ChainSet:
    """Complete les colonnes derivees et renvoie un ChainSet propre."""
    d = df.copy()
    for c in REQUIRED:
        if c not in d.columns:
            d[c] = np.nan

    d["quote_date"] = pd.to_datetime(d["quote_date"])
    d["expiry"] = pd.to_datetime(d["expiry"])
    d["cp"] = d["cp"].astype(str).str.upper().str[0]

    if d["dte"].isna().all():
        d["dte"] = (d["expiry"] - d["quote_date"]).dt.total_seconds() / 86400.0
    d["dte"] = d["dte"].astype(float).clip(lower=0.0)
    d["T"] = d["dte"] / 365.0

    for c in ["strike", "bid", "ask", "last", "volume", "open_interest", "iv_provider"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    # mid : milieu de fourchette si le carnet est cote, sinon dernier prix
    two_sided = (d["bid"] > 0) & (d["ask"] > 0) & (d["ask"] >= d["bid"])
    d["mid"] = np.where(two_sided, (d["bid"] + d["ask"]) / 2.0, d["last"])
    d["mid"] = pd.to_numeric(d["mid"], errors="coerce")

    d["spread"] = np.where(two_sided, d["ask"] - d["bid"], np.nan)
    d["spread_pct"] = np.where(d["mid"] > 0, d["spread"] / d["mid"], np.nan)
    d["two_sided"] = two_sided

    d["moneyness"] = d["strike"] / float(spot)
    d["log_m"] = np.log(d["moneyness"])
    d["is_call"] = (d["cp"] == "C").astype(int)

    d = d[(d["strike"] > 0) & d["expiry"].notna()]
    d = d.sort_values(["expiry", "strike", "cp"]).reset_index(drop=True)

    return ChainSet(index_code=index_code, currency=currency, spot=float(spot),
                    quote_date=pd.to_datetime(quote_date), data=d,
                    source=source, meta=meta or {})
