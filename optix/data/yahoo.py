"""
Source d'appoint : chaines d'options via Yahoo Finance (yfinance).

Utile pour les indices que OptionsDX ne distribue pas. La couverture des
indices non americains est inegale : quand Yahoo ne renvoie rien, l'outil
bascule sur le generateur synthetique en le signalant clairement.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from .indices import get_index
from .schema import ChainSet, normalize


def available() -> bool:
    try:
        import yfinance  # noqa: F401
        return True
    except ImportError:
        return False


def fetch_spot(index_code: str) -> Optional[float]:
    try:
        import yfinance as yf
        spec = get_index(index_code)
        h = yf.Ticker(spec.yahoo).history(period="5d", interval="1d")
        if len(h):
            return float(h["Close"].iloc[-1])
    except Exception:
        pass
    return None


def fetch_chain(index_code: str, max_expiries: int = 12,
                timeout: int = 30) -> ChainSet:
    import yfinance as yf
    spec = get_index(index_code)
    tk = yf.Ticker(spec.yahoo)

    exps = list(tk.options or [])
    if not exps:
        raise RuntimeError(
            f"Yahoo ne publie pas de chaine d'options pour {spec.yahoo}. "
            f"Utilise un fichier OptionsDX ou le mode demonstration.")

    spot = fetch_spot(index_code)
    frames = []
    qd = pd.Timestamp(datetime.utcnow().date())
    for e in exps[:max_expiries]:
        try:
            oc = tk.option_chain(e)
        except Exception:
            continue
        for df, cp in ((oc.calls, "C"), (oc.puts, "P")):
            if df is None or not len(df):
                continue
            frames.append(pd.DataFrame({
                "quote_date": qd,
                "expiry": pd.Timestamp(e),
                "dte": (pd.Timestamp(e) - qd).days,
                "strike": pd.to_numeric(df.get("strike"), errors="coerce"),
                "cp": cp,
                "bid": pd.to_numeric(df.get("bid"), errors="coerce"),
                "ask": pd.to_numeric(df.get("ask"), errors="coerce"),
                "last": pd.to_numeric(df.get("lastPrice"), errors="coerce"),
                "volume": pd.to_numeric(df.get("volume"), errors="coerce"),
                "open_interest": pd.to_numeric(df.get("openInterest"), errors="coerce"),
                "iv_provider": pd.to_numeric(df.get("impliedVolatility"), errors="coerce"),
            }))
    if not frames:
        raise RuntimeError("Yahoo n'a renvoye aucune chaine exploitable.")
    long = pd.concat(frames, ignore_index=True)
    if spot is None or not np.isfinite(spot):
        spot = float(long["strike"].median())
    return normalize(long, spot=spot, quote_date=qd, index_code=spec.code,
                     currency=spec.currency, source="yahoo",
                     meta={"expiries_fetched": len(exps[:max_expiries])})
