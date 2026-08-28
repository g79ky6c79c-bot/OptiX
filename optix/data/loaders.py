"""
Aiguillage des sources de donnees.

    load(index_code="SPX", source="auto")

Ordre de preference du mode "auto" :
  1. fichiers OptionsDX presents dans data/optionsdx/
  2. Yahoo Finance si le module est installe et repond
  3. generateur synthetique (toujours disponible, clairement signale)
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import pandas as pd

from .indices import get_index
from .schema import ChainSet, normalize
from . import optionsdx, synthetic, yahoo

DATA_DIR = os.environ.get("OPTIX_DATA_DIR", "data")
OPTIONSDX_DIR = os.path.join(DATA_DIR, "optionsdx")


def load(index_code: str = "SPX", source: str = "auto",
         quote_date: Optional[str] = None, **kw) -> Tuple[ChainSet, list]:
    """Renvoie (chaine, journal). Le journal explique le chemin emprunte."""
    log = []
    spec = get_index(index_code)
    src = (source or "auto").lower()

    if src in ("auto", "optionsdx"):
        try:
            cs = optionsdx.load_directory(OPTIONSDX_DIR, index_code=spec.code,
                                          quote_date=quote_date)
            log.append(f"OptionsDX : {cs.meta.get('files_read', 0)} fichier(s) lus "
                       f"depuis {OPTIONSDX_DIR}")
            return cs, log
        except Exception as exc:
            log.append(f"OptionsDX indisponible ({exc})")
            if src == "optionsdx":
                raise

    if src in ("auto", "yahoo"):
        if yahoo.available():
            try:
                cs = yahoo.fetch_chain(spec.code)
                log.append(f"Yahoo Finance : {len(cs.data)} lignes recuperees")
                return cs, log
            except Exception as exc:
                log.append(f"Yahoo indisponible ({exc})")
                if src == "yahoo":
                    raise
        else:
            log.append("yfinance non installe")
            if src == "yahoo":
                raise RuntimeError("yfinance non installe : pip install yfinance")

    if src == "csv":
        path = kw.get("path")
        if not path:
            raise ValueError("source='csv' requiert le parametre path=")
        cs = optionsdx.load_files([path], index_code=spec.code, quote_date=quote_date)
        log.append(f"CSV : {os.path.basename(path)}")
        return cs, log

    cs = synthetic.generate(spec.code, quote_date=quote_date,
                            **{k: v for k, v in kw.items()
                               if k in ("seed", "inject_mispricing", "n_mispriced",
                                        "spot", "r", "q", "n_strikes")})
    log.append("Mode demonstration : surface synthetique (donnees simulees)")
    return cs, log


def data_status() -> dict:
    files = optionsdx.scan_directory(OPTIONSDX_DIR)
    return {
        "optionsdx_dir": os.path.abspath(OPTIONSDX_DIR),
        "optionsdx_files": files[:50],
        "optionsdx_count": len(files),
        "yahoo_available": yahoo.available(),
    }
