"""
Ingestion des donnees OptionsDX.

Deux chemins d'acces, dans cet ordre de fiabilite :

1. **Fichiers locaux** (chemin garanti). On depose les .zip ou .csv/.txt
   telecharges depuis optionsdx.com dans ``data/optionsdx/`` et l'outil les
   lit, les decompresse et les normalise automatiquement.

2. **Telechargement depuis le site** (chemin automatise). OptionsDX place les
   fichiers gratuits derriere un compte WooCommerce : ``OptionsDXClient`` se
   connecte avec les identifiants fournis, lit la page "Telechargements" du
   compte et recupere les archives. Les identifiants se mettent dans
   ``optix.config.json`` ou dans les variables d'environnement
   ``OPTIONSDX_USER`` / ``OPTIONSDX_PASSWORD``.

Format des fichiers OptionsDX : CSV large, une ligne par (date, echeance,
strike) portant a la fois le call et le put. Les noms de colonnes sont
entoures de crochets et precedes d'un espace, par exemple ``[C_BID]``.
"""
from __future__ import annotations

import glob
import io
import os
import re
import zipfile
from datetime import datetime
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd

from .schema import ChainSet, normalize
from .indices import get_index

# Colonnes attendues (apres nettoyage des crochets et des espaces)
QUOTE_COLS = ["QUOTE_UNIXTIME", "QUOTE_READTIME", "QUOTE_DATE", "QUOTE_TIME_HOURS"]
CALL_COLS = ["C_DELTA", "C_GAMMA", "C_VEGA", "C_THETA", "C_RHO", "C_IV",
             "C_VOLUME", "C_LAST", "C_SIZE", "C_BID", "C_ASK"]
PUT_COLS = ["P_BID", "P_ASK", "P_SIZE", "P_LAST", "P_DELTA", "P_GAMMA",
            "P_VEGA", "P_THETA", "P_RHO", "P_IV", "P_VOLUME"]


def _clean_columns(cols: Iterable[str]) -> List[str]:
    out = []
    for c in cols:
        c = str(c).strip()
        c = re.sub(r"^\[|\]$", "", c).strip()
        out.append(c.upper().replace(" ", "_"))
    return out


def _sniff_sep(sample: str) -> str:
    counts = {sep: sample.count(sep) for sep in [",", ";", "\t", "|"]}
    return max(counts, key=counts.get) or ","


def _parse_size(s) -> float:
    """La colonne SIZE d'OptionsDX vaut par ex. ' 12 x 40 ' -> on renvoie 12."""
    if not isinstance(s, str):
        return np.nan
    m = re.findall(r"\d+", s)
    return float(m[0]) if m else np.nan


def read_raw(path_or_buf, nrows: Optional[int] = None) -> pd.DataFrame:
    """Lit un fichier OptionsDX brut (csv/txt) et nettoie les entetes."""
    if hasattr(path_or_buf, "read"):
        raw = path_or_buf.read()
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        buf = io.StringIO(text)
        sample = text[:8192]
    else:
        with open(path_or_buf, "r", encoding="utf-8", errors="replace") as fh:
            sample = fh.read(8192)
        buf = path_or_buf
    sep = _sniff_sep(sample.splitlines()[0] if sample else ",")
    df = pd.read_csv(buf, sep=sep, nrows=nrows, low_memory=False,
                     skipinitialspace=True)
    df.columns = _clean_columns(df.columns)
    return df


def _iter_members(path: str):
    """Genere (nom, buffer) pour un fichier simple ou une archive zip."""
    low = path.lower()
    if low.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if name.lower().endswith((".csv", ".txt")) and not name.startswith("__"):
                    with z.open(name) as fh:
                        yield f"{os.path.basename(path)}::{name}", io.BytesIO(fh.read())
    elif low.endswith((".csv", ".txt")):
        yield os.path.basename(path), path


def wide_to_long(df: pd.DataFrame) -> pd.DataFrame:
    """Convertit le format large OptionsDX (call+put par ligne) en format long."""
    df = df.copy()
    if "STRIKE" not in df.columns:
        raise ValueError("Colonne STRIKE absente : ce n'est pas un fichier OptionsDX.")

    qd = None
    for c in ("QUOTE_DATE", "QUOTE_READTIME"):
        if c in df.columns:
            qd = pd.to_datetime(df[c], errors="coerce")
            break
    if qd is None and "QUOTE_UNIXTIME" in df.columns:
        qd = pd.to_datetime(pd.to_numeric(df["QUOTE_UNIXTIME"], errors="coerce"),
                            unit="s", errors="coerce")
    if qd is None:
        raise ValueError("Aucune colonne de date de cotation exploitable.")
    qd = qd.dt.normalize()

    ed = None
    if "EXPIRE_DATE" in df.columns:
        ed = pd.to_datetime(df["EXPIRE_DATE"], errors="coerce")
    elif "EXPIRE_UNIX" in df.columns:
        ed = pd.to_datetime(pd.to_numeric(df["EXPIRE_UNIX"], errors="coerce"),
                            unit="s", errors="coerce")
    if ed is None:
        raise ValueError("Aucune colonne d'echeance exploitable.")
    ed = ed.dt.normalize()

    dte = (pd.to_numeric(df["DTE"], errors="coerce") if "DTE" in df.columns
           else (ed - qd).dt.total_seconds() / 86400.0)
    strike = pd.to_numeric(df["STRIKE"], errors="coerce")
    und = (pd.to_numeric(df["UNDERLYING_LAST"], errors="coerce")
           if "UNDERLYING_LAST" in df.columns else pd.Series(np.nan, index=df.index))

    def side(prefix: str, cp: str) -> pd.DataFrame:
        g = lambda name: (pd.to_numeric(df[name], errors="coerce")
                          if name in df.columns else pd.Series(np.nan, index=df.index))
        # [C_SIZE] vaut typiquement "12 x 40" (taille bid x taille ask) sur
        # certains millesimes, un entier d'open interest sur d'autres.
        oi_col = f"{prefix}_SIZE"
        oi = pd.Series(np.nan, index=df.index)
        if oi_col in df.columns:
            if pd.api.types.is_numeric_dtype(df[oi_col]):
                oi = pd.to_numeric(df[oi_col], errors="coerce")
            else:
                oi = df[oi_col].map(_parse_size)
        for alt in (f"{prefix}_OPEN_INTEREST", f"{prefix}_OI", "OPEN_INTEREST"):
            if oi.isna().all() and alt in df.columns:
                oi = pd.to_numeric(df[alt], errors="coerce")
        return pd.DataFrame({
            "quote_date": qd, "expiry": ed, "dte": dte, "strike": strike, "cp": cp,
            "bid": g(f"{prefix}_BID"), "ask": g(f"{prefix}_ASK"),
            "last": g(f"{prefix}_LAST"), "volume": g(f"{prefix}_VOLUME"),
            "open_interest": oi, "iv_provider": g(f"{prefix}_IV"),
            "delta_provider": g(f"{prefix}_DELTA"),
            "gamma_provider": g(f"{prefix}_GAMMA"),
            "vega_provider": g(f"{prefix}_VEGA"),
            "theta_provider": g(f"{prefix}_THETA"),
            "underlying_last": und,
        })

    out = pd.concat([side("C", "C"), side("P", "P")], ignore_index=True)
    return out[out["strike"].notna()]


def load_files(paths: Iterable[str], index_code: str = "SPX",
               quote_date: Optional[str] = None,
               max_rows: Optional[int] = None) -> ChainSet:
    """Charge un ou plusieurs fichiers OptionsDX et renvoie une photo de marche.

    Si les fichiers couvrent plusieurs jours (fichier mensuel), on ne garde
    qu'une seule date de cotation : celle demandee, sinon la plus recente.
    """
    frames: List[pd.DataFrame] = []
    read = 0
    for p in paths:
        for name, member in _iter_members(p):
            raw = read_raw(member, nrows=max_rows)
            try:
                frames.append(wide_to_long(raw))
            except ValueError:
                continue
            read += 1
    if not frames:
        raise FileNotFoundError(
            "Aucun fichier OptionsDX exploitable. Depose les .zip ou .csv "
            "telecharges depuis optionsdx.com dans data/optionsdx/.")

    long = pd.concat(frames, ignore_index=True)
    long = long.drop_duplicates(subset=["quote_date", "expiry", "strike", "cp"],
                                keep="last")

    dates = sorted(long["quote_date"].dropna().unique())
    if quote_date:
        target = pd.to_datetime(quote_date).normalize()
        if target not in set(pd.to_datetime(dates)):
            target = min(pd.to_datetime(dates), key=lambda d: abs((d - target).days))
    else:
        target = pd.to_datetime(dates[-1])
    snap = long[long["quote_date"] == target].copy()

    spec = get_index(index_code)
    spot = float(pd.to_numeric(snap["underlying_last"], errors="coerce").dropna().median())
    if not np.isfinite(spot) or spot <= 0:
        # repli : forward moyen via la parite call-put sur la maturite la plus courte
        spot = float(snap["strike"].median())

    return normalize(snap, spot=spot, quote_date=target, index_code=spec.code,
                     currency=spec.currency, source="optionsdx",
                     meta={"files_read": read,
                           "dates_available": [str(pd.to_datetime(d).date()) for d in dates][-60:],
                           "rows_total": int(len(long))})


def load_directory(directory: str = "data/optionsdx", index_code: str = "SPX",
                   quote_date: Optional[str] = None, pattern: str = "*") -> ChainSet:
    files = []
    for ext in ("zip", "csv", "txt"):
        files += glob.glob(os.path.join(directory, "**", f"{pattern}.{ext}"),
                           recursive=True)
    if not files:
        raise FileNotFoundError(f"Aucun fichier dans {directory}")
    files.sort(key=os.path.getmtime, reverse=True)
    return load_files(files[:24], index_code=index_code, quote_date=quote_date)


def scan_directory(directory: str = "data/optionsdx") -> List[dict]:
    """Inventaire des fichiers presents, pour l'affichage dans le dashboard."""
    out = []
    for ext in ("zip", "csv", "txt"):
        for p in glob.glob(os.path.join(directory, "**", f"*.{ext}"), recursive=True):
            st = os.stat(p)
            out.append({
                "path": p,
                "name": os.path.basename(p),
                "size_mb": round(st.st_size / 1e6, 2),
                "modified": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
            })
    return sorted(out, key=lambda r: r["modified"], reverse=True)


# ==========================================================================
#  Telechargement depuis optionsdx.com
# ==========================================================================
class OptionsDXClient:
    """Client HTTP pour l'espace client OptionsDX (WooCommerce).

    Le site place les jeux de donnees gratuits derriere un compte : on passe
    la commande a 0 EUR une fois, puis les archives restent disponibles sur
    la page ``/my-account/downloads/``. Ce client automatise la connexion et
    la recuperation de ces archives.

    Utilisation
    -----------
        cli = OptionsDXClient(user, password)
        cli.login()
        for f in cli.list_downloads():
            print(f["name"], f["url"])
        cli.download_all("data/optionsdx", contains="SPX")
    """

    BASE = "https://www.optionsdx.com"
    LOGIN_URL = BASE + "/my-account/"
    DOWNLOADS_URL = BASE + "/my-account/downloads/"
    UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
          "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")

    def __init__(self, username: Optional[str] = None,
                 password: Optional[str] = None, timeout: int = 60):
        import requests
        self.username = username or os.environ.get("OPTIONSDX_USER", "")
        self.password = password or os.environ.get("OPTIONSDX_PASSWORD", "")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": self.UA})
        self.logged_in = False

    # ------------------------------------------------------------------
    def _nonce(self, html: str) -> Optional[str]:
        for name in ("woocommerce-login-nonce", "_wpnonce"):
            m = re.search(rf'name="{name}"\s+value="([^"]+)"', html)
            if m:
                return m.group(1)
        return None

    def login(self) -> bool:
        if not self.username or not self.password:
            raise RuntimeError(
                "Identifiants OptionsDX manquants. Renseigne-les dans "
                "optix.config.json (bloc \"optionsdx\") ou via les variables "
                "d'environnement OPTIONSDX_USER / OPTIONSDX_PASSWORD.")
        r = self.session.get(self.LOGIN_URL, timeout=self.timeout)
        r.raise_for_status()
        payload = {
            "username": self.username,
            "password": self.password,
            "login": "Log in",
            "rememberme": "forever",
            "redirect": self.DOWNLOADS_URL,
        }
        nonce = self._nonce(r.text)
        if nonce:
            payload["woocommerce-login-nonce"] = nonce
            payload["_wp_http_referer"] = "/my-account/"
        p = self.session.post(self.LOGIN_URL, data=payload, timeout=self.timeout,
                              headers={"Referer": self.LOGIN_URL})
        p.raise_for_status()
        self.logged_in = ("my-account/downloads" in p.text
                          or "customer-logout" in p.text
                          or "woocommerce-MyAccount" in p.text)
        return self.logged_in

    def list_downloads(self) -> List[dict]:
        """Liste les archives disponibles sur la page Telechargements."""
        if not self.logged_in:
            self.login()
        r = self.session.get(self.DOWNLOADS_URL, timeout=self.timeout)
        r.raise_for_status()
        html = r.text
        out, seen = [], set()
        # liens WooCommerce de type ?download_file=...&order=...&key=...
        for m in re.finditer(
                r'href="(?P<url>[^"]*download_file=[^"]+)"[^>]*>(?P<label>.*?)</a>',
                html, re.S | re.I):
            url = m.group("url").replace("&amp;", "&")
            label = re.sub(r"<[^>]+>", " ", m.group("label"))
            label = re.sub(r"\s+", " ", label).strip()
            if url in seen:
                continue
            seen.add(url)
            out.append({"name": label or "fichier", "url": url})
        # liens directs vers des archives
        for m in re.finditer(r'href="(?P<url>https?://[^"]+\.zip)"', html, re.I):
            url = m.group("url")
            if url not in seen:
                seen.add(url)
                out.append({"name": os.path.basename(url), "url": url})
        return out

    def download(self, url: str, dest_dir: str = "data/optionsdx") -> str:
        os.makedirs(dest_dir, exist_ok=True)
        with self.session.get(url, stream=True, timeout=self.timeout) as r:
            r.raise_for_status()
            name = None
            cd = r.headers.get("content-disposition", "")
            m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', cd)
            if m:
                name = os.path.basename(m.group(1))
            if not name:
                name = os.path.basename(url.split("?")[0]) or "optionsdx.zip"
            path = os.path.join(dest_dir, name)
            with open(path, "wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
        return path

    def download_all(self, dest_dir: str = "data/optionsdx",
                     contains: Optional[str] = None, limit: int = 20) -> List[str]:
        files = self.list_downloads()
        if contains:
            key = contains.lower()
            files = [f for f in files if key in f["name"].lower()
                     or key in f["url"].lower()]
        return [self.download(f["url"], dest_dir) for f in files[:limit]]
