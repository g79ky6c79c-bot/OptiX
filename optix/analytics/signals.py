"""
Moteur de signaux de trading.

Principe
--------
Un ecart entre prix modele et prix marche n'est PAS une opportunite tant
qu'on ne peut pas l'executer. Trois verrous successifs :

1. **Executabilite** : on achete a l'ASK, on vend au BID. Le signal exige
   que le prix theorique depasse le prix executable, pas le mid. Un ecart
   de 2 points sur une fourchette de 6 points ne vaut rien.

2. **Marge en volatilite** : l'ecart doit depasser un seuil exprime en
   POINTS DE VOL (ex. 1,5 pt), pas en pourcentage du prix. Un pourcentage
   favorise mecaniquement les options a 0,50 point ou tout est bruit.

3. **Qualite du carnet** : volume, position ouverte, largeur relative de
   fourchette, distance a la monnaie, vega minimum, maturite minimum.

Ensuite seulement on calcule un score de conviction, une couverture delta
et un P&L theorique.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..engine import core
from ..data.indices import get_index


@dataclass
class SignalConfig:
    # --- seuils de decision ---
    reference_model: str = "bs_svi"     # modele qui definit la juste valeur
    min_vol_edge: float = 0.0075        # 0,75 point de vol d'ecart minimum
    min_edge_ticks: float = 2.0         # et au moins 2 pas de cotation
    min_edge_pct: float = 0.02          # et au moins 2 % de la prime
    require_executable: bool = True      # comparer au bid/ask, pas au mid
    edge_vs_half_spread: float = 1.0    # ecart >= 1 x demi-fourchette (en vol)

    # --- filtres de qualite du carnet ---
    min_volume: float = 50.0
    min_open_interest: float = 100.0
    max_spread_pct: float = 0.25        # fourchette <= 25 % de la prime
    min_dte: float = 5.0
    max_dte: float = 400.0
    moneyness_min: float = 0.80
    moneyness_max: float = 1.20
    min_vega: float = 0.02              # vega par point de vol, en points d'indice
    require_two_sided: bool = True
    otm_only: bool = True

    # --- accord entre modeles ---
    confirm_models: List[str] = field(default_factory=lambda: ["sabr", "heston"])
    confirm_tolerance_vol: float = 0.01  # 1 pt de vol
    min_confirmations: int = 1

    # --- dimensionnement ---
    contracts: int = 1
    capital: float = 100000.0            # dans la devise de l'indice

    def to_dict(self) -> dict:
        return asdict(self)


LABELS = {
    "bs_flat": "Black-Scholes (vol plate)",
    "bs_svi": "Black-Scholes sur surface SVI",
    "sabr": "SABR",
    "heston": "Heston",
    "localvol": "Vol locale (Dupire)",
    "binomial": "Arbre binomial",
    "mc": "Monte Carlo",
}


def generate(valued: pd.DataFrame, spot: float, index_code: str,
             cfg: Optional[SignalConfig] = None) -> pd.DataFrame:
    """Renvoie la table des signaux, triee par conviction decroissante."""
    cfg = cfg or SignalConfig()
    spec = get_index(index_code)
    d = valued.copy()

    ref = cfg.reference_model
    px_col, iv_col = f"px_{ref}", f"iv_{ref}"
    if px_col not in d.columns:
        raise ValueError(f"Le modele de reference '{ref}' n'a pas ete calcule.")

    d = d[d[px_col].notna() & d["mid"].notna() & (d["mid"] > 0)].copy()
    if not len(d):
        return _empty()

    # ------------------------------------------------------- executabilite
    d["fair"] = d[px_col]
    d["iv_fair"] = d[iv_col] if iv_col in d.columns else np.nan
    buy_ref = d["ask"].where(cfg.require_executable & (d["ask"] > 0), d["mid"])
    sell_ref = d["bid"].where(cfg.require_executable & (d["bid"] > 0), d["mid"])

    d["edge_buy"] = d["fair"] - buy_ref        # > 0 : l'option est sous-valorisee
    d["edge_sell"] = sell_ref - d["fair"]      # > 0 : l'option est sur-valorisee
    d["exec_price_buy"] = buy_ref
    d["exec_price_sell"] = sell_ref

    d["side"] = np.where(d["edge_buy"] >= d["edge_sell"], "ACHAT", "VENTE")
    d["edge"] = np.maximum(d["edge_buy"], d["edge_sell"])
    d["exec_price"] = np.where(d["side"] == "ACHAT",
                               d["exec_price_buy"], d["exec_price_sell"])
    d["edge_pct"] = d["edge"] / d["mid"]

    # ----------------------------------------------- ecart en points de vol
    # ecart de vol contre la vol EXECUTABLE (iv de l'ask a l'achat, du bid a la vente)
    iv_exec = np.where(d["side"] == "ACHAT", d["iv_ask"], d["iv_bid"])
    d["iv_exec"] = iv_exec
    d["edge_vol"] = np.where(d["side"] == "ACHAT",
                             d["iv_fair"] - d["iv_ask"],
                             d["iv_bid"] - d["iv_fair"])
    d["half_spread_vol"] = d["iv_spread"] / 2.0

    # --------------------------------------------------------- filtres
    f = {}
    f["prix executable"] = d["edge"] > 0
    f["ecart en vol"] = d["edge_vol"] >= cfg.min_vol_edge
    f["ecart vs fourchette"] = (d["edge_vol"]
                                >= cfg.edge_vs_half_spread * d["half_spread_vol"].fillna(0))
    f["ecart en pas de cotation"] = d["edge"] >= cfg.min_edge_ticks * spec.tick_size
    f["ecart en % de prime"] = d["edge_pct"] >= cfg.min_edge_pct
    f["volume"] = d["volume"].fillna(0) >= cfg.min_volume
    f["position ouverte"] = d["open_interest"].fillna(0) >= cfg.min_open_interest
    f["fourchette"] = d["spread_pct"].fillna(9.9) <= cfg.max_spread_pct
    f["maturite"] = d["dte"].between(cfg.min_dte, cfg.max_dte)
    f["monnaie"] = (d["strike"] / spot).between(cfg.moneyness_min, cfg.moneyness_max)
    f["vega"] = d["vega"].fillna(0) >= cfg.min_vega
    if cfg.require_two_sided:
        f["carnet deux jambes"] = d.get("two_sided", pd.Series(True, index=d.index))
    if cfg.otm_only and "is_otm" in d.columns:
        f["hors de la monnaie"] = d["is_otm"]

    keep = pd.Series(True, index=d.index)
    reject_counts = {}
    for name, m in f.items():
        m = m.fillna(False)
        reject_counts[name] = int((~m).sum())
        keep &= m

    # ------------------------------------------- confirmation inter-modeles
    conf_cols = [f"iv_{m}" for m in cfg.confirm_models if f"iv_{m}" in d.columns]
    if conf_cols:
        agree = pd.Series(0, index=d.index)
        for c in conf_cols:
            same_sign = np.sign(d[c] - d["iv"]) == np.sign(d["iv_fair"] - d["iv"])
            close = (d[c] - d["iv_fair"]).abs() <= cfg.confirm_tolerance_vol
            agree += (same_sign & close).fillna(False).astype(int)
        d["n_confirmations"] = agree
        d["models_checked"] = len(conf_cols)
        m = agree >= cfg.min_confirmations
        reject_counts["accord entre modeles"] = int((~m).sum())
        keep &= m
    else:
        d["n_confirmations"] = 0
        d["models_checked"] = 0

    sig = d[keep].copy()
    if not len(sig):
        out = _empty()
        out.attrs["rejects"] = reject_counts
        out.attrs["n_candidates"] = int(len(d))
        return out

    # ------------------------------------------------------- conviction
    # 4 composantes, chacune normalisee dans [0, 1], puis moyenne ponderee
    s_edge = np.clip(sig["edge_vol"] / (4.0 * cfg.min_vol_edge), 0, 1)
    liq = np.log1p(sig["volume"].fillna(0)) + np.log1p(sig["open_interest"].fillna(0))
    s_liq = np.clip(liq / (liq.max() or 1.0), 0, 1)
    s_spread = np.clip(1.0 - sig["spread_pct"].fillna(0.5) / max(cfg.max_spread_pct, 1e-6), 0, 1)
    s_conf = (sig["n_confirmations"] / sig["models_checked"].replace(0, np.nan)).fillna(0.5)
    disp = sig.get("model_dispersion_pct", pd.Series(0.0, index=sig.index)).fillna(0)
    s_disp = np.clip(1.0 - disp / 0.15, 0, 1)

    sig["score"] = (0.40 * s_edge + 0.20 * s_liq + 0.15 * s_spread
                    + 0.15 * s_conf + 0.10 * s_disp)
    sig["score_100"] = (100 * sig["score"]).round(1)
    sig["conviction"] = pd.cut(sig["score"], [-0.01, 0.4, 0.55, 0.7, 1.01],
                               labels=["faible", "moyenne", "bonne", "forte"])

    # ------------------------------------------------- P&L et couverture
    mult = spec.multiplier
    n = max(1, int(cfg.contracts))
    sign = np.where(sig["side"] == "ACHAT", 1.0, -1.0)

    sig["contracts"] = n
    sig["notional_prime"] = sig["exec_price"] * mult * n
    sig["edge_points"] = sig["edge"]
    sig["edge_ccy"] = sig["edge"] * mult * n
    sig["edge_bp_capital"] = np.where(cfg.capital > 0,
                                      1e4 * sig["edge_ccy"] / cfg.capital, np.nan)

    # couverture delta : nombre d'unites d'indice a vendre/acheter
    sig["delta_position"] = sign * sig["delta"] * mult * n
    sig["hedge_units"] = -sig["delta_position"]
    sig["hedge_notional"] = sig["hedge_units"] * spot
    sig["gamma_position"] = sign * sig["gamma"] * mult * n
    sig["vega_position"] = sign * sig["vega"] * mult * n
    sig["theta_position"] = sign * sig["theta"] * mult * n

    # portage : le theta paye (ou encaisse) par jour, une fois couvert en delta
    sig["theta_par_jour_ccy"] = sig["theta_position"]
    sig["jours_pour_manger_edge"] = np.where(
        sig["theta_position"] < 0, sig["edge_ccy"] / -sig["theta_position"], np.inf)

    # rendement de la convergence : si la vol revient a la juste valeur
    sig["pnl_si_convergence"] = sig["edge_ccy"]
    sig["pnl_si_mi_chemin"] = 0.5 * sig["edge_ccy"]
    # perte si la vol s'ecarte encore d'autant
    sig["pnl_si_divergence"] = -sig["edge_ccy"]

    sig["currency"] = spec.currency
    sig["multiplier"] = mult
    sig["index"] = spec.code
    sig["reference_model"] = LABELS.get(ref, ref)
    sig["ticket"] = sig.apply(lambda r: _ticket(r, spec), axis=1)
    sig["rationale"] = sig.apply(lambda r: _rationale(r, spec, cfg), axis=1)
    sig["carry"] = sig.apply(lambda r: carry_text(r, spec.currency), axis=1)

    cols = ["expiry", "dte", "strike", "cp", "side", "conviction", "score_100",
            "bid", "ask", "mid", "exec_price", "fair", "edge_points", "edge_pct",
            "iv", "iv_exec", "iv_fair", "edge_vol", "half_spread_vol",
            "n_confirmations", "models_checked", "model_dispersion_pct",
            "volume", "open_interest", "spread_pct", "moneyness", "k",
            "delta", "gamma", "vega", "theta", "forward",
            "contracts", "multiplier", "currency", "notional_prime", "edge_ccy",
            "edge_bp_capital", "delta_position", "hedge_units", "hedge_notional",
            "gamma_position", "vega_position", "theta_position",
            "jours_pour_manger_edge", "pnl_si_convergence", "pnl_si_mi_chemin",
            "pnl_si_divergence", "reference_model", "ticket", "rationale", "carry"]
    out = sig[[c for c in cols if c in sig.columns]].copy()
    out = out.sort_values("score_100", ascending=False).reset_index(drop=True)
    out.attrs["rejects"] = reject_counts
    out.attrs["n_candidates"] = int(len(d))
    out.attrs["config"] = cfg.to_dict()
    return out


def _ticket(r, spec) -> str:
    exp = pd.Timestamp(r["expiry"]).strftime("%d %b %Y")
    kind = "CALL" if r["cp"] == "C" else "PUT"
    return (f"{r['side']} {int(r['contracts'])} x {spec.option_root} {exp} "
            f"{r['strike']:.0f} {kind} @ {r['exec_price']:.2f}")


def _rationale(r, spec, cfg) -> str:
    sens = "sous-valorise" if r["side"] == "ACHAT" else "sur-valorise"
    return (
        f"Le marche traite cette option a {r['iv_exec'] * 100:.2f} % de vol "
        f"alors que la surface lissee donne {r['iv_fair'] * 100:.2f} % : "
        f"{abs(r['edge_vol']) * 100:.2f} points de vol {sens}, "
        f"soit {r['edge_points']:.2f} points d'indice = "
        f"{r['edge_ccy']:,.0f} {spec.currency} sur {int(r['contracts'])} contrat(s). "
        f"L'ecart depasse la demi-fourchette "
        f"({r['half_spread_vol'] * 100:.2f} pt de vol) et "
        f"{int(r['n_confirmations'])}/{int(r['models_checked'])} modele(s) "
        f"independant(s) confirment."
    ).replace(",", " ")


def carry_text(r, currency: str) -> str:
    """Phrase de portage : le theta joue-t-il pour ou contre la position ?"""
    th = r["theta_position"]
    if th >= 0:
        return (f"Portage favorable : la position encaisse {th:,.1f} {currency} "
                f"par jour tant que rien ne bouge.").replace(",", " ")
    days = r["jours_pour_manger_edge"]
    return (f"Portage defavorable : {-th:,.1f} {currency} par jour ; "
            f"l'ecart est entierement consomme en {days:.1f} jour(s) "
            f"si le marche ne converge pas.").replace(",", " ")


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "expiry", "dte", "strike", "cp", "side", "conviction", "score_100",
        "bid", "ask", "mid", "exec_price", "fair", "edge_points", "edge_pct",
        "iv", "iv_fair", "edge_vol", "edge_ccy", "ticket", "rationale"])


# ==========================================================================
#  Arbitrages statiques : violations qui ne dependent d'AUCUN modele
# ==========================================================================
def static_arbitrage(iv_table: pd.DataFrame, spot: float, index_code: str,
                     min_gain_ticks: float = 2.0,
                     min_volume: float = 10.0,
                     rate_bounds: tuple = (-0.02, 0.12)) -> pd.DataFrame:
    """Violations de bornes de non-arbitrage lisibles directement dans le carnet.

    Regle de lecture : une opportunite n'existe que si on peut la MONTER en
    payant les fourchettes. On achete donc toujours a l'ask et on vend
    toujours au bid, sur chaque jambe. C'est ce qui elimine les faux
    positifs classiques (un ecart de mid qui disparait des qu'on croise).

    Trois familles :

    * **Boite** (box spread) : long synthetique en K1, court synthetique en
      K2. Le payoff a l'echeance vaut exactement K2 - K1, quoi qu'il arrive.
      On en deduit un TAUX DE FINANCEMENT implicite ; s'il sort de bornes
      plausibles, c'est soit une opportunite, soit une cotation perimee.
    * **Vertical** : un call spread ne peut pas rapporter plus que
      df (K2 - K1) a la vente, ni couter moins que zero a l'achat.
    * **Papillon** : structure a payoff toujours positif ; si on l'achete
      en encaissant de l'argent, c'est un arbitrage sec.
    """
    spec = get_index(index_code)
    tick = spec.tick_size
    rows: List[dict] = []
    d = iv_table[(iv_table["bid"] > 0) & (iv_table["ask"] > 0)].copy()
    empty = pd.DataFrame(columns=["type", "expiry", "strike", "detail",
                                  "gain_points", "gain_ccy", "volume", "jambes"])
    if not len(d):
        return empty

    for exp, g in d.groupby("expiry"):
        T = float(g["T"].iloc[0])
        df_ = float(g["df"].iloc[0])
        calls = g[g["cp"] == "C"].set_index("strike")
        puts = g[g["cp"] == "P"].set_index("strike")
        exp_s = pd.Timestamp(exp).strftime("%Y-%m-%d")
        common = np.sort(calls.index.intersection(puts.index).to_numpy(float))

        # ---------------------------------------------------------- boites
        for i in range(len(common) - 1):
            K1, K2 = common[i], common[i + 1]
            c1, p1, c2, p2 = calls.loc[K1], puts.loc[K1], calls.loc[K2], puts.loc[K2]
            payoff = K2 - K1
            # achat de la boite : long synthetique K1, court synthetique K2
            cost = (c1["ask"] - p1["bid"]) - (c2["bid"] - p2["ask"])
            # vente de la boite
            proceeds = (c1["bid"] - p1["ask"]) - (c2["ask"] - p2["bid"])
            vol_min = float(min(c1["volume"] or 0, p1["volume"] or 0,
                                c2["volume"] or 0, p2["volume"] or 0))
            if cost <= 0 and payoff > 0:
                rows.append(dict(type="Boite (credit)", expiry=exp_s, strike=float(K1),
                                 detail=f"boite {K1:.0f}/{K2:.0f} achetee pour "
                                        f"{cost:.2f} et paie {payoff:.0f} a l'echeance",
                                 gain_points=float(payoff - cost), volume=vol_min,
                                 jambes=f"ACHAT call {K1:.0f} / VENTE put {K1:.0f} / "
                                        f"VENTE call {K2:.0f} / ACHAT put {K2:.0f}"))
                continue
            if proceeds > payoff + min_gain_ticks * tick:
                rows.append(dict(type="Boite (vente au-dessus du nominal)", expiry=exp_s,
                                 strike=float(K1),
                                 detail=f"boite {K1:.0f}/{K2:.0f} vendue {proceeds:.2f} "
                                        f"pour un remboursement de {payoff:.0f}",
                                 gain_points=float(proceeds - payoff), volume=vol_min,
                                 jambes=f"VENTE call {K1:.0f} / ACHAT put {K1:.0f} / "
                                        f"ACHAT call {K2:.0f} / VENTE put {K2:.0f}"))
                continue
            # taux de financement implicite de la boite
            if T > 0.02 and cost > 0 and payoff > 0 and vol_min >= min_volume:
                rate = float(-np.log(min(cost / payoff, 0.999999)) / T)
                if rate < rate_bounds[0] or rate > rate_bounds[1]:
                    gain = abs(payoff * np.exp(-0.5 * (rate_bounds[0] + rate_bounds[1]) * T)
                               - cost)
                    if gain > min_gain_ticks * tick:
                        rows.append(dict(
                            type="Boite (taux implicite aberrant)", expiry=exp_s,
                            strike=float(K1),
                            detail=f"boite {K1:.0f}/{K2:.0f} : taux implicite "
                                   f"{rate * 100:.2f} % (hors de "
                                   f"[{rate_bounds[0]*100:.0f} ; {rate_bounds[1]*100:.0f}] %)",
                            gain_points=float(gain), volume=vol_min,
                            jambes=f"boite {K1:.0f}/{K2:.0f}"))

        # -------------------------------------------------------- verticaux
        for side, tbl in (("call", calls), ("put", puts)):
            ks = np.sort(tbl.index.to_numpy(float))
            for i in range(len(ks) - 1):
                K1, K2 = ks[i], ks[i + 1]
                a, b = tbl.loc[K1], tbl.loc[K2]
                cap = df_ * (K2 - K1)
                vol_min = float(min(a["volume"] or 0, b["volume"] or 0))
                if side == "call":
                    # achat du spread (long K1, court K2) : cout paye
                    cost = a["ask"] - b["bid"]
                    # vente du spread : encaissement recu
                    proceeds = a["bid"] - b["ask"]
                else:
                    cost = b["ask"] - a["bid"]        # long K2, court K1
                    proceeds = b["bid"] - a["ask"]
                if cost < -min_gain_ticks * tick:
                    rows.append(dict(type="Vertical (credit anormal)", expiry=exp_s,
                                     strike=float(K1),
                                     detail=f"{side} spread {K1:.0f}/{K2:.0f} achete "
                                            f"en encaissant {-cost:.2f}",
                                     gain_points=float(-cost), volume=vol_min,
                                     jambes=f"ACHAT {side} "
                                            f"{K1 if side == 'call' else K2:.0f} / "
                                            f"VENTE {side} "
                                            f"{K2 if side == 'call' else K1:.0f}"))
                elif proceeds > cap + min_gain_ticks * tick:
                    rows.append(dict(type="Vertical (vente au-dessus du cap)", expiry=exp_s,
                                     strike=float(K1),
                                     detail=f"{side} spread {K1:.0f}/{K2:.0f} vendu "
                                            f"{proceeds:.2f} alors que la perte maximale "
                                            f"vaut {cap:.2f}",
                                     gain_points=float(proceeds - cap), volume=vol_min,
                                     jambes=f"VENTE {side} "
                                            f"{K1 if side == 'call' else K2:.0f} / "
                                            f"ACHAT {side} "
                                            f"{K2 if side == 'call' else K1:.0f}"))

        # --------------------------------------------------------- papillons
        for side, tbl in (("call", calls), ("put", puts)):
            ks = np.sort(tbl.index.to_numpy(float))
            for i in range(1, len(ks) - 1):
                K0, K1, K2 = ks[i - 1], ks[i], ks[i + 1]
                if abs((K1 - K0) - (K2 - K1)) > 1e-9:
                    continue
                lo, mid_, hi = tbl.loc[K0], tbl.loc[K1], tbl.loc[K2]
                cost = lo["ask"] + hi["ask"] - 2 * mid_["bid"]
                if cost < -min_gain_ticks * tick:
                    rows.append(dict(type="Papillon (credit)", expiry=exp_s,
                                     strike=float(K1),
                                     detail=f"papillon {side} {K0:.0f}/{K1:.0f}/{K2:.0f} "
                                            f"encaisse {-cost:.2f} et ne peut pas perdre",
                                     gain_points=float(-cost),
                                     volume=float(mid_["volume"] or 0),
                                     jambes=f"ACHAT {side} {K0:.0f} + ACHAT {side} {K2:.0f} "
                                            f"/ VENTE 2 x {side} {K1:.0f}"))

    out = pd.DataFrame(rows)
    if not len(out):
        return empty
    out = out[out["volume"].fillna(0) >= min_volume]
    if not len(out):
        return empty
    out["gain_ccy"] = out["gain_points"] * spec.multiplier
    out["currency"] = spec.currency
    return out.sort_values("gain_points", ascending=False).reset_index(drop=True)


def summarize(signals: pd.DataFrame, index_code: str) -> dict:
    spec = get_index(index_code)
    if not len(signals):
        return dict(n=0, currency=spec.currency,
                    rejects=signals.attrs.get("rejects", {}),
                    n_candidates=signals.attrs.get("n_candidates", 0))
    return dict(
        n=int(len(signals)),
        n_achat=int((signals["side"] == "ACHAT").sum()),
        n_vente=int((signals["side"] == "VENTE").sum()),
        edge_total_ccy=float(signals["edge_ccy"].sum()),
        edge_median_vol=float(signals["edge_vol"].median()),
        edge_max_vol=float(signals["edge_vol"].max()),
        score_median=float(signals["score_100"].median()),
        n_forte=int((signals["conviction"] == "forte").sum()),
        currency=spec.currency,
        rejects=signals.attrs.get("rejects", {}),
        n_candidates=signals.attrs.get("n_candidates", 0),
    )
