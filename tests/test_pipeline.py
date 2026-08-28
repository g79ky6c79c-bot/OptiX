"""
Tests de bout en bout : donnees -> surface -> modeles -> signaux.

Le generateur synthetique sert de banc d'essai : comme on connait la
surface qui a produit les prix ET les options volontairement mal cotees,
on peut verifier que la chaine de traitement les retrouve, et surtout
qu'elle n'invente rien la ou tout est propre.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optix.data import synthetic, optionsdx                     # noqa: E402
from optix.data.indices import get_index, list_indices          # noqa: E402
from optix.models import ivsurface as ivs, svi, dupire, sabr_calib as sc  # noqa: E402
from optix.analytics import signals as sig_mod                  # noqa: E402
from optix.engine import core                                   # noqa: E402


@pytest.fixture(scope="module")
def chain():
    return synthetic.generate("SPX", seed=99)


@pytest.fixture(scope="module")
def table(chain):
    return ivs.build(chain)


@pytest.fixture(scope="module")
def surface(table):
    return ivs.market_surface(table)


@pytest.fixture(scope="module")
def svi_surface(surface):
    return svi.calibrate_surface(surface)


# --------------------------------------------------------------- referentiel
def test_toutes_les_devises_sont_coherentes():
    for spec in list_indices():
        assert spec["multiplier"] > 0
        assert len(spec["currency"]) == 3
        assert spec["exercise"] in ("european", "american")


def test_le_dax_na_pas_de_dividende():
    """Le DAX est un indice de performance : dividendes reinvestis, q = 0."""
    assert get_index("DAX").typical_div_yield == 0.0
    assert get_index("CAC40").typical_div_yield > 0.02


def test_conversion_en_devise():
    cac = get_index("CAC40")
    assert cac.contract_value(215.0) == pytest.approx(2150.0)
    nk = get_index("NIKKEI")
    assert nk.contract_value(215.0) == pytest.approx(215000.0)


# ----------------------------------------------------------------- donnees
def test_aller_retour_format_optionsdx(tmp_path, chain):
    p = str(tmp_path / "test.csv")
    synthetic.to_optionsdx_csv(chain, p)
    back = optionsdx.load_files([p], index_code="SPX")
    assert abs(back.spot - chain.spot) < 1e-6
    assert back.data["expiry"].nunique() == chain.data["expiry"].nunique()
    assert back.data["open_interest"].sum() > 0
    # les prix doivent survivre a l'aller-retour
    a = chain.data.set_index(["expiry", "strike", "cp"])["bid"].sort_index()
    b = back.data.set_index(["expiry", "strike", "cp"])["bid"].sort_index()
    common = a.index.intersection(b.index)
    assert len(common) > 500
    assert np.nanmax(np.abs(a.loc[common].to_numpy()
                            - b.loc[common].to_numpy())) < 1e-6


def test_schema_normalise(chain):
    d = chain.data
    for c in ("quote_date", "expiry", "dte", "T", "strike", "cp", "bid", "ask",
              "mid", "moneyness", "log_m", "is_call"):
        assert c in d.columns
    assert set(d["cp"].unique()) <= {"C", "P"}
    assert (d["T"] >= 0).all()


# ------------------------------------------------------- forwards et vol
def test_forward_implicite_retrouve_les_parametres(chain):
    """Les prix ont ete generes avec un r et un q connus : on doit les retrouver."""
    fw = ivs.implied_forwards(chain)
    longs = fw[fw["T"] > 0.4]
    assert (longs["method"] == "parite call-put").all()
    assert abs(longs["r_implied"].median() - chain.meta["r_used"]) < 5e-4
    assert abs(longs["q_implied"].median() - chain.meta["q_used"]) < 5e-4
    assert (longs["fit_r2"] > 0.999).all()


def test_vol_implicite_retrouve_la_surface_source(table):
    """La vol inversee doit coincider avec celle qui a servi a generer les prix."""
    d = table.dropna(subset=["iv"])
    d = d[d["iv_provider"].notna() & (d["dte"] > 7)]
    err = (d["iv"] - d["iv_provider"]).abs()
    assert err.median() < 2e-3          # 0,2 point de vol
    assert (err < 0.02).mean() > 0.9


def test_vol_bid_ask_encadre_le_mid(table):
    d = table.dropna(subset=["iv", "iv_bid", "iv_ask"])
    assert len(d) > 100
    assert (d["iv_bid"] <= d["iv"] + 1e-9).mean() > 0.99
    assert (d["iv_ask"] >= d["iv"] - 1e-9).mean() > 0.99


def test_surface_de_marche_non_vide(surface):
    assert len(surface) > 200
    assert surface["iv"].between(0.02, 1.5).all()


def test_skew_saplatit_avec_la_maturite(surface):
    """Propriete empirique des indices, reproduite par le generateur."""
    term = ivs.atm_term_structure(surface)
    term = term.dropna(subset=["skew"])
    court = term[term["T"] < 0.15]["skew"].abs().mean()
    long_ = term[term["T"] > 0.7]["skew"].abs().mean()
    assert court > long_


# ------------------------------------------------------------------- SVI
def test_svi_ajuste_bien(svi_surface):
    rep = svi_surface.report()
    assert len(rep) >= 8
    assert rep["rmse_vol"].median() < 0.01      # 1 point de vol
    assert rep["butterfly_free"].all()


def test_svi_sans_arbitrage_calendaire(svi_surface):
    assert svi_surface.calendar_arbitrage()["n_violations"] == 0


def test_svi_derivees_analytiques(svi_surface):
    sl = svi_surface.slices[len(svi_surface.slices) // 2]
    ks = np.linspace(-0.2, 0.2, 21)
    h = 1e-5
    num1 = (sl.w(ks + h) - sl.w(ks - h)) / (2 * h)
    num2 = (sl.w(ks + h) - 2 * sl.w(ks) + sl.w(ks - h)) / h ** 2
    assert np.max(np.abs(sl.dw_dk(ks) - num1)) < 1e-6
    assert np.max(np.abs(sl.d2w_dk2(ks) - num2)) < 1e-3


def test_svi_densite_positive(svi_surface):
    for sl in svi_surface.slices:
        ks = np.linspace(sl.k_min, sl.k_max, 120)
        assert np.min(sl.density(ks)) > -1e-8


def test_interpolation_en_variance_totale_croissante(svi_surface):
    """w(k, T) doit croitre en T : c'est l'absence d'arbitrage calendaire."""
    ks = np.linspace(-0.15, 0.15, 21)
    Ts = np.linspace(0.05, float(svi_surface.Ts[-1]), 30)
    W = np.array([svi_surface.total_variance(ks, float(t)) for t in Ts])
    assert (np.diff(W, axis=0) > -1e-8).all()


# ------------------------------------------------------------- vol locale
def test_vol_locale_reprice_le_marche():
    """Test central : une surface de Dupire correcte doit rendre, par EDP,
    les memes prix que la surface implicite dont elle est issue.

    On part d'une surface PROPRE (sans mauvais prix injecte) : c'est la
    coherence mathematique de la formule de Dupire qu'on teste ici, pas la
    capacite de la grille a resoudre des dislocations isolees.
    """
    chain = synthetic.generate("SPX", seed=99, inject_mispricing=False)
    surface = ivs.market_surface(ivs.build(chain))
    svi_surface = svi.calibrate_surface(surface)
    fw = ivs.implied_forwards(chain)
    r = float(fw["r_implied"].median())
    q = float(fw["q_implied"].median())
    span = float(np.clip(np.nanpercentile(np.abs(surface["k"]), 98) * 1.2, 0.15, 0.9))
    lv = dupire.build_grid(svi_surface, chain.spot, r, q, t_max=1.0, x_span=span)
    assert not lv.arbitrage_flag
    ts, xs, vals = lv.as_core_grid()
    errs = []
    for mny in (0.92, 0.96, 1.0, 1.04, 1.08):
        for T in (0.25, 0.5, 1.0):
            K = chain.spot * mny
            F = chain.spot * np.exp((r - q) * T)
            iv = float(svi_surface.iv(np.array([np.log(K / F)]), T)[0])
            ref = core.bs_price(chain.spot, K, T, r, q, iv, "call")
            got = core.pde_localvol(ts, xs, vals, chain.spot, K, T, r, q,
                                    "call", "european", 500, 500)["price"]
            errs.append(abs(got / ref - 1))
    assert np.mean(errs) < 0.005         # 0,5 % en moyenne
    assert np.max(errs) < 0.015


# ------------------------------------------------------------------ SABR
def test_sabr_ajuste_bien(surface):
    sb = sc.calibrate_surface(surface, beta=0.5)
    rep = sb.report()
    assert len(rep) >= 8
    assert rep["rmse_vol"].median() < 0.012


# ---------------------------------------------------------------- signaux
def test_signaux_retrouvent_les_mauvais_prix():
    """Verite terrain : on connait les options volontairement mal cotees."""
    from optix.pipeline import Analysis, RunSettings
    cs = synthetic.generate("SPX", seed=99)
    truth = pd.DataFrame(cs.meta["mispriced_truth"])
    assert len(truth) > 5

    st = RunSettings(heston_enabled=False, localvol_enabled=False,
                     models=["bs_flat", "bs_svi", "sabr"])
    a = Analysis("SPX", source="synthetic", settings=st, seed=99)
    a.run()
    assert a.ready
    sig = a.signals(sig_mod.SignalConfig(confirm_models=["sabr"]))

    found = set(zip(sig["strike"].round(0), sig["cp"]))
    expected = set(zip(truth["strike"].round(0), truth["cp"]))
    assert len(found & expected) >= 3, "aucun mauvais prix retrouve"
    # aucune option correctement cotee ne doit remonter
    assert len(found - expected) == 0, f"faux positifs : {found - expected}"


def test_le_sens_du_signal_est_correct():
    from optix.pipeline import Analysis, RunSettings
    cs = synthetic.generate("SPX", seed=99)
    truth = pd.DataFrame(cs.meta["mispriced_truth"])
    st = RunSettings(heston_enabled=False, localvol_enabled=False,
                     models=["bs_flat", "bs_svi", "sabr"])
    a = Analysis("SPX", source="synthetic", settings=st, seed=99)
    a.run()
    sig = a.signals(sig_mod.SignalConfig(confirm_models=["sabr"]))
    tmap = {(round(r.strike), r.cp): r.direction for r in truth.itertuples()}
    for r in sig.itertuples():
        key = (round(r.strike), r.cp)
        if key in tmap:
            attendu = "ACHAT" if tmap[key] == "sous-valorise" else "VENTE"
            assert r.side == attendu, f"{key}: {r.side} au lieu de {attendu}"


def test_signaux_toujours_executables():
    """Un signal d'achat doit pouvoir etre achete a l'ask sous la juste valeur."""
    from optix.pipeline import Analysis, RunSettings
    st = RunSettings(heston_enabled=False, localvol_enabled=False,
                     models=["bs_flat", "bs_svi", "sabr"])
    a = Analysis("SPX", source="synthetic", settings=st, seed=99).run()
    sig = a.signals(sig_mod.SignalConfig(confirm_models=["sabr"]))
    for r in sig.itertuples():
        if r.side == "ACHAT":
            assert r.exec_price == pytest.approx(r.ask)
            assert r.fair > r.ask
        else:
            assert r.exec_price == pytest.approx(r.bid)
            assert r.fair < r.bid


def test_arbitrages_statiques_sur_donnees_propres():
    """Sans mauvais prix injecte, il ne doit rester aucun arbitrage."""
    cs = synthetic.generate("CAC40", seed=5, inject_mispricing=False)
    tbl = ivs.build(cs)
    arb = sig_mod.static_arbitrage(tbl, cs.spot, "CAC40")
    assert len(arb) == 0, arb.head().to_string()


def test_montants_dans_la_devise_de_l_indice():
    from optix.pipeline import Analysis, RunSettings
    st = RunSettings(heston_enabled=False, localvol_enabled=False,
                     models=["bs_flat", "bs_svi", "sabr"])
    a = Analysis("CAC40", source="synthetic", settings=st).run()
    sig = a.signals(sig_mod.SignalConfig(contracts=2))
    if len(sig):
        assert (sig["currency"] == "EUR").all()
        assert (sig["multiplier"] == 10.0).all()
        ratio = sig["edge_ccy"] / (sig["edge_points"] * 10.0 * 2)
        assert np.allclose(ratio, 1.0)
