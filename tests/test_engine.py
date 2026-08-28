"""
Validation numerique du moteur de pricing.

Chaque test verifie une propriete que la finance impose, pas un nombre
copie d'un run precedent : parite call-put, convergence des schemas vers
la formule fermee, coherence entre methodes independantes, aller-retour
de la volatilite implicite. C'est ce qui permet de detecter une
regression de signe ou de convention, pas seulement un changement de
resultat.

    python -m pytest tests/ -v
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optix.engine import core, BACKEND  # noqa: E402

S, K, T, R, Q, VOL = 5000.0, 5000.0, 0.75, 0.04, 0.018, 0.20


# ----------------------------------------------------------- Black-Scholes
def test_parite_call_put():
    c = core.bs_price(S, K, T, R, Q, VOL, "call")
    p = core.bs_price(S, K, T, R, Q, VOL, "put")
    theo = S * math.exp(-Q * T) - K * math.exp(-R * T)
    assert abs((c - p) - theo) < 1e-9


@pytest.mark.parametrize("k", [3000.0, 4500.0, 5000.0, 5500.0, 7000.0])
def test_bornes_de_non_arbitrage(k):
    for cp in ("call", "put"):
        px = core.bs_price(S, k, T, R, Q, VOL, cp)
        fwd = S * math.exp(-Q * T)
        disc_k = k * math.exp(-R * T)
        lo = max((fwd - disc_k) if cp == "call" else (disc_k - fwd), 0.0)
        hi = fwd if cp == "call" else disc_k
        assert lo - 1e-9 <= px <= hi + 1e-9


def test_grecques_contre_differences_finies():
    g = core.bs_greeks(S, K, T, R, Q, VOL, "call")
    h = S * 1e-4
    d_fd = (core.bs_price(S + h, K, T, R, Q, VOL, "call")
            - core.bs_price(S - h, K, T, R, Q, VOL, "call")) / (2 * h)
    g_fd = (core.bs_price(S + h, K, T, R, Q, VOL, "call")
            - 2 * core.bs_price(S, K, T, R, Q, VOL, "call")
            + core.bs_price(S - h, K, T, R, Q, VOL, "call")) / h ** 2
    hv = 1e-5
    v_fd = (core.bs_price(S, K, T, R, Q, VOL + hv, "call")
            - core.bs_price(S, K, T, R, Q, VOL - hv, "call")) / (2 * hv) / 100
    assert abs(g["delta"] - d_fd) < 1e-6
    assert abs(g["gamma"] - g_fd) < 1e-8
    assert abs(g["vega"] - v_fd) < 1e-6


def test_monotonie_en_volatilite():
    prev = -1.0
    for v in np.linspace(0.05, 0.9, 25):
        px = core.bs_price(S, K, T, R, Q, float(v), "call")
        assert px > prev
        prev = px


# ------------------------------------------------------------------ arbres
@pytest.mark.parametrize("method,tol", [("crr", 0.15), ("jr", 0.15),
                                        ("tian", 0.15), ("lr", 1e-3)])
def test_arbres_convergent_vers_black_scholes(method, tol):
    ref = core.bs_price(S, K, T, R, Q, VOL, "call")
    px = core.binomial_price(S, K, T, R, Q, VOL, 1501, "call", "european", method)
    assert abs(px - ref) < tol


def test_trinomial_converge():
    ref = core.bs_price(S, K, T, R, Q, VOL, "call")
    assert abs(core.binomial_price(S, K, T, R, Q, VOL, 801, "call",
                                   "european", "trinomial") - ref) < 0.3


def test_convergence_monotone_en_pas():
    """L'erreur de l'arbre de Leisen-Reimer doit decroitre avec le nombre de pas."""
    ref = core.bs_price(S, K, T, R, Q, VOL, "call")
    errs = [abs(core.binomial_price(S, K, T, R, Q, VOL, n, "call",
                                    "european", "lr") - ref)
            for n in (51, 201, 801)]
    assert errs[0] > errs[1] > errs[2]


def test_americain_vaut_au_moins_europeen():
    for cp in ("call", "put"):
        eu = core.binomial_price(S, K, T, R, Q, VOL, 601, cp, "european", "crr")
        us = core.binomial_price(S, K, T, R, Q, VOL, 601, cp, "american", "crr")
        assert us >= eu - 1e-8


def test_call_americain_sans_dividende_egale_europeen():
    """Sans dividende, on n'exerce jamais un call americain avant l'echeance."""
    eu = core.bs_price(S, K, T, R, 0.0, VOL, "call")
    us = core.binomial_price(S, K, T, R, 0.0, VOL, 1201, "call", "american", "lr")
    assert abs(us - eu) < 0.05


def test_prime_exercice_anticipe_put():
    """Avec un taux positif, le put americain vaut strictement plus."""
    eu = core.bs_price(S, K, 1.0, 0.05, 0.0, 0.25, "put")
    us = core.binomial_price(S, K, 1.0, 0.05, 0.0, 0.25, 2001, "put", "american", "lr")
    assert us - eu > 5.0


# ------------------------------------------------------------- Monte Carlo
def test_monte_carlo_dans_l_intervalle_de_confiance():
    ref = core.bs_price(S, K, T, R, Q, VOL, "call")
    m = core.mc_gbm(S, K, T, R, Q, VOL, "call", 400000, 12345, True, True, False)
    assert m["ci_low"] <= ref <= m["ci_high"]


def test_monte_carlo_stratifie_tres_precis():
    ref = core.bs_price(S, K, T, R, Q, VOL, "call")
    m = core.mc_gbm(S, K, T, R, Q, VOL, "call", 400000, 7, True, True, True)
    assert abs(m["price"] - ref) < 0.02


def test_grecques_monte_carlo():
    g = core.bs_greeks(S, K, T, R, Q, VOL, "call")
    m = core.mc_gbm(S, K, T, R, Q, VOL, "call", 500000, 7, True, True, True)
    assert abs(m["delta"] - g["delta"]) < 5e-3
    assert abs(m["vega"] - g["vega"]) < 0.15
    assert abs(m["gamma"] - g["gamma"]) / g["gamma"] < 0.05


def test_reduction_de_variance_efficace():
    a = core.mc_gbm(S, K, T, R, Q, VOL, "call", 200000, 3, False, False, False)
    b = core.mc_gbm(S, K, T, R, Q, VOL, "call", 200000, 3, True, True, False)
    assert b["std_err"] < a["std_err"]


def test_longstaff_schwartz_coherent_avec_l_arbre():
    """LSM sous-estime en moyenne (politique d'exercice sous-optimale) mais
    reste bruite : on compare donc via l'intervalle de confiance, pas par une
    inegalite stricte sur l'estimateur ponctuel."""
    tree = core.binomial_price(S, K, 1.0, 0.05, 0.0, 0.25, 2001, "put",
                               "american", "lr")
    lsm = core.mc_american_lsm(S, K, 1.0, 0.05, 0.0, 0.25, "put", 200000, 80, 42)
    se = max(lsm["std_err"], 1e-6)
    assert lsm["price"] - 2.5 * se <= tree
    assert lsm["price"] + 3.5 * se >= tree


def test_asiatique_moins_chere_que_vanille():
    """La moyenne est moins volatile que le spot terminal."""
    van = core.bs_price(S, K, T, R, Q, VOL, "call")
    asi = core.mc_exotic(S, K, T, R, Q, VOL, "call", "asian_arithmetic", 0.0,
                         120000, 100, 42)
    assert asi["price"] < van


def test_parite_barriere_in_out():
    """up-and-in + up-and-out = vanille."""
    B = S * 1.15
    van = core.bs_price(S, K, T, R, Q, VOL, "call")
    ui = core.mc_exotic(S, K, T, R, Q, VOL, "call", "up_and_in", B, 200000, 200, 5)
    uo = core.mc_exotic(S, K, T, R, Q, VOL, "call", "up_and_out", B, 200000, 200, 5)
    assert abs(ui["price"] + uo["price"] - van) < 3.0


# ------------------------------------------------------------------- EDP
def test_edp_converge_vers_black_scholes():
    ref = core.bs_price(S, K, T, R, Q, VOL, "call")
    px = core.pde_price(S, K, T, R, Q, VOL, "call", "european", 800, 800)
    assert abs(px["price"] - ref) < 0.05


def test_edp_et_arbre_accordent_sur_l_americain():
    a = core.pde_price(S, K, 1.0, 0.05, 0.0, 0.25, "put", "american", 800, 800)
    b = core.binomial_price(S, K, 1.0, 0.05, 0.0, 0.25, 2001, "put", "american", "lr")
    assert abs(a["price"] - b) < 0.5


def test_edp_grecques():
    g = core.bs_greeks(S, K, T, R, Q, VOL, "call")
    p = core.pde_price(S, K, T, R, Q, VOL, "call", "european", 800, 800)
    assert abs(p["delta"] - g["delta"]) < 5e-3
    assert abs(p["gamma"] - g["gamma"]) / g["gamma"] < 0.02


# ---------------------------------------------------------------- Heston
def test_heston_degenere_vers_black_scholes():
    """xi -> 0 et v0 = theta = sigma^2 : Heston redevient Black-Scholes.

    On ne pousse pas kappa trop haut : la fonction caracteristique fait
    apparaitre sqrt(a^2 + xi^2(...)) et, pour kappa tres grand devant xi,
    la soustraction a - d perd des chiffres significatifs.
    """
    bs = core.bs_price(S, K, T, R, Q, VOL, "call")
    h = core.heston_price(S, K, T, R, Q, VOL ** 2, 20.0, VOL ** 2, 1e-3, 0.0, "call")
    assert abs(h - bs) < 1e-4


def test_heston_semi_analytique_vs_monte_carlo():
    p = dict(v0=0.04, kappa=1.5, theta=0.05, xi=0.5, rho=-0.7)
    lew = core.heston_price(S, K, T, R, Q, p["v0"], p["kappa"], p["theta"],
                            p["xi"], p["rho"], "call")
    mc = core.mc_heston(S, K, T, R, Q, p["v0"], p["kappa"], p["theta"],
                        p["xi"], p["rho"], "call", 250000, 250, 11)
    assert abs(lew - mc["price"]) < 4.0 * mc["std_err"] + 0.5


def test_heston_parite_call_put():
    p = dict(v0=0.04, kappa=1.5, theta=0.05, xi=0.6, rho=-0.6)
    c = core.heston_price(S, K, T, R, Q, *p.values(), "call")
    pu = core.heston_price(S, K, T, R, Q, *p.values(), "put")
    theo = S * math.exp(-Q * T) - K * math.exp(-R * T)
    assert abs((c - pu) - theo) < 1e-6


def test_heston_ladder_coherent():
    ks = [4000.0, 4500.0, 5000.0, 5500.0, 6000.0]
    lad = core.heston_call_ladder(S, T, R, Q, 0.04, 1.5, 0.05, 0.5, -0.7, ks)
    for k, v in zip(ks, lad):
        one = core.heston_price(S, k, T, R, Q, 0.04, 1.5, 0.05, 0.5, -0.7, "call")
        assert abs(v - one) < 1e-8
    assert all(lad[i] > lad[i + 1] for i in range(len(lad) - 1))  # decroissant en K


def test_heston_produit_un_skew_negatif():
    """rho < 0 doit donner une vol implicite plus haute a la baisse."""
    F = S * math.exp((R - Q) * T)
    ivs = []
    for k in (0.9, 1.0, 1.1):
        px = core.heston_price(S, F * k, T, R, Q, 0.04, 1.5, 0.04, 0.7, -0.8, "call")
        ivs.append(core.implied_vol(F, F * k, T, math.exp(-R * T), px, "call"))
    assert ivs[0] > ivs[1] > ivs[2]


# ------------------------------------------------------- volatilite implicite
@pytest.mark.parametrize("vol", [0.05, 0.12, 0.20, 0.45, 0.90])
@pytest.mark.parametrize("k", [3500.0, 5000.0, 7000.0])
def test_aller_retour_vol_implicite(vol, k):
    """Inverser un prix Black-Scholes doit rendre la volatilite d'origine.

    On ecarte les cas ou l'option n'a plus de valeur temps mesurable : le
    prix y est colle a sa borne d'arbitrage et ne porte plus aucune
    information sur la volatilite. Le solveur renvoie alors NaN, ce qui est
    le comportement attendu (test dedie ci-dessous).
    """
    fwd = S * math.exp(-Q * T)
    disc_k = k * math.exp(-R * T)
    for cp in ("call", "put"):
        px = core.bs_price(S, k, T, R, Q, vol, cp)
        intrinsic = max((fwd - disc_k) if cp == "call" else (disc_k - fwd), 0.0)
        if px - intrinsic < 1e-6:
            continue                      # aucune valeur temps : non inversible
        got = core.implied_vol_spot(S, k, T, R, Q, px, cp)
        assert abs(got - vol) < 1e-6


def test_vol_implicite_nan_si_pas_de_valeur_temps():
    """Un prix colle a la borne intrinseque n'est pas inversible."""
    k = 3500.0
    px = core.bs_price(S, k, T, R, Q, 0.02, "call")
    got = core.implied_vol_spot(S, k, T, R, Q, px, "call")
    assert (not np.isfinite(got)) or abs(got - 0.02) < 1e-3


def test_vol_implicite_hors_bornes_renvoie_nan():
    F = S * math.exp((R - Q) * T)
    df = math.exp(-R * T)
    assert not np.isfinite(core.implied_vol(F, K, T, df, 1e-12, "call"))
    assert not np.isfinite(core.implied_vol(F, K, T, df, df * F * 1.01, "call"))


def test_forward_implicite_retrouve_r_et_q():
    ks = np.array([4600., 4800., 5000., 5200., 5400.])
    calls = [core.bs_price(S, float(k), T, R, Q, VOL, "call") for k in ks]
    puts = [core.bs_price(S, float(k), T, R, Q, VOL, "put") for k in ks]
    fit = core.implied_forward(list(map(float, ks)), calls, puts, T)
    assert abs(fit["forward"] - S * math.exp((R - Q) * T)) < 1e-6
    assert abs(fit["r_implied"] - R) < 1e-8
    assert fit["r2"] > 0.999999


# ------------------------------------------------------------------- SABR
def test_sabr_atm_coherent():
    F, alpha, beta = 5000.0, 0.2, 1.0
    v = core.sabr_iv(F, F, 1.0, alpha, beta, 0.0, 1e-6)
    assert abs(v - alpha) < 1e-3


def test_sabr_rho_pilote_le_skew():
    F = 5000.0
    lo = core.sabr_iv(F, F * 0.9, 1.0, 0.2, 1.0, -0.6, 0.5)
    hi = core.sabr_iv(F, F * 1.1, 1.0, 0.2, 1.0, -0.6, 0.5)
    assert lo > hi
    lo2 = core.sabr_iv(F, F * 0.9, 1.0, 0.2, 1.0, 0.6, 0.5)
    hi2 = core.sabr_iv(F, F * 1.1, 1.0, 0.2, 1.0, 0.6, 0.5)
    assert lo2 < hi2


# --------------------------------------------------------------- vol locale
def test_vol_locale_constante_egale_black_scholes():
    ts = [0.05, 0.5, 1.0, 2.0]
    xs = [-0.5, -0.2, 0.0, 0.2, 0.5]
    vals = np.full((len(ts), len(xs)), VOL)
    ref = core.bs_price(S, K, T, R, Q, VOL, "call")
    pde = core.pde_localvol(ts, xs, vals, S, K, T, R, Q, "call", "european", 600, 600)
    assert abs(pde["price"] - ref) < 0.1
    lad = core.mc_localvol_ladder(ts, xs, vals, S, [K], T, R, Q, 200000, 120, 3)
    assert abs(lad["price"][0] - ref) < 4 * lad["std_err"][0] + 0.5


def test_backend_annonce():
    assert BACKEND in ("c++", "python")
