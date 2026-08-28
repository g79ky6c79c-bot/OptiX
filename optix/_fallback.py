"""
Moteur de repli NumPy/SciPy.

Ce module reimplemente, en Python pur, l'integralite de l'API exposee par
l'extension C++ ``optix_core``. Il sert de filet de securite : si la
compilation echoue (pas de compilateur, environnement verrouille...),
l'application reste 100 % fonctionnelle, simplement plus lente sur les
parties Monte Carlo et arbres.

Les signatures et les conventions (grecques par point de vol / de taux,
theta par jour, devise de l'indice) sont strictement identiques.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.optimize import brentq

__version__ = "1.0.0-python"
IS_FALLBACK = True

SQRT2PI = math.sqrt(2.0 * math.pi)


# scipy.stats.norm.cdf/pdf/ppf passent par la machinerie generique de
# rv_continuous : ~250x plus lent par appel scalaire que les ufuncs
# ndtr/ndtri de scipy.special (mesure : 27s vs 0.1s pour 200 000 appels).
# La calibration Heston et l'inversion de vol implicite font des centaines
# de milliers d'appels scalaires : avec norm.cdf, elles ne terminent
# simplement jamais dans un temps raisonnable.
class _Norm:
    cdf = staticmethod(ndtr)
    ppf = staticmethod(ndtri)

    @staticmethod
    def pdf(x):
        return np.exp(-0.5 * np.asarray(x, dtype=float) ** 2) / SQRT2PI


norm = _Norm()


def _is_call(t) -> bool:
    return str(t).lower().startswith("c")


# ---------------------------------------------------------------- Black-Scholes
def _d1d2(S, K, T, r, q, sigma):
    vsqrt = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / vsqrt
    return d1, d1 - vsqrt


def bs_price(S, K, T, r, q, sigma, type="call"):
    phi = 1.0 if _is_call(type) else -1.0
    if T <= 1e-12 or sigma <= 1e-12:
        return max(phi * (S * math.exp(-q * T) - K * math.exp(-r * T)), 0.0)
    d1, d2 = _d1d2(S, K, T, r, q, sigma)
    return float(phi * (S * math.exp(-q * T) * norm.cdf(phi * d1)
                        - K * math.exp(-r * T) * norm.cdf(phi * d2)))


def bs_greeks(S, K, T, r, q, sigma, type="call"):
    phi = 1.0 if _is_call(type) else -1.0
    out = dict(price=0.0, delta=0.0, gamma=0.0, vega=0.0, theta=0.0, rho=0.0,
               epsilon=0.0, vanna=0.0, volga=0.0, charm=0.0, speed=0.0, zomma=0.0)
    if T <= 1e-12 or sigma <= 1e-12:
        out["price"] = bs_price(S, K, T, r, q, sigma, type)
        out["delta"] = phi if phi * (S - K) > 0 else 0.0
        return out
    sq = math.sqrt(T)
    d1, d2 = _d1d2(S, K, T, r, q, sigma)
    dfq, dfr = math.exp(-q * T), math.exp(-r * T)
    nd1 = norm.pdf(d1)
    Nd1, Nd2 = norm.cdf(phi * d1), norm.cdf(phi * d2)
    out["price"] = float(phi * (S * dfq * Nd1 - K * dfr * Nd2))
    out["delta"] = float(phi * dfq * Nd1)
    out["gamma"] = float(dfq * nd1 / (S * sigma * sq))
    out["vega"] = float(S * dfq * nd1 * sq / 100.0)
    out["theta"] = float((-S * dfq * nd1 * sigma / (2 * sq)
                          + phi * q * S * dfq * Nd1
                          - phi * r * K * dfr * Nd2) / 365.0)
    out["rho"] = float(phi * K * T * dfr * Nd2 / 100.0)
    out["epsilon"] = float(-phi * S * T * dfq * Nd1 / 100.0)
    out["vanna"] = float(-dfq * nd1 * d2 / sigma / 100.0)
    out["volga"] = float(S * dfq * nd1 * sq * d1 * d2 / sigma / 10000.0)
    out["charm"] = float((phi * q * dfq * Nd1 - dfq * nd1
                          * (2 * (r - q) * T - d2 * sigma * sq)
                          / (2 * T * sigma * sq)) / 365.0)
    out["speed"] = float(-out["gamma"] / S * (d1 / (sigma * sq) + 1.0))
    out["zomma"] = float(out["gamma"] * (d1 * d2 - 1.0) / sigma / 100.0)
    return out


def bs_price_fwd(F, K, T, df, sigma, type="call"):
    phi = 1.0 if _is_call(type) else -1.0
    if T <= 1e-12 or sigma <= 1e-12:
        return float(df * max(phi * (F - K), 0.0))
    vsqrt = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sigma ** 2 * T) / vsqrt
    d2 = d1 - vsqrt
    return float(df * phi * (F * norm.cdf(phi * d1) - K * norm.cdf(phi * d2)))


def bs_price_vec(S, K, T, r, q, sigma, is_call):
    K, T, r, q, sigma = map(np.asarray, (K, T, r, q, sigma))
    phi = np.where(np.asarray(is_call) > 0, 1.0, -1.0)
    sigma = np.maximum(sigma, 1e-12)
    T = np.maximum(T, 1e-12)
    d1, d2 = _d1d2(S, K, T, r, q, sigma)
    return phi * (S * np.exp(-q * T) * norm.cdf(phi * d1)
                  - K * np.exp(-r * T) * norm.cdf(phi * d2))


def bs_greeks_vec(S, K, T, r, q, sigma, is_call):
    K, T, r, q, sigma = map(np.asarray, (K, T, r, q, sigma))
    phi = np.where(np.asarray(is_call) > 0, 1.0, -1.0)
    sigma = np.maximum(sigma, 1e-12)
    T = np.maximum(T, 1e-12)
    sq = np.sqrt(T)
    d1, d2 = _d1d2(S, K, T, r, q, sigma)
    dfq, dfr = np.exp(-q * T), np.exp(-r * T)
    nd1 = norm.pdf(d1)
    Nd1, Nd2 = norm.cdf(phi * d1), norm.cdf(phi * d2)
    price = phi * (S * dfq * Nd1 - K * dfr * Nd2)
    delta = phi * dfq * Nd1
    gamma = dfq * nd1 / (S * sigma * sq)
    vega = S * dfq * nd1 * sq / 100.0
    theta = (-S * dfq * nd1 * sigma / (2 * sq) + phi * q * S * dfq * Nd1
             - phi * r * K * dfr * Nd2) / 365.0
    rho = phi * K * T * dfr * Nd2 / 100.0
    vanna = -dfq * nd1 * d2 / sigma / 100.0
    volga = S * dfq * nd1 * sq * d1 * d2 / sigma / 10000.0
    charm = (phi * q * dfq * Nd1 - dfq * nd1
             * (2 * (r - q) * T - d2 * sigma * sq) / (2 * T * sigma * sq)) / 365.0
    return np.vstack([price, delta, gamma, vega, theta, rho, vanna, volga, charm])


def american_bs2002(S, K, T, r, q, sigma, type="call"):
    """Approximation de Bjerksund-Stensland (2002)."""
    if not _is_call(type):
        return american_bs2002(K, S, T, q, r, sigma, "call")
    b = r - q
    if b >= r:
        return bs_price(S, K, T, r, q, sigma, "call")
    v2 = sigma ** 2
    beta = (0.5 - b / v2) + math.sqrt((b / v2 - 0.5) ** 2 + 2 * r / v2)
    Binf = beta / (beta - 1.0) * K
    B0 = max(K, r / max(r - b, 1e-12) * K)
    ht = -(b * T + 2 * sigma * math.sqrt(T)) * B0 / (Binf - B0)
    I = B0 + (Binf - B0) * (1 - math.exp(ht))
    if S >= I:
        return S - K

    def phi_f(S_, T_, gamma, H, I_):
        lam = (-r + gamma * b + 0.5 * gamma * (gamma - 1) * v2) * T_
        d = -(math.log(S_ / H) + (b + (gamma - 0.5) * v2) * T_) / (sigma * math.sqrt(T_))
        kappa = 2 * b / v2 + (2 * gamma - 1)
        return (math.exp(lam) * S_ ** gamma
                * (norm.cdf(d) - (I_ / S_) ** kappa
                   * norm.cdf(d - 2 * math.log(I_ / S_) / (sigma * math.sqrt(T_)))))

    alpha = (I - K) * I ** (-beta)
    return float(alpha * S ** beta - alpha * phi_f(S, T, beta, I, I)
                 + phi_f(S, T, 1.0, I, I) - phi_f(S, T, 1.0, K, I)
                 - K * phi_f(S, T, 0.0, I, I) + K * phi_f(S, T, 0.0, K, I))


# ---------------------------------------------------------------------- Arbres
def _peizer_pratt(z, n):
    c = z / (n + 1.0 / 3.0 + 0.1 / (n + 1.0))
    return 0.5 + math.copysign(0.5, z) * math.sqrt(1 - math.exp(-c * c * (n + 1.0 / 6.0)))


def _tree_params(S, K, T, r, q, sigma, n, method):
    dt = T / n
    m = str(method).lower()
    if m in ("jr", "jarrow_rudd", "jarrowrudd"):
        nu = r - q - 0.5 * sigma ** 2
        u = math.exp(nu * dt + sigma * math.sqrt(dt))
        d = math.exp(nu * dt - sigma * math.sqrt(dt))
        p = 0.5
    elif m == "tian":
        v = math.exp(sigma ** 2 * dt)
        M = math.exp((r - q) * dt)
        u = 0.5 * M * v * (v + 1 + math.sqrt(v * v + 2 * v - 3))
        d = 0.5 * M * v * (v + 1 - math.sqrt(v * v + 2 * v - 3))
        p = (M - d) / (u - d)
    elif m in ("lr", "leisen_reimer"):
        vsqrt = sigma * math.sqrt(T)
        d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / vsqrt
        d2 = d1 - vsqrt
        p = _peizer_pratt(d2, n)
        u = math.exp((r - q) * dt) * _peizer_pratt(d1, n) / p
        d = (math.exp((r - q) * dt) - p * u) / (1 - p)
    else:  # CRR
        u = math.exp(sigma * math.sqrt(dt))
        d = 1.0 / u
        p = (math.exp((r - q) * dt) - d) / (u - d)
    return dt, u, d, min(1.0, max(0.0, p))


def binomial(S, K, T, r, q, sigma, n=500, type="call", exercise="european",
             method="crr"):
    if str(method).lower() == "trinomial":
        return _trinomial(S, K, T, r, q, sigma, n, type, exercise)
    n = max(3, int(n))
    if str(method).lower() in ("lr", "leisen_reimer") and n % 2 == 0:
        n += 1
    dt, u, d, p = _tree_params(S, K, T, r, q, sigma, n, method)
    disc = math.exp(-r * dt)
    phi = 1.0 if _is_call(type) else -1.0
    amer = str(exercise).lower().startswith("a")

    j = np.arange(n + 1)
    ST = S * u ** j * d ** (n - j)
    v = np.maximum(phi * (ST - K), 0.0)
    lvl = {}
    for step in range(n - 1, -1, -1):
        v = disc * (p * v[1:] + (1 - p) * v[:-1])
        if amer:
            jj = np.arange(step + 1)
            v = np.maximum(v, phi * (S * u ** jj * d ** (step - jj) - K))
        if step in (1, 2):
            lvl[step] = v.copy()
    price = float(v[0])
    S11, S10 = S * u, S * d
    S22, S21, S20 = S * u * u, S * u * d, S * d * d
    v11, v10 = lvl[1][1], lvl[1][0]
    v22, v21, v20 = lvl[2][2], lvl[2][1], lvl[2][0]
    delta = (v11 - v10) / (S11 - S10)
    gamma = ((v22 - v21) / (S22 - S21) - (v21 - v20) / (S21 - S20)) / (0.5 * (S22 - S20))
    theta = (v21 - price) / (2 * dt) / 365.0
    return dict(price=price, delta=float(delta), gamma=float(gamma), theta=float(theta))


def _trinomial(S, K, T, r, q, sigma, n, type, exercise):
    n = max(3, int(n))
    dt = T / n
    disc = math.exp(-r * dt)
    phi = 1.0 if _is_call(type) else -1.0
    amer = str(exercise).lower().startswith("a")
    dx = sigma * math.sqrt(3 * dt)
    nu = r - q - 0.5 * sigma ** 2
    pu = 1/6 + (nu*nu*dt*dt + nu*dt*dx) / (2*dx*dx)
    pm = 2/3 - nu*nu*dt*dt / (dx*dx)
    pd = 1/6 + (nu*nu*dt*dt - nu*dt*dx) / (2*dx*dx)
    j = np.arange(2 * n + 1)
    Sg = S * np.exp((j - n) * dx)
    v = np.maximum(phi * (Sg - K), 0.0)
    v1 = None
    for step in range(n - 1, -1, -1):
        lo, hi = n - step, n + step
        core = disc * (pu * v[lo+1:hi+2] + pm * v[lo:hi+1] + pd * v[lo-1:hi])
        if amer:
            core = np.maximum(core, phi * (Sg[lo:hi+1] - K))
        v = v.copy()
        v[lo:hi+1] = core
        if step == 1:
            v1 = (v[n-1], v[n], v[n+1])
    price = float(v[n])
    Su, Sd = S * math.exp(dx), S * math.exp(-dx)
    delta = (v1[2] - v1[0]) / (Su - Sd)
    gamma = ((v1[2]-v1[1])/(Su-S) - (v1[1]-v1[0])/(S-Sd)) / (0.5*(Su-Sd))
    return dict(price=price, delta=float(delta), gamma=float(gamma),
                theta=float((v1[1] - price) / dt / 365.0))


def binomial_price(S, K, T, r, q, sigma, n=500, type="call", exercise="european",
                   method="crr"):
    return binomial(S, K, T, r, q, sigma, n, type, exercise, method)["price"]


def binomial_richardson(S, K, T, r, q, sigma, n=500, type="call",
                        exercise="american", method="lr"):
    return (2 * binomial_price(S, K, T, r, q, sigma, n, type, exercise, method)
            - binomial_price(S, K, T, r, q, sigma, n // 2, type, exercise, method))


def binomial_convergence(S, K, T, r, q, sigma, ns, type="call",
                         exercise="european", method="crr"):
    return [binomial_price(S, K, T, r, q, sigma, int(nn), type, exercise, method)
            for nn in ns]


def tree_greeks(S, K, T, r, q, sigma, n=300, type="call", exercise="european",
                method="crr"):
    base = binomial(S, K, T, r, q, sigma, n, type, exercise, method)
    g = dict(price=base["price"], delta=base["delta"], gamma=base["gamma"],
             theta=base["theta"], rho=0.0, vega=0.0, epsilon=0.0,
             vanna=0.0, volga=0.0, charm=0.0, speed=0.0, zomma=0.0)

    def px(s=S, t=T, rr=r, qq=q, vv=sigma):
        return binomial_price(s, K, t, rr, qq, vv, n, type, exercise, method)

    hv, hr = 0.01, 1e-4
    g["vega"] = (px(vv=sigma + hv) - px(vv=max(sigma - hv, 1e-6))) / (2 * hv) / 100.0
    g["rho"] = (px(rr=r + hr) - px(rr=r - hr)) / (2 * hr) / 100.0
    g["epsilon"] = (px(qq=q + hr) - px(qq=q - hr)) / (2 * hr) / 100.0
    return g


def exercise_boundary(S, K, T, r, q, sigma, n=200, type="put"):
    n = max(3, int(n))
    dt = T / n
    disc = math.exp(-r * dt)
    u = math.exp(sigma * math.sqrt(dt)); d = 1 / u
    p = min(1.0, max(0.0, (math.exp((r - q) * dt) - d) / (u - d)))
    phi = 1.0 if _is_call(type) else -1.0
    j = np.arange(n + 1)
    v = np.maximum(phi * (S * u ** j * d ** (n - j) - K), 0.0)
    out = [float("nan")] * (n + 1)
    out[n] = K
    for step in range(n - 1, -1, -1):
        cont = disc * (p * v[1:] + (1 - p) * v[:-1])
        jj = np.arange(step + 1)
        ST = S * u ** jj * d ** (step - jj)
        intr = phi * (ST - K)
        ex = intr > cont
        v = np.where(ex, intr, cont)
        if ex.any():
            out[step] = float(ST[ex].min() if _is_call(type) else ST[ex].max())
    return out


# ---------------------------------------------------------------- Monte Carlo
def _mc_pack(vals, n_steps=1, delta=0.0, gamma=0.0, vega=0.0):
    n = len(vals)
    m = float(np.mean(vals))
    se = float(np.std(vals, ddof=1) / math.sqrt(n))
    return dict(price=m, std_err=se, ci_low=m - 1.96 * se, ci_high=m + 1.96 * se,
                delta=delta, gamma=gamma, vega=vega, n_paths=n, n_steps=n_steps)


def mc_gbm(S, K, T, r, q, sigma, type="call", n_paths=200000, seed=42,
           antithetic=True, control_variate=True, stratified=False):
    rng = np.random.default_rng(seed)
    phi = 1.0 if _is_call(type) else -1.0
    n_draw = (n_paths + 1) // 2 if antithetic else n_paths
    if stratified:
        u = (np.arange(n_draw) + rng.random(n_draw)) / n_draw
    else:
        u = rng.random(n_draw)
    z = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
    z = np.concatenate([z, -z]) if antithetic else z
    drift = (r - q - 0.5 * sigma ** 2) * T
    vol = sigma * math.sqrt(T)
    disc = math.exp(-r * T)
    ST = S * np.exp(drift + vol * z)
    pay = disc * np.maximum(phi * (ST - K), 0.0)
    ind = (phi * (ST - K) > 0).astype(float)
    delta = float(np.mean(disc * phi * ind * ST / S))
    vega = float(np.mean(disc * phi * ind * ST * (z * math.sqrt(T) - sigma * T)) / 100.0)
    gamma = float(np.mean(pay * ((z ** 2 - 1) / (S * S * vol * vol) - z / (S * S * vol))))
    if control_variate:
        cv = disc * ST
        beta = np.cov(pay, cv)[0, 1] / max(np.var(cv), 1e-30)
        pay = pay - beta * (cv - S * math.exp(-q * T))
    return _mc_pack(pay, 1, delta, gamma, vega)


def mc_heston(S, K, T, r, q, v0, kappa, theta, xi, rho, type="call",
              n_paths=100000, n_steps=100, seed=42):
    """Schema QE d'Andersen, vectorise sur les trajectoires."""
    rng = np.random.default_rng(seed)
    phi = 1.0 if _is_call(type) else -1.0
    n_half = (n_paths + 1) // 2
    dt = T / n_steps
    E = math.exp(-kappa * dt)
    g1 = g2 = 0.5
    K0 = -rho * kappa * theta * dt / xi
    K1 = g1 * dt * (kappa * rho / xi - 0.5) - rho / xi
    K2 = g2 * dt * (kappa * rho / xi - 0.5) + rho / xi
    K3 = g1 * dt * (1 - rho ** 2)
    K4 = g2 * dt * (1 - rho ** 2)
    x = np.full(2 * n_half, math.log(S))
    v = np.full(2 * n_half, float(v0))
    for _ in range(n_steps):
        U = np.tile(rng.random(n_half), 2)
        zh = norm.ppf(np.clip(rng.random(n_half), 1e-12, 1 - 1e-12))
        z = np.concatenate([zh, -zh])
        m = theta + (v - theta) * E
        s2 = (v * xi ** 2 * E * (1 - E) / kappa
              + theta * xi ** 2 * (1 - E) ** 2 / (2 * kappa))
        psi = s2 / np.maximum(m ** 2, 1e-300)
        vn = np.empty_like(v)
        lo = psi <= 1.5
        if lo.any():
            inv = 2.0 / psi[lo]
            b2 = inv - 1 + np.sqrt(np.maximum(inv * (inv - 1), 0))
            b = np.sqrt(np.maximum(b2, 0))
            a = m[lo] / (1 + b2)
            zv = norm.ppf(np.clip(U[lo], 1e-12, 1 - 1e-12))
            vn[lo] = a * (b + zv) ** 2
        hi = ~lo
        if hi.any():
            pp = (psi[hi] - 1) / (psi[hi] + 1)
            beta = (1 - pp) / np.maximum(m[hi], 1e-300)
            vn[hi] = np.where(U[hi] <= pp, 0.0,
                              np.log((1 - pp) / np.maximum(1 - U[hi], 1e-300)) / beta)
        x = (x + (r - q) * dt + K0 + K1 * v + K2 * vn
             + np.sqrt(np.maximum(K3 * v + K4 * vn, 0)) * z)
        v = vn
    ST = np.exp(x)
    return _mc_pack(math.exp(-r * T) * np.maximum(phi * (ST - K), 0.0), n_steps)


def mc_localvol(ts, xs, vals, S, K, T, r, q, type="call", n_paths=100000,
                n_steps=100, seed=42):
    from scipy.interpolate import RegularGridInterpolator
    ts = np.asarray(ts, float); xs = np.asarray(xs, float)
    vals = np.asarray(vals, float)
    itp = RegularGridInterpolator((ts, xs), vals, bounds_error=False, fill_value=None)
    rng = np.random.default_rng(seed)
    phi = 1.0 if _is_call(type) else -1.0
    n_half = (n_paths + 1) // 2
    dt = T / n_steps
    sdt = math.sqrt(dt)
    St = np.full(2 * n_half, float(S))
    t = 0.0
    for _ in range(n_steps):
        zh = norm.ppf(np.clip(rng.random(n_half), 1e-12, 1 - 1e-12))
        z = np.concatenate([zh, -zh])
        x = np.log(np.maximum(St, 1e-12) / S)
        pts = np.column_stack([np.full_like(x, min(max(t, ts[0]), ts[-1])),
                               np.clip(x, xs[0], xs[-1])])
        sg = np.clip(itp(pts), 0.01, 3.0)
        St = St * np.exp((r - q - 0.5 * sg ** 2) * dt + sg * sdt * z)
        t += dt
    return _mc_pack(math.exp(-r * T) * np.maximum(phi * (St - K), 0.0), n_steps)


def mc_american_lsm(S, K, T, r, q, sigma, type="put", n_paths=100000,
                    n_steps=50, seed=42):
    rng = np.random.default_rng(seed)
    phi = 1.0 if _is_call(type) else -1.0
    n_half = (n_paths + 1) // 2
    dt = T / n_steps
    disc = math.exp(-r * dt)
    drift = (r - q - 0.5 * sigma ** 2) * dt
    vol = sigma * math.sqrt(dt)
    zh = norm.ppf(np.clip(rng.random((n_half, n_steps)), 1e-12, 1 - 1e-12))
    z = np.vstack([zh, -zh])
    logp = np.cumsum(drift + vol * z, axis=1)
    paths = S * np.exp(logp)
    cf = np.maximum(phi * (paths[:, -1] - K), 0.0)
    for s in range(n_steps - 2, -1, -1):
        cf *= disc
        Sx = paths[:, s]
        itm = phi * (Sx - K) > 0
        if itm.sum() > 5:
            x = Sx[itm] / K
            A = np.vstack([np.ones_like(x), x, x ** 2, x ** 3]).T
            coef, *_ = np.linalg.lstsq(A, cf[itm], rcond=None)
            cont = A @ coef
            intr = phi * (Sx[itm] - K)
            ex = intr > cont
            idx = np.where(itm)[0][ex]
            cf[idx] = intr[ex]
    return _mc_pack(cf * disc, n_steps)


def mc_exotic(S, K, T, r, q, sigma, type="call", kind="asian_arithmetic",
              barrier=0.0, n_paths=100000, n_steps=100, seed=42):
    rng = np.random.default_rng(seed)
    phi = 1.0 if _is_call(type) else -1.0
    n_half = (n_paths + 1) // 2
    dt = T / n_steps
    drift = (r - q - 0.5 * sigma ** 2) * dt
    vol = sigma * math.sqrt(dt)
    zh = norm.ppf(np.clip(rng.random((n_half, n_steps)), 1e-12, 1 - 1e-12))
    z = np.vstack([zh, -zh])
    paths = S * np.exp(np.cumsum(drift + vol * z, axis=1))
    ST = paths[:, -1]
    k = str(kind).lower()
    if k == "asian_arithmetic":
        pay = np.maximum(phi * (paths.mean(axis=1) - K), 0)
    elif k == "asian_geometric":
        pay = np.maximum(phi * (np.exp(np.log(paths).mean(axis=1)) - K), 0)
    elif k in ("up_and_out", "up_and_in"):
        hit = (paths >= barrier).any(axis=1)
        base = np.maximum(phi * (ST - K), 0)
        pay = np.where(hit, 0, base) if k == "up_and_out" else np.where(hit, base, 0)
    elif k in ("down_and_out", "down_and_in"):
        hit = (paths <= barrier).any(axis=1)
        base = np.maximum(phi * (ST - K), 0)
        pay = np.where(hit, 0, base) if k == "down_and_out" else np.where(hit, base, 0)
    elif k == "lookback":
        pay = (np.maximum(paths.max(axis=1) - K, 0) if _is_call(type)
               else np.maximum(K - paths.min(axis=1), 0))
    else:  # digital
        pay = (phi * (ST - K) > 0).astype(float)
    return _mc_pack(math.exp(-r * T) * pay, n_steps)


# -------------------------------------------------------------------- Heston
def _heston_cf(u, T, v0, kappa, theta, xi, rho):
    """CF du log-rendement sans derive (formulation 'little trap')."""
    i = 1j
    a = kappa - rho * xi * i * u
    d = np.sqrt(a ** 2 + xi ** 2 * (i * u + u ** 2))
    g = (a - d) / (a + d)
    edt = np.exp(-d * T)
    C = kappa * theta / xi ** 2 * ((a - d) * T - 2 * np.log((1 - g * edt) / (1 - g)))
    D = (a - d) / xi ** 2 * (1 - edt) / (1 - g * edt)
    return np.exp(C + D * v0)


_GL = {}


def _gauss_legendre(n):
    if n not in _GL:
        _GL[n] = np.polynomial.legendre.leggauss(n)
    return _GL[n]


def _heston_call_array(S, T, r, q, v0, kappa, theta, xi, rho, strikes,
                       n_nodes=96, u_max=200.0, panels=8):
    strikes = np.atleast_1d(np.asarray(strikes, float))
    if T <= 1e-12:
        return np.maximum(S - strikes, 0.0)
    F = S * math.exp((r - q) * T)
    gx, gw = _gauss_legendre(n_nodes)
    h = u_max / panels
    integ = np.zeros_like(strikes)
    X = np.log(F / strikes)
    for p in range(panels):
        a, b = p * h, (p + 1) * h
        c1, c2 = 0.5 * (b - a), 0.5 * (b + a)
        u = np.maximum(c1 * gx + c2, 1e-10)
        phi = _heston_cf(u - 0.5j, T, v0, kappa, theta, xi, rho)
        w = c1 * gw / (u ** 2 + 0.25)
        integ += ((np.exp(1j * np.outer(X, u)) * phi[None, :]).real * w[None, :]).sum(axis=1)
    return np.maximum(math.exp(-r * T) * (F - np.sqrt(F * strikes) / math.pi * integ), 0.0)


def heston_price(S, K, T, r, q, v0, kappa, theta, xi, rho, type="call"):
    c = float(_heston_call_array(S, T, r, q, v0, kappa, theta, xi, rho, [K])[0])
    if _is_call(type):
        return c
    return c - S * math.exp(-q * T) + K * math.exp(-r * T)


def heston_call_ladder(S, T, r, q, v0, kappa, theta, xi, rho, strikes):
    return list(_heston_call_array(S, T, r, q, v0, kappa, theta, xi, rho, strikes))


def heston_greeks(S, K, T, r, q, v0, kappa, theta, xi, rho, type="call"):
    f = lambda s, t, rr, qq, vv: heston_price(s, K, t, rr, qq, vv, kappa, theta,
                                              xi, rho, type)
    hs, hr, hv = S * 1e-3, 1e-4, 1e-4
    p0 = f(S, T, r, q, v0)
    dv0 = (f(S, T, r, q, v0 + hv) - f(S, T, r, q, max(v0 - hv, 1e-8))) / (
        (v0 + hv) - max(v0 - hv, 1e-8))
    return dict(
        price=p0,
        delta=(f(S + hs, T, r, q, v0) - f(S - hs, T, r, q, v0)) / (2 * hs),
        gamma=(f(S + hs, T, r, q, v0) - 2 * p0 + f(S - hs, T, r, q, v0)) / hs ** 2,
        vega=dv0 * 2 * math.sqrt(max(v0, 1e-12)) / 100.0,
        theta=(f(S, T - 1 / 365, r, q, v0) - p0) if T > 2 / 365 else 0.0,
        rho=(f(S, T, r + hr, q, v0) - f(S, T, r - hr, q, v0)) / (2 * hr) / 100.0,
        epsilon=(f(S, T, r, q + hr, v0) - f(S, T, r, q - hr, v0)) / (2 * hr) / 100.0,
        vanna=0.0, volga=0.0, charm=0.0, speed=0.0, zomma=0.0)


def heston_feller(kappa, theta, xi):
    return 2 * kappa * theta > xi ** 2


# ---------------------------------------------------------------------- SABR
def sabr_iv(F, K, T, alpha, beta, rho, nu):
    return float(sabr_iv_vec(F, np.array([K], float), T, alpha, beta, rho, nu)[0])


def sabr_iv_vec(F, K, T, alpha, beta, rho, nu):
    K = np.maximum(np.asarray(K, float), 1e-12)
    one_b = 1.0 - beta
    logFK = np.log(F / K)
    FKb = (F * K) ** (0.5 * one_b)
    A = alpha / (FKb * (1 + one_b ** 2 / 24 * logFK ** 2
                        + one_b ** 4 / 1920 * logFK ** 4))
    B = 1 + (one_b ** 2 / 24 * alpha ** 2 / FKb ** 2
             + 0.25 * rho * beta * nu * alpha / FKb
             + (2 - 3 * rho ** 2) / 24 * nu ** 2) * T
    z = nu / alpha * FKb * logFK
    with np.errstate(divide="ignore", invalid="ignore"):
        xz = np.log((np.sqrt(1 - 2 * rho * z + z ** 2) + z - rho) / (1 - rho))
        ratio = np.where(np.abs(xz) < 1e-12, 1.0, z / xz)
    atm = alpha / F ** one_b * B
    return np.where(np.abs(logFK) < 1e-9, atm, A * ratio * B)


# ------------------------------------------------------------- Vol implicite
def implied_vol(F, K, T, df, price, type="call"):
    phi = 1.0 if _is_call(type) else -1.0
    if T <= 0 or F <= 0 or K <= 0 or df <= 0:
        return float("nan")
    lo = df * max(phi * (F - K), 0.0)
    hi = df * (F if phi > 0 else K)
    if not (lo + 1e-10 < price < hi - 1e-12):
        return float("nan")
    f = lambda s: bs_price_fwd(F, K, T, df, s, type) - price
    try:
        return float(brentq(f, 1e-6, 5.0, xtol=1e-10, maxiter=200))
    except Exception:
        return float("nan")


def implied_vol_spot(S, K, T, r, q, price, type="call"):
    return implied_vol(S * math.exp((r - q) * T), K, T, math.exp(-r * T), price, type)


def implied_vol_vec(F, K, T, df, price, is_call):
    F, K, T, df, price = map(lambda a: np.atleast_1d(np.asarray(a, float)),
                             (F, K, T, df, price))
    ic = np.atleast_1d(np.asarray(is_call))
    return np.array([implied_vol(F[i], K[i], T[i], df[i], price[i],
                                 "call" if ic[i] else "put") for i in range(len(K))])


def implied_forward(strikes, call_mid, put_mid, T):
    x = np.asarray(strikes, float)
    y = np.asarray(call_mid, float) - np.asarray(put_mid, float)
    ok = np.isfinite(y) & (np.asarray(call_mid, float) > 0) & (np.asarray(put_mid, float) > 0)
    if ok.sum() < 2:
        return dict(forward=0.0, df=1.0, r_implied=0.0, n_used=0, r2=0.0)
    slope, icept = np.polyfit(x[ok], y[ok], 1)
    df = -slope
    if df <= 0 or df > 1.5:
        df = 1.0
    pred = slope * x[ok] + icept
    sst = float(((y[ok] - y[ok].mean()) ** 2).sum())
    sse = float(((y[ok] - pred) ** 2).sum())
    return dict(forward=float(icept / df), df=float(df),
                r_implied=float(-math.log(df) / T) if T > 0 else 0.0,
                n_used=int(ok.sum()), r2=float(1 - sse / sst) if sst > 0 else 0.0)


# ----------------------------------------------------------------------- EDP
def _pde_core(S, K, T, r, q, sigma, type, exercise, n_space, n_time, lvfun=None):
    phi = 1.0 if _is_call(type) else -1.0
    amer = str(exercise).lower().startswith("a")
    sig_ref = lvfun(0.5 * T, S) if lvfun else sigma
    width = 6.0 * sig_ref * math.sqrt(max(T, 1e-6))
    xc = math.log(S) + (r - q - 0.5 * sig_ref ** 2) * T
    N, M = int(n_space), int(n_time)
    dx = 2 * width / N
    dt = T / M
    x = xc - width + dx * np.arange(N + 1)
    Sg = np.exp(x)
    V = np.maximum(phi * (Sg - K), 0.0)
    payoff = V.copy()
    V_at_dt = 0.0
    for n in range(M):
        t_rem = T - n * dt
        t_next = max(t_rem - dt, 0.0)
        th = 1.0 if n < 2 else 0.5
        sg = (np.clip(lvfun(t_next, Sg[1:N]), 0.01, 3.0) if lvfun
              else np.full(N - 1, sigma))
        s2 = sg ** 2
        nu = r - q - 0.5 * s2
        A = 0.5 * s2 / dx ** 2 - 0.5 * nu / dx
        B = -s2 / dx ** 2 - r
        C = 0.5 * s2 / dx ** 2 + 0.5 * nu / dx
        lower = -th * dt * A
        diag = 1 - th * dt * B
        upper = -th * dt * C
        rhs = V[1:N] + (1 - th) * dt * (A * V[0:N-1] + B * V[1:N] + C * V[2:N+1])
        if _is_call(type):
            lo, hi = 0.0, Sg[N] * math.exp(-q * t_next) - K * math.exp(-r * t_next)
        else:
            lo, hi = K * math.exp(-r * t_next) - Sg[0] * math.exp(-q * t_next), 0.0
        if amer:
            lo = max(lo, phi * (Sg[0] - K)); hi = max(hi, phi * (Sg[N] - K))
        lo, hi = max(lo, 0.0), max(hi, 0.0)
        rhs[0] += th * dt * A[0] * lo
        rhs[-1] += th * dt * C[-1] * hi
        # Thomas
        cp = np.empty(N - 1); dp = np.empty(N - 1)
        cp[0] = upper[0] / diag[0]; dp[0] = rhs[0] / diag[0]
        for i in range(1, N - 1):
            m = diag[i] - lower[i] * cp[i-1]
            cp[i] = upper[i] / m
            dp[i] = (rhs[i] - lower[i] * dp[i-1]) / m
        sol = np.empty(N - 1)
        sol[-1] = dp[-1]
        for i in range(N - 3, -1, -1):
            sol[i] = dp[i] - cp[i] * sol[i+1]
        Vn = np.empty(N + 1)
        Vn[0], Vn[N] = lo, hi
        Vn[1:N] = sol
        if amer:
            Vn = np.maximum(Vn, payoff)
        V = Vn
        if n == M - 2:
            V_at_dt = float(np.interp(S, Sg, V))
    price = float(np.interp(S, Sg, V))
    i = int(np.searchsorted(Sg, S)); i = min(max(i, 1), N - 1)
    Sm, S0, Sp = Sg[i-1], Sg[i], Sg[i+1]
    Vm, V0, Vp = V[i-1], V[i], V[i+1]
    delta = (Vp - Vm) / (Sp - Sm)
    gamma = 2 * ((Vp - V0)/(Sp - S0) - (V0 - Vm)/(S0 - Sm)) / (Sp - Sm)
    return dict(price=price, delta=float(delta), gamma=float(gamma),
                theta=float((V_at_dt - price) / dt / 365.0))


def pde_price(S, K, T, r, q, sigma, type="call", exercise="european",
              n_space=400, n_time=400):
    return _pde_core(S, K, T, r, q, sigma, type, exercise, n_space, n_time)


def pde_localvol(ts, xs, vals, S, K, T, r, q, type="call", exercise="european",
                 n_space=400, n_time=400):
    from scipy.interpolate import RegularGridInterpolator
    ts = np.asarray(ts, float); xs = np.asarray(xs, float)
    itp = RegularGridInterpolator((ts, xs), np.asarray(vals, float),
                                  bounds_error=False, fill_value=None)

    def lvfun(t, Sv):
        Sv = np.atleast_1d(Sv)
        xx = np.clip(np.log(np.maximum(Sv, 1e-12) / S), xs[0], xs[-1])
        tt = np.full_like(xx, min(max(t, ts[0]), ts[-1]))
        out = itp(np.column_stack([tt, xx]))
        return out if out.size > 1 else float(out[0])

    return _pde_core(S, K, T, r, q, 0.2, type, exercise, n_space, n_time, lvfun)


def mc_localvol_ladder(ts, xs, vals, S, strikes, T, r, q, n_paths=120000,
                       n_steps=100, seed=42):
    """Toute une echelle de strikes sur le meme jeu de trajectoires."""
    from scipy.interpolate import RegularGridInterpolator
    ts = np.asarray(ts, float); xs = np.asarray(xs, float)
    itp = RegularGridInterpolator((ts, xs), np.asarray(vals, float),
                                  bounds_error=False, fill_value=None)
    rng = np.random.default_rng(seed)
    n_half = (n_paths + 1) // 2
    dt = T / n_steps
    sdt = math.sqrt(dt)
    St = np.full(2 * n_half, float(S))
    t = 0.0
    for _ in range(n_steps):
        zh = norm.ppf(np.clip(rng.random(n_half), 1e-12, 1 - 1e-12))
        z = np.concatenate([zh, -zh])
        x = np.log(np.maximum(St, 1e-12) / S)
        pts = np.column_stack([np.full_like(x, min(max(t, ts[0]), ts[-1])),
                               np.clip(x, xs[0], xs[-1])])
        sg = np.clip(itp(pts), 0.01, 3.0)
        St = St * np.exp((r - q - 0.5 * sg ** 2) * dt + sg * sdt * z)
        t += dt
    disc = math.exp(-r * T)
    K = np.asarray(strikes, float)
    pay = disc * np.maximum(St[:, None] - K[None, :], 0.0)
    n = pay.shape[0]
    return dict(price=list(pay.mean(axis=0)),
                std_err=list(pay.std(axis=0, ddof=1) / math.sqrt(n)),
                n_paths=n, n_steps=n_steps)


def mc_gbm_ladder(S, strikes, T, r, q, sigma, n_paths=200000, seed=42):
    rng = np.random.default_rng(seed)
    n_half = (n_paths + 1) // 2
    u = (np.arange(n_half) + rng.random(n_half)) / n_half
    z = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
    z = np.concatenate([z, -z])
    ST = S * np.exp((r - q - 0.5 * sigma ** 2) * T + sigma * math.sqrt(T) * z)
    disc = math.exp(-r * T)
    K = np.asarray(strikes, float)
    pay = disc * np.maximum(ST[:, None] - K[None, :], 0.0)
    n = pay.shape[0]
    return dict(price=list(pay.mean(axis=0)),
                std_err=list(pay.std(axis=0, ddof=1) / math.sqrt(n)),
                n_paths=n, n_steps=1)


norm_cdf = lambda x: float(norm.cdf(x))
norm_pdf = lambda x: float(norm.pdf(x))
norm_inv = lambda p: float(norm.ppf(p))
