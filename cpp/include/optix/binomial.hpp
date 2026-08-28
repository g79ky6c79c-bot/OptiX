// =====================================================================
//  binomial.hpp : arbres binomiaux et trinomial
//  Parametrisations : CRR, Jarrow-Rudd, Tian, Leisen-Reimer
//  Exercice europeen ou americain, dividende continu q.
// =====================================================================
#pragma once
#include "common.hpp"
#include "black_scholes.hpp"

namespace optix {
namespace tree {

enum class Method { CRR = 0, JarrowRudd = 1, Tian = 2, LeisenReimer = 3, Trinomial = 4 };

// Inversion de Peizer-Pratt (methode 2) utilisee par Leisen-Reimer
inline double peizer_pratt(double z, int n) {
    const double nn = static_cast<double>(n);
    const double c  = z / (nn + 1.0 / 3.0 + 0.1 / (nn + 1.0));
    return 0.5 + (z < 0 ? -0.5 : 0.5)
         * std::sqrt(1.0 - std::exp(-c * c * (nn + 1.0 / 6.0)));
}

struct TreeResult {
    double price = 0.0;
    double delta = 0.0;
    double gamma = 0.0;
    double theta = 0.0;   // par jour
};

// ---------------------------------------------------------------------
// Arbre binomial generique. Renvoie prix + delta/gamma/theta lus dans
// l'arbre (technique de l'arbre etendu : on utilise les noeuds t=1 et t=2).
// ---------------------------------------------------------------------
inline TreeResult binomial(double S, double K, double T, double r, double q,
                           double sigma, int n, OptionType type,
                           Exercise ex, Method method = Method::CRR) {
    if (n < 3) n = 3;
    if (method == Method::LeisenReimer && n % 2 == 0) n += 1;  // LR exige n impair

    const double dt   = T / n;
    const double disc = std::exp(-r * dt);
    const double phi  = (type == OptionType::Call) ? 1.0 : -1.0;
    double u, d, p;

    switch (method) {
    case Method::JarrowRudd: {
        const double nu = r - q - 0.5 * sigma * sigma;
        u = std::exp(nu * dt + sigma * std::sqrt(dt));
        d = std::exp(nu * dt - sigma * std::sqrt(dt));
        p = 0.5;
        break;
    }
    case Method::Tian: {
        const double v = std::exp(sigma * sigma * dt);
        const double M = std::exp((r - q) * dt);
        u = 0.5 * M * v * (v + 1.0 + std::sqrt(v * v + 2.0 * v - 3.0));
        d = 0.5 * M * v * (v + 1.0 - std::sqrt(v * v + 2.0 * v - 3.0));
        p = (M - d) / (u - d);
        break;
    }
    case Method::LeisenReimer: {
        const double vsqrt = sigma * std::sqrt(T);
        const double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vsqrt;
        const double d2 = d1 - vsqrt;
        const double pp = peizer_pratt(d2, n);
        const double pd = peizer_pratt(d1, n);
        p = pp;
        u = std::exp((r - q) * dt) * pd / pp;
        d = (std::exp((r - q) * dt) - p * u) / (1.0 - p);
        break;
    }
    case Method::CRR:
    default: {
        u = std::exp(sigma * std::sqrt(dt));
        d = 1.0 / u;
        p = (std::exp((r - q) * dt) - d) / (u - d);
        break;
    }
    }
    p = std::min(1.0, std::max(0.0, p));   // garde-fou numerique

    // Valeurs terminales
    std::vector<double> v(n + 1);
    for (int i = 0; i <= n; ++i) {
        double ST = S * std::pow(u, i) * std::pow(d, n - i);
        v[i] = std::max(phi * (ST - K), 0.0);
    }
    // Remontee de l'arbre, memorisation des niveaux 2 et 1 pour les grecques
    double v20 = 0, v21 = 0, v22 = 0, v10 = 0, v11 = 0;
    for (int step = n - 1; step >= 0; --step) {
        for (int i = 0; i <= step; ++i) {
            v[i] = disc * (p * v[i + 1] + (1.0 - p) * v[i]);
            if (ex == Exercise::American) {
                double ST = S * std::pow(u, i) * std::pow(d, step - i);
                v[i] = std::max(v[i], phi * (ST - K));
            }
        }
        if (step == 2) { v20 = v[0]; v21 = v[1]; v22 = v[2]; }
        if (step == 1) { v10 = v[0]; v11 = v[1]; }
    }

    TreeResult res;
    res.price = v[0];
    const double S11 = S * u,     S10 = S * d;
    const double S22 = S * u * u, S21 = S * u * d, S20 = S * d * d;
    res.delta = (v11 - v10) / (S11 - S10);
    const double dU = (v22 - v21) / (S22 - S21);
    const double dD = (v21 - v20) / (S21 - S20);
    res.gamma = (dU - dD) / (0.5 * (S22 - S20));
    res.theta = (v21 - res.price) / (2.0 * dt) / 365.0;
    return res;
}

// Prix seul (plus rapide, pas de memorisation)
inline double binomial_price(double S, double K, double T, double r, double q,
                             double sigma, int n, OptionType type,
                             Exercise ex, Method method = Method::CRR) {
    return binomial(S, K, T, r, q, sigma, n, type, ex, method).price;
}

// Extrapolation de Richardson : combine n et n/2 pour accelerer la convergence
inline double binomial_richardson(double S, double K, double T, double r, double q,
                                  double sigma, int n, OptionType type,
                                  Exercise ex, Method method = Method::LeisenReimer) {
    double pn  = binomial_price(S, K, T, r, q, sigma, n,     type, ex, method);
    double pn2 = binomial_price(S, K, T, r, q, sigma, n / 2, type, ex, method);
    return 2.0 * pn - pn2;
}

// ---------------------------------------------------------------------
// Arbre trinomial (Boyle) : convergence plus lisse, utile pour l'americain
// ---------------------------------------------------------------------
inline TreeResult trinomial(double S, double K, double T, double r, double q,
                            double sigma, int n, OptionType type, Exercise ex) {
    if (n < 3) n = 3;
    const double dt   = T / n;
    const double disc = std::exp(-r * dt);
    const double phi  = (type == OptionType::Call) ? 1.0 : -1.0;
    const double dx   = sigma * std::sqrt(3.0 * dt);
    const double nu   = r - q - 0.5 * sigma * sigma;
    const double pu = 1.0/6.0 + (nu*nu*dt*dt + nu*dt*dx) / (2.0*dx*dx);
    const double pm = 2.0/3.0 -  nu*nu*dt*dt / (dx*dx);
    const double pd = 1.0/6.0 + (nu*nu*dt*dt - nu*dt*dx) / (2.0*dx*dx);

    const int sz = 2 * n + 1;
    std::vector<double> v(sz);
    for (int j = 0; j < sz; ++j) {
        double ST = S * std::exp((j - n) * dx);
        v[j] = std::max(phi * (ST - K), 0.0);
    }
    double v1m = 0, v1u = 0, v1d = 0;
    std::vector<double> vn(sz);
    for (int step = n - 1; step >= 0; --step) {
        // mise a jour hors-place : v[j-1] du pas courant ne doit pas
        // ecraser la valeur du pas suivant encore necessaire
        for (int j = n - step; j <= n + step; ++j) {
            double val = disc * (pu * v[j + 1] + pm * v[j] + pd * v[j - 1]);
            if (ex == Exercise::American) {
                double ST = S * std::exp((j - n) * dx);
                val = std::max(val, phi * (ST - K));
            }
            vn[j] = val;
        }
        for (int j = n - step; j <= n + step; ++j) v[j] = vn[j];
        if (step == 1) { v1d = v[n - 1]; v1m = v[n]; v1u = v[n + 1]; }
    }
    TreeResult res;
    res.price = v[n];
    const double Su = S * std::exp(dx), Sd = S * std::exp(-dx);
    res.delta = (v1u - v1d) / (Su - Sd);
    res.gamma = ((v1u - v1m) / (Su - S) - (v1m - v1d) / (S - Sd)) / (0.5 * (Su - Sd));
    res.theta = (v1m - res.price) / dt / 365.0;
    return res;
}

// Grecques completes : lecture dans l'arbre + bump pour vega/rho/epsilon
inline Greeks tree_greeks(double S, double K, double T, double r, double q,
                          double sigma, int n, OptionType type,
                          Exercise ex, Method method) {
    Greeks g;
    TreeResult base = (method == Method::Trinomial)
        ? trinomial(S, K, T, r, q, sigma, n, type, ex)
        : binomial (S, K, T, r, q, sigma, n, type, ex, method);
    g.price = base.price;
    g.delta = base.delta;
    g.gamma = base.gamma;
    g.theta = base.theta;

    auto px = [&](double s, double k, double t, double rr, double qq, double vv) {
        return (method == Method::Trinomial)
            ? trinomial(s, k, t, rr, qq, vv, n, type, ex).price
            : binomial_price(s, k, t, rr, qq, vv, n, type, ex, method);
    };
    const double hv = 0.01, hr = 1e-4;
    g.vega    = (px(S,K,T,r,q,sigma+hv) - px(S,K,T,r,q,std::max(sigma-hv,1e-6)))
              / (2.0 * hv) / 100.0;
    g.rho     = (px(S,K,T,r+hr,q,sigma) - px(S,K,T,r-hr,q,sigma)) / (2.0*hr) / 100.0;
    g.epsilon = (px(S,K,T,r,q+hr,sigma) - px(S,K,T,r,q-hr,sigma)) / (2.0*hr) / 100.0;
    // vanna / volga par differences croisees
    const double hs = S * 1e-3;
    g.vanna = (px(S+hs,K,T,r,q,sigma+hv) - px(S-hs,K,T,r,q,sigma+hv)
             - px(S+hs,K,T,r,q,sigma-hv) + px(S-hs,K,T,r,q,sigma-hv))
            / (4.0 * hs * hv) / 100.0;
    g.volga = (px(S,K,T,r,q,sigma+hv) - 2.0*base.price + px(S,K,T,r,q,std::max(sigma-hv,1e-6)))
            / (hv * hv) / 10000.0;
    return g;
}

// Frontiere d'exercice anticipe d'une option americaine (par pas de temps)
inline std::vector<double> exercise_boundary(double S, double K, double T,
                                             double r, double q, double sigma,
                                             int n, OptionType type) {
    if (n < 3) n = 3;
    const double dt = T / n, disc = std::exp(-r * dt);
    const double u = std::exp(sigma * std::sqrt(dt)), d = 1.0 / u;
    double p = (std::exp((r - q) * dt) - d) / (u - d);
    p = std::min(1.0, std::max(0.0, p));
    const double phi = (type == OptionType::Call) ? 1.0 : -1.0;

    std::vector<double> v(n + 1), boundary(n + 1, std::numeric_limits<double>::quiet_NaN());
    for (int i = 0; i <= n; ++i)
        v[i] = std::max(phi * (S * std::pow(u, i) * std::pow(d, n - i) - K), 0.0);
    boundary[n] = K;
    for (int step = n - 1; step >= 0; --step) {
        double best = std::numeric_limits<double>::quiet_NaN();
        for (int i = 0; i <= step; ++i) {
            double cont = disc * (p * v[i + 1] + (1.0 - p) * v[i]);
            double ST   = S * std::pow(u, i) * std::pow(d, step - i);
            double intr = phi * (ST - K);
            if (intr > cont) {
                v[i] = intr;
                // call : plus petit S exerce ; put : plus grand S exerce
                if (std::isnan(best)) best = ST;
                else best = (type == OptionType::Call) ? std::min(best, ST)
                                                       : std::max(best, ST);
            } else {
                v[i] = cont;
            }
        }
        boundary[step] = best;
    }
    return boundary;
}

} // namespace tree
} // namespace optix
