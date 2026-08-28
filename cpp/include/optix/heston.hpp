// =====================================================================
//  heston.hpp : pricing semi-analytique Heston + SABR
//   - fonction caracteristique (formulation "little trap" d'Albrecher,
//     numeriquement stable pour les longues maturites)
//   - formule de Lewis (2000) : integrale unique, quadrature de Gauss-Legendre
//   - Carr-Madan par FFT : toute une echelle de strikes en un seul passage
//   - Hagan et al. (2002) : vol implicite SABR (lognormal et normal)
// =====================================================================
#pragma once
#include "common.hpp"
#include "black_scholes.hpp"
#include "montecarlo.hpp"
#include <complex>

namespace optix {
namespace heston {

using cplx = std::complex<double>;
using mc::HestonParams;

// Fonction caracteristique du log-rendement sans derive : E[exp(i u ln(S_T/F))]
inline cplx cf_driftless(cplx u, double T, const HestonParams& p) {
    const cplx i(0.0, 1.0);
    const double xi2 = p.xi * p.xi;
    cplx a = p.kappa - p.rho * p.xi * i * u;
    cplx d = std::sqrt(a * a + xi2 * (i * u + u * u));
    // "little trap" : on choisit g = (a-d)/(a+d) pour eviter la discontinuite
    cplx g = (a - d) / (a + d);
    cplx edt = std::exp(-d * T);
    cplx C = p.kappa * p.theta / xi2
           * ((a - d) * T - 2.0 * std::log((1.0 - g * edt) / (1.0 - g)));
    cplx D = (a - d) / xi2 * (1.0 - edt) / (1.0 - g * edt);
    return std::exp(C + D * p.v0);
}

// ---------------------------------------------------------------------
// Noeuds et poids de Gauss-Legendre sur [-1,1] (Newton sur P_n)
// ---------------------------------------------------------------------
inline void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
    x.assign(n, 0.0); w.assign(n, 0.0);
    for (int i = 0; i < (n + 1) / 2; ++i) {
        double z = std::cos(PI * (i + 0.75) / (n + 0.5)), z1, pp = 1.0;
        for (int it = 0; it < 100; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 0; j < n; ++j) {
                double p3 = p2; p2 = p1;
                p1 = ((2.0 * j + 1.0) * z * p2 - j * p3) / (j + 1.0);
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            z1 = z; z = z1 - p1 / pp;
            if (std::fabs(z - z1) < 1e-15) break;
        }
        x[i] = -z; x[n - 1 - i] = z;
        w[i] = 2.0 / ((1.0 - z * z) * pp * pp);
        w[n - 1 - i] = w[i];
    }
}

// ---------------------------------------------------------------------
// Formule de Lewis : prix d'un call europeen sous Heston
//   C = e^{-rT} [ F - sqrt(F K)/pi * INT_0^inf Re( e^{iuX} phi(u - i/2) ) du/(u^2+1/4) ]
// avec X = ln(F/K). Integration sur [0, Umax] decoupee en panneaux.
// ---------------------------------------------------------------------
inline double call_lewis(double S, double K, double T, double r, double q,
                         const HestonParams& p, int n_nodes = 96,
                         double u_max = 200.0) {
    if (T <= EPS) return std::max(S - K, 0.0);
    const double F  = S * std::exp((r - q) * T);
    const double X  = std::log(F / K);
    const cplx   i(0.0, 1.0);

    static thread_local std::vector<double> gx, gw;
    static thread_local int cached = -1;
    if (cached != n_nodes) { gauss_legendre(n_nodes, gx, gw); cached = n_nodes; }

    const int panels = 8;
    const double h = u_max / panels;
    double integral = 0.0;
    for (int pn = 0; pn < panels; ++pn) {
        double a = pn * h, b = a + h;
        double c1 = 0.5 * (b - a), c2 = 0.5 * (b + a);
        for (int k = 0; k < n_nodes; ++k) {
            double u = c1 * gx[k] + c2;
            if (u < 1e-10) u = 1e-10;
            cplx phi = cf_driftless(u - 0.5 * i, T, p);
            double f = std::real(std::exp(i * u * X) * phi) / (u * u + 0.25);
            integral += c1 * gw[k] * f;
        }
    }
    double price = std::exp(-r * T) * (F - std::sqrt(F * K) / PI * integral);
    return std::max(price, 0.0);
}

inline double price(double S, double K, double T, double r, double q,
                    const HestonParams& p, OptionType type) {
    double c = call_lewis(S, K, T, r, q, p);
    if (type == OptionType::Call) return c;
    // parite call-put
    return c - S * std::exp(-q * T) + K * std::exp(-r * T);
}

// Grecques Heston par differences finies sur la formule semi-analytique
inline Greeks greeks(double S, double K, double T, double r, double q,
                     const HestonParams& p, OptionType type) {
    Greeks g;
    auto f = [&](double s, double t, double rr, double qq, HestonParams pp) {
        return price(s, K, t, rr, qq, pp, type);
    };
    const double hs = S * 1e-3, hr = 1e-4, hv = 1e-4;
    double p0 = f(S, T, r, q, p);
    g.price = p0;
    g.delta = (f(S+hs,T,r,q,p) - f(S-hs,T,r,q,p)) / (2*hs);
    g.gamma = (f(S+hs,T,r,q,p) - 2*p0 + f(S-hs,T,r,q,p)) / (hs*hs);
    HestonParams pu = p, pd = p;
    pu.v0 = p.v0 + hv; pd.v0 = std::max(p.v0 - hv, 1e-8);
    // vega ramene a une sensibilite en vol (dV/dsqrt(v0)) puis par point
    double dv0 = (f(S,T,r,q,pu) - f(S,T,r,q,pd)) / (pu.v0 - pd.v0);
    g.vega  = dv0 * 2.0 * std::sqrt(std::max(p.v0, 1e-12)) / 100.0;
    g.theta = (T > 2.0/365.0) ? (f(S, T - 1.0/365.0, r, q, p) - p0) : 0.0;
    g.rho     = (f(S,T,r+hr,q,p) - f(S,T,r-hr,q,p)) / (2*hr) / 100.0;
    g.epsilon = (f(S,T,r,q+hr,p) - f(S,T,r,q-hr,p)) / (2*hr) / 100.0;
    return g;
}

// ---------------------------------------------------------------------
// Carr-Madan : prix de calls sur une grille de strikes en un passage.
// Integration directe (pas de FFT) mais vectorisee sur les strikes :
// la CF n'est evaluee qu'une fois par noeud, ce qui domine le cout.
// ---------------------------------------------------------------------
inline std::vector<double> call_ladder(double S, double T, double r, double q,
                                       const HestonParams& p,
                                       const std::vector<double>& strikes,
                                       int n_nodes = 96, double u_max = 200.0) {
    const std::size_t m = strikes.size();
    std::vector<double> out(m, 0.0);
    if (T <= EPS) {
        for (std::size_t j = 0; j < m; ++j) out[j] = std::max(S - strikes[j], 0.0);
        return out;
    }
    const double F = S * std::exp((r - q) * T);
    const cplx i(0.0, 1.0);
    std::vector<double> gx, gw; gauss_legendre(n_nodes, gx, gw);
    const int panels = 8;
    const double h = u_max / panels;
    std::vector<double> integ(m, 0.0);
    for (int pn = 0; pn < panels; ++pn) {
        double a = pn * h, b = a + h;
        double c1 = 0.5 * (b - a), c2 = 0.5 * (b + a);
        for (int k = 0; k < n_nodes; ++k) {
            double u = c1 * gx[k] + c2;
            if (u < 1e-10) u = 1e-10;
            cplx phi = cf_driftless(u - 0.5 * i, T, p);
            double wgt = c1 * gw[k] / (u * u + 0.25);
            for (std::size_t j = 0; j < m; ++j) {
                double X = std::log(F / strikes[j]);
                integ[j] += wgt * std::real(std::exp(i * u * X) * phi);
            }
        }
    }
    for (std::size_t j = 0; j < m; ++j)
        out[j] = std::max(std::exp(-r * T)
               * (F - std::sqrt(F * strikes[j]) / PI * integ[j]), 0.0);
    return out;
}

// Condition de Feller : 2 kappa theta > xi^2 (variance strictement positive)
inline bool feller_ok(const HestonParams& p) {
    return 2.0 * p.kappa * p.theta > p.xi * p.xi;
}

} // namespace heston

// =====================================================================
//  SABR : dF = alpha F^beta dW,  d(alpha) = nu alpha dZ,  <dW,dZ> = rho
// =====================================================================
namespace sabr {

struct Params { double alpha = 0.2; double beta = 1.0;
                double rho = -0.3;  double nu = 0.4; };

// Vol implicite lognormale de Hagan et al. (2002), avec limite ATM
inline double implied_vol(double F, double K, double T, const Params& p) {
    const double a = p.alpha, b = p.beta, rho = p.rho, nu = p.nu;
    if (F <= EPS || K <= EPS || T <= EPS) return a;
    const double one_b = 1.0 - b;
    const double logFK = std::log(F / K);
    const double FKb   = std::pow(F * K, 0.5 * one_b);

    double A = a / (FKb * (1.0 + one_b*one_b/24.0*logFK*logFK
                         + std::pow(one_b, 4)/1920.0*std::pow(logFK, 4)));
    double B = 1.0 + (one_b*one_b/24.0 * a*a/(FKb*FKb)
                    + 0.25*rho*b*nu*a/FKb
                    + (2.0 - 3.0*rho*rho)/24.0 * nu*nu) * T;
    if (std::fabs(logFK) < 1e-9) {                   // cas ATM
        return a / std::pow(F, one_b) * B;
    }
    double z = nu / a * FKb * logFK;
    double xz = std::log((std::sqrt(1.0 - 2.0*rho*z + z*z) + z - rho) / (1.0 - rho));
    if (std::fabs(xz) < 1e-12) return A * B;
    return A * (z / xz) * B;
}

// Vol implicite normale (Bachelier) - utile quand les taux/forwards sont bas
inline double implied_vol_normal(double F, double K, double T, const Params& p) {
    const double a = p.alpha, b = p.beta, rho = p.rho, nu = p.nu;
    const double one_b = 1.0 - b;
    if (std::fabs(F - K) < 1e-9) {
        return a * std::pow(F, b)
             * (1.0 + ((-b*(2.0-b)*a*a)/(24.0*std::pow(F, 2.0-2.0*b))
                     + 0.25*rho*nu*a*b/std::pow(F, one_b)
                     + (2.0-3.0*rho*rho)/24.0*nu*nu) * T);
    }
    double FKb = std::pow(F * K, 0.5 * b);
    double logFK = std::log(F / K);
    double z = nu / a * std::pow(F * K, 0.5 * one_b) * logFK;
    double xz = std::log((std::sqrt(1.0 - 2.0*rho*z + z*z) + z - rho) / (1.0 - rho));
    double num = a * FKb * (1.0 + logFK*logFK/24.0 + std::pow(logFK,4)/1920.0);
    double den = 1.0 + one_b*one_b*logFK*logFK/24.0
                     + std::pow(one_b,4)*std::pow(logFK,4)/1920.0;
    double corr = 1.0 + ((-b*(2.0-b)*a*a)/(24.0*std::pow(F*K, one_b))
                       + 0.25*rho*nu*a*b/std::pow(F*K, 0.5*one_b)
                       + (2.0-3.0*rho*rho)/24.0*nu*nu) * T;
    return num / den * (std::fabs(xz) > 1e-12 ? z / xz : 1.0) * corr;
}

} // namespace sabr
} // namespace optix
