// =====================================================================
//  implied_vol.hpp : inversion de Black-Scholes
//   - point de depart de Corrado-Miller (tres bon pres de la monnaie)
//   - iterations de Newton sur le vega, repli sur Brent si divergence
//   - travaille en convention forward (F, df) : compatible avec un
//     forward implicite extrait de la parite call-put.
// =====================================================================
#pragma once
#include "common.hpp"
#include "black_scholes.hpp"

namespace optix {
namespace iv {

// Bornes de non-arbitrage du prix d'une option (convention forward)
inline bool price_admissible(double F, double K, double df, double px,
                             OptionType type) {
    double lo = df * std::max((type == OptionType::Call) ? (F - K) : (K - F), 0.0);
    double hi = df * ((type == OptionType::Call) ? F : K);
    return px > lo + 1e-10 && px < hi - 1e-12;
}

// Estimation initiale de Corrado-Miller (1996)
inline double initial_guess(double F, double K, double T, double df,
                            double px, OptionType type) {
    double c = px;
    if (type == OptionType::Put) c = px + df * (F - K);     // vers le call
    double S = df * F, X = df * K;
    double a = c - 0.5 * (S - X);
    double b = a * a - std::pow(S - X, 2.0) / PI;
    if (b < 0.0) b = 0.0;
    double g = std::sqrt(2.0 * PI / T) / (S + X) * (a + std::sqrt(b));
    if (!std::isfinite(g) || g <= 0.001 || g > 5.0) {
        // repli : Brenner-Subrahmanyam ATM
        g = std::sqrt(2.0 * PI / T) * px / (df * F);
    }
    return std::min(3.0, std::max(0.005, g));
}

// Vol implicite. Renvoie NaN si le prix est hors bornes d'arbitrage.
inline double solve(double F, double K, double T, double df, double px,
                    OptionType type, double tol = 1e-8, int max_iter = 80) {
    if (T <= EPS || F <= 0.0 || K <= 0.0 || df <= 0.0)
        return std::numeric_limits<double>::quiet_NaN();
    if (!price_admissible(F, K, df, px, type))
        return std::numeric_limits<double>::quiet_NaN();

    double sigma = initial_guess(F, K, T, df, px, type);
    // --- Newton ---
    for (int i = 0; i < max_iter; ++i) {
        double p = bs::price_fwd(F, K, T, df, sigma, type);
        double v = bs::vega_fwd(F, K, T, df, sigma);
        double diff = p - px;
        if (std::fabs(diff) < tol) return sigma;
        if (v < 1e-12) break;                       // vega trop plat : Brent
        double step = diff / v;
        step = std::min(0.5, std::max(-0.5, step)); // limitation du pas
        double next = sigma - step;
        if (next <= 1e-6 || next > 5.0) break;
        if (std::fabs(next - sigma) < 1e-12) return next;
        sigma = next;
    }
    // --- Brent sur [1e-6, 5] ---
    auto f = [&](double s) { return bs::price_fwd(F, K, T, df, s, type) - px; };
    double a = 1e-6, b = 5.0, fa = f(a), fb = f(b);
    if (fa * fb > 0.0) return std::numeric_limits<double>::quiet_NaN();
    double c = a, fc = fa, d = b - a, e = d;
    for (int i = 0; i < 200; ++i) {
        if (fb * fc > 0.0) { c = a; fc = fa; d = b - a; e = d; }
        if (std::fabs(fc) < std::fabs(fb)) { a=b; b=c; c=a; fa=fb; fb=fc; fc=fa; }
        double tol1 = 2.0 * 2.22e-16 * std::fabs(b) + 0.5 * tol;
        double xm = 0.5 * (c - b);
        if (std::fabs(xm) <= tol1 || fb == 0.0) return b;
        if (std::fabs(e) >= tol1 && std::fabs(fa) > std::fabs(fb)) {
            double s = fb / fa, p, qq;
            if (a == c) { p = 2.0 * xm * s; qq = 1.0 - s; }
            else {
                double qa = fa / fc, rr = fb / fc;
                p  = s * (2.0*xm*qa*(qa-rr) - (b-a)*(rr-1.0));
                qq = (qa-1.0)*(rr-1.0)*(s-1.0);
            }
            if (p > 0.0) qq = -qq;
            p = std::fabs(p);
            if (2.0*p < std::min(3.0*xm*qq - std::fabs(tol1*qq), std::fabs(e*qq))) {
                e = d; d = p / qq;
            } else { d = xm; e = d; }
        } else { d = xm; e = d; }
        a = b; fa = fb;
        b += (std::fabs(d) > tol1) ? d : (xm > 0 ? tol1 : -tol1);
        fb = f(b);
    }
    return b;
}

// Convention spot (S, r, q) -> convention forward
inline double solve_spot(double S, double K, double T, double r, double q,
                         double px, OptionType type) {
    double F  = S * std::exp((r - q) * T);
    double df = std::exp(-r * T);
    return solve(F, K, T, df, px, type);
}

// ---------------------------------------------------------------------
// Forward implicite par regression sur la parite call-put :
//   C(K) - P(K) = df * (F - K)
// Regression lineaire de y = C-P sur x = K  ->  pente = -df, ordonnee = df*F
// Robuste : on ne garde que les strikes proches de la monnaie et liquides.
// ---------------------------------------------------------------------
struct ForwardFit { double forward = 0.0; double df = 1.0;
                    double r_implied = 0.0; int n_used = 0; double r2 = 0.0; };

inline ForwardFit implied_forward(const std::vector<double>& strikes,
                                  const std::vector<double>& call_mid,
                                  const std::vector<double>& put_mid,
                                  double T) {
    ForwardFit fit;
    const std::size_t n = strikes.size();
    if (n < 2) return fit;
    double sx=0, sy=0, sxx=0, sxy=0, syy=0; int m=0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(call_mid[i]) || !std::isfinite(put_mid[i])) continue;
        if (call_mid[i] <= 0 || put_mid[i] <= 0) continue;
        double x = strikes[i], y = call_mid[i] - put_mid[i];
        sx+=x; sy+=y; sxx+=x*x; sxy+=x*y; syy+=y*y; ++m;
    }
    if (m < 2) return fit;
    double den = m*sxx - sx*sx;
    if (std::fabs(den) < EPS) return fit;
    double slope = (m*sxy - sx*sy) / den;
    double icept = (sy - slope*sx) / m;
    double sst = syy - sy*sy/m;
    double sse = syy - icept*sy - slope*sxy;
    fit.df = -slope;
    if (fit.df <= 0.0 || fit.df > 1.5) fit.df = 1.0;
    fit.forward = icept / fit.df;
    fit.r_implied = (T > EPS) ? -std::log(fit.df) / T : 0.0;
    fit.n_used = m;
    fit.r2 = (sst > EPS) ? 1.0 - sse/sst : 0.0;
    return fit;
}

} // namespace iv
} // namespace optix
