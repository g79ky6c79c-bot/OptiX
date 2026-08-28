// =====================================================================
//  montecarlo.hpp : moteurs Monte Carlo
//   - GBM europeen (antithetique + variable de controle + pathwise greeks)
//   - Heston, schema QE d'Andersen (2008) avec martingale correction
//   - Volatilite locale (surface de Dupire tabulee, log-Euler)
//   - Longstaff-Schwartz pour l'exercice americain
//   - Payoffs exotiques : asiatique, barriere, lookback, digitale
// =====================================================================
#pragma once
#include "common.hpp"
#include "black_scholes.hpp"
#include <random>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace optix {
namespace mc {

struct MCResult {
    double price    = 0.0;
    double std_err  = 0.0;   // erreur type de l'estimateur
    double ci_low   = 0.0;   // IC 95 %
    double ci_high  = 0.0;
    double delta    = 0.0;   // grecques pathwise (GBM uniquement)
    double gamma    = 0.0;
    double vega     = 0.0;
    long   n_paths  = 0;
    int    n_steps  = 0;
};

inline void finalize(MCResult& r, double sum, double sum2, long n) {
    r.price   = sum / n;
    double var = std::max(0.0, (sum2 / n - r.price * r.price)) / std::max(1L, n - 1) * n;
    r.std_err = std::sqrt(std::max(0.0, var / n));
    r.ci_low  = r.price - 1.959963985 * r.std_err;
    r.ci_high = r.price + 1.959963985 * r.std_err;
    r.n_paths = n;
}

// ---------------------------------------------------------------------
// 1) Europeen sous GBM : simulation exacte en une etape.
//    Reduction de variance : antithetique + variable de controle sur S_T.
//    Grecques par methode pathwise (delta, vega) et LRM-pathwise (gamma).
// ---------------------------------------------------------------------
inline MCResult gbm_european(double S, double K, double T, double r, double q,
                             double sigma, OptionType type, long n_paths,
                             unsigned long seed = 42, bool antithetic = true,
                             bool control_variate = true,
                             bool stratified = false) {
    const double phi   = (type == OptionType::Call) ? 1.0 : -1.0;
    const double drift = (r - q - 0.5 * sigma * sigma) * T;
    const double vol   = sigma * std::sqrt(T);
    const double disc  = std::exp(-r * T);

    double sum = 0.0, sum2 = 0.0, sumd = 0.0, sumg = 0.0, sumv = 0.0;
    double cv_sum = 0.0, cv_pay = 0.0, cv_s2 = 0.0, cv_cross = 0.0;
    const long n_draw = antithetic ? (n_paths + 1) / 2 : n_paths;
    long count = 0;

    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    std::vector<double> pays; pays.reserve(antithetic ? 2 * n_draw : n_draw);
    std::vector<double> sts;  sts.reserve(pays.capacity());

    for (long i = 0; i < n_draw; ++i) {
        // stratification : un tirage par strate de probabilite 1/n_draw
        double u = stratified
                 ? (static_cast<double>(i) + unif(gen)) / static_cast<double>(n_draw)
                 : unif(gen);
        u = std::min(1.0 - 1e-12, std::max(1e-12, u));
        double z = norm_inv(u);
        const int reps = antithetic ? 2 : 1;
        for (int a = 0; a < reps; ++a) {
            double zz = (a == 0) ? z : -z;
            double ST = S * std::exp(drift + vol * zz);
            double pay = std::max(phi * (ST - K), 0.0);
            double dpay = disc * pay;
            sum  += dpay; sum2 += dpay * dpay; ++count;
            pays.push_back(dpay); sts.push_back(disc * ST);
            // grecques pathwise
            double ind = (phi * (ST - K) > 0.0) ? 1.0 : 0.0;
            sumd += disc * phi * ind * ST / S;
            sumv += disc * phi * ind * ST * (zz * std::sqrt(T) - sigma * T);
            // gamma : estimateur du ratio de vraisemblance (le pathwise
            // ne s'applique pas, le payoff n'est pas deux fois derivable)
            sumg += dpay * ((zz * zz - 1.0) / (S * S * vol * vol)
                          -  zz / (S * S * vol));
            cv_sum += disc * ST; cv_pay += dpay;
            cv_s2  += (disc * ST) * (disc * ST);
            cv_cross += dpay * (disc * ST);
        }
    }
    MCResult res;
    if (control_variate && count > 2) {
        // beta optimal sur la variable de controle E[e^{-rT} S_T] = S e^{-qT}
        double n = static_cast<double>(count);
        double meanS = cv_sum / n, meanP = cv_pay / n;
        double covSP = cv_cross / n - meanS * meanP;
        double varS  = cv_s2   / n - meanS * meanS;
        double beta  = (varS > EPS) ? covSP / varS : 0.0;
        double target = S * std::exp(-q * T);
        double s = 0.0, s2 = 0.0;
        for (std::size_t i = 0; i < pays.size(); ++i) {
            double adj = pays[i] - beta * (sts[i] - target);
            s += adj; s2 += adj * adj;
        }
        finalize(res, s, s2, count);
    } else {
        finalize(res, sum, sum2, count);
    }
    res.delta = sumd / count;
    res.vega  = sumv / count / 100.0;
    res.gamma = sumg / count;
    res.n_steps = 1;
    return res;
}

// ---------------------------------------------------------------------
// 2) Heston : schema Quadratic-Exponential d'Andersen avec correction
//    de martingale sur le sous-jacent.
//    dS = (r-q) S dt + sqrt(v) S dW1
//    dv = kappa (theta - v) dt + xi sqrt(v) dW2,  corr(dW1,dW2) = rho
// ---------------------------------------------------------------------
struct HestonParams {
    double v0    = 0.04;
    double kappa = 1.5;
    double theta = 0.04;
    double xi    = 0.5;
    double rho   = -0.7;
};

inline MCResult heston_mc(double S, double K, double T, double r, double q,
                          const HestonParams& hp, OptionType type,
                          long n_paths, int n_steps, unsigned long seed = 42,
                          bool antithetic = true) {
    const double phi  = (type == OptionType::Call) ? 1.0 : -1.0;
    const double dt   = T / n_steps;
    const double disc = std::exp(-r * T);
    const double psi_c = 1.5;                        // seuil de bascule QE
    const double gamma1 = 0.5, gamma2 = 0.5;         // schema central
    const double K0 = -hp.rho * hp.kappa * hp.theta * dt / hp.xi;
    const double K1 = gamma1 * dt * (hp.kappa * hp.rho / hp.xi - 0.5) - hp.rho / hp.xi;
    const double K2 = gamma2 * dt * (hp.kappa * hp.rho / hp.xi - 0.5) + hp.rho / hp.xi;
    const double K3 = gamma1 * dt * (1.0 - hp.rho * hp.rho);
    const double K4 = gamma2 * dt * (1.0 - hp.rho * hp.rho);
    const double E  = std::exp(-hp.kappa * dt);

    double sum = 0.0, sum2 = 0.0;
    long count = 0;
    const long n_draw = antithetic ? (n_paths + 1) / 2 : n_paths;

    for (long i = 0; i < n_draw; ++i) {
        std::mt19937_64 gen(seed + 7919UL * static_cast<unsigned long>(i));
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        const int reps = antithetic ? 2 : 1;
        // memes uniformes pour la variance, gaussiennes opposees pour le spot
        std::vector<double> uv(n_steps), uz(n_steps);
        for (int s = 0; s < n_steps; ++s) { uv[s] = unif(gen); uz[s] = unif(gen); }

        for (int a = 0; a < reps; ++a) {
            double x = std::log(S), v = hp.v0;
            for (int s = 0; s < n_steps; ++s) {
                // --- pas de variance (QE) ---
                double m  = hp.theta + (v - hp.theta) * E;
                double s2 = v * hp.xi * hp.xi * E * (1.0 - E) / hp.kappa
                          + hp.theta * hp.xi * hp.xi * (1.0 - E) * (1.0 - E)
                            / (2.0 * hp.kappa);
                double psi = s2 / (m * m + EPS);
                double vnext;
                double U = uv[s];
                if (psi <= psi_c) {
                    double inv = 2.0 / psi;
                    double b2 = inv - 1.0 + std::sqrt(std::max(inv * (inv - 1.0), 0.0));
                    double b  = std::sqrt(std::max(b2, 0.0));
                    double aa = m / (1.0 + b2);
                    double zv = norm_inv(U);
                    vnext = aa * (b + zv) * (b + zv);
                } else {
                    double pp = (psi - 1.0) / (psi + 1.0);
                    double beta = (1.0 - pp) / (m + EPS);
                    vnext = (U <= pp) ? 0.0 : std::log((1.0 - pp) / (1.0 - U)) / beta;
                }
                // --- pas du log-spot ---
                double z = norm_inv(uz[s]);
                if (a == 1) z = -z;
                x += (r - q) * dt + K0 + K1 * v + K2 * vnext
                   + std::sqrt(std::max(K3 * v + K4 * vnext, 0.0)) * z;
                v = vnext;
            }
            double ST = std::exp(x);
            double pay = disc * std::max(phi * (ST - K), 0.0);
            sum += pay; sum2 += pay * pay; ++count;
        }
    }
    MCResult res;
    finalize(res, sum, sum2, count);
    res.n_steps = n_steps;
    return res;
}

// ---------------------------------------------------------------------
// 3) Volatilite locale : sigma_loc(t, x) tabulee, x = log(S/S0).
//    Discretisation log-Euler avec interpolation bilineaire.
// ---------------------------------------------------------------------
struct LocalVolGrid {
    std::vector<double> ts;      // maturites croissantes
    std::vector<double> xs;      // log-moneyness croissants, x = log(S/S0)
    std::vector<double> vals;    // taille ts.size()*xs.size(), row-major sur ts
    double S0 = 1.0;

    double at(double t, double S) const {
        double x = std::log(std::max(S, EPS) / S0);
        double v = interp_bilinear(ts, xs, vals, t, x);
        return std::min(3.0, std::max(0.01, v));   // bornes de securite
    }
};

inline MCResult localvol_mc(const LocalVolGrid& lv, double S, double K, double T,
                            double r, double q, OptionType type,
                            long n_paths, int n_steps, unsigned long seed = 42,
                            bool antithetic = true) {
    const double phi  = (type == OptionType::Call) ? 1.0 : -1.0;
    const double dt   = T / n_steps;
    const double sdt  = std::sqrt(dt);
    const double disc = std::exp(-r * T);
    double sum = 0.0, sum2 = 0.0;
    long count = 0;
    const long n_draw = antithetic ? (n_paths + 1) / 2 : n_paths;

    for (long i = 0; i < n_draw; ++i) {
        std::mt19937_64 gen(seed + 104729UL * static_cast<unsigned long>(i));
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        std::vector<double> us(n_steps);
        for (int s = 0; s < n_steps; ++s) us[s] = unif(gen);
        const int reps = antithetic ? 2 : 1;
        for (int a = 0; a < reps; ++a) {
            double St = S, t = 0.0;
            for (int s = 0; s < n_steps; ++s) {
                double z = norm_inv(us[s]);
                if (a == 1) z = -z;
                double sg = lv.at(t, St);
                St *= std::exp((r - q - 0.5 * sg * sg) * dt + sg * sdt * z);
                t += dt;
            }
            double pay = disc * std::max(phi * (St - K), 0.0);
            sum += pay; sum2 += pay * pay; ++count;
        }
    }
    MCResult res;
    finalize(res, sum, sum2, count);
    res.n_steps = n_steps;
    return res;
}

// ---------------------------------------------------------------------
// 3bis) Echelle de strikes en un seul jeu de trajectoires.
//   Simuler puis evaluer TOUS les strikes sur la meme distribution
//   terminale coute a peine plus cher qu'un seul strike, et garantit que
//   les prix obtenus sont mutuellement coherents (pas de bruit MC
//   different d'un strike a l'autre, donc pas de faux arbitrage papillon).
// ---------------------------------------------------------------------
struct LadderResult {
    std::vector<double> price;
    std::vector<double> std_err;
    long n_paths = 0;
    int  n_steps = 0;
};

inline LadderResult localvol_ladder(const LocalVolGrid& lv, double S,
                                    const std::vector<double>& strikes,
                                    double T, double r, double q,
                                    long n_paths, int n_steps,
                                    unsigned long seed = 42) {
    const std::size_t m = strikes.size();
    LadderResult out;
    out.price.assign(m, 0.0);
    out.std_err.assign(m, 0.0);
    const double dt = T / n_steps, sdt = std::sqrt(dt), disc = std::exp(-r * T);
    const long n_half = (n_paths + 1) / 2;
    std::vector<double> sum(m, 0.0), sum2(m, 0.0);
    long count = 0;

    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::vector<double> us(n_steps);
    for (long i = 0; i < n_half; ++i) {
        for (int s = 0; s < n_steps; ++s) us[s] = unif(gen);
        for (int a = 0; a < 2; ++a) {
            double St = S, t = 0.0;
            for (int s = 0; s < n_steps; ++s) {
                double z = norm_inv(us[s]);
                if (a == 1) z = -z;
                double sg = lv.at(t, St);
                St *= std::exp((r - q - 0.5 * sg * sg) * dt + sg * sdt * z);
                t += dt;
            }
            for (std::size_t j = 0; j < m; ++j) {
                double pay = disc * std::max(St - strikes[j], 0.0);
                sum[j] += pay; sum2[j] += pay * pay;
            }
            ++count;
        }
    }
    for (std::size_t j = 0; j < m; ++j) {
        double mean = sum[j] / count;
        double var = std::max(0.0, sum2[j] / count - mean * mean);
        out.price[j]   = mean;
        out.std_err[j] = std::sqrt(var / count);
    }
    out.n_paths = count; out.n_steps = n_steps;
    return out;
}

inline LadderResult gbm_ladder(double S, const std::vector<double>& strikes,
                               double T, double r, double q, double sigma,
                               long n_paths, unsigned long seed = 42) {
    const std::size_t m = strikes.size();
    LadderResult out;
    out.price.assign(m, 0.0); out.std_err.assign(m, 0.0);
    const double drift = (r - q - 0.5 * sigma * sigma) * T;
    const double vol = sigma * std::sqrt(T), disc = std::exp(-r * T);
    const long n_half = (n_paths + 1) / 2;
    std::vector<double> sum(m, 0.0), sum2(m, 0.0);
    long count = 0;
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    for (long i = 0; i < n_half; ++i) {
        double u = (static_cast<double>(i) + unif(gen)) / static_cast<double>(n_half);
        double z = norm_inv(std::min(1.0 - 1e-12, std::max(1e-12, u)));
        for (int a = 0; a < 2; ++a) {
            double ST = S * std::exp(drift + vol * (a == 0 ? z : -z));
            for (std::size_t j = 0; j < m; ++j) {
                double pay = disc * std::max(ST - strikes[j], 0.0);
                sum[j] += pay; sum2[j] += pay * pay;
            }
            ++count;
        }
    }
    for (std::size_t j = 0; j < m; ++j) {
        double mean = sum[j] / count;
        double var = std::max(0.0, sum2[j] / count - mean * mean);
        out.price[j] = mean;
        out.std_err[j] = std::sqrt(var / count);
    }
    out.n_paths = count; out.n_steps = 1;
    return out;
}

// ---------------------------------------------------------------------
// 4) Longstaff-Schwartz : option americaine par Monte Carlo
//    Base polynomiale de degre 3 sur les trajectoires dans la monnaie.
// ---------------------------------------------------------------------
inline MCResult longstaff_schwartz(double S, double K, double T, double r, double q,
                                   double sigma, OptionType type, long n_paths,
                                   int n_steps, unsigned long seed = 42) {
    const double phi  = (type == OptionType::Call) ? 1.0 : -1.0;
    const double dt   = T / n_steps;
    const double disc = std::exp(-r * dt);
    const double drift= (r - q - 0.5 * sigma * sigma) * dt;
    const double vol  = sigma * std::sqrt(dt);

    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    // Generation des trajectoires (antithetique)
    const long half = (n_paths + 1) / 2;
    const long N = 2 * half;
    std::vector<double> paths(static_cast<std::size_t>(N) * (n_steps + 1));
    auto P = [&](long i, int s) -> double& {
        return paths[static_cast<std::size_t>(i) * (n_steps + 1) + s]; };
    for (long i = 0; i < half; ++i) {
        P(2*i, 0) = S; P(2*i+1, 0) = S;
        for (int s = 1; s <= n_steps; ++s) {
            double z = norm_inv(unif(gen));
            P(2*i,   s) = P(2*i,   s-1) * std::exp(drift + vol * z);
            P(2*i+1, s) = P(2*i+1, s-1) * std::exp(drift - vol * z);
        }
    }
    // Cash-flows terminaux
    std::vector<double> cf(N), tex(N, static_cast<double>(n_steps));
    for (long i = 0; i < N; ++i) cf[i] = std::max(phi * (P(i, n_steps) - K), 0.0);

    const int deg = 3;
    for (int s = n_steps - 1; s >= 1; --s) {
        std::vector<long> itm;
        for (long i = 0; i < N; ++i)
            if (phi * (P(i, s) - K) > 0.0) itm.push_back(i);
        if (itm.size() < static_cast<std::size_t>(deg + 2)) {
            for (long i = 0; i < N; ++i) cf[i] *= disc;
            continue;
        }
        // regression moindres carres : Y = a0 + a1 x + a2 x^2 + a3 x^3
        const int m = deg + 1;
        std::vector<double> A(m * m, 0.0), b(m, 0.0);
        for (long idx : itm) {
            double x = P(idx, s) / K;                 // normalisation pour le conditionnement
            double y = cf[idx] * disc;
            double pw[4] = {1.0, x, x * x, x * x * x};
            for (int a2 = 0; a2 < m; ++a2) {
                b[a2] += pw[a2] * y;
                for (int c = 0; c < m; ++c) A[a2 * m + c] += pw[a2] * pw[c];
            }
        }
        // resolution par elimination de Gauss avec pivot partiel
        std::vector<double> coef(m, 0.0);
        {
            std::vector<double> M(A); std::vector<double> rhs(b);
            bool ok = true;
            for (int c = 0; c < m && ok; ++c) {
                int piv = c;
                for (int rr = c + 1; rr < m; ++rr)
                    if (std::fabs(M[rr*m+c]) > std::fabs(M[piv*m+c])) piv = rr;
                if (std::fabs(M[piv*m+c]) < 1e-12) { ok = false; break; }
                if (piv != c) {
                    for (int k = 0; k < m; ++k) std::swap(M[c*m+k], M[piv*m+k]);
                    std::swap(rhs[c], rhs[piv]);
                }
                for (int rr = c + 1; rr < m; ++rr) {
                    double f = M[rr*m+c] / M[c*m+c];
                    for (int k = c; k < m; ++k) M[rr*m+k] -= f * M[c*m+k];
                    rhs[rr] -= f * rhs[c];
                }
            }
            if (ok) {
                for (int rr = m - 1; rr >= 0; --rr) {
                    double acc = rhs[rr];
                    for (int k = rr + 1; k < m; ++k) acc -= M[rr*m+k] * coef[k];
                    coef[rr] = acc / M[rr*m+rr];
                }
            }
        }
        for (long i = 0; i < N; ++i) cf[i] *= disc;
        for (long idx : itm) {
            double x = P(idx, s) / K;
            double cont = coef[0] + coef[1]*x + coef[2]*x*x + coef[3]*x*x*x;
            double intr = phi * (P(idx, s) - K);
            if (intr > cont) cf[idx] = intr;
        }
    }
    double sum = 0.0, sum2 = 0.0;
    for (long i = 0; i < N; ++i) { double v = cf[i] * disc; sum += v; sum2 += v * v; }
    MCResult res;
    finalize(res, sum, sum2, N);
    res.n_steps = n_steps;
    return res;
}

// ---------------------------------------------------------------------
// 5) Payoffs exotiques sur GBM (bonus : structuration / couverture)
// ---------------------------------------------------------------------
enum class Exotic { AsianArithmetic = 0, AsianGeometric = 1,
                    UpAndOut = 2, DownAndOut = 3, UpAndIn = 4, DownAndIn = 5,
                    LookbackFixed = 6, Digital = 7 };

inline MCResult exotic_mc(double S, double K, double T, double r, double q,
                          double sigma, OptionType type, Exotic kind,
                          double barrier, long n_paths, int n_steps,
                          unsigned long seed = 42) {
    const double phi  = (type == OptionType::Call) ? 1.0 : -1.0;
    const double dt   = T / n_steps;
    const double disc = std::exp(-r * T);
    const double drift= (r - q - 0.5 * sigma * sigma) * dt;
    const double vol  = sigma * std::sqrt(dt);
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    double sum = 0.0, sum2 = 0.0;
    const long half = (n_paths + 1) / 2;
    long count = 0;
    for (long i = 0; i < half; ++i) {
        std::vector<double> zs(n_steps);
        for (int s = 0; s < n_steps; ++s) zs[s] = norm_inv(unif(gen));
        for (int a = 0; a < 2; ++a) {
            double St = S, arith = 0.0, geo = 0.0;
            double mx = S, mn = S; bool touched_up = false, touched_dn = false;
            for (int s = 0; s < n_steps; ++s) {
                double z = (a == 0) ? zs[s] : -zs[s];
                St *= std::exp(drift + vol * z);
                arith += St; geo += std::log(St);
                mx = std::max(mx, St); mn = std::min(mn, St);
                if (St >= barrier) touched_up = true;
                if (St <= barrier) touched_dn = true;
            }
            double pay = 0.0;
            switch (kind) {
            case Exotic::AsianArithmetic:
                pay = std::max(phi * (arith / n_steps - K), 0.0); break;
            case Exotic::AsianGeometric:
                pay = std::max(phi * (std::exp(geo / n_steps) - K), 0.0); break;
            case Exotic::UpAndOut:
                pay = touched_up ? 0.0 : std::max(phi * (St - K), 0.0); break;
            case Exotic::DownAndOut:
                pay = touched_dn ? 0.0 : std::max(phi * (St - K), 0.0); break;
            case Exotic::UpAndIn:
                pay = touched_up ? std::max(phi * (St - K), 0.0) : 0.0; break;
            case Exotic::DownAndIn:
                pay = touched_dn ? std::max(phi * (St - K), 0.0) : 0.0; break;
            case Exotic::LookbackFixed:
                pay = (type == OptionType::Call) ? std::max(mx - K, 0.0)
                                                 : std::max(K - mn, 0.0); break;
            case Exotic::Digital:
                pay = (phi * (St - K) > 0.0) ? 1.0 : 0.0; break;
            }
            pay *= disc;
            sum += pay; sum2 += pay * pay; ++count;
        }
    }
    MCResult res;
    finalize(res, sum, sum2, count);
    res.n_steps = n_steps;
    return res;
}

} // namespace mc
} // namespace optix
