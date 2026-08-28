// =====================================================================
//  black_scholes.hpp : formule fermee de Black-Scholes-Merton
//  Convention indice : rendement de dividende continu q.
//  Toutes les grandeurs monetaires sont dans la devise de l'indice.
// =====================================================================
#pragma once
#include "common.hpp"

namespace optix {
namespace bs {

// Prix analytique
inline double price(double S, double K, double T, double r, double q,
                    double sigma, OptionType type) {
    const double phi = (type == OptionType::Call) ? 1.0 : -1.0;
    if (T <= EPS || sigma <= EPS) {                 // valeur intrinseque actualisee
        double fwd = S * std::exp(-q * T);
        double kd  = K * std::exp(-r * T);
        return std::max(phi * (fwd - kd), 0.0);
    }
    const double vsqrt = sigma * std::sqrt(T);
    const double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vsqrt;
    const double d2 = d1 - vsqrt;
    return phi * (S * std::exp(-q * T) * norm_cdf(phi * d1)
                - K * std::exp(-r * T) * norm_cdf(phi * d2));
}

// Prix + jeu complet de grecques (formules fermees, pas de differences finies)
inline Greeks greeks(double S, double K, double T, double r, double q,
                     double sigma, OptionType type) {
    Greeks g;
    const double phi = (type == OptionType::Call) ? 1.0 : -1.0;
    if (T <= EPS || sigma <= EPS) {
        g.price = price(S, K, T, r, q, sigma, type);
        g.delta = (phi * (S - K) > 0.0) ? phi : 0.0;
        return g;
    }
    const double sq    = std::sqrt(T);
    const double vsqrt = sigma * sq;
    const double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vsqrt;
    const double d2 = d1 - vsqrt;
    const double dfq = std::exp(-q * T);
    const double dfr = std::exp(-r * T);
    const double nd1 = norm_pdf(d1);
    const double Nd1 = norm_cdf(phi * d1);
    const double Nd2 = norm_cdf(phi * d2);

    g.price = phi * (S * dfq * Nd1 - K * dfr * Nd2);
    g.delta = phi * dfq * Nd1;
    g.gamma = dfq * nd1 / (S * vsqrt);
    g.vega  = S * dfq * nd1 * sq / 100.0;                       // par point de vol
    g.theta = (-S * dfq * nd1 * sigma / (2.0 * sq)
               + phi * q * S * dfq * Nd1
               - phi * r * K * dfr * Nd2) / 365.0;              // par jour calendaire
    g.rho     =  phi * K * T * dfr * Nd2 / 100.0;               // par point de taux
    g.epsilon = -phi * S * T * dfq * Nd1 / 100.0;               // par point de dividende
    g.vanna = -dfq * nd1 * d2 / sigma / 100.0;
    g.volga = S * dfq * nd1 * sq * d1 * d2 / sigma / 10000.0;
    g.charm = (phi * q * dfq * Nd1
               - dfq * nd1 * (2.0*(r - q)*T - d2*vsqrt) / (2.0*T*vsqrt)) / 365.0;
    g.speed = -g.gamma / S * (d1 / vsqrt + 1.0);
    g.zomma =  g.gamma * (d1 * d2 - 1.0) / sigma / 100.0;
    return g;
}

// Variante "forward" (Black 76) : utile quand on a un forward implicite
// extrait de la parite call-put plutot qu'un couple (S, q).
inline double price_fwd(double F, double K, double T, double df,
                        double sigma, OptionType type) {
    const double phi = (type == OptionType::Call) ? 1.0 : -1.0;
    if (T <= EPS || sigma <= EPS) return df * std::max(phi * (F - K), 0.0);
    const double vsqrt = sigma * std::sqrt(T);
    const double d1 = (std::log(F / K) + 0.5 * sigma * sigma * T) / vsqrt;
    const double d2 = d1 - vsqrt;
    return df * phi * (F * norm_cdf(phi * d1) - K * norm_cdf(phi * d2));
}

inline double vega_fwd(double F, double K, double T, double df, double sigma) {
    if (T <= EPS || sigma <= EPS) return 0.0;
    const double vsqrt = sigma * std::sqrt(T);
    const double d1 = (std::log(F / K) + 0.5 * sigma * sigma * T) / vsqrt;
    return df * F * norm_pdf(d1) * std::sqrt(T);
}

// -------------------------------------------------------------------
// Approximation de Bjerksund-Stensland (2002) pour un call americain
// avec dividende continu. Sert de reference rapide face a l'arbre.
// -------------------------------------------------------------------
namespace detail {
inline double bs_phi(double S, double T, double gamma, double H, double I,
                     double r, double b, double sigma) {
    double v2 = sigma * sigma;
    double lambda = (-r + gamma * b + 0.5 * gamma * (gamma - 1.0) * v2) * T;
    double d = -(std::log(S / H) + (b + (gamma - 0.5) * v2) * T) / (sigma * std::sqrt(T));
    double kappa = 2.0 * b / v2 + (2.0 * gamma - 1.0);
    return std::exp(lambda) * std::pow(S, gamma)
         * (norm_cdf(d) - std::pow(I / S, kappa)
            * norm_cdf(d - 2.0 * std::log(I / S) / (sigma * std::sqrt(T))));
}
} // namespace detail

inline double american_call_bs2002(double S, double K, double T,
                                   double r, double q, double sigma) {
    const double b = r - q;                  // cout de portage
    if (b >= r) return price(S, K, T, r, q, sigma, OptionType::Call); // jamais exerce
    const double v2 = sigma * sigma;
    const double beta = (0.5 - b / v2)
                      + std::sqrt(std::pow(b / v2 - 0.5, 2.0) + 2.0 * r / v2);
    const double Binf = beta / (beta - 1.0) * K;
    const double B0   = std::max(K, r / std::max(r - b, EPS) * K);
    const double ht   = -(b * T + 2.0 * sigma * std::sqrt(T)) * B0 / (Binf - B0);
    const double I    = B0 + (Binf - B0) * (1.0 - std::exp(ht));
    if (S >= I) return S - K;
    const double alpha = (I - K) * std::pow(I, -beta);
    return alpha * std::pow(S, beta)
         - alpha * detail::bs_phi(S, T, beta, I, I, r, b, sigma)
         +         detail::bs_phi(S, T, 1.0,  I, I, r, b, sigma)
         -         detail::bs_phi(S, T, 1.0,  K, I, r, b, sigma)
         -    K *  detail::bs_phi(S, T, 0.0,  I, I, r, b, sigma)
         +    K *  detail::bs_phi(S, T, 0.0,  K, I, r, b, sigma);
}

// Put americain par la symetrie de McDonald-Schroder
inline double american_bs2002(double S, double K, double T, double r,
                              double q, double sigma, OptionType type) {
    if (type == OptionType::Call) return american_call_bs2002(S, K, T, r, q, sigma);
    return american_call_bs2002(K, S, T, q, r, sigma);
}

} // namespace bs
} // namespace optix
