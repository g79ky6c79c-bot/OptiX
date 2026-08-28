// =====================================================================
//  OptiX  -  Moteur de pricing d'options sur indices
//  common.hpp : primitives numeriques partagees
// =====================================================================
#pragma once

#include <cmath>
#include <limits>
#include <vector>
#include <stdexcept>
#include <algorithm>

namespace optix {

constexpr double PI          = 3.14159265358979323846;
constexpr double INV_SQRT_2PI= 0.39894228040143267794;
constexpr double SQRT_2      = 1.41421356237309504880;
constexpr double EPS         = 1e-12;

enum class OptionType { Call = 0, Put = 1 };
enum class Exercise   { European = 0, American = 1 };

// ---------------------------------------------------------------------
// Densite et fonction de repartition de la loi normale centree reduite
// ---------------------------------------------------------------------
inline double norm_pdf(double x) noexcept {
    return INV_SQRT_2PI * std::exp(-0.5 * x * x);
}

inline double norm_cdf(double x) noexcept {
    // erfc est precis sur toute la droite reelle (pas de perte dans les queues)
    return 0.5 * std::erfc(-x / SQRT_2);
}

// ---------------------------------------------------------------------
// Inverse de la normale (algorithme d'Acklam, raffine par Halley)
// Utilise pour transformer des uniformes en gaussiennes (MC / quasi-MC)
// ---------------------------------------------------------------------
inline double norm_inv(double p) noexcept {
    if (p <= 0.0) return -std::numeric_limits<double>::infinity();
    if (p >= 1.0) return  std::numeric_limits<double>::infinity();

    static const double a[6] = {-3.969683028665376e+01,  2.209460984245205e+02,
                                -2.759285104469687e+02,  1.383577518672690e+02,
                                -3.066479806614716e+01,  2.506628277459239e+00};
    static const double b[5] = {-5.447609879822406e+01,  1.615858368580409e+02,
                                -1.556989798598866e+02,  6.680131188771972e+01,
                                -1.328068155288572e+01};
    static const double c[6] = {-7.784894002430293e-03, -3.223964580411365e-01,
                                -2.400758277161838e+00, -2.549732539343734e+00,
                                 4.374664141464968e+00,  2.938163982698783e+00};
    static const double d[4] = { 7.784695709041462e-03,  3.224671290700398e-01,
                                 2.445134137142996e+00,  3.754408661907416e+00};
    const double p_low = 0.02425, p_high = 1.0 - p_low;
    double x;
    if (p < p_low) {
        double q = std::sqrt(-2.0 * std::log(p));
        x = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
            ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    } else if (p <= p_high) {
        double q = p - 0.5, r = q * q;
        x = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q /
            (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0);
    } else {
        double q = std::sqrt(-2.0 * std::log(1.0 - p));
        x = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
             ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    }
    // un pas de Halley pour atteindre la precision machine
    double e = 0.5 * std::erfc(-x / SQRT_2) - p;
    double u = e * std::sqrt(2.0 * PI) * std::exp(0.5 * x * x);
    x = x - u / (1.0 + 0.5 * x * u);
    return x;
}

// ---------------------------------------------------------------------
// Structure de resultat : prix + jeu complet de sensibilites
// Les grecques sont exprimees dans la devise de l'indice.
// ---------------------------------------------------------------------
struct Greeks {
    double price = 0.0;
    double delta = 0.0;   // dV/dS
    double gamma = 0.0;   // d2V/dS2
    double vega  = 0.0;   // dV/dsigma, par point de vol (soit /100)
    double theta = 0.0;   // dV/dt, par jour calendaire
    double rho   = 0.0;   // dV/dr, par point de taux (soit /100)
    double epsilon = 0.0; // dV/dq, sensibilite au dividende (par point)
    double vanna = 0.0;   // d2V/dS dsigma
    double volga = 0.0;   // d2V/dsigma2
    double charm = 0.0;   // d(delta)/dt, par jour
    double speed = 0.0;   // d3V/dS3
    double zomma = 0.0;   // d(gamma)/dsigma
};

// Interpolation lineaire sur grille croissante
inline double interp_linear(const std::vector<double>& xs,
                            const std::vector<double>& ys, double x) {
    const std::size_t n = xs.size();
    if (n == 0) return 0.0;
    if (n == 1) return ys[0];
    if (x <= xs.front()) return ys.front();
    if (x >= xs.back())  return ys.back();
    std::size_t i = static_cast<std::size_t>(
        std::lower_bound(xs.begin(), xs.end(), x) - xs.begin());
    if (i == 0) return ys[0];
    double t = (x - xs[i-1]) / (xs[i] - xs[i-1]);
    return ys[i-1] * (1.0 - t) + ys[i] * t;
}

// Interpolation bilineaire sur grille (t, log-moneyness) -> vol locale
inline double interp_bilinear(const std::vector<double>& xs,
                              const std::vector<double>& ys,
                              const std::vector<double>& z, // taille xs*ys, row-major sur xs
                              double x, double y) {
    const std::size_t nx = xs.size(), ny = ys.size();
    if (nx == 0 || ny == 0) return 0.0;
    auto clampidx = [](std::size_t i, std::size_t n) {
        return i == 0 ? std::size_t(1) : (i >= n ? n - 1 : i);
    };
    std::size_t i = clampidx(static_cast<std::size_t>(
        std::lower_bound(xs.begin(), xs.end(), x) - xs.begin()), nx);
    std::size_t j = clampidx(static_cast<std::size_t>(
        std::lower_bound(ys.begin(), ys.end(), y) - ys.begin()), ny);
    if (nx == 1) i = 0;
    if (ny == 1) j = 0;
    double tx = (nx == 1) ? 0.0 : (x - xs[i-1]) / (xs[i] - xs[i-1]);
    double ty = (ny == 1) ? 0.0 : (y - ys[j-1]) / (ys[j] - ys[j-1]);
    tx = std::min(1.0, std::max(0.0, tx));
    ty = std::min(1.0, std::max(0.0, ty));
    std::size_t i0 = (nx == 1) ? 0 : i - 1, i1 = (nx == 1) ? 0 : i;
    std::size_t j0 = (ny == 1) ? 0 : j - 1, j1 = (ny == 1) ? 0 : j;
    double z00 = z[i0 * ny + j0], z01 = z[i0 * ny + j1];
    double z10 = z[i1 * ny + j0], z11 = z[i1 * ny + j1];
    return (1-tx)*(1-ty)*z00 + (1-tx)*ty*z01 + tx*(1-ty)*z10 + tx*ty*z11;
}

} // namespace optix
