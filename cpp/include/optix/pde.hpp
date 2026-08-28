// =====================================================================
//  pde.hpp : resolution par differences finies de l'EDP de Black-Scholes
//   - grille en log-spot, schema de Crank-Nicolson
//   - demarrage Rannacher (2 pas implicites) pour amortir l'oscillation
//     due au coude du payoff
//   - volatilite constante OU surface de vol locale (Dupire)
//   - exercice americain par projection sur le payoff
// =====================================================================
#pragma once
#include "common.hpp"
#include "montecarlo.hpp"   // LocalVolGrid

namespace optix {
namespace pde {

struct PDEResult {
    double price = 0.0;
    double delta = 0.0;
    double gamma = 0.0;
    double theta = 0.0;                  // par jour
    std::vector<double> grid_S;
    std::vector<double> grid_V;
};

// Resolution d'un systeme tridiagonal (algorithme de Thomas)
inline void thomas(const std::vector<double>& a, const std::vector<double>& b,
                   const std::vector<double>& c, std::vector<double>& d) {
    const std::size_t n = d.size();
    std::vector<double> cp(n), dp(n);
    cp[0] = c[0] / b[0]; dp[0] = d[0] / b[0];
    for (std::size_t i = 1; i < n; ++i) {
        double m = b[i] - a[i] * cp[i-1];
        cp[i] = c[i] / m;
        dp[i] = (d[i] - a[i] * dp[i-1]) / m;
    }
    d[n-1] = dp[n-1];
    for (std::size_t i = n - 1; i-- > 0; ) d[i] = dp[i] - cp[i] * d[i+1];
}

// Moteur principal. Si lv != nullptr, la vol locale remplace sigma.
inline PDEResult solve(double S, double K, double T, double r, double q,
                       double sigma, OptionType type, Exercise ex,
                       int n_space = 400, int n_time = 400,
                       const mc::LocalVolGrid* lv = nullptr,
                       double n_std = 6.0) {
    PDEResult res;
    if (n_space < 20) n_space = 20;
    if (n_time  < 10) n_time  = 10;
    const double phi = (type == OptionType::Call) ? 1.0 : -1.0;
    const double sig_ref = (lv ? lv->at(0.5 * T, S) : sigma);
    const double width = n_std * sig_ref * std::sqrt(std::max(T, 1e-6));
    const double xc = std::log(S) + (r - q - 0.5 * sig_ref * sig_ref) * T;
    const double xmin = xc - width, xmax = xc + width;
    const int    N  = n_space;
    const double dx = (xmax - xmin) / N;
    const double dt = T / n_time;

    std::vector<double> x(N + 1), Sg(N + 1), V(N + 1);
    for (int i = 0; i <= N; ++i) {
        x[i]  = xmin + i * dx;
        Sg[i] = std::exp(x[i]);
        V[i]  = std::max(phi * (Sg[i] - K), 0.0);
    }
    std::vector<double> payoff = V;
    std::vector<double> a(N - 1), b(N - 1), c(N - 1), d(N - 1);
    double V_at_dt = 0.0;

    for (int n = 0; n < n_time; ++n) {
        double t_rem = T - n * dt;
        double theta_s = (n < 2) ? 1.0 : 0.5;   // Rannacher

        for (int i = 1; i < N; ++i) {
            double sg = lv ? lv->at(std::max(t_rem - dt, 0.0), Sg[i]) : sigma;
            double s2 = sg * sg;
            double nu = r - q - 0.5 * s2;
            double A = 0.5 * s2 / (dx * dx) - 0.5 * nu / dx;
            double B = -s2 / (dx * dx) - r;
            double C = 0.5 * s2 / (dx * dx) + 0.5 * nu / dx;
            a[i-1] = -theta_s * dt * A;
            b[i-1] = 1.0 - theta_s * dt * B;
            c[i-1] = -theta_s * dt * C;
            d[i-1] = V[i] + (1.0 - theta_s) * dt
                          * (A * V[i-1] + B * V[i] + C * V[i+1]);
        }
        double t_next = std::max(t_rem - dt, 0.0);
        double lo, hi;
        if (type == OptionType::Call) {
            lo = 0.0;
            hi = Sg[N] * std::exp(-q * t_next) - K * std::exp(-r * t_next);
        } else {
            lo = K * std::exp(-r * t_next) - Sg[0] * std::exp(-q * t_next);
            hi = 0.0;
        }
        if (ex == Exercise::American) {
            lo = std::max(lo, phi * (Sg[0] - K));
            hi = std::max(hi, phi * (Sg[N] - K));
        }
        lo = std::max(lo, 0.0); hi = std::max(hi, 0.0);
        {
            double sg0 = lv ? lv->at(t_next, Sg[1]) : sigma;
            double s20 = sg0 * sg0, nu0 = r - q - 0.5 * s20;
            double A0 = 0.5*s20/(dx*dx) - 0.5*nu0/dx;
            double sgN = lv ? lv->at(t_next, Sg[N-1]) : sigma;
            double s2N = sgN * sgN, nuN = r - q - 0.5 * s2N;
            double CN = 0.5*s2N/(dx*dx) + 0.5*nuN/dx;
            d[0]     += theta_s * dt * A0 * lo;
            d[N - 2] += theta_s * dt * CN * hi;
        }
        thomas(a, b, c, d);
        std::vector<double> Vnew(N + 1);
        Vnew[0] = lo; Vnew[N] = hi;
        for (int i = 1; i < N; ++i) Vnew[i] = d[i-1];
        if (ex == Exercise::American)
            for (int i = 0; i <= N; ++i) Vnew[i] = std::max(Vnew[i], payoff[i]);
        V.swap(Vnew);
        if (n == n_time - 2) V_at_dt = interp_linear(Sg, V, S);
    }

    res.price = interp_linear(Sg, V, S);
    std::size_t idx = static_cast<std::size_t>(
        std::lower_bound(Sg.begin(), Sg.end(), S) - Sg.begin());
    if (idx == 0) idx = 1;
    if (idx >= static_cast<std::size_t>(N)) idx = N - 1;
    double Sm = Sg[idx-1], S0 = Sg[idx], Sp = Sg[idx+1];
    double Vm = V[idx-1],  V0 = V[idx],  Vp = V[idx+1];
    res.delta = (Vp - Vm) / (Sp - Sm);
    res.gamma = 2.0 * ((Vp - V0)/(Sp - S0) - (V0 - Vm)/(S0 - Sm)) / (Sp - Sm);
    res.theta = (V_at_dt - res.price) / dt / 365.0;
    res.grid_S = Sg; res.grid_V = V;
    return res;
}

} // namespace pde
} // namespace optix
