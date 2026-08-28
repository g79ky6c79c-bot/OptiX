// =====================================================================
//  bindings.cpp : exposition du coeur C++ vers Python (pybind11)
//  Module compile : optix_core
// =====================================================================
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include "optix/common.hpp"
#include "optix/black_scholes.hpp"
#include "optix/binomial.hpp"
#include "optix/montecarlo.hpp"
#include "optix/heston.hpp"
#include "optix/implied_vol.hpp"
#include "optix/pde.hpp"

namespace py = pybind11;
using namespace optix;

namespace {

OptionType to_type(const std::string& s) {
    char c = s.empty() ? 'c' : static_cast<char>(std::tolower(s[0]));
    return (c == 'p') ? OptionType::Put : OptionType::Call;
}
Exercise to_exercise(const std::string& s) {
    char c = s.empty() ? 'e' : static_cast<char>(std::tolower(s[0]));
    return (c == 'a') ? Exercise::American : Exercise::European;
}
tree::Method to_method(const std::string& s) {
    std::string t; for (char c : s) t += static_cast<char>(std::tolower(c));
    if (t == "jr" || t == "jarrow_rudd" || t == "jarrowrudd") return tree::Method::JarrowRudd;
    if (t == "tian")                                          return tree::Method::Tian;
    if (t == "lr" || t == "leisen_reimer")                    return tree::Method::LeisenReimer;
    if (t == "trinomial")                                     return tree::Method::Trinomial;
    return tree::Method::CRR;
}
mc::Exotic to_exotic(const std::string& s) {
    std::string t; for (char c : s) t += static_cast<char>(std::tolower(c));
    if (t == "asian_geometric")  return mc::Exotic::AsianGeometric;
    if (t == "up_and_out")       return mc::Exotic::UpAndOut;
    if (t == "down_and_out")     return mc::Exotic::DownAndOut;
    if (t == "up_and_in")        return mc::Exotic::UpAndIn;
    if (t == "down_and_in")      return mc::Exotic::DownAndIn;
    if (t == "lookback")         return mc::Exotic::LookbackFixed;
    if (t == "digital")          return mc::Exotic::Digital;
    return mc::Exotic::AsianArithmetic;
}

py::dict greeks_to_dict(const Greeks& g) {
    py::dict d;
    d["price"]=g.price; d["delta"]=g.delta; d["gamma"]=g.gamma; d["vega"]=g.vega;
    d["theta"]=g.theta; d["rho"]=g.rho;     d["epsilon"]=g.epsilon;
    d["vanna"]=g.vanna; d["volga"]=g.volga; d["charm"]=g.charm;
    d["speed"]=g.speed; d["zomma"]=g.zomma;
    return d;
}
py::dict mc_to_dict(const mc::MCResult& r) {
    py::dict d;
    d["price"]=r.price; d["std_err"]=r.std_err; d["ci_low"]=r.ci_low;
    d["ci_high"]=r.ci_high; d["delta"]=r.delta; d["gamma"]=r.gamma;
    d["vega"]=r.vega; d["n_paths"]=r.n_paths; d["n_steps"]=r.n_steps;
    return d;
}

mc::HestonParams make_hp(double v0, double kappa, double theta,
                         double xi, double rho) {
    mc::HestonParams p; p.v0=v0; p.kappa=kappa; p.theta=theta; p.xi=xi; p.rho=rho;
    return p;
}

mc::LocalVolGrid make_lv(const std::vector<double>& ts,
                         const std::vector<double>& xs,
                         py::array_t<double, py::array::c_style | py::array::forcecast> vals,
                         double S0) {
    mc::LocalVolGrid lv;
    lv.ts = ts; lv.xs = xs; lv.S0 = S0;
    auto buf = vals.unchecked<2>();
    lv.vals.resize(ts.size() * xs.size());
    for (py::ssize_t i = 0; i < buf.shape(0); ++i)
        for (py::ssize_t j = 0; j < buf.shape(1); ++j)
            lv.vals[static_cast<std::size_t>(i) * xs.size() + j] = buf(i, j);
    return lv;
}

} // namespace

PYBIND11_MODULE(optix_core, m) {
    m.doc() = "OptiX core - moteur de pricing d'options (C++17)";
    m.attr("__version__") = "1.0.0";

    // ---------------- Black-Scholes ----------------
    m.def("bs_price", [](double S, double K, double T, double r, double q,
                         double sigma, const std::string& type) {
        return bs::price(S, K, T, r, q, sigma, to_type(type));
    }, py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("q"),
       py::arg("sigma"), py::arg("type") = "call");

    m.def("bs_greeks", [](double S, double K, double T, double r, double q,
                          double sigma, const std::string& type) {
        return greeks_to_dict(bs::greeks(S, K, T, r, q, sigma, to_type(type)));
    }, py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("q"),
       py::arg("sigma"), py::arg("type") = "call");

    m.def("bs_price_fwd", [](double F, double K, double T, double df,
                             double sigma, const std::string& type) {
        return bs::price_fwd(F, K, T, df, sigma, to_type(type));
    }, py::arg("F"), py::arg("K"), py::arg("T"), py::arg("df"),
       py::arg("sigma"), py::arg("type") = "call");

    m.def("american_bs2002", [](double S, double K, double T, double r,
                                double q, double sigma, const std::string& type) {
        return bs::american_bs2002(S, K, T, r, q, sigma, to_type(type));
    }, py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("q"),
       py::arg("sigma"), py::arg("type") = "call");

    // Version vectorisee : toute une chaine d'options en un appel
    m.def("bs_price_vec", [](double S,
            py::array_t<double, py::array::c_style | py::array::forcecast> K,
            py::array_t<double, py::array::c_style | py::array::forcecast> T,
            py::array_t<double, py::array::c_style | py::array::forcecast> r,
            py::array_t<double, py::array::c_style | py::array::forcecast> q,
            py::array_t<double, py::array::c_style | py::array::forcecast> sigma,
            py::array_t<int,    py::array::c_style | py::array::forcecast> is_call) {
        auto k=K.unchecked<1>(); auto t=T.unchecked<1>(); auto rr=r.unchecked<1>();
        auto qq=q.unchecked<1>(); auto sg=sigma.unchecked<1>(); auto ic=is_call.unchecked<1>();
        py::ssize_t n = k.shape(0);
        py::array_t<double> out(n);
        auto o = out.mutable_unchecked<1>();
        for (py::ssize_t i = 0; i < n; ++i)
            o(i) = bs::price(S, k(i), t(i), rr(i), qq(i), sg(i),
                             ic(i) ? OptionType::Call : OptionType::Put);
        return out;
    });

    m.def("bs_greeks_vec", [](double S,
            py::array_t<double, py::array::c_style | py::array::forcecast> K,
            py::array_t<double, py::array::c_style | py::array::forcecast> T,
            py::array_t<double, py::array::c_style | py::array::forcecast> r,
            py::array_t<double, py::array::c_style | py::array::forcecast> q,
            py::array_t<double, py::array::c_style | py::array::forcecast> sigma,
            py::array_t<int,    py::array::c_style | py::array::forcecast> is_call) {
        auto k=K.unchecked<1>(); auto t=T.unchecked<1>(); auto rr=r.unchecked<1>();
        auto qq=q.unchecked<1>(); auto sg=sigma.unchecked<1>(); auto ic=is_call.unchecked<1>();
        py::ssize_t n = k.shape(0);
        py::array_t<double> out({static_cast<py::ssize_t>(9), n});
        auto o = out.mutable_unchecked<2>();
        for (py::ssize_t i = 0; i < n; ++i) {
            Greeks g = bs::greeks(S, k(i), t(i), rr(i), qq(i), sg(i),
                                  ic(i) ? OptionType::Call : OptionType::Put);
            o(0,i)=g.price; o(1,i)=g.delta; o(2,i)=g.gamma; o(3,i)=g.vega;
            o(4,i)=g.theta; o(5,i)=g.rho;   o(6,i)=g.vanna; o(7,i)=g.volga;
            o(8,i)=g.charm;
        }
        return out;
    });

    // ---------------- Arbres ----------------
    m.def("binomial", [](double S, double K, double T, double r, double q,
                         double sigma, int n, const std::string& type,
                         const std::string& exercise, const std::string& method) {
        auto meth = to_method(method);
        py::dict d;
        tree::TreeResult res = (meth == tree::Method::Trinomial)
            ? tree::trinomial(S, K, T, r, q, sigma, n, to_type(type), to_exercise(exercise))
            : tree::binomial (S, K, T, r, q, sigma, n, to_type(type),
                              to_exercise(exercise), meth);
        d["price"]=res.price; d["delta"]=res.delta;
        d["gamma"]=res.gamma; d["theta"]=res.theta;
        return d;
    }, py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("q"),
       py::arg("sigma"), py::arg("n") = 500, py::arg("type") = "call",
       py::arg("exercise") = "european", py::arg("method") = "crr");

    m.def("binomial_price", [](double S, double K, double T, double r, double q,
                               double sigma, int n, const std::string& type,
                               const std::string& exercise, const std::string& method) {
        auto meth = to_method(method);
        if (meth == tree::Method::Trinomial)
            return tree::trinomial(S,K,T,r,q,sigma,n,to_type(type),to_exercise(exercise)).price;
        return tree::binomial_price(S,K,T,r,q,sigma,n,to_type(type),
                                    to_exercise(exercise), meth);
    }, py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("q"),
       py::arg("sigma"), py::arg("n") = 500, py::arg("type") = "call",
       py::arg("exercise") = "european", py::arg("method") = "crr");

    m.def("binomial_richardson", [](double S, double K, double T, double r, double q,
                                    double sigma, int n, const std::string& type,
                                    const std::string& exercise, const std::string& method) {
        return tree::binomial_richardson(S,K,T,r,q,sigma,n,to_type(type),
                                         to_exercise(exercise), to_method(method));
    }, py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("q"),
       py::arg("sigma"), py::arg("n") = 500, py::arg("type") = "call",
       py::arg("exercise") = "american", py::arg("method") = "lr");

    m.def("tree_greeks", [](double S, double K, double T, double r, double q,
                            double sigma, int n, const std::string& type,
                            const std::string& exercise, const std::string& method) {
        return greeks_to_dict(tree::tree_greeks(S,K,T,r,q,sigma,n,to_type(type),
                                                to_exercise(exercise), to_method(method)));
    }, py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("q"),
       py::arg("sigma"), py::arg("n") = 300, py::arg("type") = "call",
       py::arg("exercise") = "european", py::arg("method") = "crr");

    m.def("exercise_boundary", [](double S, double K, double T, double r, double q,
                                  double sigma, int n, const std::string& type) {
        return tree::exercise_boundary(S,K,T,r,q,sigma,n,to_type(type));
    }, py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("q"),
       py::arg("sigma"), py::arg("n") = 200, py::arg("type") = "put");

    // Convergence : prix pour une liste de nombres de pas
    m.def("binomial_convergence", [](double S, double K, double T, double r, double q,
                                     double sigma, const std::vector<int>& ns,
                                     const std::string& type,
                                     const std::string& exercise,
                                     const std::string& method) {
        std::vector<double> out; out.reserve(ns.size());
        for (int n : ns)
            out.push_back(tree::binomial_price(S,K,T,r,q,sigma,n,to_type(type),
                                               to_exercise(exercise), to_method(method)));
        return out;
    });

    // ---------------- Monte Carlo ----------------
    m.def("mc_gbm", [](double S, double K, double T, double r, double q,
                       double sigma, const std::string& type, long n_paths,
                       unsigned long seed, bool antithetic, bool control_variate,
                       bool stratified) {
        py::gil_scoped_release rel;
        auto res = mc::gbm_european(S,K,T,r,q,sigma,to_type(type),n_paths,seed,
                                    antithetic,control_variate,stratified);
        py::gil_scoped_acquire acq;
        return mc_to_dict(res);
    }, py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("q"),
       py::arg("sigma"), py::arg("type") = "call", py::arg("n_paths") = 200000,
       py::arg("seed") = 42, py::arg("antithetic") = true,
       py::arg("control_variate") = true, py::arg("stratified") = false);

    m.def("mc_heston", [](double S, double K, double T, double r, double q,
                          double v0, double kappa, double theta, double xi,
                          double rho, const std::string& type, long n_paths,
                          int n_steps, unsigned long seed) {
        auto hp = make_hp(v0,kappa,theta,xi,rho);
        py::gil_scoped_release rel;
        auto res = mc::heston_mc(S,K,T,r,q,hp,to_type(type),n_paths,n_steps,seed);
        py::gil_scoped_acquire acq;
        return mc_to_dict(res);
    }, py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("q"),
       py::arg("v0"), py::arg("kappa"), py::arg("theta"), py::arg("xi"),
       py::arg("rho"), py::arg("type") = "call", py::arg("n_paths") = 100000,
       py::arg("n_steps") = 100, py::arg("seed") = 42);

    m.def("mc_localvol", [](const std::vector<double>& ts,
                            const std::vector<double>& xs,
                            py::array_t<double, py::array::c_style | py::array::forcecast> vals,
                            double S, double K, double T, double r, double q,
                            const std::string& type, long n_paths, int n_steps,
                            unsigned long seed) {
        auto lv = make_lv(ts, xs, vals, S);
        py::gil_scoped_release rel;
        auto res = mc::localvol_mc(lv,S,K,T,r,q,to_type(type),n_paths,n_steps,seed);
        py::gil_scoped_acquire acq;
        return mc_to_dict(res);
    }, py::arg("ts"), py::arg("xs"), py::arg("vals"), py::arg("S"), py::arg("K"),
       py::arg("T"), py::arg("r"), py::arg("q"), py::arg("type") = "call",
       py::arg("n_paths") = 100000, py::arg("n_steps") = 100, py::arg("seed") = 42);

    m.def("mc_american_lsm", [](double S, double K, double T, double r, double q,
                                double sigma, const std::string& type,
                                long n_paths, int n_steps, unsigned long seed) {
        py::gil_scoped_release rel;
        auto res = mc::longstaff_schwartz(S,K,T,r,q,sigma,to_type(type),
                                          n_paths,n_steps,seed);
        py::gil_scoped_acquire acq;
        return mc_to_dict(res);
    }, py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("q"),
       py::arg("sigma"), py::arg("type") = "put", py::arg("n_paths") = 100000,
       py::arg("n_steps") = 50, py::arg("seed") = 42);

    m.def("mc_exotic", [](double S, double K, double T, double r, double q,
                          double sigma, const std::string& type,
                          const std::string& kind, double barrier,
                          long n_paths, int n_steps, unsigned long seed) {
        py::gil_scoped_release rel;
        auto res = mc::exotic_mc(S,K,T,r,q,sigma,to_type(type),to_exotic(kind),
                                 barrier,n_paths,n_steps,seed);
        py::gil_scoped_acquire acq;
        return mc_to_dict(res);
    }, py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("q"),
       py::arg("sigma"), py::arg("type") = "call",
       py::arg("kind") = "asian_arithmetic", py::arg("barrier") = 0.0,
       py::arg("n_paths") = 100000, py::arg("n_steps") = 100, py::arg("seed") = 42);

    m.def("mc_localvol_ladder", [](const std::vector<double>& ts,
                                   const std::vector<double>& xs,
                                   py::array_t<double, py::array::c_style | py::array::forcecast> vals,
                                   double S, const std::vector<double>& strikes,
                                   double T, double r, double q,
                                   long n_paths, int n_steps, unsigned long seed) {
        auto lv = make_lv(ts, xs, vals, S);
        mc::LadderResult res;
        {
            py::gil_scoped_release rel;
            res = mc::localvol_ladder(lv, S, strikes, T, r, q, n_paths, n_steps, seed);
        }
        py::dict d;
        d["price"]=res.price; d["std_err"]=res.std_err;
        d["n_paths"]=res.n_paths; d["n_steps"]=res.n_steps;
        return d;
    }, py::arg("ts"), py::arg("xs"), py::arg("vals"), py::arg("S"),
       py::arg("strikes"), py::arg("T"), py::arg("r"), py::arg("q"),
       py::arg("n_paths") = 120000, py::arg("n_steps") = 100, py::arg("seed") = 42);

    m.def("mc_gbm_ladder", [](double S, const std::vector<double>& strikes,
                              double T, double r, double q, double sigma,
                              long n_paths, unsigned long seed) {
        mc::LadderResult res;
        {
            py::gil_scoped_release rel;
            res = mc::gbm_ladder(S, strikes, T, r, q, sigma, n_paths, seed);
        }
        py::dict d;
        d["price"]=res.price; d["std_err"]=res.std_err;
        d["n_paths"]=res.n_paths; d["n_steps"]=res.n_steps;
        return d;
    }, py::arg("S"), py::arg("strikes"), py::arg("T"), py::arg("r"), py::arg("q"),
       py::arg("sigma"), py::arg("n_paths") = 200000, py::arg("seed") = 42);

    // ---------------- Heston semi-analytique ----------------
    m.def("heston_price", [](double S, double K, double T, double r, double q,
                             double v0, double kappa, double theta, double xi,
                             double rho, const std::string& type) {
        return heston::price(S,K,T,r,q,make_hp(v0,kappa,theta,xi,rho),to_type(type));
    }, py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("q"),
       py::arg("v0"), py::arg("kappa"), py::arg("theta"), py::arg("xi"),
       py::arg("rho"), py::arg("type") = "call");

    m.def("heston_greeks", [](double S, double K, double T, double r, double q,
                              double v0, double kappa, double theta, double xi,
                              double rho, const std::string& type) {
        return greeks_to_dict(heston::greeks(S,K,T,r,q,
                              make_hp(v0,kappa,theta,xi,rho), to_type(type)));
    });

    m.def("heston_call_ladder", [](double S, double T, double r, double q,
                                   double v0, double kappa, double theta,
                                   double xi, double rho,
                                   const std::vector<double>& strikes) {
        auto hp = make_hp(v0,kappa,theta,xi,rho);
        py::gil_scoped_release rel;
        auto res = heston::call_ladder(S,T,r,q,hp,strikes);
        py::gil_scoped_acquire acq;
        return res;
    });

    m.def("heston_feller", [](double kappa, double theta, double xi) {
        return 2.0 * kappa * theta > xi * xi;
    });

    // ---------------- SABR ----------------
    m.def("sabr_iv", [](double F, double K, double T, double alpha, double beta,
                        double rho, double nu) {
        sabr::Params p; p.alpha=alpha; p.beta=beta; p.rho=rho; p.nu=nu;
        return sabr::implied_vol(F, K, T, p);
    }, py::arg("F"), py::arg("K"), py::arg("T"), py::arg("alpha"),
       py::arg("beta"), py::arg("rho"), py::arg("nu"));

    m.def("sabr_iv_vec", [](double F,
            py::array_t<double, py::array::c_style | py::array::forcecast> K,
            double T, double alpha, double beta, double rho, double nu) {
        sabr::Params p; p.alpha=alpha; p.beta=beta; p.rho=rho; p.nu=nu;
        auto k = K.unchecked<1>();
        py::array_t<double> out(k.shape(0));
        auto o = out.mutable_unchecked<1>();
        for (py::ssize_t i = 0; i < k.shape(0); ++i)
            o(i) = sabr::implied_vol(F, k(i), T, p);
        return out;
    });

    // ---------------- Volatilite implicite ----------------
    m.def("implied_vol", [](double F, double K, double T, double df, double px,
                            const std::string& type) {
        return iv::solve(F, K, T, df, px, to_type(type));
    }, py::arg("F"), py::arg("K"), py::arg("T"), py::arg("df"), py::arg("price"),
       py::arg("type") = "call");

    m.def("implied_vol_spot", [](double S, double K, double T, double r, double q,
                                 double px, const std::string& type) {
        return iv::solve_spot(S, K, T, r, q, px, to_type(type));
    }, py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("q"),
       py::arg("price"), py::arg("type") = "call");

    m.def("implied_vol_vec", [](
            py::array_t<double, py::array::c_style | py::array::forcecast> F,
            py::array_t<double, py::array::c_style | py::array::forcecast> K,
            py::array_t<double, py::array::c_style | py::array::forcecast> T,
            py::array_t<double, py::array::c_style | py::array::forcecast> df,
            py::array_t<double, py::array::c_style | py::array::forcecast> px,
            py::array_t<int,    py::array::c_style | py::array::forcecast> is_call) {
        auto f=F.unchecked<1>(); auto k=K.unchecked<1>(); auto t=T.unchecked<1>();
        auto d=df.unchecked<1>(); auto p=px.unchecked<1>(); auto c=is_call.unchecked<1>();
        py::ssize_t n = k.shape(0);
        py::array_t<double> out(n);
        auto o = out.mutable_unchecked<1>();
        {
            py::gil_scoped_release rel;
            for (py::ssize_t i = 0; i < n; ++i)
                o(i) = iv::solve(f(i), k(i), t(i), d(i), p(i),
                                 c(i) ? OptionType::Call : OptionType::Put);
        }
        return out;
    });

    m.def("implied_forward", [](const std::vector<double>& strikes,
                                const std::vector<double>& call_mid,
                                const std::vector<double>& put_mid, double T) {
        auto fit = iv::implied_forward(strikes, call_mid, put_mid, T);
        py::dict d;
        d["forward"]=fit.forward; d["df"]=fit.df; d["r_implied"]=fit.r_implied;
        d["n_used"]=fit.n_used;   d["r2"]=fit.r2;
        return d;
    });

    // ---------------- EDP (differences finies) ----------------
    m.def("pde_price", [](double S, double K, double T, double r, double q,
                          double sigma, const std::string& type,
                          const std::string& exercise, int n_space, int n_time) {
        py::gil_scoped_release rel;
        auto res = pde::solve(S,K,T,r,q,sigma,to_type(type),to_exercise(exercise),
                              n_space,n_time,nullptr);
        py::gil_scoped_acquire acq;
        py::dict d;
        d["price"]=res.price; d["delta"]=res.delta;
        d["gamma"]=res.gamma; d["theta"]=res.theta;
        return d;
    }, py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("q"),
       py::arg("sigma"), py::arg("type") = "call", py::arg("exercise") = "european",
       py::arg("n_space") = 400, py::arg("n_time") = 400);

    m.def("pde_localvol", [](const std::vector<double>& ts,
                             const std::vector<double>& xs,
                             py::array_t<double, py::array::c_style | py::array::forcecast> vals,
                             double S, double K, double T, double r, double q,
                             const std::string& type, const std::string& exercise,
                             int n_space, int n_time) {
        auto lv = make_lv(ts, xs, vals, S);
        py::gil_scoped_release rel;
        auto res = pde::solve(S,K,T,r,q,0.2,to_type(type),to_exercise(exercise),
                              n_space,n_time,&lv);
        py::gil_scoped_acquire acq;
        py::dict d;
        d["price"]=res.price; d["delta"]=res.delta;
        d["gamma"]=res.gamma; d["theta"]=res.theta;
        return d;
    }, py::arg("ts"), py::arg("xs"), py::arg("vals"), py::arg("S"), py::arg("K"),
       py::arg("T"), py::arg("r"), py::arg("q"), py::arg("type") = "call",
       py::arg("exercise") = "european", py::arg("n_space") = 400,
       py::arg("n_time") = 400);

    // ---------------- Utilitaires ----------------
    m.def("norm_cdf", &norm_cdf);
    m.def("norm_pdf", &norm_pdf);
    m.def("norm_inv", &norm_inv);
}
