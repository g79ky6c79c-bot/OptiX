# OptiX

Index options pricing and analysis tool: **C++** calculation core, **Python** orchestration, **Flask** dashboard.

It does three things:

1. **Price** an option using all classic models (Black-Scholes, binomial and trinomial trees, Monte Carlo, finite differences, Heston, Dupire's local volatility, SABR) and compare their results.
2. **Reconstruct the market volatility surface** from an actual options chain, smooth it without arbitrage (SVI), derive local volatility, and calibrate Heston and SABR to it.
3. **Detect mispriced options** by comparing the model price to the actually executable price, then issue a quantified trading signal, including delta hedging and theoretical P&L.

Everything is calculated and displayed **in the index currency**: a call on the CAC 40 is output in euros, a call on the Nikkei in yen. No conversion to dollars anywhere.

---

## Installation

### Windows

```bat
install.bat
```

The script installs dependencies, attempts to compile the C++ engine, and verifies the installation. Compilation requires [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/). **If it fails, the tool still works**: it falls back to a Python engine that gives exactly the same results, just slower on the Monte Carlo and tree parts.

### Linux / macOS

```bash
pip install -r requirements.txt
python setup.py build_ext --inplace
```

### Launch

```bash
python run.py
```

Then open <http://127.0.0.1:5000>.

### Verification

```bash
python -m pytest tests/ -v
```

76 tests. They do not compare to fixed values: they verify properties dictated by finance (call-put parity, convergence of schemes towards the closed formula, no-arbitrage bounds, implied volatility round-trip, agreement between independent methods).

---

## Feeding Data to the Tool

### OptionsDX (primary source)

OptionsDX freely distributes end-of-day history for US underlyings (SPX, SPY, QQQ, NDX...), in the form of ZIP archives of CSVs. Two paths:

**Manual (most reliable).** Download the archives from the site and drop them in `data/optionsdx/`. The tool detects them, decompresses them, and normalizes them automatically. No configuration.

**Automatic.** *Data* tab → enter the OptionsDX account ID and password → *List* then *Download*. Credentials can also be placed in `optix.config.json` or in the environment variables `OPTIONSDX_USER` / `OPTIONSDX_PASSWORD`. They are never written to disk by the application.

The parser accepts files in `.csv`, `.txt`, and `.zip`, with or without brackets around column names, and detects the separator.

### Non-US Indices

OptionsDX does not cover the CAC 40, DAX, or Nikkei. Two options:

- **Yahoo Finance** (`pip install yfinance`): uneven coverage but free and automatic;
- **Demonstration Mode**: a realistic simulated surface (skew that flattens with the square root of time, term structure in contango, credible spreads and liquidity) allows the tool to run end-to-end. It is **always indicated in orange** in the interface.

Since the input format is documented and the schema normalized, plugging in another source (broker, Refinitiv, in-house file) requires about thirty lines in `optix/data/`.

---

## Covered Indices

| Index | Currency | Multiplier | Exercise | Particularity |
|---|---|---|---|---|
| S&P 500 (SPX) | USD | 100 | European | cash settlement at SET |
| Nasdaq 100 (NDX) | USD | 100 | European | |
| Russell 2000 (RUT) | USD | 100 | European | |
| CAC 40 (PXA) | EUR | 10 | European | high and seasonal dividends |
| DAX 40 (ODAX) | EUR | 5 | European | **performance index: q ≈ 0** |
| Euro Stoxx 50 (OESX) | EUR | 10 | European | |
| Nikkei 225 | JPY | 1,000 | European | premiums quoted in whole yen |
| FTSE 100 | GBP | 10 | European | |
| SMI, IBEX, AEX, Hang Seng, KOSPI 200 | CHF / EUR / HKD / KRW | variable | European | |
| SPY, QQQ (ETF) | USD | 100 | **American** | discrete dividends |

The difference between the DAX and CAC 40 is not anecdotal: the DAX reinvests its dividends, so its forward is above spot, whereas the CAC 40's is significantly below. A tool that applies the same `q` to both will be wrong by several percents on long maturities. This is why the dividend yield is **extracted from prices** rather than imposed.

---

## What the Processing Pipeline Does

### 1. Implied Forward, First and Foremost

For each maturity, we regress `C(K) − P(K)` on `K`. The slope gives the discount factor, the y-intercept gives the forward. We deduce the implied risk-free rate and dividend yield, without any external assumptions. The quality of the fit (R²) is displayed: when it degrades, it means the chain is too sparse or the quotes are desynchronized, and the tool explicitly falls back to catalog values, indicating this.

### 2. Implied Volatility, Forward Convention

Inversion of Black-Scholes via accelerated Newton (Corrado-Miller starting point) with a fallback to Brent. Only **out-of-the-money** options are retained: ITMs have low time value compared to their spread and their implied volatility is noisy.

The bid and ask are inverted **separately**. The spread width expressed in volatility points is the metric then used as a decision threshold: this distinguishes an exploitable gap from a mere crossing cost.

### 3. SVI Smoothing

One SVI slice per maturity:

```
w(k) = a + b [ ρ (k − m) + √((k − m)² + σ²) ]
```

Calibrated on total variance, weighted by vega (a volatility point on a high-vega option costs much more than a point on an illiquid wing). The Jacobian is **analytical** — without it, SciPy differentiates numerically and the calibration of a full surface goes from 1s to 30s.

Two passes:

- **Butterfly**: Durrleman's condition `g(k) ≥ 0`, imposed under constraint;
- **Calendar**: increasing maturity pass imposing `w(k, T₁) ≤ w(k, T₂)`, with a guaranteed fallback (minimal slice translation) if constrained re-calibration degrades the fit too much.

This second pass is not cosmetic: where `w` decreases with maturity, Dupire's derivative `∂w/∂T` becomes negative and local volatility collapses to its floor. PDE repricing then drops by several percents.

### 4. Dupire's Local Volatility

Gatheral's formula, in total variance:

```
                   ∂w/∂T
σ²_loc(k,T) = ──────────────────────────────────────────────────
              1 − (k/w)·∂w/∂k
                + ¼(−¼ − 1/w + k²/w²)(∂w/∂k)²
                + ½·∂²w/∂k²
```

Derivatives in `k` are analytical (SVI), the derivative in `T` is the exact slope of the piecewise affine interpolator — not a centered finite difference, which would step over a maturity node and mix two slopes.

The grid is tightened in the square root of time (local volatility moves much faster in the first weeks) and **doubled at each quoted expiry**, because local volatility is discontinuous there.

**Consistency check**: on a clean surface, PDE pricing in local volatility recovers implied surface prices to **0.13% on average, 0.44% at worst**. This is the core test in `tests/test_pipeline.py`.

### 5. Heston and SABR

**Heston** is calibrated over the entire surface using Lewis's formula (single integral, Gauss-Legendre quadrature on eight panels, characteristic function in Albrecher's "little trap" formulation, stable for long maturities). Global search via differential evolution then local refinement. The objective is in **volatility points**, weighted by vega and liquidity — not in price, where a one euro difference on a €5 option and a €500 option do not have the same meaning.

**SABR** is calibrated slice by slice using Hagan's formula. `β` is not calibrated (indistinguishable from `ρ` on index data); `α` is resolved by the ATM relation, and only `ρ` and `ν` are fitted.

Heston imposes a **coherent dynamic across maturities**, SABR does not. When the two diverge, it's this difference speaking.

### 6. Trading Signals

A gap between model price and market price is not an opportunity until it can be executed. Three successive locks:

1. **Executability.** We buy at the **ask**, we sell at the **bid**. The signal requires the theoretical price to exceed the executable price, not the mid.
2. **Volatility Margin.** The gap must exceed a threshold in **volatility points** (0.75 pts by default) *and* the half-spread expressed in volatility. A threshold in percentage of the price would mechanically favor $0.50 options, where everything is noise.
3. **Book Quality.** Volume, open interest, relative spread width, distance to the money, minimum vega, minimum maturity, two-legged quotation.

Then a **cross-confirmation**: at least one other independent model must point in the same direction and within one volatility point.

The conviction score combines five normalized components: size of the gap (40%), liquidity (20%), spread quality (15%), agreement between models (15%), inter-model dispersion (10%).

Each signal is delivered with an executable ticket, delta hedge in index units, daily carry, and the number of days after which theta will have consumed the gap.

### 7. Static Arbitrages

In parallel, the tool looks for bound violations that do **not depend on any model** — boxes (box spreads), verticals, butterflies — paying the spreads on each leg. On a liquid index, a detection more often signals a stale quote than a real opportunity: it's also the best test of the quality of the loaded file.

---

## The Interface

| Tab | Content |
|---|---|
| **Market** | Term structure, implied forwards / rates / dividends, full enriched chain |
| **Pricer** | One option, all models, all greeks, convergence study |
| **3D Surfaces** | Two surfaces side-by-side with shared scale, plus their difference map |
| **Smile & Models** | Smile for one maturity, all models superimposed, risk-neutral density, calibrated parameters |
| **Signals** | Detector settings, gap map, opportunities table, ticket and reasoning |
| **Arbitrages** | Static violations, leg by leg |
| **Risk & Scenarios** | Greek profiles, multi-leg position, Spot × Volatility P&L matrix |
| **Data** | OptionsDX files, upload, direct download, index registry |
| **Method** | What the tool does, in order, and what it doesn't do |

The 3D surfaces leave **empty** the area beyond the strikes actually quoted for the maturity in question. The models know how to answer there, but no option is tradable there: extrapolating would produce volatility spikes at 70% with no market counterparty.

---

## Architecture

```
optix/
├── cpp/                        # C++17 calculation core
│   ├── include/optix/
│   │   ├── common.hpp          # normal, inverse normal, interpolation
│   │   ├── black_scholes.hpp   # closed formula + greeks + Bjerksund-Stensland
│   │   ├── binomial.hpp        # CRR, Jarrow-Rudd, Tian, Leisen-Reimer, trinomial
│   │   ├── montecarlo.hpp      # GBM, Heston QE, local vol, Longstaff-Schwartz, exotics
│   │   ├── heston.hpp          # characteristic function, Lewis, strike scale, SABR
│   │   ├── implied_vol.hpp     # Newton + Brent, implied forward
│   │   └── pde.hpp             # Crank-Nicolson + Rannacher, local vol, American
│   └── src/bindings.cpp        # pybind11
│
├── optix/
│   ├── engine.py               # C++ / Python fallback router
│   ├── _fallback.py            # same API, in NumPy/SciPy
│   ├── pipeline.py             # orchestration + cache
│   ├── data/
│   │   ├── indices.py          # registry: currency, multiplier, exercise
│   │   ├── schema.py           # normalized chain schema
│   │   ├── optionsdx.py        # parser + HTTP client
│   │   ├── yahoo.py            # secondary source
│   │   ├── synthetic.py        # market generator
│   │   └── loaders.py          # source router
│   ├── models/
│   │   ├── ivsurface.py        # implied forwards, implied vol, diagnostics
│   │   ├── svi.py              # SVI + butterfly and calendar no-arbitrage
│   │   ├── dupire.py           # local volatility
│   │   ├── heston_calib.py     # Heston calibration
│   │   └── sabr_calib.py       # SABR calibration
│   ├── analytics/
│   │   ├── valuation.py        # multi-model valuation of a chain
│   │   └── signals.py          # signals + static arbitrages
│   └── web/                    # Flask + Plotly front-end
│
├── tests/                      # 76 tests
├── setup.py                    # extension build
└── run.py                      # entry point
```

### The Dual Engine

`optix/engine.py` exposes a `core` object that points either to the compiled C++ extension or to `_fallback.py`. **Both implement exactly the same API** and the engine tests pass identically on both. On deterministic methods, the results coincide to six decimal places.

Force Python fallback (useful for debugging):

```bash
OPTIX_FORCE_PYTHON=1 python run.py
```

---

## Implementation Details That Make the Difference

**Variance Reduction in Monte Carlo.** Antithetic + control variate on `E[e^{-rT} S_T]` with optimal β + uniform stratification. On an at-the-money call, 200,000 paths give an error of 8·10⁻⁶ index points where raw Monte Carlo gives 0.2.

**Monte Carlo Greeks.** Delta and vega via *pathwise* method, gamma via likelihood ratio (since the payoff is not twice differentiable, pathwise doesn't apply to gamma). Result: five-decimal agreement with closed formulas.

**Andersen's QE Scheme** for Heston, with martingale correction. The Feller condition is verified and displayed: it is most often violated on equity indices, which is normal and documented in the interface.

**Rannacher.** The first two time steps of the Crank-Nicolson are fully implicit, to dampen oscillations caused by the payoff kink.

**Leisen-Reimer Tree + Richardson Extrapolation** for American options: convergence in 1/n² instead of 1/n, with the error alternating sign at each step in CRR.

**Strike Scales.** Monte Carlo in local volatility and Heston evaluate an entire scale of strikes on the **same set of paths**: cost almost identical to a single strike, and above all, mutually coherent prices — no different noise from one strike to another, therefore no false butterfly arbitrage manufactured by the simulator.

---

## What the Tool Does Not Do

It does not take into account transaction costs beyond the displayed spread, nor margin calls, nor market impact. It assumes the read quotes are simultaneous, which is false on end-of-day data where illiquid series freeze before the close. It does not model discrete dividends (relevant for SPY and QQQ, not for cash-settled indices).

Finally, a persistent gap is more often the sign of stale data or a poorly anticipated dividend than an opportunity. The static arbitrage module is precisely meant to do this sorting: if a file produces dozens of elementary bound violations, it's the data that must be questioned, not the market.

**This repository is an analysis and educational tool, not investment advice.**
