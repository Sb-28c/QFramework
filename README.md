# QFramework

A Python quantitative finance framework for derivatives pricing, stochastic modelling, volatility surfaces and model calibration.

**Live application:** [QFramework Web](https://qframework-web.onrender.com/)

## Features

| Model | Pricing                                        | Main capabilities |
| --- |------------------------------------------------| --- |
| Black-Scholes | Closed-form and Monte Carlo                    | European and digital options, analytical Greeks, pathwise Vega |
| SSVI | Direct pricing from implied volatility surface | Power-form implied volatility surfaces, analytical derivatives and smile-consistent digital prices |
| Dupire | Monte Carlo                                    | Local volatility derived from either a call price grid or an SSVI surface |
| Heston | Semi-analytical and Monte Carlo                | Characteristic function integration, stochastic variance simulation and calibration |

### Instruments

- European calls and puts.
- Cash-or-nothing digital calls and puts.
- Weighted combinations of vanilla and digital options.
- Range accrual notes.

## Installation

Clone this repository and run the following commands from its root directory.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The Python dependencies are NumPy, SciPy and Matplotlib. The repository contains the quantitative library; the separate web interface is not required to run it.

## Quick start

### Black-Scholes pricing

```python
from Objects.option import Call
from Models.models import Black_and_Scholes
from Pricing.pricing import Pricing

option = Call(S0=100, K=100, T=1)
model = Black_and_Scholes(sigma=0.20, r=0.03, q=0.02)

engine = Pricing(option, model)

print("Analytical price:", engine.analytic())
print("Monte Carlo price:", engine.monte_carlo(252, 20000))
print("Greeks:", engine.compute_analytic_greek())
```




### Heston pricing

```python
from Models.models import Heston
from Pricing.pricing import Pricing

heston = Heston(r=0.03, q=0.02,kappa=2.0, teta=0.04, sigma=0.30,rho=-0.70, v0=0.09)

engine = Pricing(option, heston)
print("Semi-analytical price:", engine.analytic())
print("Monte Carlo price:", engine.monte_carlo(252, 20000))
```

Here, `option` is the European call defined in the preceding example. The parameter `sigma` in Heston denotes the volatility-of-volatility parameter.

### SSVI and Dupire

An SSVI surface can be calibrated to implied volatility observations and used to construct a Dupire local volatility surface. The two models can then be compared by repricing European options.

```python
import numpy as np
from Parametrics.vol_param import ssvi_surface
from Models.models import Dupire
from Objects.modes import analytic

K = np.linspace(60, 160, 101)
T = np.linspace(0.01, 5, 101)

surface = ssvi_surface(K, T, 100, 0.03, 0.02,-0.40, 0.50, 0.40, 0.20)

dupire = Dupire(0.03, 0.02, surface, analytic)
local_vol = dupire.compute_local_vol()
```

### SSVI calibration

```python
from Models.models import SSVI
from Objects.modes import analytic, numerical
from Objects.nature import CalibVol
from Calibration.calibration_price_vol import Calib_model
from Calibration.calib_methodes import Gauss_Newton

initial_model = SSVI(r=0.03, q=0.02, rho=-0.35,eta=0.45, gamma=0.35, sigma_atmf=0.23)

calibration = Calib_model(100, initial_model, CalibVol, surface)

params, rmse = calibration.compute(analytic, Gauss_Newton,derivation_mode=numerical,max_iter=40, alpha=0.5)

print("Calibrated parameters:", params)
print("RMSE in volatility basis points:", rmse * 10000)
```

This example uses the synthetic surface constructed above. The calibration engine supports missing implied volatility observations represented by NaN values. RMSE is evaluated over available observations.

## Project structure

```text
QFramework/
├── Models/          # Model definitions and stochastic dynamics
├── Objects/         # Financial instruments and structured products
├── Pricing/         # Pricing engines, closed-form formulas and Greeks
├── Calibration/     # Implied volatility inversion and model calibration
├── Parametrics/     # SSVI parametrisation and analytical derivatives
├── datasets/        # Synthetic data generation
├── tools/           # Integration, Heston and payment calendar utilities
├── test/            # Examples
└── requirements.txt
```

The pricing and calibration engines use registries to dispatch the appropriate formulas according to the instrument, model and calculation mode.

## Web interface

A separate interactive web application provides workspaces for pricing, option structures, note products, simulations, volatility surfaces, calibration and model validation.

## Current scope and limitations

- The library focuses for now on single-underlying derivatives, with constant interest and dividend rates.
- Gauss-Newton is a local optimiser; convergence depends on initial parameters and input data. Parameter constraints and global arbitrage-free calibration are not fully enforced.
- Heston quadrature and Dupire local volatility depend on numerical grid selection. Short maturities and extreme strikes require additional stability checks.
- The validation datasets discussed here are synthetic, not live market quotes.
- This is an educational project, not a production-ready pricing or trading system.
