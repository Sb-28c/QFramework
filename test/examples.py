from Objects.option import Call,Put,Digit_call,Digit_put
from Models.models import Black_and_Scholes
from Pricing.pricing import Pricing
from Models.models import SSVI
from Objects.modes import analytic, numerical
from Objects.nature import CalibVol
from Calibration.calibration_price_vol import Calib_model
from Calibration.calib_methodes import Gauss_Newton
from Models.models import Heston
from Pricing.pricing import Pricing
import numpy as np
from Parametrics.vol_param import ssvi_surface
from Models.models import Dupire
from Objects.modes import analytic
from Objects.linear_structured_products import Linear_Vanilla
from Pricing.pricing_linear import PricingLinear
import matplotlib.pyplot as plt

S0 = 100
T = 1
r = 0.03
q = 0.02

#-----------------------------------------------
#-----------------------------------------------
                #PRICING SECTION
#-----------------------------------------------
#-----------------------------------------------

#Option construction

option = Call(S0=S0, K=100, T=1)

#B&S Pricing

model = Black_and_Scholes(sigma=0.20, r=r, q=q)
engine_bs = Pricing(option, model)
print("Black Scholes price")
print("Analytical price:", engine_bs.analytic())
print("Monte Carlo price:", engine_bs.monte_carlo(252, 50000))
print("Greeks:", engine_bs.compute_analytic_greek())

#Heston Pricing
kappa = 2
teta = 0.04
volvol = 0.30
rho_heston = -0.70
v0 = 0.09
heston = Heston(r=r, q=q,kappa=kappa , teta=teta, sigma=volvol,rho=rho_heston, v0=v0)

engine_hest = Pricing(option, heston)
print("\nHeston price")
print("Semi-analytical price:", engine_hest.analytic())
print("Monte Carlo price:", engine_hest.monte_carlo(252, 50000))

#Market Data construction

K = np.linspace(S0*0.6, S0*1.6, 6)
T = np.linspace(0.3, 5, 6)

rho = -0.40
eta = 0.50
gamma = 0.40
sigma_atmf = 0.20

surface = ssvi_surface(K, T, S0, r, q,rho, eta, gamma, sigma_atmf)

#Dupire and SSVI pricing

dupire = Dupire(r, q, surface, analytic)
ssvi_mod = SSVI(r,q,rho,eta,gamma,sigma_atmf)
local_vol = dupire.compute_local_vol()
engine_dup = Pricing(option, dupire)
engine_ssvi = Pricing(option, ssvi_mod)

print("\nThe performance can be lowered by the number of points present in the market Data construction")
print("Dupire prices")
print("Analytical price:", engine_ssvi.analytic())
print("Monte Carlo price:", engine_dup.monte_carlo(252, 50000))


#-----------------------------------------------
#-----------------------------------------------
                #CALIBRATION SECTION
#-----------------------------------------------
#-----------------------------------------------

#SSVI Calibration
print("\n SSVI Calibration")

initial_model = SSVI(r=r, q=q, rho=-rho,eta=eta, gamma=gamma, sigma_atmf=sigma_atmf)

calibration = Calib_model(100, initial_model, CalibVol, surface)

ssvi_params, ssvi_rmse = calibration.compute(analytic, Gauss_Newton,derivation_mode=numerical,max_iter=40, alpha=0.5)

print("Calibrated parameters:", ssvi_params)
print("RMSE in volatility basis points:", ssvi_rmse * 10000)

#Heston's calibration

print("\n Heston Calibration")
print("Be aware that if the grid maturity is starting too close to zero, the Heston calibration may fail")
print("Calibration may take some time...")
initial_heston = Heston(r=r,q=q,kappa=kappa,teta=teta,sigma=volvol,rho=rho_heston,v0=v0)

calibration_heston = Calib_model(S0, initial_heston, CalibVol, surface)

heston_params, heston_rmse = calibration_heston.compute(analytic, Gauss_Newton,derivation_mode=numerical,h=1e-5,tol=1e-8, max_iter=40,alpha=0.5)


print("Calibrated parameters:", heston_params)
print("RMSE in volatility basis points:", heston_rmse * 10000)

#Once the parameters are calibrated, we can now price different structures with the differents models :

T_option = 1

# OPTION STRUCTURES

print("\nOPTION STRUCTURES PRICING")

#-----------------------------------------------------------------------------
call_spread = Linear_Vanilla(S0, T_option, Call, S0, 1,Call, S0*1.1, -1)

put_spread = Linear_Vanilla(S0, T_option,Put, S0, 1,Put, S0*0.9, -1)

butterfly = Linear_Vanilla(S0, T_option,Call, S0*0.9, 1,Call, S0, -2,Call, S0*1.1, 1)

straddle = Linear_Vanilla(S0, T_option,Call, S0, 1,Put, S0, 1)

strangle = Linear_Vanilla(S0, T_option,Call, S0*1.1, 1,Put, S0*0.9, 1)
#-----------------------------------------------------------------------------
structures = {"Call Spread": call_spread,"Put Spread": put_spread,"Butterfly": butterfly,"Straddle": straddle,"Strangle": strangle}

#=============================MODEL CREATION==================================
#=============================================================================
ssvi_calibrated_model = SSVI(r, q,*ssvi_params)

heston_calibrated_model = Heston(r, q, *heston_params)

#Once the SSVI surface is calibrated, we can add points for the Dupire pricing
#-----------------------------------------------------------------------------
K_dupire = np.linspace(S0*0.4, S0*2, 201)
T_dupire = np.linspace(0.001, 5, 201)
surface_dupire = ssvi_surface(K_dupire, T_dupire, S0, r, q,*ssvi_params)
dupire_model = Dupire(r,q,surface_dupire,analytic)
#-----------------------------------------------------------------------------
#=============================================================================
#=============================================================================

n_paths = 50000
n_steps = 252
dt = 1/n_steps

for name, structure in structures.items():
    print("\n" ,name)
    engine_calib_ssvi = PricingLinear(structure,ssvi_calibrated_model)
    engine_calib_hest = PricingLinear(structure,heston_calibrated_model)
    engine_dupire = PricingLinear(structure,dupire_model)
    print("SSVI analytical price ", ":", engine_calib_ssvi.analytic())
    print("Dupire MC price ", ":", engine_dupire.monte_carlo(n_paths, dt))
    print("Heston semi-analytic price ", ":", engine_calib_hest.analytic())
    print("Heston MC price ", ":", engine_calib_hest.monte_carlo(n_paths,dt))

