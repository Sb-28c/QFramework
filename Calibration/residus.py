from Models.models import Black_and_Scholes,Dupire,Heston,SSVI
from Objects import nature
from Objects.modes import analytic,numerical
from Objects.nature import CalibVol,CalibPrice
from Parametrics.vol_param import ssvi_surface
import numpy as np
from Objects.option import Call
from time import perf_counter
from Calibration.calib_iv_bs import ImpliedVol
from Calibration.b_s_methodes import Newton,Dichotomie
from tools.Heston_tools import heston_call_surface,gauss_legendre_grid


dico_residus = {}
def save_residus_formula(model,mode,nature):
    def getfunc(func):
        dico_residus[(model,mode,nature)] = func
        return func
    return getfunc

@save_residus_formula(SSVI,analytic,CalibVol)
def ssvi_residus_analytical(params,S0,r,q,dico_mkt):
    rho, eta, gamma, sigma_atmf = params
    IV = dico_mkt["set"]
    T = dico_mkt["maturity"]
    K = dico_mkt["strike"]
    surface_calib_dico = ssvi_surface(K,T,S0,r,q,rho,eta,gamma,sigma_atmf)
    surface_calib = surface_calib_dico["set"]
    mask = np.isfinite(IV)  #pour gérer les trous dans les vols imp mkt
    residus = (surface_calib - IV)
    return residus[mask]

#directement vectorisé pour accélerer le processus
u, weights = gauss_legendre_grid(128, 150)
@save_residus_formula(Heston, analytic, CalibVol)
def heston_residus_analytical(params, S0, r, q, dico_mkt):

    kappa, teta, sigma, rho, v0 = params

    IV = dico_mkt["set"]
    T = dico_mkt["maturity"]
    K = dico_mkt["strike"]
    #model = Heston(r, q, kappa, teta, sigma, rho, v0)
    prices = heston_call_surface(S0, K, T, r, q, teta, kappa,rho, sigma, v0, u, weights)
    K_grid,T_grid = np.meshgrid(K,T)
    mask = np.isfinite(IV)
    #surface_calib = np.zeros_like(IV, dtype=float)
    model_bs = Black_and_Scholes(0.20, r, q)
    products = Call(S0,K_grid[mask],T_grid[mask],1)
    iv_object = ImpliedVol(products,model_bs,prices[mask] )
    surface_calib = iv_object.compute_vectorized(analytic, Newton,x0=IV[mask],error=1e-10)
    residus = surface_calib - IV[mask]

    return residus

