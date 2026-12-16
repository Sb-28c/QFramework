from Models.models import Black_and_Scholes,Dupire,Heston,SSVI
from Objects import nature
from Objects.modes import analytic,numerical
from Objects.nature import CalibVol,CalibPrice
from Parametrics.vol_param import ssvi_surface
import numpy as np
from Objects.option import Call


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
    mask = np.isfinite(IV)
    surface_calib = np.zeros_like(IV, dtype=float)

    for i in range(len(T)):
        for j in range(len(K)):
            if not mask[i, j]:
                continue
            product = Call(S0, K[j], T[i], 1) #on se restreint aux calls pour l'instant -> même vol impli sur (K,T)

            # Inversion Black-Scholes avec ImpliedVol
            model_bs_for_inversion = Black_and_Scholes(IV[i,j],r,q)
            iv_object = ImpliedVol(product,model_bs_for_inversion,prices[i,j])
            iv_heston = iv_object.compute(analytic,Newton,x0 = IV[i,j],error=1e-10)  #on part de la vol implicite présente sur le mkt/à voir pr modifier par le point d'inflexion
            surface_calib[i,j] = iv_heston

    residus = surface_calib - IV

    return residus[mask]

