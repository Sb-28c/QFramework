import numpy as np
from scipy.stats import norm
from Objects.option import Call, Put, Digit_call, Digit_put
from Models.models import Black_and_Scholes
from Objects.greeks_object import Delta, Gamma,Theta, Vega, Rho, Psi
from Objects.modes import numerical,analytic

dico_greek = {}

"""Vega --> diviser par 100 pr 1% de var / Delta --> +1 100 à 101 / Thêta sensi sur 1 an --> à diviser par 365 pr jour / Rhô --> à diviser par 100 pr +1% """

def save_formula(product, model, mode, greek):
    def getfunc(func):
        if (product, model,mode) not in dico_greek:
            dico_greek[(product, model,mode)] = {}
        dico_greek[(product, model,mode)][greek] = func
        return func
    return getfunc

@save_formula(Call,Black_and_Scholes,analytic,Delta)
def bs_call_delta(product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0/K)+(r-q+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    return  np.exp(-q * T) * norm.cdf(d1)

@save_formula(Call,Black_and_Scholes,analytic,Gamma)
def bs_call_gamma(product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0/K)+(r-q+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    return  np.exp(-q * T) * norm.pdf(d1)/(S0*sigma*np.sqrt(T))

@save_formula(Call,Black_and_Scholes,analytic,Theta)
def bs_call_theta(product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0/K)+(r-q+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return  -(S0*np.exp(-q*T)*norm.pdf(d1)*sigma)/(2*np.sqrt(T)) -r*K*np.exp(-r*T)*norm.cdf(d2)+q*S0*np.exp(-q*T)*norm.cdf(d1)

@save_formula(Call,Black_and_Scholes,analytic,Vega)
def bs_call_vega(product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0/K)+(r-q+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    return S0 * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)

@save_formula(Call,Black_and_Scholes,analytic,Rho)
def bs_call_rho(product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0/K)+(r-q+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K*T*np.exp(-r*T)*norm.cdf(d2)

@save_formula(Put,Black_and_Scholes,analytic,Delta)
def bs_put_delta(product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0/K)+(r-q+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    return  - np.exp(-q * T) * norm.cdf(-d1)

@save_formula(Put,Black_and_Scholes,analytic,Gamma)
def bs_put_gamma(product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0/K)+(r-q+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    return  np.exp(-q * T) * norm.pdf(d1)/(S0*sigma*np.sqrt(T))

@save_formula(Put,Black_and_Scholes,analytic,Theta)
def bs_put_theta(product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0/K)+(r-q+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return  -(S0*np.exp(-q*T)*norm.pdf(d1)*sigma)/(2*np.sqrt(T)) +r*K*np.exp(-r*T)*norm.cdf(-d2)-q*S0*np.exp(-q*T)*norm.cdf(-d1)

@save_formula(Put,Black_and_Scholes,analytic,Vega)
def bs_put_vega(product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0/K)+(r-q+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    return S0 * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)

@save_formula(Put,Black_and_Scholes,analytic,Rho)
def bs_put_rho(product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0/K)+(r-q+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return -K*T*np.exp(-r*T)*norm.cdf(-d2)

@save_formula(Digit_call,Black_and_Scholes,analytic,Delta)
def bs_digit_call_delta (product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return  np.exp(-r * T) *norm.pdf(d2)/(S0*sigma*np.sqrt(T))

@save_formula(Digit_call,Black_and_Scholes,analytic,Gamma)
def bs_digit_call_gamma (product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return  -(np.exp(-r * T) *norm.pdf(d2)/((S0**2)*sigma*np.sqrt(T)))*(1+d2/(sigma*np.sqrt(T)))

@save_formula(Digit_call,Black_and_Scholes,analytic,Vega)
def bs_digit_call_vega (product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return  -np.exp(-r * T) *norm.pdf(d2)*d1/sigma

@save_formula(Digit_call,Black_and_Scholes,analytic,Theta)
def bs_digit_call_theta (product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return  r*np.exp(-r*T)*norm.cdf(d2) + np.exp(-r*T)*norm.pdf(d2)*((r-q)/(sigma*np.sqrt(T)) -d1/(2*T))

@save_formula(Digit_call,Black_and_Scholes,analytic,Rho)
def bs_digit_call_rho (product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return  -T*np.exp(-r*T)*norm.cdf(d2)+np.exp(-r*T)*norm.pdf(d2)*np.sqrt(T)/sigma

@save_formula(Digit_call,Black_and_Scholes,analytic,Psi)
def bs_digit_call_psi (product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return  -np.exp(-r*T)*norm.pdf(d2)*np.sqrt(T)/sigma

@save_formula(Digit_put,Black_and_Scholes,analytic,Delta)
def bs_digit_put_delta (product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return  -np.exp(-r * T) *norm.pdf(d2)/(S0*sigma*np.sqrt(T))

@save_formula(Digit_put,Black_and_Scholes,analytic,Gamma)
def bs_digit_put_gamma (product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return  (np.exp(-r * T) *norm.pdf(d2)/((S0**2)*sigma*np.sqrt(T)))*(1+d2/(sigma*np.sqrt(T)))

@save_formula(Digit_put,Black_and_Scholes,analytic,Vega)
def bs_digit_put_vega (product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return  np.exp(-r * T) *norm.pdf(d2)*d1/sigma

@save_formula(Digit_put,Black_and_Scholes,analytic,Theta)
def bs_digit_put_theta (product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return  r*np.exp(-r*T)*norm.cdf(-d2) - np.exp(-r*T)*norm.pdf(d2)*((r-q)/(sigma*np.sqrt(T)) -d1/(2*T))

@save_formula(Digit_put,Black_and_Scholes,analytic,Rho)
def bs_digit_put_rho (product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return  -T*np.exp(-r*T)*norm.cdf(-d2)-np.exp(-r*T)*norm.pdf(d2)*np.sqrt(T)/sigma

@save_formula(Digit_put,Black_and_Scholes,analytic,Psi)
def bs_digit_put_psi (product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return  np.exp(-r*T)*norm.pdf(d2)*np.sqrt(T)/sigma



@save_formula(Call,Black_and_Scholes,numerical,Vega)
def bs_call_vega_numerical(product,model,Z_vec):
    """Following Pathwise method"""
    S0 = product.S0
    T = product.T
    r = model.r
    """
    trajectories_and_random_var = model.markov_trajectories(S0, product.T, n_paths)
    S_T = trajectories_and_random_var["SJ"]
    Z_T = trajectories_and_random_var["Random"]"""
    S_T = model.markov_trajectories(S0, product.T, Z_vec)
    indic_exercice_ = product.exercice(S_T)
    indic_cross_S = indic_exercice_ * S_T
    vega_sum = indic_cross_S * (-model.sigma * T + np.sqrt(T) * Z_vec)
    vega = (np.exp(-r * T) * np.mean(vega_sum))
    return vega

@save_formula(Put,Black_and_Scholes,numerical,Vega)
def bs_put_vega_numerical(product,model,Z_vec):
    """Following Pathwise method"""
    S0 = product.S0
    T = product.T
    r = model.r
    """
    trajectories_and_random_var = model.markov_trajectories(S0, product.T, n_paths)
    S_T = trajectories_and_random_var["SJ"]
    Z_T = trajectories_and_random_var["Random"]"""
    S_T = model.markov_trajectories(S0, product.T, Z_vec)
    indic_exercice_ = product.exercice(S_T)
    indic_cross_S = indic_exercice_ * S_T
    vega_sum = -indic_cross_S * (-model.sigma * T + np.sqrt(T) * Z_vec)
    vega = (np.exp(-r * T) * np.mean(vega_sum))
    return vega




