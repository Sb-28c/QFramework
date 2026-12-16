import numpy as np
from scipy.stats import norm
from Objects.option import Call, Put, Digit_call, Digit_put
from Models.models import Black_and_Scholes,SSVI,Heston
from tools.Heston_tools import P1,P2

dico_formule_close = {}

def save_formula(product,model):
    def getfunc(func):
        dico_formule_close[(product,model)] = func
        return func
    return getfunc

@save_formula(Call,Black_and_Scholes)
def b_s_call(product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0/K)+(r-q+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return S0 * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

@save_formula(Put,Black_and_Scholes)
def b_s_put(product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0/K)+(r-q+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * np.exp(-q * T) * norm.cdf(-d1)

@save_formula(Digit_call,Black_and_Scholes)
def b_s_digit_call (product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return  np.exp(-r * T) *norm.cdf(d2)

@save_formula(Digit_put,Black_and_Scholes)
def b_s_digit_put (product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    sigma = model.sigma
    r = model.r
    q = model.q
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return  np.exp(-r * T) *norm.cdf(-d2)

@save_formula(Call, SSVI)
def ssvi_call(product, model):
    sigma = model.implied_vol(product.S0, product.K, product.T)
    bs = Black_and_Scholes(sigma, model.r, model.q)
    return b_s_call(product, bs)

@save_formula(Put, SSVI)
def ssvi_put(product, model):
    sigma = model.implied_vol(product.S0, product.K, product.T)
    bs = Black_and_Scholes(sigma, model.r, model.q)
    return b_s_put(product, bs)

@save_formula(Digit_call, SSVI)
def ssvi_digit_call(product, model):
    S0 = product.S0
    K = product.K
    T = product.T
    r = model.r
    k = model.log_moneyness(S0,K, T)
    w = model.w(k,T)
    w_k = model.derivative_k(k,T)
    d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
    return np.exp(-r*T)*(norm.cdf(d2)-norm.pdf(d2)*w_k/(2 * np.sqrt(w)))


@save_formula(Digit_put, SSVI)
def ssvi_digit_put(product, model):
    S0 = product.S0
    K = product.K
    T = product.T
    r = model.r
    k = model.log_moneyness(S0,K, T)
    w = model.w(k,T)
    w_k = model.derivative_k(k,T)
    d2 = -k / np.sqrt(w) - np.sqrt(w) / 2

    return np.exp(-r*T)*(norm.cdf(-d2)+norm.pdf(d2)*w_k/(2 * np.sqrt(w)))

@save_formula(Call,Heston)
def heston_call(product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    r = model.r
    q = model.q
    kappa = model.kappa
    teta = model.teta
    sigma = model.sigma
    rho = model.rho
    v0 = model.v0
    p1 = P1(S0,K,T,r,q,teta,kappa,rho,sigma,v0)
    p2 = P2(S0,K,T,r,q,teta,kappa,rho,sigma,v0)
    return S0*np.exp(-q*T)*p1 - K*np.exp(-r*T)*p2

@save_formula(Put,Heston)
def heston_put(product,model):
    call_price = heston_call(product,model)
    S0 = product.S0
    K = product.K
    T = product.T
    r = model.r
    q = model.q
    return call_price-S0*np.exp(-q*T) + K*np.exp(-r*T)

@save_formula(Digit_call,Heston)
def heston_digit_call(product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    r = model.r
    q = model.q
    kappa = model.kappa
    teta = model.teta
    sigma = model.sigma
    rho = model.rho
    v0 = model.v0
    p2 = P2(S0,K,T,r,q,teta,kappa,rho,sigma,v0)
    return np.exp(-r*T) * p2

@save_formula(Digit_put,Heston)
def heston_digit_put(product,model):
    S0 = product.S0
    K = product.K
    T = product.T
    r = model.r
    q = model.q
    kappa = model.kappa
    teta = model.teta
    sigma = model.sigma
    rho = model.rho
    v0 = model.v0
    p2 = P2(S0,K,T,r,q,teta,kappa,rho,sigma,v0)
    return np.exp(-r*T) * (1-p2)


#for (product, model), func in dico_formule_close.items():
    #print(product.__name__, model.__name__, func.__name__)