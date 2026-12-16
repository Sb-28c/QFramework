import numpy as np
from scipy.integrate import quad #pour commencer
from numpy.polynomial.legendre import leggauss

def d_u(kappa,u,rho,sigma):
    return np.sqrt((kappa-1j*u*rho*sigma)**2 +sigma**2*(u**2+1j*u))

def g_u(kappa,u,rho,sigma):
    d = d_u(kappa,u,rho,sigma)
    num = kappa - 1j*u*rho*sigma-d
    denom = kappa - 1j*u*rho*sigma + d
    return num/denom

def B_T_u(T,kappa,u,rho,sigma):
    d = d_u(kappa,u,rho,sigma)
    num = (kappa - 1j*u*rho*sigma - d)*(1-np.exp(-d*T))
    denom = sigma**2*(1-g_u(kappa,u,rho,sigma)*np.exp(-d*T))
    return num/denom

def A_T_u(T,r,q,teta,kappa,u,rho,sigma):
    d = d_u(kappa, u, rho, sigma)
    return 1j*u*(r-q)*T+kappa*teta/(sigma**2)*((kappa-1j*u*rho*sigma-d)*T-2*np.log((1-g_u(kappa,u,rho,sigma)*np.exp(-d*T))/(1-g_u(kappa,u,rho,sigma))))

def phi_T_u(S0,T,r,q,teta,kappa,u,rho,sigma,v0):
    A = A_T_u(T,r,q,teta,kappa,u,rho,sigma)
    B = B_T_u(T,kappa,u,rho,sigma)
    return np.exp(1j*u*np.log(S0) + A + B*v0)


def integrand_P1(u,S0,K,T,r,q,teta,kappa,rho,sigma,v0):
    forward = S0*np.exp((r-q)*T)
    phi = phi_T_u(S0,T,r,q,teta,kappa,u-1j,rho,sigma,v0)
    return np.real(np.exp(-1j*u*np.log(K))*phi/(1j*u*forward))


def integrand_P2(u,S0,K,T,r,q,teta,kappa,rho,sigma,v0):

    phi = phi_T_u(S0,T,r,q,teta,kappa,u,rho,sigma,v0)

    return np.real(np.exp(-1j*u*np.log(K))*phi/(1j*u))

#vecto sous u et K pr calcul de l'inté

def integrand_P1_vectorized(u, S0, K, T, r, q, teta, kappa, rho, sigma, v0):
    forward = S0 * np.exp((r - q) * T)
    phi = phi_T_u(S0, T, r, q, teta, kappa,u - 1j, rho, sigma, v0)
    G = phi / (1j * u * forward)
    M = np.exp(-1j * u[:, None] * np.log(K)[None, :])
    return np.real(M * G[:, None])


def integrand_P2_vectorized(u, S0, K, T, r, q, teta, kappa, rho, sigma, v0):
    phi = phi_T_u(S0, T, r, q, teta, kappa,u, rho, sigma, v0)
    G = phi / (1j * u)
    M = np.exp(-1j * u[:, None] * np.log(K)[None, :])
    return np.real(M * G[:, None])


def gauss_legendre_grid(n_points=128, U_max=150):

    nodes, weights = leggauss(n_points)

    u = U_max / 2 * (nodes + 1)
    weights = U_max / 2 * weights

    return u, weights

#u,K

def P1_vectorized(S0, K, T, r, q, teta, kappa, rho, sigma, v0,u, weights):
    integrand_matrix = integrand_P1_vectorized( u, S0, K, T, r, q, teta,kappa, rho, sigma, v0)
    integral = weights @ integrand_matrix
    return 0.5 + integral / np.pi

def P2_vectorized(S0, K, T, r, q, teta, kappa, rho, sigma, v0,u, weights):
    integrand_matrix = integrand_P2_vectorized(u, S0, K, T, r, q, teta,kappa, rho, sigma, v0)
    integral = weights @ integrand_matrix

    return 0.5 + integral / np.pi


def P1(S0,K,T,r,q,teta,kappa,rho,sigma,v0):
    integral, error = quad(integrand_P1,0,np.inf,args=(S0,K,T,r,q,teta,kappa,rho,sigma,v0),epsabs=1e-10,epsrel=1e-10,limit=200)

    return 0.5 + integral / np.pi

def P2(S0,K,T,r,q,teta,kappa,rho,sigma,v0):

    integral, error = quad(integrand_P2,0, np.inf,args=(S0,K,T,r,q,teta,kappa,rho,sigma,v0), epsabs=1e-10,epsrel=1e-10,limit=200)

    return 0.5 + integral/np.pi


#version vectorisé pour calib :
def heston_call_surface(S0, K, T, r, q, teta, kappa, rho, sigma, v0, u, weights):

    price_surface = np.zeros((len(T), len(K)))

    for i in range(len(T)):

        p1 = P1_vectorized( S0, K, T[i], r, q, teta, kappa,rho, sigma, v0, u, weights)

        p2 = P2_vectorized( S0, K, T[i], r, q, teta, kappa, rho, sigma, v0, u, weights)

        price_surface[i, :] = ( S0 * np.exp(-q * T[i]) * p1- K * np.exp(-r * T[i]) * p2)

    return price_surface



"""
S0 = 100
r = 0.04
q = 0.02
T = 1
u = np.array([0.1, 0.2, 0.3, 0.4])
K = np.array([80, 90, 100, 110, 120])
kappa = 2
teta = 0.04 #vol 20%
volvol = 0.30
rho = -0.7
v0 = 0.09 #30%

phi = phi_T_u(S0, T, r, q, teta, kappa, u, rho, volvol, v0)

print(phi)
print(phi.shape)

M = u[:,None]*K[None,:]
print(M)

from time import perf_counter

u, weights = gauss_legendre_grid(
    n_points=128,
    U_max=150
)

# Pricing classique

start = perf_counter()

prices_classic = np.array([
    S0 * np.exp(-q*T) *
    P1(S0, k, T, r, q, teta, kappa, rho, volvol, v0)
    - k * np.exp(-r*T) *
    P2(S0, k, T, r, q, teta, kappa, rho, volvol, v0)
    for k in K
])

time_classic = perf_counter() - start


# Pricing vectorisé

start = perf_counter()

p1 = P1_vectorized(
    S0, K, T, r, q, teta, kappa,
    rho, volvol, v0, u, weights
)

p2 = P2_vectorized(
    S0, K, T, r, q, teta, kappa,
    rho, volvol, v0, u, weights
)

prices_vectorized = (
    S0 * np.exp(-q*T) * p1
    - K * np.exp(-r*T) * p2
)

time_vectorized = perf_counter() - start


print("Classic prices :", prices_classic)
print("Vectorized prices :", prices_vectorized)

print("Absolute errors :", np.abs(
    prices_classic - prices_vectorized
))

print("Maximum error :", np.max(
    np.abs(prices_classic - prices_vectorized)
))

print("Classic time :", time_classic)
print("Vectorized time :", time_vectorized)
"""




