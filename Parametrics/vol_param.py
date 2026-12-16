import numpy as np

"""Utilité : Pour générer une vol impli de marché """
"""https://github.com/JackJacquier/SSVI/blob/master/SSVILocalVol.ipynb"""
"""https://arxiv.org/pdf/1204.0646"""

"""On se limite pour le moment à une SSVI dans sa forme puissance"""


def ssvi_parameters(k, theta, rho, eta, gamma):

    phi = eta / theta**gamma

    D = np.sqrt((phi * k + rho)**2 + 1 - rho**2)

    return phi, D


def ssvi_surface(K, T, S0, r, q, rho, eta, gamma,sigma_atmf, theta_func=None, theta_prime_func=None):

    K_grid, T_grid = np.meshgrid(K, T)

    F_grid = S0 * np.exp((r - q) * T_grid)
    k = np.log(K_grid / F_grid)

    if theta_func is None:
        theta = sigma_atmf**2 * T_grid
        theta_prime = sigma_atmf**2
    else:
        if theta_prime_func is None:
            raise ValueError("theta_prime_func must be provided")

        theta = theta_func(T_grid)
        theta_prime = theta_prime_func(T_grid)

    W = ssvi_total_variance(k, theta, rho, eta, gamma)

    IV = np.sqrt(W / T_grid)

    dico_ssvi = {}

    dico_ssvi["set"] = IV
    dico_ssvi["maturity"] = T
    dico_ssvi["strike"] = K

    dico_ssvi["k"] = k
    dico_ssvi["theta"] = theta
    dico_ssvi["theta_prime"] = theta_prime
    dico_ssvi["W"] = W

    dico_ssvi["rho"] = rho
    dico_ssvi["eta"] = eta
    dico_ssvi["gamma"] = gamma

    return dico_ssvi


def ssvi_derivative_k(k, theta, rho, eta, gamma):

    """First derivative of W with respect to k."""

    phi, D = ssvi_parameters(k, theta, rho, eta, gamma)

    return theta * phi / 2 * (rho + (phi * k + rho) / D )

def ssvi_derivative_kk(k, theta, rho, eta, gamma):

    """Second derivative of W with respect to k."""

    phi, D = ssvi_parameters(k, theta, rho, eta, gamma)

    return theta * phi**2 * (1 - rho**2) / (2 * D**3)

def ssvi_derivative_T(k, theta, theta_prime, rho, eta, gamma):

    """First derivative of W with respect to T at fixed k."""

    phi, D = ssvi_parameters(k, theta, rho, eta, gamma)

    return theta_prime / 2 * (1 + rho * phi * k + D- gamma * phi * k * ( rho + (phi * k + rho) / D))


def ssvi_total_variance(k, theta, rho, eta, gamma):

    phi, D = ssvi_parameters(k, theta, rho, eta, gamma)

    return theta / 2 * (1 + rho * phi * k + D)
"""SABR par exemple a rajouter"""