from Pricing.pricing import Pricing
from Objects.modes import analytic,numerical
import numpy as np

class b_s_Method:
    def __init__(self,name):
        self.name = name
    def get_functions_analytic(self,**kwargs):
        "TBD in daughter"
        pass
    def get_functions_numerical(self,**kwargs):
        "TBD in daughter"
        pass
    def solve(self,**kwargs):
        "TBD in daughter"
        pass

"""Définit pour les modèles à sigma, à définir une classe plus générale pour calibrer n'importe quel paramètre"""

class Newton(b_s_Method):

    def __init__(self):
        super().__init__("Newton")

    @staticmethod
    def get_functions_analytic(product,model):
        def df(sigma):
            new_model = model.new_model(sigma=sigma)
            return Pricing(product,new_model).compute_analytic_vega()
        return {"df": df}

    @staticmethod
    def get_functions_numerical_markov(product, model,Z_vec):
        def df(sigma):
            new_model = model.new_model(sigma=sigma)
            return Pricing(product, new_model).compute_numerical_vega_markov(Z_vec)
        return {"df": df}

    def solve(self, f, df, x0, error):
        x = x0
        for i in range(100):
            f_x = f(x)
            if abs(f_x) < error:
                return x
            derivative = df(x)
            if abs(derivative) < 1e-14:
                raise ValueError("Derivative too close to zero")
            x = x - f_x / derivative
        raise ValueError("Newton didn't converge")

    def solve_vectorized(self, f, df, x0, error):
        x = np.array(x0, dtype=float, copy=True)
        for i in range(100):
            f_x = f(x)
            if not np.all(np.isfinite(f_x)):
                raise ValueError("Non-finite residuals")
            non_converge = np.abs(f_x) >= error
            if not np.any(non_converge):
                return x
            derivative = df(x)
            if np.any(~np.isfinite(derivative[non_converge])):
                raise ValueError("Non-finite derivative")
            if np.any(np.abs(derivative[non_converge]) < 1e-14):
                raise ValueError("Derivative too close to zero")
            x[non_converge] -= f_x[non_converge] / derivative[non_converge]
        raise ValueError("Vectorized Newton didn't converge")



class Dichotomie(b_s_Method):
    def __init__(self):
        super().__init__("Dichotomie")

    @staticmethod
    def get_functions_analytic(product,model):
        pass
    @staticmethod
    def get_functions_numerical_markov(product,model,n_paths):
        pass
    def solve(self, f, a,b, error):
        for i in range(100):
            c = (a+b)/2
            f_a = f(a)
            f_c = f(c)
            if abs(f_c) < error:
                return c
            if f_a*f_c < 0:
                b = c
            else :
                a = c
        raise ValueError("Bisection didn't converge")




