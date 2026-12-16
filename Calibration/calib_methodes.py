import numpy as np
from Objects.modes import analytic,numerical
from time import perf_counter

class CalibMethod:
    def __init__(self,name):
        self.name = name


class Gauss_Newton(CalibMethod):
    def __init__(self):
        super().__init__("Gauss Newton")

    def jacobian_numerical(self,residu_function,params, S0, r, q, dico_mkt, h=1e-5):
        IV = dico_mkt["set"]
        n_obs = np.sum(np.isfinite(IV)) #Gérer les voids
        jacobian = np.zeros((n_obs, len(params)))
        for i in range(len(params)):
            cop = params.copy()
            cop[i] = params[i] - h
            diff_minus = residu_function(cop, S0, r, q, dico_mkt)
            cop[i] = params[i] + h
            diff_plus = residu_function(cop, S0, r, q, dico_mkt)
            jacobian[:, i] = (diff_plus - diff_minus) / (2 * h)
        return jacobian

    def algo_tool(self,derivation_mode,residu_function,params, S0, r, q, dico_mkt, h=1e-5):
        if derivation_mode == analytic:
            return self.jacobian_analytic()  #A IMPLEMENTER
        elif derivation_mode == numerical:
            return self.jacobian_numerical(residu_function,params, S0, r, q, dico_mkt, h)

    def solve(self,initial_params, residu_function,S0, r, q, dico_mkt,derivation_mode=numerical,h=1e-5, tol=1e-8, max_iter=20,alpha=0.5):
        new_params = initial_params.copy()
        for i in range(max_iter):
            #start = perf_counter()
            res = residu_function(new_params, S0, r, q, dico_mkt)
            #print("Iteration :", i)
            #print("Objective :", 0.5 * np.sum(res ** 2))
            #print("Parameters :", new_params)
            jacobian = self.algo_tool(derivation_mode,residu_function,new_params, S0, r, q, dico_mkt, h)
            gradient = jacobian.T @ res
            hessian_approx = jacobian.T @ jacobian
            dp = np.linalg.solve(hessian_approx, gradient)
            new_params = new_params - alpha*dp #pour heston réduire le pas

            #print("Iteration time :", perf_counter() - start, flush=True)
            if np.linalg.norm(alpha*dp) < tol:
                break
        res_final = residu_function(new_params, S0, r, q, dico_mkt)
        rmse = np.sqrt(np.mean(res_final ** 2))

        return new_params,rmse