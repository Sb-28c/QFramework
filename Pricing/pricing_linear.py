import numpy as np
from Objects.bonds import Bond_cst
from Pricing.pricing import Pricing

list_acceptable_greek = ["Delta","Gamma","Vega"]

"""Pour le moment pas adapté pour une diffusion sto des taux notamment pour rho et theta"""
"""Pour montecarlo, on va généré des trajectoires avec un pas multiple de 252"""
"""On ne peut pas se réferer à t_obs à cause des Autocalls par exemple avec des observations non journalières"""

class PricingLinear:
    def __init__(self,linear_product,model):
        self.linear_product =linear_product
        self.model=model
        self.price = None
        self.trajectories = None
        self.standard_error = None
        self.confidence_interval = None

    def analytic(self):
        price_linear = 0
        dico_components = self.linear_product.components
        DF = Bond_cst(self.model.r,self.linear_product.T).value
        if self.linear_product.redemption == 1 :
            oblig_value = self.linear_product.notional*DF
        else:
            oblig_value = 0

        for comp in dico_components:
            product = dico_components[comp]["product"]
            t_obs = dico_components[comp]["t_obs"]
            t_pay =  dico_components[comp]["t_pay"]
            weight = dico_components[comp]["weight"]
            pricing_engine = Pricing(product,self.model)
            price_linear += weight*np.exp(-self.model.r*(t_pay-t_obs))*pricing_engine.analytic()
        self.price = price_linear + oblig_value
        return self.price

    def compute_analytic_greek(self):
        dico_compute = {}
        dico_components = self.linear_product.components
        bool_ = True
        DF = Bond_cst(self.model.r, self.linear_product.T).value
        if self.linear_product.redemption == 1 :
            oblig_value = self.linear_product.notional*DF
        else:
            oblig_value = 0

        for comp in dico_components:
            product = dico_components[comp]["product"]
            t_obs = dico_components[comp]["t_obs"]
            t_pay =  dico_components[comp]["t_pay"]
            weight = dico_components[comp]["weight"]
            pricing_engine = Pricing(product,self.model)
            greek = pricing_engine.compute_analytic_greek()
            DF_component = np.exp(-self.model.r * (t_pay - t_obs))
            if bool_:
                for pr_gr in greek.keys():
                    if pr_gr == "Price":
                        dico_compute[pr_gr] = oblig_value
                    elif pr_gr == "Rho":
                        dico_compute[pr_gr] = -self.linear_product.T*oblig_value
                    elif pr_gr =="Theta":
                        dico_compute[pr_gr] = self.model.r * oblig_value
                    else:
                        dico_compute[pr_gr] = 0
                bool_ = False
            for name, value in greek.items():
                if name == "Rho":
                    value -= (t_pay - t_obs) * greek["Price"] #à gérer lors d'une diffusion des taux !!!!!!!!!!!!!!!!
                dico_compute[name] += weight * DF_component * value
        return dico_compute

    def monte_carlo(self,n_paths = 50000,dt=1/252):
        if 1/dt % 252 != 0:
            raise ValueError("1/dt must be divisible by 252")
        dico_compute = {}
        n_steps = int(np.ceil(self.linear_product.T * 1/dt))
        dico_components = self.linear_product.components
        self.trajectories = self.model.trajectories(self.linear_product.S0, self.linear_product.T, n_steps, n_paths,dt=dt)
        S  = self.trajectories["SJ"]
        t_list = self.trajectories["Time"]
        price_linear = 0
        DF = Bond_cst(self.model.r, self.linear_product.T).value
        if self.linear_product.redemption == 1 :
            oblig_value = self.linear_product.notional*DF
        else:
            oblig_value = 0

        #u=0
        for comp in dico_components:
            #u+=1
            product = dico_components[comp]["product"]
            t_obs = dico_components[comp]["t_obs"]
            #print(u)
            #print(t_obs)
            t_pay =  dico_components[comp]["t_pay"]
            weight = dico_components[comp]["weight"]
            S_index = np.where(np.isclose(t_list, t_obs, atol=1e-12, rtol=0))[0][0] #afin d'éviter les erreurs d'arrondi numériques
            S_prod = S[:,S_index]
            payoff = product.Buy_or_Sell*product.payoff(S_prod)
            price_linear += weight * np.exp(-self.model.r * t_pay) * payoff
        values = price_linear + oblig_value
        self.price = np.mean(values)
        self.standard_error = ( np.std(values, ddof=1) / np.sqrt(n_paths))

        self.confidence_interval = (self.price - 1.96 * self.standard_error,self.price + 1.96 * self.standard_error)

        return self.price