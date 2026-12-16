import numpy as np
import matplotlib.pyplot as plt
from Pricing.close_formulas import dico_formule_close
from Pricing.greeks import dico_greek
from Objects.modes import analytic,numerical
from Objects.greeks_object import Delta,Vega
from Objects.option import Call,Put
close = dico_formule_close
greek = dico_greek

class Pricing:
    def __init__(self,product, model):
        self.product = product
        self.model = model
        self.trajectories = None
        self.price = None

    def analytic(self):
        if (type(self.product),type(self.model)) not in close.keys():
            raise ValueError("No closed form formula for " + type(self.product).__name__ + " " + type(self.model).__name__)
        else:
            close_func = close[(type(self.product),type(self.model))]
            self.price =  self.product.Buy_or_Sell*close_func(self.product,self.model)
            return self.price

    def compute_analytic_vega(self):
        if (type(self.product),type(self.model),analytic) not in greek.keys():
            raise ValueError("No analytical formula for " + type(self.product).__name__ + " " + type(self.model).__name__ +" Vega")
        else:
            vega = self.product.Buy_or_Sell*greek[(type(self.product),type(self.model),analytic)][Vega](self.product,self.model)
        return vega

    def compute_analytic_greek(self):
        dico_compute = {}
        val = self.analytic()
        dico_compute["Price"] = val
        for gr in greek[(type(self.product),type(self.model),analytic)].keys():
            dico_compute[gr.__name__] = self.product.Buy_or_Sell*greek[(type(self.product),type(self.model),analytic)][gr](self.product,self.model)

        return dico_compute

    def monte_carlo(self,n_steps, n_paths,**kwargs):
        self.trajectories = self.model.trajectories(self.product.S0, self.product.T,n_steps, n_paths,**kwargs)["SJ"]
        S_T = self.trajectories[:, -1]
        payoff = self.product.payoff(S_T)
        self.price = self.product.Buy_or_Sell*(np.exp(-self.model.r * self.product.T)* np.mean(payoff))

        return self.price

    def monte_carlo_markov(self,n_paths = 20000,Z_vec = None ):
        if Z_vec is None:
            Z_vec = self.model.markov_random(n_paths)
        """On ajoute l'argument Z_vec pour conserver le même vecteur aléatoire pour la calibration"""
        S0 = self.product.S0
        T = self.product.T
        r = self.model.r
        S_T = self.model.markov_trajectories(S0, self.product.T,Z_vec)
        payoff = self.product.payoff(S_T)
        self.price = self.product.Buy_or_Sell*(np.exp(-r * T) * np.mean(payoff))
        return self.price

    def compute_numerical_vega_markov(self,Z_vec):
        """Following Pathwise method"""
        if (type(self.product),type(self.model),numerical) not in greek.keys():
            raise ValueError("No numerical formula implemented for " + type(self.product).__name__ + " " + type(self.model).__name__ +" Vega")
        else:
            vega = self.product.Buy_or_Sell*greek[(type(self.product),type(self.model),numerical)][Vega](self.product,self.model,Z_vec)

        return vega
    #BS
    def compute_numerical_vega(self,n_paths = 20000,n_steps = 365):
        """Following Pathwise method, tbd --> a adapter pour tous les modèles avec dico_save"""
        S0 = self.product.S0
        T = self.product.T
        r = self.model.r
        sigma = self.model.sigma
        trajectories_and_random_var = self.model.trajectories(S0, T, n_steps, n_paths)
        S_T = trajectories_and_random_var["SJ"][:, -1]
        Z_T = np.sum(trajectories_and_random_var["Random"][:, 1:],axis=1)/np.sqrt(n_steps)
        if isinstance(self.product, Call):
            derivative_payoff = self.product.exercice(S_T)
        elif isinstance(self.product, Put):
            derivative_payoff = -self.product.exercice(S_T)
        else:
            raise ValueError("Pathwise Vega not implemented for this product")
        vega_sum = derivative_payoff * S_T * (-sigma * T  + Z_T)
        vega = self.product.Buy_or_Sell * (np.exp(-r * T) * np.mean(vega_sum))
        return vega
    def plot_trajectories(self, n_paths=None):
        if self.trajectories is None:
            raise ValueError("No trajectory generated.")
        if n_paths is None:
            n_paths = self.trajectories.shape[0]

        trajectories = self.trajectories[:n_paths]
        T = self.product.T
        n_steps = self.trajectories.shape[1] - 1

        time = np.linspace(0, T, n_steps + 1)

        for trajectory in trajectories:
            plt.plot(time, trajectory)

        plt.xlabel("Temps")
        plt.ylabel("S")
        plt.title(f"{n_paths} trajectoires")

        plt.show()

