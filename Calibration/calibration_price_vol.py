from Pricing.close_formulas import dico_formule_close
from Pricing.pricing import Pricing
from Objects.modes import analytic,numerical
from Models.models import Black_and_Scholes,Heston
import numpy as np
from Objects.nature import CalibVol,CalibPrice
from Calibration.residus import dico_residus


params_model_dico = {"Heston" : ["kappa","teta","sigma","rho","v0"],
                     "SSVI" : ["rho", "eta", "gamma", "sigma_atmf"]}

class Calib_model:
    def __init__(self,S0,model,nature,dico_mkt):
        self.S0 = S0  #product n'est utile que lors de la calibration sur les prix
        self.initial_model = model
        self.dico_mkt = dico_mkt
        #self.IV = dico_mkt["set"]
        #self.T = dico_mkt["maturity"]
        #self.K = dico_mkt["strike"]
        self.nature = nature
        self.calibmodel = None  #a implémenter avec model.update(params) pour stocker

    def compute(self,mode,method,**kwargs):
        key_tuple = (type(self.initial_model),mode,self.nature)
        if  key_tuple not in dico_residus.keys():
            raise ValueError("Calibration for " + f'{type(self.initial_model).__name__}' + " using " + f'{type(mode).__name__}' + " formulas is not implemented to " +
                             f'{type(self.nature).__name__}')
        else:
            residu_func = dico_residus[key_tuple]
        params = []
        for attr in params_model_dico[type(self.initial_model).__name__]:
            params += [self.initial_model.__getattribute__(attr)]

        new_params = method().solve(params, residu_func, self.S0, self.initial_model.r, self.initial_model.q, self.dico_mkt, **kwargs)
        return new_params