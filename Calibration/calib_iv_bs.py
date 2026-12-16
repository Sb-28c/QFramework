
from Pricing.close_formulas import dico_formule_close
from Pricing.pricing import Pricing
from Objects.modes import analytic,numerical
from Models.models import Black_and_Scholes,Heston
import numpy as np
from Objects.nature import CalibVol,CalibPrice

dico_markov = {Black_and_Scholes.__name__: True }

close = dico_formule_close
auto_path = 50000
auto_step = 365


class ImpliedVol:
    def __init__(self,product,model,mkt_price):
        self.product = product
        self.model = model
        self.mkt_price = mkt_price

    def compute(self,mode,method,**kwargs):

        if mode == analytic:
            """! pour maturité courte à adapter pour trouver la bonne vol impli avec Newton"""

            def f(sigma):
                new_model = self.model.new_model(sigma=sigma)
                price = Pricing(self.product, new_model).analytic()
                return price - self.mkt_price
            functions = {"f": f}
            additional_info = method().get_functions_analytic(self.product,self.model)
            if additional_info is not None:
                functions.update(additional_info)
            return method().solve(**functions,**kwargs)

        elif mode == numerical:
            paths = kwargs.pop("n_path", auto_path) #/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\
            steps = kwargs.pop("n_step", auto_step)  #/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\
            Z_vec = self.model.markov_random(paths) # On enregistre le vecteur aléatoire pour la calibration
            def f(sigma):
                new_model = self.model.new_model(sigma=sigma)
                if dico_markov[type(new_model).__name__]:
                    price = Pricing(self.product, new_model).monte_carlo_markov(paths,Z_vec)
                else:
                    raise ValueError("Non-Markov model not implemented yet")
                return price - self.mkt_price
            functions = {"f": f}
            additional_info = method().get_functions_numerical_markov(self.product, self.model,Z_vec) #On utilise le même vecteur aléatoire
            if additional_info is not None:
                functions.update(additional_info)
            return method().solve(**functions, **kwargs)

    def compute_vectorized(self,mode,method,**kwargs):

        if mode == analytic:
            """! pour maturité courte à adapter pour trouver la bonne vol impli avec Newton"""

            def f(sigma):
                new_model = self.model.new_model(sigma=sigma)
                price = Pricing(self.product, new_model).analytic()
                return price - self.mkt_price
            functions = {"f": f}
            additional_info = method().get_functions_analytic(self.product,self.model)
            if additional_info is not None:
                functions.update(additional_info)
            return method().solve_vectorized(**functions,**kwargs)

        elif mode == numerical:
            paths = kwargs.pop("n_path", auto_path) #/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\
            steps = kwargs.pop("n_step", auto_step)  #/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\/!\
            Z_vec = self.model.markov_random(paths) # On enregistre le vecteur aléatoire pour la calibration
            def f(sigma):
                new_model = self.model.new_model(sigma=sigma)
                if dico_markov[type(new_model).__name__]:
                    price = Pricing(self.product, new_model).monte_carlo_markov(paths,Z_vec)
                else:
                    raise ValueError("Non-Markov model not implemented yet")
                return price - self.mkt_price
            functions = {"f": f}
            additional_info = method().get_functions_numerical_markov(self.product, self.model,Z_vec) #On utilise le même vecteur aléatoire
            if additional_info is not None:
                functions.update(additional_info)
            return method().solve_vectorized(**functions, **kwargs)


    def compute_surface(self,mode,method,**kwargs):

        """A organiser sous forme --> profondeur 1 : term-structure --> profondeur 2 : Strike
        ! pour maturité courte à adapter pour trouver la bonne vol impli avec Newton
        """
        surface = []
        prod = np.array(self.product)
        mktprice = np.array(self.mkt_price)

        if prod.shape != mktprice.shape:
            raise ValueError("Shape between your products and your market prices does not match")
        else:
            for t in range(len(prod)):
                strike_struct  = []
                for k in range(len(prod[t])):
                    point = ImpliedVol(prod[t][k],self.model,mktprice[t][k])
                    vol_val = point.compute(mode,method,**kwargs)
                    strike_struct.append(vol_val)
                surface.append(strike_struct)
        return np.array(surface)

    def compute_surface_vectorized(self,mode, method, **kwargs):
        prod = np.array(self.product)
        mktprice = np.array(self.mkt_price)
        #surface = np.zeros_like(mktprice)
        if prod.shape != mktprice.shape:
            raise ValueError("Shape between your products and your market prices does not match")
        points = ImpliedVol(prod,self.model,mktprice)
        surface = points.compute_vectorized(mode,method,**kwargs)
        return surface


