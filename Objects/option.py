import numpy as np


class Product:
    def __init__(self,S0,T,Buy_or_Sell=1):
        #if Buy_or_Sell not in (1, -1):
            #raise ValueError("Buy_or_Sell must be 1 or -1")
        self.S0 = S0
        self.T = T
        self.Buy_or_Sell = Buy_or_Sell

class Call(Product):
    def __init__(self, S0, K, T, Buy_or_Sell=1):
        super().__init__(S0, T, Buy_or_Sell)
        self.K = K
    def payoff(self, S):
        return np.maximum(S - self.K, 0)
    def exercice(self, S):
        return np.where(S >= self.K, 1, 0)


class Put(Product):
    def __init__(self, S0, K, T, Buy_or_Sell=1):
        super().__init__(S0, T, Buy_or_Sell)
        self.K = K

    def payoff(self, S):
        return np.maximum(self.K - S, 0)
    def exercice(self, S):
        return np.where(S <= self.K, 1, 0)


class Digit_call(Product):

    def __init__(self, S0, K, T, Buy_or_Sell=1):

        super().__init__(S0, T, Buy_or_Sell)
        self.K = K
    def payoff(self, S):
        return np.where(S >= self.K, 1, 0)


class Digit_put(Product):
    def __init__(self, S0, K, T, Buy_or_Sell=1):
        super().__init__(S0, T, Buy_or_Sell)
        self.K = K
    def payoff(self, S):
        return np.where(S < self.K, 1, 0)
