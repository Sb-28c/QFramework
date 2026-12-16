import numpy as np

class Bond:
    def __init__(self):
        pass

class Bond_cst(Bond):
    def __init__(self,r,T):
        self.r = r
        self.T = T
        self.value = self.compute()

    def compute(self):
        return np.exp(-self.r * self.T)