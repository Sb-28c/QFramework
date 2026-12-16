from Objects.option import  Product,Call,Put,Digit_call,Digit_put
from tools.calendar_tools import pay_period, t_pay, period_nbr, period_to_day,period_duration,period_observation_nbr

"""On va mettre toutes les options à la chaîne dans le dico quitte à destructurer afin d'éviter d'adapter le code"""
"""Si 1.1 an par exemple, et paiement annuel alors paiement une fois à T = 1 et une autre à 1.1"""
class Linear_combi_options(Product):
    def __init__(self,S0,T):
        super().__init__(S0,T,Buy_or_Sell=1)
    def construction(self):
        pass

class Range_Accrual(Linear_combi_options):
    def __init__(self,S0,T,down,up,coupon,payment_freq,notional=100):
        super().__init__(S0,T)
        self.down = down
        self.up = up
        self.notional = notional
        self.coupon = coupon
        self.payment_freq = payment_freq
        self.nbr_obs = int(self.T * 252)
        self.components = self.construction()
        self.redemption = 1


    def construction(self):
        dico_options = {}
        pay_p = pay_period(self.payment_freq)
        nbr_period = period_nbr(self.T,pay_p) #
        obs_period_nbr = period_to_day(self.payment_freq)
        nbr_obs_total = self.nbr_obs  #A REEMPLOYE POUR COHERENCE DANS PRICING LINEAR

        for i in range(1,nbr_obs_total+1):
            t = i/252 #à modifier pour fréquence d'observation ici que daily
            t_paiement = t_pay(self.T,nbr_period,obs_period_nbr,"D",t)
            period = (i - 1) // obs_period_nbr + 1
            delta = period_duration(self.T, period, self.payment_freq )
            n_obs = period_observation_nbr(self.T, period, self.payment_freq)
            weight = self.notional * self.coupon * delta / n_obs
            dico_options[f"Long digit_call of maturity : {i}"] = {"product": Digit_call(self.S0, self.down, t, 1),
                                                                    "t_obs": t,
                                                                    "t_pay": t_paiement,
                                                                  "weight" :  weight }
            dico_options["Short digit_call of maturity : " f'{i}'] = {"product" : Digit_call(self.S0,self.up,t,-1),
                                                                               "t_obs" : t,
                                                                               "t_pay" : t_paiement,
                                                                            "weight" : weight}

        return dico_options

class Linear_Vanilla(Linear_combi_options):
    def __init__(self,S0,T,*args):
        super().__init__(S0, T)
        self.args = args

        if len(self.args) % 3 != 0:
            if len(self.args[0]) % 3 != 0:
                raise ValueError("Each option requires 3 arguments : option type, strike, quantity")
            else:
                self.args = self.args[0]
        self.components = self.construction()
        self.redemption = 0
        self.nbr_obs = int(self.T * 252)

    def construction(self):
        dico_options = {}
        #print(type(self.args))
        for i in range(0, len(self.args), 3):
            option_type, K, quantity = self.args[i:i+3]
            option = option_type(self.S0, K, self.T, quantity)

            dico_options[i // 3] = {"option": option,"product": option,
                "t_obs": self.T,
                "t_pay": self.T,
                "weight": 1}

        return dico_options

"""
from Objects.option import Call,Put,Digit_call,Digit_put

call_spread = Linear_Vanilla(100,1,Call,100,1,Call,110,-2)

dic = call_spread.components
for key in dic.keys():
    print(dic[key]["option"].Buy_or_Sell)
print(dic)
"""
"""
test = Range_Accrual(100,1.10,1,90,110,"S")

built = test.construction()

"""
