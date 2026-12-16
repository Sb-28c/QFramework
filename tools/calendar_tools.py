import math

def int_sup(x):
    return math.ceil(x)

def pay_period(freq="A"):
    if freq == "A":
        return 1
    if freq == "S":
        return 2
    if freq == "Q":
        return 4
    if freq == "M":
        return 12
    if freq == "D":
        return 252   #conv

def period_nbr(T,freq_value):
    if T*freq_value - int(T*freq_value) != 0 :
        return int(T*freq_value)+1
    else:
        return int(T*freq_value)

def period_to_day(freq="A"):
    if freq == "A":
        return 252
    if freq == "S":
        return 126
    if freq == "Q":
        return 63
    if freq == "M":
        return 21
    if freq == "D":
        return 1

def period_to_year(freq="A"):
    if freq == "A":
        return 1
    if freq == "S":
        return 1/2
    if freq == "Q":
        return 1/4
    if freq == "M":
        return 1/12
    if freq == "D":
        return 1/252

def t_pay(maturity,nbre_period,obs_period_nbr,freq_obs,t):
    for n in range(1,nbre_period+1):
        if t <= n*obs_period_nbr*period_to_year(freq_obs):
            return min(maturity,n*obs_period_nbr*period_to_year(freq_obs))


def period_duration(T, period, payment_freq):
    freq = pay_period(payment_freq)
    t_start = (period - 1) / freq
    t_end = min(T, period / freq)
    return t_end - t_start

def period_observation_nbr(T, period, payment_freq):
    freq = pay_period(payment_freq)
    t_start = (period - 1) / freq
    t_end = min(T, period / freq)
    nbr_obs_start = int(t_start * 252)
    nbr_obs_end = int(t_end * 252)
    return nbr_obs_end - nbr_obs_start