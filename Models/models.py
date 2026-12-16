import numpy as np
from Objects.modes import analytic,numerical


"""Pour Dupire"""
"""---------------------------------------------------------------------------------------"""
from Parametrics.vol_param import ssvi_derivative_k,ssvi_derivative_kk,ssvi_derivative_T,ssvi_total_variance
"""---------------------------------------------------------------------------------------"""



class Model:
    def __init__(self,name):
        self.name = name

class ImpliedVolatilitySurface:

    def __init__(self, name, r, q):
        self.name = name
        self.r = r
        self.q = q

    def forward(self, S0, T):
        return S0 * np.exp((self.r - self.q) * T)

    def log_moneyness(self, S0, K, T):
        return np.log(K / self.forward(S0, T))

    def w(self, k, T):
        raise NotImplementedError

    def derivative_k(self, k, T):
        raise NotImplementedError

    def derivative_kk(self, k, T):
        raise NotImplementedError

    def derivative_T(self, k, T):
        raise NotImplementedError

    def implied_vol(self, S0, K, T):
        k = self.log_moneyness(S0, K, T)
        return np.sqrt(self.w(k, T) / T)



class Black_and_Scholes(Model):

    def __init__(self, sigma, r, q):
        super().__init__("Black-Scholes")
        self.sigma = sigma
        self.r = r
        self.q = q

    def trajectories(self, S0, T, n_steps, n_paths,dt = None):
        if dt == None:
            dt = T / n_steps

        S = np.zeros((n_paths, n_steps + 1))
        Z_vec = np.zeros((n_paths, n_steps + 1))
        S[:, 0] = S0
        t_list = [0]
        for i in range(n_steps-1):
            Z = np.random.normal(0, 1, n_paths)
            S[:, i + 1] = (S[:, i]* np.exp((self.r - self.q - 0.5 * self.sigma**2) * dt+ self.sigma * np.sqrt(dt) * Z))
            Z_vec[:, i + 1] = Z
            t_list.append((i + 1) * dt)
        #On gère la dernière date ici :
        Z = np.random.normal(0, 1, n_paths)
        S[:, n_steps] = (S[:, -2] * np.exp((self.r - self.q - 0.5 * self.sigma ** 2) * min(dt,T-t_list[-1]) + self.sigma * np.sqrt(min(dt,T-t_list[-1])) * Z))
        Z_vec[:, n_steps] = Z
        t_list.append(min(T,t_list[-1] + dt))

        return {"SJ" : S , "Random" : Z_vec , "Time" : t_list}

    def markov_random(self, n_paths):
        paths = n_paths // 2
        Z_plus = np.random.normal(0, 1, paths)
        Z_vec = np.concatenate([Z_plus, -Z_plus])

        return Z_vec

    def markov_trajectories(self, S0, T, Z_vec):
        S = (S0* np.exp((self.r - self.q - 0.5 * self.sigma ** 2) * T+ self.sigma * np.sqrt(T) * Z_vec))
        return S

    def new_model(self,**kwargs):
        parameters = {"r": self.r, "sigma": self.sigma, "q": self.q}
        parameters.update(kwargs)
        return Black_and_Scholes(**parameters)

    def bump_model(self,**kwargs):
        parameters = {"r": self.r, "sigma": self.sigma, "q": self.q}
        for key in kwargs:
            parameters[key] += kwargs[key]
        return Black_and_Scholes(**parameters)

#sigma vol of vol
class Heston(Model):
    def __init__(self, r,q,kappa,teta,sigma,rho,v0):
        super().__init__("Heston")
        self.r = r
        self.q = q
        self.kappa = kappa
        self.teta = teta
        self.sigma = sigma
        self.rho = rho
        self.v0 = v0
        self.valid_mod = self.valid_model()

    def valid_model(self):
        if self.kappa >0 and self.teta >0 and self.sigma >= 0 and -1 <= self.rho <= 1 and self.v0 >=0 :
            return True
        else:
            raise ValueError("Invalid parameters, kappa and teta must be stricly positiv and sigma/v0 positiv ; rho must be between -1 and 1 ")

    def feller_bool(self):
        if 2*self.kappa*self.teta >= self.sigma**2:
            return True
        else:
            return False

    def generate_random(self, n_steps, n_paths):

        Z_SJ = np.random.normal( 0, 1, (n_paths, n_steps))

        Z_orto = np.random.normal(0, 1, (n_paths, n_steps))

        return Z_SJ, Z_orto

#full trunc euler pour vol, on ne conserve pas le brownien de var pour pouvoir calculer sensi correl

    def trajectories(self, S0, T, n_steps, n_paths,dt = None,Z_SJ_vec = None,Z_orto_vec = None):

        if dt == None:
            dt = T / n_steps

        S = np.zeros((n_paths, n_steps + 1))
        var =  np.zeros((n_paths, n_steps + 1))
        if Z_SJ_vec is None and Z_orto_vec is None:
            Z_SJ_vec, Z_orto_vec = self.generate_random(n_steps, n_paths)
        elif Z_SJ_vec is None or Z_orto_vec is None:
            raise ValueError("Both random matrices must be provided")
        Z_var_vec = np.zeros((n_paths, n_steps + 1))
        S[:, 0] = S0
        var[:, 0] = self.v0
        t_list = [0]
        for i in range(n_steps-1):
            Z_SJ = Z_SJ_vec[:,i]
            Z_orto = Z_orto_vec[:,i]
            Z_var = self.rho * Z_SJ + np.sqrt(1 - self.rho ** 2) * Z_orto
            v_pos = np.maximum(var[:, i], 0)
            var[:,i+1] = var[:,i] + self.kappa*(self.teta-v_pos)*dt+self.sigma*np.sqrt(v_pos)*np.sqrt(dt) * Z_var
            S[:,i+1] =  (S[:, i]* np.exp((self.r - self.q - 0.5 * v_pos) * dt+ np.sqrt(v_pos) * np.sqrt(dt) * Z_SJ))
            Z_var_vec[:,i+1] = Z_var
            t_list.append((i + 1) * dt)

        #On gère la dernière date ici :

        Z_SJ = Z_SJ_vec[:,-1]
        Z_orto = Z_orto_vec[:,-1]
        Z_var = self.rho * Z_SJ + np.sqrt(1 - self.rho ** 2) * Z_orto

        v_pos = np.maximum(var[:, -2], 0)
        var[:,n_steps] = var[:, -2] + self.kappa * (self.teta - v_pos) * min(dt,T-t_list[-1]) + self.sigma * np.sqrt(v_pos) * np.sqrt(min(dt,T-t_list[-1])) * Z_var
        S[:, n_steps] = (S[:, -2]* np.exp((self.r - self.q - 0.5 * v_pos) * min(dt,T-t_list[-1])+ np.sqrt(v_pos) * np.sqrt(min(dt,T-t_list[-1])) * Z_SJ))

        Z_var_vec[:, n_steps] = Z_var
        t_list.append(min(T,t_list[-1] + dt))

        return {"SJ" : S ,"Var_raw": var,"Var": np.maximum(var, 0), "Random_SJ" : Z_SJ_vec ,  "Random_orto": Z_orto_vec ,"Random_vol":Z_var_vec ,"Time" : t_list}



class Dupire(Model):

    def __init__(self, r, q, dico_implied,mode,call_bs_price_surface =None):
        super().__init__("Dupire")
        self.surface = dico_implied
        self.r = r
        self.q = q
        self.vol_implied_surface = dico_implied["set"]
        self.T = dico_implied["maturity"]
        self.K = dico_implied["strike"]
        self.bs = call_bs_price_surface
        self.bool = 0
        self.mode = mode

        """
        def verif_implied_errors(self):
            if self.bool == 0:
                calls = []
                for i in range(len(self.T)):
                    mini_call = []
                    for k in range(len(self.K)):
                        mini_call.append(Call(S0, K[k], T[i]))
                    calls.append(mini_call)
            else :
                pass
        """

    def compute_local_vol_numerical(self, debug=False, threshold=1.0, top_n=10):

        if self.bs is None:
            raise ValueError("Call price surface must be provided")

        dC_dT = np.gradient(self.bs, self.T, axis=0, edge_order=2)
        dC_dK = np.gradient(self.bs, self.K, axis=1, edge_order=2)
        d2C_d2K = np.gradient(dC_dK, self.K, axis=1, edge_order=2)
        K_grille = np.broadcast_to(self.K[None, :], self.bs.shape)
        num = (dC_dT+ (self.r - self.q) * K_grille * dC_dK+ self.q * self.bs)

        denom = 0.5 * K_grille ** 2 * d2C_d2K

        #On rempli de NaN pour les erreurs issues des gradients
        with np.errstate(divide="ignore", invalid="ignore"):
            local_variance = num / denom
            valid = (num >= 0) & (denom > 0) & np.isfinite(local_variance)
            self.vol_loc_surface_numerical = np.sqrt(np.where(valid, local_variance, np.nan))

        if debug:

            mask = (np.isfinite(self.vol_loc_surface_numerical)& (self.vol_loc_surface_numerical > threshold))

            indices = np.argwhere(mask)

            # Sort anomalies by decreasing volatility

            indices = sorted( indices,key=lambda ij: self.vol_loc_surface_numerical[ij[0], ij[1]],reverse=True)

            print("\n===== DUPIRE DIAGNOSTICS =====")

            print("Total points :", self.vol_loc_surface_numerical.size)
            print("Anomalies :", len(indices))

            print("Non-finite values :", np.sum(~np.isfinite(self.vol_loc_surface_numerical)))

            print("Negative or zero denominator :",
                  np.sum(denom <= 0))

            print("Negative numerator :",
                  np.sum(num < 0))

            for i, j in indices[:top_n]:
                print("\n-------------------------")

                print(f"T : {self.T[i]:.6f}")
                print(f"K : {self.K[j]:.6f}")

                print(f"Local vol : {self.vol_loc_surface_numerical[i, j]:.2%}")

                print(f"Call price : {self.bs[i, j]:.6e}")
                print(f"dC/dT : {dC_dT[i, j]:.6e}")
                print(f"dC/dK : {dC_dK[i, j]:.6e}")
                print(f"d2C/dK2 : {d2C_d2K[i, j]:.6e}")

                print(f"Numerator : {num[i, j]:.6e}")
                print(f"Denominator : {denom[i, j]:.6e}")
                print(f"Local variance : {local_variance[i, j]:.6e}")

        return self.vol_loc_surface_numerical

    def compute_local_vol_surface_from_power_SSVI(self):
        """On utilise ici les dérivées analytique, utile pour les faibles maturités où np.gradient dans compute_local_vol renvoit des valeurs trop petites
        à cause du pas de discrétisation du même ordre de grandeur que la maturité"""
        k = self.surface["k"]
        theta = self.surface["theta"]
        theta_prime = self.surface["theta_prime"]
        W = self.surface["W"]
        rho = self.surface["rho"]
        eta = self.surface["eta"]
        gamma = self.surface["gamma"]

        dW_dT = ssvi_derivative_T(k, theta, theta_prime, rho, eta, gamma )

        dW_dk = ssvi_derivative_k(k, theta, rho, eta, gamma)

        d2W_dk2 = ssvi_derivative_kk(k, theta, rho, eta, gamma)

        num = dW_dT

        denom = ((1 - k * dW_dk /(2 * W)) **2- dW_dk ** 2/4 * (1 / W + 1 / 4)+ 0.5 * d2W_dk2)

        if np.any(~np.isfinite(denom)) or np.any(denom <= 0):
            raise ValueError("Invalid Dupire denominator")

        if np.any(~np.isfinite(num)) or np.any(num < 0):
            raise ValueError("Invalid time derivative")

        self.vol_loc_surface_power_SSVI = np.sqrt(num / denom)

        return self.vol_loc_surface_power_SSVI

    def compute_local_vol(self):

        if self.mode == numerical:
            self.vol_loc_surface = ( self.compute_local_vol_numerical())
        elif self.mode == analytic:
            self.vol_loc_surface = (self.compute_local_vol_surface_from_power_SSVI())

        #else:
            #raise ValueError("Unknown Dupire mode")

        return self.vol_loc_surface

    def get_local_vol(self, t, S):

        if not hasattr(self, "vol_loc_surface"):
            self.compute_local_vol()

        if t > self.T[-1]:
            raise ValueError("Maturity is too high")
        t = max(t, self.T[0])
        S = np.clip(S, self.K[0], self.K[-1])
        i = np.clip(np.searchsorted(self.T, t) - 1,0,len(self.T) - 2)

        j = np.clip(np.searchsorted(self.K, S) - 1,0,len(self.K) - 2)

        t1 = self.T[i]
        t2 = self.T[i + 1]

        k1 = self.K[j]
        k2 = self.K[j + 1]

        a = (t - t1) / (t2 - t1)
        b = (S - k1) / (k2 - k1)
        vol = ((1 - a) * (1 - b) * self.vol_loc_surface[i, j]+ (1 - a) * b * self.vol_loc_surface[i, j + 1]+ a * (1 - b) * self.vol_loc_surface[i + 1, j]
        + a * b * self.vol_loc_surface[i + 1, j + 1])
        return vol

    def trajectories(self, S0, T, n_steps,n_paths,dt = None):
        if dt == None:
            dt = T / n_steps
        S = np.zeros((n_paths, n_steps + 1))
        Z_mat = np.zeros((n_paths, n_steps + 1))
        S[:, 0] = S0
        t_list = [0]

        for i in range(n_steps-1):
            t = i * dt
            sigma = self.get_local_vol(t, S[:, i])
            Z = np.random.normal(0, 1, n_paths)
            S[:, i + 1] = S[:, i] * np.exp((self.r - self.q - 0.5 * sigma ** 2) * dt+ sigma * np.sqrt(dt) * Z)
            Z_mat[:, i + 1] = Z
            t_list.append((i + 1) * dt)

        # On gère la dernière date ici :
        sigma = self.get_local_vol(t_list[-1], S[:, -2])
        Z = np.random.normal(0, 1, n_paths)
        S[:,n_steps ] = S[:, n_steps-1] * np.exp((self.r - self.q - 0.5 * sigma ** 2) * min(dt,T-t_list[-1]) + sigma * np.sqrt(min(dt,T-t_list[-1])) * Z)
        Z_mat[:, n_steps] = Z
        t_list.append(min(T, t_list[-1] + dt))

        return {"SJ": S, "Random": Z_mat,"Time" : t_list}


"""On va donner des formules analytiques pour pseudo-Dupire pour les options vanilles en paramétrant la surface de vol implicite par SSVI, on ne passera donc 
plus par Dupire : nous n'avons pas besoin de passer par la génération d'une vol locale"""


class SSVI(ImpliedVolatilitySurface):
    def __init__(self, r, q, rho, eta, gamma, sigma_atmf):
        super().__init__("SSVI", r, q)
        self.rho = rho
        self.eta = eta
        self.gamma = gamma
        self.sigma_atmf = sigma_atmf
    def theta(self, T):
        return self.sigma_atmf**2 * T
    def theta_prime(self, T):
        return self.sigma_atmf**2
    def phi(self, T):
        return self.eta / self.theta(T)**self.gamma
    def w(self, k, T):
        return ssvi_total_variance(k,self.theta(T),self.rho,self.eta,self.gamma)
    def derivative_k(self, k, T):
        return ssvi_derivative_k(k,self.theta(T),self.rho,self.eta,self.gamma)
    def derivative_kk(self, k, T):
        return ssvi_derivative_kk(k,self.theta(T),self.rho, self.eta,self.gamma)
    def derivative_T(self, k, T):
        return ssvi_derivative_T(k,self.theta(T),self.theta_prime(T),self.rho,self.eta,self.gamma)
