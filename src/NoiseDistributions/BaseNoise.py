from abc import ABC, abstractmethod
import numpy as np
import jax.numpy as jnp
import jax

def analytic_order_var(N):
    return float((N**2 - 1) / 12.0)


class BaseNoiseDistr(ABC):

    def __init__(self, config):
        self.config = config
        self.beta_factor = self.config["beta_factor"]
        self.n_diffusion_steps =  self.config["n_diffusion_steps"]
        print("diff schedule", self.config["diff_schedule"])
        self.beta_list = []
        for i in range(self.n_diffusion_steps):
            self.beta_list.append(self.beta_t_func(i, self.n_diffusion_steps, self.beta_factor))

        beta_forward = jnp.array(self.beta_list)  # [0.01, 0.144, ..., 0.95]
        # Step 3: NOW flip everything for reverse indexing
        self.beta_arr = jnp.flip(beta_forward, axis=-1)           # [0.95, 0.816, ..., 0.01]


        print("noise potential", self.config["noise_potential"])
        print("diff schedule :", self.config["diff_schedule"])
        print("beta_arr (reverse order):", self.beta_arr)

    @abstractmethod
    def get_log_p_T_0(self):
        pass

    @abstractmethod
    def calc_noise_loss(self):
        pass

    @abstractmethod
    def sample_prior(self):
        pass

    @abstractmethod
    def sample_posterior(self):
        pass

    @abstractmethod
    def beta_t_func(self):
        pass

    @abstractmethod
    def combine_losses(self):
        pass

    @abstractmethod
    def calculate_noise_distr_reward(self):
        pass


    def calc_noise_step_relaxed(self):
        raise ValueError("calc_noise_step_relaxed function not implemented")
        pass

    @abstractmethod
    def calc_noise_step(self):
        pass

    def beta_t_func(self, t, n_diffusion_steps, k = 0.):
        if(self.config["diff_schedule"] == "own"):
            tau = 30
            beta = 1 / (tau*((n_diffusion_steps-t-1)/n_diffusion_steps) + 2)
        elif(self.config["diff_schedule"] == "exp"):
            tau = 6
            x = (n_diffusion_steps-t-1)/n_diffusion_steps
            beta = 2**(-tau*x)*0.5

        elif (self.config["diff_schedule"] == "DiffUCO"):
            beta = 1 / (n_diffusion_steps - t + 1)
        elif (self.config["diff_schedule"] == "Ho"):
            beta = (1-(n_diffusion_steps - (t+1))/(n_diffusion_steps -t))/2
            beta = max([beta, 0.01])
        elif (self.config["diff_schedule"] == "Campell"):
            b = 100
            a = 0.01
            Tau =n_diffusion_steps

            beta = 0.5*(1-np.exp(Tau*a*(b**(t/Tau) - b**((t+1)/Tau))))
            beta = max([beta, 0.01])
            alpha_T = np.exp(Tau * a * (1 - b))
            print("alpha hat T = ", alpha_T)

        elif (self.config["diff_schedule"] == "gaussian"):
            # Linear schedule; endpoints configurable via config["gaussian_b_0"]
            # and config["gaussian_b_T"] (defaults preserve historical behavior).
            b_0 = self.config.get("gaussian_b_0", 0.01)
            b_T = self.config.get("gaussian_b_T", 0.99)
            #b0 = 1e-4
            #bT = 0.02
            #eps_clip = 1e-5
            #T = n_diffusion_steps
            beta = b_0 + (t / (n_diffusion_steps - 1)) * (b_T - b_0)
            #beta_forward = b0 + (t / float(max(1, T - 1))) * (bT - b0)
            #beta_forward = jnp.clip(beta_forward, eps_clip, 1.0 - eps_clip)
            #alpha_forward = 1.0 - beta_forward
            #alpha_bar_forward = jnp.cumprod(alpha_forward)
            # diagnostics: for scaled data sigma0^2 = 1 -> var_t = 1 for all t (analytic)
            #sigma0_sq = 1.0
            #var_t = alpha_bar_forward * sigma0_sq + (1.0 - alpha_bar_forward)
            #sigma_t = jnp.sqrt(var_t)
            #print(f"Step {t}: beta={beta_forward}, var_t={var_t}, sigma_t={sigma_t}")
            #beta  = beta_forward
            #beta = b_0 + ((t / (n_diffusion_steps -1))) * (b_T - b_0)

            #beta = 0.01 * (10 ** ((t) / (n_diffusion_steps -1)))
            #beta = b_0 * (b_T / b_0) ** (t / (n_diffusion_steps - 1))

            #s_t = ((t / (n_diffusion_steps -1)) ** tau) * (n_diffusion_steps -1)
            #beta = b_0 + jnp.floor(s_t)/(n_diffusion_steps -1) * (b_T - b_0)
            #b_0 = 0.99
            #b_T = 0.1
            #tau = 1.0
            #s_t = ((t / (n_diffusion_steps - 1)) ** tau) * (n_diffusion_steps - 1)
            #beta = b_0 + s_t / (n_diffusion_steps - 1) * (b_T - b_0)

        else:
            #beta = 1 / ((n_diffusion_steps-1) - t + 2)
            tau = 20
            beta = 1 / (tau * ((n_diffusion_steps-t-1)/n_diffusion_steps) + 2)
        return beta

    def get_gamma_t(self, t_idx):

        return self.beta_arr[t_idx]



