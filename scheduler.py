import torch
import torch.nn as nn

# manage noise schedule for ddpm
class DDPMScheduler(nn.Module):
    def __init__(self, num_train_timesteps, beta_1, beta_T, mode="linear", sigma_type="small"):
        super().__init__()
        self.num_train_timesteps = num_train_timesteps
        self.timesteps = torch.arange(num_train_timesteps - 1, -1, -1) # time going from t-1 to 0 -> use this during sampling = denoising

        self.betas = None
        self.alphas = None
        self.alphas_cumprod = None
        self.sigmas = sigma_type # from args

        # ====================================================== #
        # 1. getting beta = b1, b2, ... , bt for t = 1, 2, ..., t
        # values of β specify how much noise is added at each step
        # small beta early on = small noise step, big beta = large noise step

        # t_range = 1d tensor [0, 1, ..., T-1] used to compute the schedule
        # map to [1,2, ..., T]
        t_range = torch.arange(num_train_timesteps) # shape = [T]


        # different modes:
        if mode == "linear":
            # linear mode
            # βt = β1 + (t−1)/(T−1)*(βT−β1) =
            # β1 + (t_range)/(T−1)*(βT−β1)
            # t= 1,...,T
            # defines βt as increasing linearly from β1 to βT over T steps.
            beta_t = beta_1 + ((t_range)/(num_train_timesteps - 1))*(beta_T - beta_1)
        elif mode == "quadratic":
            # quadratic mode
            # βt = (sqrt(β1) + (t−1)/(T-1)*(sqrt(βT)− sqrt(β1)))^2 =
            # βt = (sqrt(β1) + (t_range)/(T-1)*(sqrt(βT)− sqrt(β1)))^2
            # t = 1,...,T
            # βt follows a quadratic schedule, starting with smaller increments and increasing more rapidly toward the end
            beta_t = (beta_1**0.5 + (t_range / (num_train_timesteps - 1))*(beta_T ** 0.5 - beta_1 ** 0.5)) ** 2
        else:
            raise ValueError(f"Unknown mode: {mode}. Choose 'linear' or 'quadratic'.")

        # ====================================================== #

        # ====================================================== #
        # 2. getting alpha and alpha_cap
        # α_t = 1 - β_t
        # alpha_t = how much of original  signal is kept at each step
        # higher alpha = most of signal is preserved (early steps)
        alpha_t = 1 - beta_t # shape = [T]

        # α̂_t = α_1 * α_2 * ... * α_t
        # tells us how much of original image x0 survives after t steps
        # at t=0, alpha_cap almost 1 = little noise
        # at t=T, alpha_cap almost = 0 = almost all signal gone, mainly noise
        alpha_cap = torch.cumprod(alpha_t, dim=0) # shape = [T]

        # ====================================================== #

        # ====================================================== #
        # 3. defining sigma
        # σt controls the noise reintroduced during the reverse process = x_t -> x_(t-1) -> ...
        # higher sigma = more random diverse samples
        alpha_cap_t_minus_1 = torch.cat([
            torch.tensor([1.0]), # alpha_cap_0 = 1 = no noise before first step
            alpha_cap[:-1]        # alpha_cap_1, alpha_cap_2, ..., alpha_cap_t_minus_1
        ]) # shape = [T]

        if sigma_type == "small":
            # σt = sqrt(((1-alpha_cap_t_minus_1)/(1-alpha_cap))*beta_t)
            # keeps variance relatively low at each reverse step = less diverse samples
            sigma_t = torch.sqrt((1.0 - alpha_cap_t_minus_1) / (1.0 - alpha_cap) * beta_t)
        elif sigma_type == "large":
            # σt = sqrt(beta_t)
            # larger variance can lead to more stochasticity in generation, potentially yielding more diverse samples
            sigma_t = torch.sqrt(beta_t)
        else:
            raise ValueError(f"Unknown sigma_type: {sigma_type}. Choose 'small' or 'large'.")


        # register as non-transferable buffers
        # buffers = tensors part of module's state = saved/loaded with module = not updated by optimizer
        self.register_buffer("beta_t", beta_t)
        self.register_buffer("alpha_t", alpha_t)
        self.register_buffer("alpha_cap", alpha_cap)
        self.register_buffer("alpha_cap_t_minus_1", alpha_cap_t_minus_1)
        self.register_buffer("sigma_t", sigma_t)



    def uniform_sample_t(self, batch_size, device):
        # randomly sample one timestamp per image in batch
        # return a tensor of shape [batch_size] with values in [0, T-1]
        # each value = int timestamp index

        # torch.randint = sample integers uniformly [0, num_train_timesteps]
        # t belongs to 1, 2, ..., T
        # we need 0 index
        # so index 0 = t=1 and index T-1 = t=T
        return torch.randint(0, self.num_train_timesteps, (batch_size,), device=device)

    def add_noise(self, x0, t, noise=None):
        # the forward process adds noise to data
        # the reverse process removes it

        # smple fresh Gaussian noise eps ~ N(0, I) if none was provided.
        if noise is None:
            noise = torch.randn_like(x0)  # shape = [B, C, H, W]

        # look up alpha_cap_t for each item in batch
        # self.alpha_cap has shape [T]
        # indexing with t (shape [B]) gives shape [B]
        # step 2 of init
        alpha_hat = self.alpha_cap[t]  # shape = [B]

        # reshape from [B] -> [B, 1, 1, 1] so the scalar per-image factor
        # broadcasts correctly over the C, H, W spatial dims
        alpha_hat = alpha_hat.view(-1,1,1,1) # shape = [B,1,1,1]

        # for a clean sample x0 at t= 0, to get a noisy version x_t at an arbitrary t
        # jump DIRECTLY to any noise level in a SINGLE step using
        # x_t = sqrt(alpha_cap)*x_0 +  sqrt(1-alpha_cap)*eps
        eps = noise
        x_t = torch.sqrt(alpha_hat) * x0 + torch.sqrt(1.0 - alpha_hat) * eps

        return x_t, eps

    def step(self, x_t, t, eps_theta):
        # x_t is noisy sample at t
        # model predicted noise eps_theta, mean for reverse step is

        # get the scalars for this timestamp t
        beta_t = self.beta_t[t] # noise variance at step t
        alpha_t = self.alpha_t[t] # 1 - beta_t = signal retention at step t
        alpha_hat_t = self.alpha_cap[t] # how much total signal survives up to t
        sigma_t = self.sigma_t[t] # std of noise to add in this reverse step

        # mean_t = 1/(alpha_t)*(x_t-((1-alpha_t)/(sqrt(1-alpha_hat)))*eps_theta)
        # mean_t = 1/(alpha_t)*(x_t-((coeff)*eps_theta)
        # coeff = (1-alpha_t)/(sqrt(1-alpha_hat))
        # coefficient
        coeff = (1.0 - alpha_t) /(torch.sqrt(1.0 - alpha_hat_t))

        mean_t = (1.0 / torch.sqrt(alpha_t)) * (x_t - coeff * eps_theta)

        # sample x_t as
        # x_t_minus_1 = u_t + eps_t*eta for t > 0
        # x_t_minus_1 = u_t for t = 0
        if t > 0:
            # for all steps except the last
            # inject Gaussian noise eta ~ N(0, I) scaled by sigma_t
            # without it every sample starting from the same xT would converge to the same x0
            # small differences accumulate to produce diverse generated images
            eta = torch.randn_like(x_t) # eta ~ N(0, I), shape = [B,C,H,W]
            x_t_minus_1 = mean_t + sigma_t * eta
        else:
            # at t=0  = the very last denoising step
            # return the mean directly
            # adding noise here would hurt final image quality = so skip it
            x_t_minus_1 = mean_t

        return x_t_minus_1







