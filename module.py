import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from scheduler import DDPMScheduler

class DiffusionModule(nn.Module):
    def __init__(self, network, scheduler: DDPMScheduler):
        super().__init__()
        self.network = network
        self.scheduler = scheduler

    def get_loss(self, x0, class_label=None, noise=None):
        # randomly pick a timestep t from [1,...,T]
        # noise the original sample x0 to xt: x_t = sqrt(alpha_hat)*x_0 + sqrt(1-alpha_hat)*eps
        # model predicts eps_hat from x_t and t
        # we compute an MSE loss = L = ||eps_hat - eps||**2

        # batch size
        B = x0.shape[0]

        # step 1: randomly pick a timestep t from [1,...,T]
        # each img gets its own indep timestamp = model trains on all noise at once
        t = self.scheduler.uniform_sample_t(B, x0.device) # shape = [B]

        # step 2: noise the original sample x0 to xt: x_t = sqrt(alpha_hat)*x_0 + sqrt(1-alpha_hat)*eps
        x_t, eps = self.scheduler.add_noise(x0, t, noise) # shape = [B, C, H, W]

        # step 3: model predicts eps_hat from x_t and t +  we compute an MSE loss = L = ||eps_hat - eps||**2
        eps_hat = self.network(x_t, t, cls=class_label) # shape = [B, C, H, W]

        # step 4: we compute an MSE loss = L = ||eps_hat - eps||**2
        loss = F.mse_loss(eps_hat, eps)

        return loss


    @torch.no_grad()
    def sample(self, batch_size, class_label = None, guidance_scale=7.5):
        # to generate new samples, start with noise x_T ∼N(0,I)
        # apply the reverse step for each t= T,T−1,...,1
        # until reaching t= 0
        # final x0 is a generated image

        # step 1: start with noise x_T ∼ N(0,I)
        # shape = [B, 3, H, W]
        x_T = torch.randn(
            batch_size, 3,
            self.network.image_size,
            self.network.image_size).to(next(self.parameters()).device)  # put on same device as model

        # iterate each t= T,T−1,...,1
        for t in tqdm(self.scheduler.timesteps, desc="Sampling"):
            # make batch of same timestamp t for every image
            # network expects shape [B]
            t_batch = torch.full((batch_size,), t, dtype=torch.long).to(x_T.device)  # shape = [B]

            # ask network to predict noise in x_T at t
            # if using cfg with gyudance_scale > 1, unet runs uncond
            eps_hat = self.network(
                x_T, t_batch,
                cls=class_label,
                scale=guidance_scale if class_label is not None else 1.0
            )  # shape = [B, C, H, W]

            # take one reverse step = use pred noise to go from x_t to x_{t-1}
            x_T = self.scheduler.step(x_T, t, eps_hat) # shape = [B, C, H, W]

        # after all T steps, x_T is now x_0
        # final x0 is a generated image
        return x_T

    def save_model(self, file_path):
        params = {"model": self.network, "scheduler": self.scheduler}
        state = self.state_dict()
        torch.save({"params": params, "state": state}, file_path)

    def load_model(self, file_path):
        # data = torch.load(file_path, map_location="cpu")
        data = torch.load(file_path, map_location="cpu", weights_only=False)
        params = data["params"]
        state = data["state"]
        # self.network = params["model"]
        # self.scheduler = params["scheduler"]
        # self.load_state_dict(state)
        self.network = params["model"]
        self.scheduler = params["scheduler"]
        self.load_state_dict(state)
        # reset device after loading so it works on both CPU and GPU
        self.network.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  