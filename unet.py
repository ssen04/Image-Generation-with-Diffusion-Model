import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Initialize weights.
def init_w(module, gain=1.0):
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)

# Down-sampling block: a stride-2 conv.
class Down(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        init_w(self.conv)
    def forward(self, inp, time_emb=None):
        return self.conv(inp)

# Up-sampling block: nearest neighbor upsample then conv.
class Up(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        init_w(self.conv)
    def forward(self, inp, time_emb=None):
        inp = F.interpolate(inp, scale_factor=2, mode='nearest')
        return self.conv(inp)

# Self-attention block.
class Attn(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        for conv in (self.q, self.k, self.v, self.proj):
            init_w(conv)
    def forward(self, inp):
        batch, channel, height, width = inp.shape
        normed = self.norm(inp)
        query = self.q(normed).permute(0, 2, 3, 1).reshape(batch, height * width, channel)
        key = self.k(normed).reshape(batch, channel, height * width)
        attn_scores = torch.bmm(query, key) * (channel ** -0.5)
        attn_scores = F.softmax(attn_scores, dim=-1)
        value = self.v(normed).permute(0, 2, 3, 1).reshape(batch, height * width, channel)
        out = torch.bmm(attn_scores, value).reshape(batch, height, width, channel).permute(0, 3, 1, 2)
        return inp + self.proj(out)

# Residual block with optional attention.
class Res(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim, dropout, use_attn=False):
        super().__init__()

        # ==================== block 1 ==================== #
        # GroupNorm + SiLU + Conv2D
        # dropout = n/a
        # conv params = K=3, S=1, P=1

        # GroupNorm input channel = c_i
        self.norm_1 = nn.GroupNorm(32, in_channels)
        # SiLU
        self.activation_1 = nn.SiLU()
        # Conv2D - K=3, S=1, P=1 [B, Ci, H, W ] [B, Co, H, W ]
        self.conv_1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        # ==================== block 1 ==================== #

        # ==================== time embedding injection ==================== #
        # time embedding injection
        # time_emb: [B, time_dim] (one vector per image)
        # Linear → [B, out_channels] -> reshape to [B, out_channels, 1, 1]
        # so it can be added to the feature map [B, out_channels, H, W]
        # tells the block the current diffusion timestep
        self.time_projection = nn.Linear(time_dim, out_channels)
        # ==================== time embedding injection ==================== #

        # ==================== block 2 ==================== #
        # GroupNorm + SiLU + Dropout + Conv2D
        # dropout = 0.1
        # conv params = K=3, S=1, P=1

        # GroupNorm output channel = c_o
        self.norm_2 = nn.GroupNorm(32, out_channels)
        # SiLU
        self.activation_2 = nn.SiLU()
        # dropout = 0.1
        self.dropout = nn.Dropout(dropout)
        # Conv2D - K=3, S=1, P=1 [B, Co, H, W ] [B, Co, H, W ]
        self.conv_2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        # ==================== block 2 ==================== #

        # ==================== shortcut ==================== #
        # 1×1 Conv / ID
        # dropout = n/a
        # K=1, S=1, P=0

        # residual conn adds input to output
        # if c_i == c_o, shape matches, using identity
        # if c_i != c_0, need 1x1 conv to project c_i to c_o to match shapes

        # Shortcut 1×1 Conv / ID - K=1, S=1, P=0
        if in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

        # ==================== shortcut ==================== #

        self.attn = Attn(out_channels) if use_attn else nn.Identity()
        self.apply(lambda module: init_w(module) if isinstance(module, (nn.Conv2d, nn.Linear)) else None)

    def forward(self, inp, time_emb):
        h = inp
        # TODO: Implement the forward pass for the residual block and store the output in `h`.

        # =========== block 1 =========== #
        h = self.norm_1(h) # GroupNorm - [B, Ci, H, W ] [B, Ci, H, W ]
        h = self.activation_1(h) # SiLU - [B, Ci, H, W ] [B, Ci, H, W ]
        h = self.conv_1(h) # Conv2D - K=3, S=1, P=1 [B, Ci, H, W ] [B, Co, H, W ]

        # =========== time inject =========== #
        # project time_emb from [B, time_dim] -> [B, C_o]
        # reshape to [B, Co, 1, 1] = broadcasts over H and W
        # add it to h so every spatial position gets time signal
        t = self.time_projection(time_emb) # [B, Co]
        t = t.view(t.shape[0], -1, 1, 1) # [B, Co, 1, 1]
        h = h + t # [B, Co, H, W] = time is injected here

        # =========== block 2 =========== #
        h = self.norm_2(h) # GroupNorm - [B, Co, H, W ] [B, Co, H, W ]
        h = self.activation_2(h) # SiLU - [B, Co, H, W ] [B, Co, H, W ]
        h = self.dropout(h)  # Dropout = 0.1 - [B, Co, H, W ] [B, Co, H, W ]
        h = self.conv_2(h) # Conv2D - K=3, S=1, P=1 [B, Co, H, W ] [B, Co, H, W ]

        # =========== shortcut =========== #
        # add to original input
        # h = F(x) + x
        h = h + self.shortcut(inp) # 1×1 Conv / ID - K=1, S=1, P=0 [B, Ci, H, W ] [B, Co, H, W ]

        # attn applied after residual add
        return self.attn(h)

# Time embedding using sinusoidal features.
class TimeEmbed(nn.Module):
    def __init__(self, hidden_dim, freq=256):
        super().__init__()
        self.freq = freq # total = n/2 cos + n/2 sin = n
        # MLP Linear + SiLU + Linear
        # [B, freq] = input
        # [B, hidden_dim] = hidden
        # [B, hidden_dim] = hidden
        self.mlp = nn.Sequential(
            nn.Linear(freq, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    @staticmethod
    def sin_emb(time_input, dim, max_period=10000):
        # half_dim = n/2 = num of freq = num of cos = num of sin values
        half_dim = dim // 2

        # w_i = exp(- (2 ×log(max_period))/n * i)
        # i in [1,...,n/2]
        i = torch.arange(half_dim, dtype=torch.float32).to(time_input.device)
        w_i = torch.exp(-(2 * math.log(max_period) / dim) * i)  # shape = [half_dim]

        # get time input shape [B]
        t = time_input.float().view(-1) # shape = B

        # compute t*w_i for all pair
        # t[:, None] is [B, 1] and freqs[None, :] is [1, half]
        # their product broadcasts to [B, half]
        args_t = t[:, None] * w_i[None, :] # shape: [B, half]

        # concat cos and sin along last dim
        # emb(t) = [cos(t·w_1), ..., cos(t·w_n/2), sin(t·w_1), ..., sin(t·w_n/2)]
        # shape: [B, half] + [B, half] = [B, dim]
        emb_t = torch.cat([torch.cos(args_t), torch.sin(args_t)], dim=1)  # # shape = [B, dim]

        return emb_t

    def forward(self, time_input):
        # Sinusoidal sin_emb (cos,sin) freq=256, max_period=10000 [B] or [B, 1] [B, freq]
        x = self.sin_emb(time_input, self.freq)

        # MLP Linear + SiLU + Linear hidden_dim=H [B, freq] [B, H]
        x = self.mlp(x)

        return x

# U-Net model with classifier-free guidance.
class UNet(nn.Module):
    def __init__(
            self, 
            num_timesteps=1000, 
            image_size=64, 
            base_channels=128, 
            channel_mults=[1, 2, 2, 2],
            attn_levels=[1], 
            num_res_blocks=4, 
            dropout=0.1, 
            use_cfg=False, 
            cfg_dropout=0.1, 
            num_classes=None,
            device=None
            ):
        super().__init__()
        time_dim = base_channels * 4
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.time_embed = TimeEmbed(time_dim).to(self.device)
        self.image_size = image_size
        self.use_cfg = use_cfg
        self.cfg_dropout = cfg_dropout
        if use_cfg:
            assert num_classes is not None, "num_cls must be provided for CFG"
            self.cls_emb = nn.Embedding(num_classes + 1, time_dim)
        self.head = nn.Conv2d(3, base_channels, 3, padding=1)
        self.down_blocks = nn.ModuleList()
        skip_channels = [base_channels]
        current_channels = base_channels
        for i, multiplier in enumerate(channel_mults):
            out_channels = base_channels * multiplier
            for _ in range(num_res_blocks):
                self.down_blocks.append(Res(current_channels, out_channels, time_dim, dropout, use_attn=(i in attn_levels)).to(self.device))
                current_channels = out_channels
                skip_channels.append(current_channels)
            if i != len(channel_mults) - 1:
                self.down_blocks.append(Down(current_channels).to(self.device))
                skip_channels.append(current_channels)
        self.mid_blocks = nn.ModuleList([Res(current_channels, current_channels, time_dim, dropout, True),
                                         Res(current_channels, current_channels, time_dim, dropout)])
        self.up_blocks = nn.ModuleList()
        for i, multiplier in reversed(list(enumerate(channel_mults))):
            out_channels = base_channels * multiplier
            for _ in range(num_res_blocks + 1):
                self.up_blocks.append(Res(skip_channels.pop() + current_channels, out_channels, time_dim, dropout, use_attn=(i in attn_levels)).to(self.device))
                current_channels = out_channels
            if i:
                self.up_blocks.append(Up(current_channels).to(self.device))
        self.tail = nn.Sequential(
            nn.GroupNorm(32, current_channels), nn.SiLU(), 
            nn.Conv2d(current_channels, 3, 3, padding=1).to(self.device)
            )
        init_w(self.head)
        init_w(self.tail[-1], gain=1e-5)
    def _forward(self, inp, time_emb):
        h = self.head(inp)
        skip_connections = [h]
        for block in self.down_blocks:
            h = block(h, time_emb)
            skip_connections.append(h)
        for block in self.mid_blocks:
            h = block(h, time_emb)
        for block in self.up_blocks:
            if isinstance(block, Res):
                h = torch.cat([h, skip_connections.pop()], dim=1)
            h = block(h, time_emb)
        return self.tail(h)
    def forward(self, inp, time_step, cls=None, scale=1.0):
        inp, time_step = inp.to(self.device), time_step.to(self.device)
        base_time_emb = self.time_embed(time_step)
        if self.use_cfg:
            null_class = self.cls_emb.num_embeddings - 1
            if self.training and cls is not None:
                drop_mask = torch.rand(inp.size(0), device=inp.device) < self.cfg_dropout
                cls = torch.where(drop_mask, torch.full_like(cls, null_class), cls)
            if cls is None:
                cond_emb = self.cls_emb(torch.full((inp.size(0),), null_class, device=inp.device))
                time_emb = base_time_emb + cond_emb
            else:
                if scale != 1.0:
                    uncond_emb = self.cls_emb(torch.full((inp.size(0),), null_class, device=inp.device))
                    cond_emb = self.cls_emb(cls)
                    time_uncond = base_time_emb + uncond_emb
                    time_cond = base_time_emb + cond_emb
                    return self._forward(inp, time_uncond) + scale * (self._forward(inp, time_cond) - self._forward(inp, time_uncond))
                else:
                    cond_emb = self.cls_emb(cls)
                    time_emb = base_time_emb + cond_emb
        else:
            time_emb = base_time_emb
        return self._forward(inp, time_emb)
