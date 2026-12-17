import torch
from torch import nn
from einops import rearrange
from einops.layers.torch import Rearrange
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from openstl.modules import Attention, PreNorm


class SwiGLU(nn.Module):
    def __init__(
            self,
            in_features,
            hidden_features=None,
            out_features=None,
            act_layer=nn.SiLU,
            norm_layer=None,
            bias=True,
            drop=0.,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        bias = to_2tuple(bias)
        drop_probs = to_2tuple(drop)
        self.fc1_g = nn.Linear(in_features, hidden_features, bias=bias[0])
        self.fc1_x = nn.Linear(in_features, hidden_features, bias=bias[0])
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])
        self.norm = norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias[1])
        self.drop2 = nn.Dropout(drop_probs[1])

    def forward(self, x):
        x_gate = self.fc1_g(x)
        x = self.fc1_x(x)
        x = self.act(x_gate) * x
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class GatedTransformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0., attn_dropout=0., drop_path=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.norm = nn.LayerNorm(dim)
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=attn_dropout)),
                PreNorm(dim, SwiGLU(dim, mlp_dim, drop=dropout)),
                DropPath(drop_path) if drop_path > 0. else nn.Identity(),
                DropPath(drop_path) if drop_path > 0. else nn.Identity(),
            ]))
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        for attn, ff, drop_path1, drop_path2 in self.layers:
            x = x + drop_path1(attn(x))
            x = x + drop_path2(ff(x))
        return self.norm(x)


class ConditioningModule(nn.Module):
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.tec_mlp_1 = nn.Linear(dim, dim)
        self.tec_mlp_2 = nn.Linear(dim, dim)
        self.cov_mlp_1 = nn.Linear(cond_dim, dim)
        self.cov_mlp_2 = nn.Linear(dim, dim)
        self.act = nn.ReLU()

    def forward(self, x, cond):
        h_x = self.tec_mlp_2(self.act(self.tec_mlp_1(x)))
        h_u = self.cov_mlp_2(self.act(self.cov_mlp_1(cond)))
        return h_x + h_u


class TSTEncoder(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0., attn_dropout=0., drop_path=0.):
        super().__init__()
        self.temporal_transformer_first = GatedTransformer(
            dim, depth, heads, dim_head, mlp_dim, dropout, attn_dropout, drop_path)
        self.space_transformer = GatedTransformer(
            dim, depth, heads, dim_head, mlp_dim, dropout, attn_dropout, drop_path)
        self.temporal_transformer_second = GatedTransformer(
            dim, depth, heads, dim_head, mlp_dim, dropout, attn_dropout, drop_path)

    def forward(self, x):
        b, t, n, _ = x.shape
        x_t = rearrange(x, 'b t n d -> b n t d')
        x_t = rearrange(x_t, 'b n t d -> (b n) t d')
        x_t = self.temporal_transformer_first(x_t)
        x_ts = rearrange(x_t, '(b n) t d -> b n t d', b=b)
        x_ts = rearrange(x_ts, 'b n t d -> b t n d')
        x_ts = rearrange(x_ts, 'b t n d -> (b t) n d')
        x_ts = self.space_transformer(x_ts)
        x_tst = rearrange(x_ts, '(b t) n d -> b t n d', b=b)
        x_tst = rearrange(x_tst, 'b t n d -> b n t d')
        x_tst = rearrange(x_tst, 'b n t d -> (b n) t d')
        x_tst = self.temporal_transformer_second(x_tst)
        x_tst = rearrange(x_tst, '(b n) t d -> b n t d', b=b)
        x_tst = rearrange(x_tst, 'b n t d -> b t n d')
        return x_tst


def sinusoidal_embedding(n_channels, dim):
    pe = torch.zeros(n_channels, dim)
    position = torch.arange(0, n_channels).unsqueeze(1).float()
    div_term = torch.exp(torch.arange(0, dim, 2).float() * -(torch.log(torch.tensor(10000.0)) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class PredFormer_Model(nn.Module):
    def __init__(self, model_config, **kwargs):
        super().__init__()
        self.height = model_config['height']
        self.width = model_config['width']
        self.patch_size = model_config['patch_size']
        self.num_patches_h = self.height // self.patch_size
        self.num_patches_w = self.width // self.patch_size
        self.num_patches = self.num_patches_h * self.num_patches_w
        self.num_frames_in = model_config['pre_seq']
        self.num_frames_out = model_config['aft_seq']
        self.dim = model_config['dim']
        self.num_channels = model_config.get('num_channels', model_config.get('in_channels', 1))
        self.heads = model_config['heads']
        self.dim_head = model_config['dim_head']
        self.dropout = model_config['dropout']
        self.attn_dropout = model_config['attn_dropout']
        self.drop_path = model_config['drop_path']
        self.scale_dim = model_config['scale_dim']
        self.depth = model_config['depth']
        self.cond_dim = model_config.get('cond_dim', 4)
        if self.height % self.patch_size != 0 or self.width % self.patch_size != 0:
            raise ValueError('spatial size must be divisible by patch size')
        self.to_patch_embedding = nn.Sequential(
            Rearrange('b t c (h p1) (w p2) -> b t (h w) (p1 p2 c)', p1=self.patch_size, p2=self.patch_size),
            nn.Linear(self.num_channels * self.patch_size ** 2, self.dim),
        )
        pos = sinusoidal_embedding(self.num_frames_in * self.num_patches, self.dim)
        pos = pos.view(1, self.num_frames_in, self.num_patches, self.dim)
        self.register_buffer('pos_embedding', pos, persistent=False)
        self.conditioning = ConditioningModule(self.dim, self.cond_dim)
        self.encoder = TSTEncoder(
            self.dim, self.depth, self.heads, self.dim_head,
            self.dim * self.scale_dim, self.dropout, self.attn_dropout, self.drop_path)
        self.head_lower = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.patch_size ** 2),
        )
        self.head_upper = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.patch_size ** 2),
        )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _decode(self, tokens, head, batch, time, height, width):
        out = head(tokens.reshape(-1, self.dim))
        out = out.view(batch, time, self.num_patches_h, self.num_patches_w, 1, self.patch_size, self.patch_size)
        out = out.permute(0, 1, 4, 2, 5, 3, 6).reshape(batch, time, 1, height, width)
        return out

    def forward(self, x, cond=None):
        batch, time, _, height, width = x.shape
        if time != self.num_frames_in:
            raise ValueError('input length must equal pre_seq')
        x = self.to_patch_embedding(x)
        x = x + self.pos_embedding.to(dtype=x.dtype)
        if cond is None:
            cond = x.new_zeros(batch, time, self.cond_dim)
        elif cond.dim() == 2:
            cond = cond.unsqueeze(0).expand(batch, time, -1)
        if cond.shape[-1] != self.cond_dim or cond.shape[0] != batch or cond.shape[1] != time:
            raise ValueError('cond must be [B, T, %d]' % self.cond_dim)
        cond = cond.unsqueeze(2).expand(batch, time, self.num_patches, self.cond_dim)
        x = self.conditioning(x, cond)
        x = self.encoder(x)
        lower = self._decode(x, self.head_lower, batch, time, height, width)
        upper = self._decode(x, self.head_upper, batch, time, height, width)
        lower, upper = torch.minimum(lower, upper), torch.maximum(lower, upper)
        out = torch.cat([lower, upper], dim=2)
        if self.num_frames_out < out.shape[1]:
            out = out[:, -self.num_frames_out:]
        return out
