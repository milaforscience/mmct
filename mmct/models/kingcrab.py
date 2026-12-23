from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

import torch
from torch import nn
import torch.nn.functional as F

from mmct.models.encoders import GeometryEncoder, LatticeParametersEncoder, SpaceGroupEncoder, WyckoffEncoder
from mmct.utils.utils import rank_zero_info, sort_batched


# %%
RNG_SEED = 42
torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)
data_type_torch = torch.float32


# %%
class ResidualNetwork(nn.Module):
    """
    Feed forward Residual Neural Network as seen in Roost.
    https://doi.org/10.1038/s41467-020-19964-7
    """

    def __init__(self, input_dim, output_dim, hidden_layer_dims):
        """
        Inputs
        ----------
        input_dim: int
        output_dim: int
        hidden_layer_dims: list(int)
        """
        super(ResidualNetwork, self).__init__()
        dims = [input_dim]+hidden_layer_dims
        self.fcs = nn.ModuleList([nn.Linear(dims[i], dims[i+1])
                                  for i in range(len(dims)-1)])
        self.res_fcs = nn.ModuleList([nn.Linear(dims[i], dims[i+1], bias=False)
                                      if (dims[i] != dims[i+1])
                                      else nn.Identity()
                                      for i in range(len(dims)-1)])
        self.acts = nn.ModuleList([nn.LeakyReLU() for _ in range(len(dims)-1)])
        self.fc_out = nn.Linear(dims[-1], output_dim)

    def forward(self, fea):
        for fc, res_fc, act in zip(self.fcs, self.res_fcs, self.acts):
            fea = act(fc(fea))+res_fc(fea)
        return self.fc_out(fea)

    def __repr__(self):
        return f'{self.__class__.__name__}'


# %%
class Embedder(nn.Module):
    def __init__(self,
                 d_model, tokens: Dict[str, int]):
        super().__init__()
        self.d_model = d_model

        elem_dir = Path(__file__).resolve().parents[1] / 'data' / 'element_properties'
        # # Choose what element information the model receives
        mat2vec = elem_dir / 'mat2vec.csv'  # element embedding
        # mat2vec = f'{elem_dir}/onehot.csv'  # onehot encoding (atomic number)
        # mat2vec = f'{elem_dir}/random_200.csv'  # random vec for elements

        mat2vec = pd.read_csv(mat2vec, index_col=0)
        feat_size = mat2vec.shape[-1]
        self.fc_mat2vec = nn.Linear(feat_size, d_model)
        cat_array = np.zeros((max(tokens.values(), default=-1) + 1, feat_size))
        for element, token_index in tokens.items():
            if element in mat2vec.index:
                cat_array[token_index] = mat2vec.loc[element].to_numpy()
        cat_array = torch.as_tensor(cat_array, dtype=data_type_torch)
        self.cbfv = nn.Embedding.from_pretrained(cat_array) \
            .to(dtype=data_type_torch)

    def forward(self, src):
        mat2vec_emb = self.cbfv(src)
        x_emb = self.fc_mat2vec(mat2vec_emb)
        return x_emb


# %%
class FractionalEncoder(nn.Module):
    """
    Encoding element fractional amount using a "fractional encoding" inspired
    by the positional encoder discussed by Vaswani.
    https://arxiv.org/abs/1706.03762
    """
    def __init__(self,
                 d_model,
                 resolution=100,
                 log10=False):
        super().__init__()
        self.d_model = d_model//2
        self.resolution = resolution
        self.log10 = log10

        x = torch.linspace(0, self.resolution - 1,
                           self.resolution,
                           requires_grad=False) \
            .view(self.resolution, 1)
        fraction = torch.linspace(0, self.d_model - 1,
                                  self.d_model,
                                  requires_grad=False) \
            .view(1, self.d_model).repeat(self.resolution, 1)

        pe = torch.zeros(self.resolution, self.d_model)
        pe[:, 0::2] = torch.sin(x /torch.pow(
            50,2 * fraction[:, 0::2] / self.d_model))
        pe[:, 1::2] = torch.cos(x / torch.pow(
            50, 2 * fraction[:, 1::2] / self.d_model))
        pe = self.register_buffer('pe', pe)

    def forward(self, x):
        x = x.clone()
        if self.log10:
            x = 0.0025 * (torch.log2(x))**2
            # clamp x[x > 1] = 1
            x = torch.clamp(x, max=1)
            # x = 1 - x  # for sinusoidal encoding at x=0
        # clamp x[x < 1/self.resolution] = 1/self.resolution
        x = torch.clamp(x, min=1/self.resolution)
        frac_idx = torch.round(x * (self.resolution)).to(dtype=torch.long) - 1
        out = self.pe[frac_idx]

        return out


# %%
class Encoder(nn.Module):
    def __init__(self,
                 d_model,
                 N,
                 heads,
                 tokens: Dict[str, int],
                 frac=False,
                 attn=True):
        super().__init__()
        self.d_model = d_model
        self.N = N
        self.heads = heads
        self.fractional = frac
        self.attention = attn
        self.embed = Embedder(d_model=self.d_model, tokens=tokens)
        self.pe = FractionalEncoder(self.d_model, resolution=5000, log10=False)
        self.ple = FractionalEncoder(self.d_model, resolution=5000, log10=True)

        self.emb_scaler = nn.parameter.Parameter(torch.tensor([1.]))
        self.pos_scaler = nn.parameter.Parameter(torch.tensor([1.]))
        self.pos_scaler_log = nn.parameter.Parameter(torch.tensor([1.]))

        if self.attention:
            encoder_layer = nn.TransformerEncoderLayer(self.d_model,
                                                       nhead=self.heads,
                                                       dim_feedforward=2048,
                                                       dropout=0.1)
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer,
                                                             num_layers=self.N, enable_nested_tensor=False)

    def forward(self, src, frac):
        x = self.embed(src) * 2**self.emb_scaler
        mask = frac.unsqueeze(dim=-1)
        mask = torch.matmul(mask, mask.transpose(-2, -1))
        mask[mask != 0] = 1
        src_mask = mask[:, 0] != 1

        pe = torch.zeros_like(x)
        ple = torch.zeros_like(x)
        pe_scaler = 2**(1-self.pos_scaler)**2
        ple_scaler = 2**(1-self.pos_scaler_log)**2
        pe[:, :, :self.d_model//2] = self.pe(frac) * pe_scaler
        ple[:, :, self.d_model//2:] = self.ple(frac) * ple_scaler

        if self.attention:
            x_src = x + pe + ple
            x_src = x_src.transpose(0, 1)
            x = self.transformer_encoder(x_src,
                                         src_key_padding_mask=src_mask)
            x = x.transpose(0, 1)

        if self.fractional:
            x = x * frac.unsqueeze(2).repeat(1, 1, self.d_model)

        hmask = mask[:, :, 0:1].repeat(1, 1, self.d_model)
        if mask is not None:
            x = x.masked_fill(hmask == 0, 0)

        return x # bs, comp_len, d_model


# %%
class CrabNet(nn.Module):
    def __init__(self,
                 out_dims=3,
                 d_model=512,
                 N=3,
                 heads=4,
                 residual_nn='roost',
                 tokens = {},
                 **kwargs):
        super().__init__()
        self.use_cls_token = kwargs.get('use_cls_token', None)
        self.out_dims = out_dims
        self.d_model = d_model
        self.N = N
        self.heads = heads
        self.tokens = tokens
        self.apply_attention = kwargs.get('apply_attention', False)
        self.encoder = Encoder(d_model=self.d_model,
                               N=self.N,
                               heads=self.heads,
                               tokens=tokens.get("comp", {}))
        self.enable_mod = kwargs.get('enable_mod', {})
        if kwargs.get('norm', False):
            self.comp_norm = nn.LayerNorm(self.d_model)

        if self.enable_mod.get('sg', False):
            rank_zero_info('sg enabled') 
            self.sg_encoder = SpaceGroupEncoder(
                len(tokens["sg"]),
                kwargs.get('sg_heads', 2),
                kwargs.get('sg_fc_dim', 1024),
                kwargs.get('sg_layers', 2),
                self.d_model, 
                kwargs.get('sg_droprate', 0.2)
            )
            if kwargs.get('norm', False):
                self.sg_norm = nn.LayerNorm(self.d_model)
        if self.enable_mod.get('lp', False):
            rank_zero_info('lp enabled')
            self.lp_encoder = LatticeParametersEncoder(
                kwargs.get('lp_inp', 6), 
                kwargs.get('lp_hidden', 128), 
                self.d_model,
                kwargs.get('lp_batch_norm', True) 
            )
            if kwargs.get('norm', False):
                self.lp_norm = nn.LayerNorm(self.d_model)

        if self.enable_mod.get('wk', False):
            rank_zero_info('wk enabled')
            self.wk_encoder = WyckoffEncoder(
                kwargs.get('use_pretrained_wk', False),
                kwargs.get('wk_pairwise_attn', False),
                kwargs.get('wk_n_tokens', 0),
                self.encoder,
                kwargs.get('wk_pairwise_heads', 2),
                kwargs.get('wk_fc_dim', 1024),
                kwargs.get('wk_pairwise_layers', 2),
                self.d_model,
                kwargs.get('wk_droprate', 0.2),
                tokens['comp']
            )
            if kwargs.get('norm', False):
                self.wk_norm = nn.LayerNorm(self.d_model)
        
        if self.enable_mod.get('geo', False):
            rank_zero_info('geo enabled')
            self.geo_encoder = GeometryEncoder(
                kwargs.get('k', 256),
                kwargs.get('geo_apply_weights', False),
                self.d_model
            )
            if kwargs.get('norm', False):
                self.geo_norm = nn.LayerNorm(self.d_model)
                    
        if residual_nn == 'roost':
            # use the Roost residual network
            self.out_hidden = [1024, 512, 256, 128]
            self.output_nn = ResidualNetwork(self.d_model,
                                             self.out_dims,
                                             self.out_hidden)
        else:
            # use a simpler residual network
            self.out_hidden = [256, 128]
            self.output_nn = ResidualNetwork(self.d_model,
                                             self.out_dims,
                                             self.out_hidden)

        self.n_mods = sum(self.enable_mod.values()) + 1
        rank_zero_info(f"{self.n_mods} encoders enabled")
        if self.n_mods>1:
            self.modalities = nn.Parameter(torch.randn(1, 1, self.d_model))
            if kwargs.get("cls_token", False):
                self.cls_token = nn.Parameter(torch.randn(1, 1, self.d_model))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.d_model,
                nhead=kwargs.get('combined_nheads', 4),
                dim_feedforward=kwargs.get('combined_hidden', 1024),
                dropout=kwargs.get('dropout', 0.1),
                batch_first=True,
            )
            self.transformer_encoder = nn.TransformerEncoder(
                encoder_layer, num_layers=kwargs.get('combined_layers', 3)
            )

    def forward(self,  x_t: Tuple[torch.Tensor], x_lp: torch.Tensor):
        # missing_mask = src==self.tokens['comp']["[MISSING]"]
        (   src,
            frac,
            sg_t,
            wk_e,
            wk_i,
            pdd,
            pdd_e
            ) = x_t
        # print(wk_i, wk_i.shape, frac, frac.shape)
        padding_mask = src == self.tokens['comp']["[PAD]"] # self.tokens['comp']["[PAD]"]

        # src[missing_mask] = self.tokens['comp']["[PAD]"]

        comp_encoding = self.encoder(src, frac)
        if hasattr(self, 'comp_norm'):
            comp_encoding = self.comp_norm(comp_encoding)
        # src, comp_encoding = sort_batched(src, comp_encoding)

        encodings = [comp_encoding]

        if self.enable_mod['sg'] and sg_t is not None:
            sg_encoding = self.sg_encoder(sg_t)
            if hasattr(self, 'sg_norm'):
                sg_encoding = self.sg_norm(sg_encoding.view(sg_encoding.shape[0], 1, -1))
            encodings.append(sg_encoding.view(sg_encoding.shape[0], 1, -1))

        if self.enable_mod['lp'] and x_lp is not None:
            lp_encodings = self.lp_encoder(x_lp)
            if hasattr(self, 'lp_norm'):
                lp_encodings = self.lp_norm(lp_encodings.view(lp_encodings.shape[0], 1, -1))
            encodings.append(lp_encodings.view(lp_encodings.shape[0], 1, -1))

        if self.enable_mod['wk'] and wk_e is not None and wk_i is not None:
            wk_encodings = self.wk_encoder(wk_e, wk_i) # bs, comp_len, n_embed
            if hasattr(self, 'wk_norm'):
                wk_encodings = self.wk_norm(wk_encodings)
            encodings.append(wk_encodings.view(wk_encodings.shape[0], wk_encodings.shape[1], -1))

        if self.enable_mod['geo'] and pdd is not None and pdd_e is not None:
            geo_encodings = self.geo_encoder(pdd, pdd_e)
            if hasattr(self, 'geo_norm'):
                geo_encodings = self.geo_norm(geo_encodings)
            encodings.append(geo_encodings.view(geo_encodings.shape[0], geo_encodings.shape[1], -1))


        # output = self.transfer_nn(output)

        output = torch.cat(encodings, dim=1) if len(encodings) > 1 else encodings[0] # bs, comp_len, 2, d_model
        bs, comp_len = output.shape[0], output.shape[1]
        padding_mask = F.pad(
            padding_mask,
            (0, output.shape[1] - padding_mask.shape[1]),
            mode='constant',
            value=0,
        )

        if self.n_mods>1 and self.apply_attention:
            size = padding_mask.shape[1]
            cls_tokens = None
            if hasattr(self, 'cls_token'):
                cls_tokens = self.cls_token.expand(bs, -1, -1)
                size +=1
            modalities = self.modalities.expand(bs, size, -1)
            if cls_tokens is not None:
                output = torch.cat((cls_tokens, output), dim=1)
            output = output + modalities
            # Prepend it to the original padding mask -> shape becomes (B, num_patches + 1)
            padding_mask = F.pad( padding_mask, (0, output.shape[1] - padding_mask.shape[1]), mode='constant', value=0)
            
            output = self.transformer_encoder(output, src_key_padding_mask=padding_mask)
            if self.use_cls_token:
                output = output[:, 0, :].reshape(bs, self.d_model)
        # average the "element contribution" at the end
        # mask so you only average "elements"
        mask = padding_mask.unsqueeze(-1).repeat(1, 1, self.out_dims)
        output = self.output_nn(output)  # simple linear
        if not self.use_cls_token:
            output = output.masked_fill(mask, 0)
            output = output.sum(dim=1) / (~mask).sum(dim=1)
        output, logits = output.chunk(2, dim=-1)
        probability = torch.ones_like(output)
        probability[:, : logits.shape[-1]] = torch.sigmoid(logits)
        output = output * probability

        return output


# %%
if __name__ == '__main__':
    model = CrabNet()
