import math
import torch.nn.functional as F
import torch
import torch.nn as nn
from timm.models.layers import Mlp, DropPath, trunc_normal_, lecun_normal_

from lib.models.layers.attn import Attention
from lib.models.layers.HyperNet_Fuison import Fusion_Module,HyperNetLite




class TemplateAggregator(nn.Module):

    def __init__(self):
        super().__init__()
        self.score = nn.Linear(768, 1)

    def forward(self, T):

        w = self.score(T)
        w = torch.softmax(w, dim=1)

        T_agg = (w * T).sum(dim=1)

        return T_agg


class HyperNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(768, 512),
            nn.GELU(),
            nn.Linear(512, 1028)
        )

        self.Aggregator = TemplateAggregator()

    def forward(self, T):
        
        T_agg = self.Aggregator(T)

        theta = self.net(T_agg)

        gamma1 = theta[:, 0:256]
        beta1 = theta[:, 256:512]

        gamma2 = theta[:, 512:768]
        beta2 = theta[:, 768:1024]

        gamma3 = theta[:, 1024:1026]
        beta3 = theta[:, 1026:1028]

        gamma = [gamma1, gamma2, gamma3]
        beta = [beta1, beta2, beta3]

        return gamma, beta


class INRModule(nn.Module):

    def __init__(self,
                 search_dim=768,
                 proj_dim=64,
                 target_dim=8,
                 hidden_dim=256,
                 num_freqs=8,
                 modal_normalization=True):
        """
        初始化INRModule
        
        Args:
            modal_normalization: 是否使用模态级归一化
                True: RGB权重之和为1，TIR权重之和为1 (使用Min-Max归一化)
                False: 每个位置RGB+TIR=1 (原版本，使用Softmax)
        """
        super().__init__()

        self.num_freqs = num_freqs
        self.modal_normalization = modal_normalization

        self.rgb_proj = nn.Linear(search_dim, proj_dim)
        self.t_proj = nn.Linear(search_dim, proj_dim)

        self.target_proj = nn.Linear(search_dim, target_dim)

        coord_dim = 2 + 2 * 2 * num_freqs

        in_dim = proj_dim * 2 + target_dim + coord_dim

        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        self.fc3 = nn.Linear(hidden_dim, 2)

        self.act = nn.GELU()
        self.Aggregator = TemplateAggregator()

    def build_target_token(self, T, N):

        target = self.Aggregator(T)
        target = self.target_proj(target)

        target = target.unsqueeze(1).repeat(1, N, 1)

        return target

    def build_coords(self, N, device):

        H = W = int(math.sqrt(N))

        y = torch.linspace(-1, 1, H, device=device)
        x = torch.linspace(-1, 1, W, device=device)

        yy, xx = torch.meshgrid(y, x, indexing="ij")

        coords = torch.stack([xx, yy], dim=-1)
        coords = coords.reshape(-1, 2)

        return coords

    def fourier_encode(self, coords):

        out = [coords]

        for i in range(self.num_freqs):

            freq = 2 ** i
            out.append(torch.sin(freq * coords))
            out.append(torch.cos(freq * coords))

        return torch.cat(out, dim=-1)

    def forward(self, F_rgb, F_t, T, gamma, beta):

        B, N, _ = F_rgb.shape

        Frgb = self.rgb_proj(F_rgb)
        Ft = self.t_proj(F_t)

        target_token = self.build_target_token(T, N)


        X = torch.cat([Frgb, Ft, target_token], dim=-1)

        h = self.fc1(X)
        h = h * (1 + gamma[0].unsqueeze(1)) + beta[0].unsqueeze(1)
        h = self.act(h)

        h = self.fc2(h)
        h = h * (1 + gamma[1].unsqueeze(1)) + beta[1].unsqueeze(1)
        h = self.act(h)

        h = self.fc3(h)
        h = h * (1 + gamma[2].unsqueeze(1)) + beta[2].unsqueeze(1)

        if self.modal_normalization:
            h_reshaped = h.transpose(1, 2)
            
            min_vals = h_reshaped.min(dim=-1, keepdim=True)[0]
            max_vals = h_reshaped.max(dim=-1, keepdim=True)[0]
            range_vals = max_vals - min_vals
            
            range_vals = torch.clamp(range_vals, min=1e-8)
            
            W_reshaped = (h_reshaped - min_vals) / range_vals
            
            W_reshaped_sum = W_reshaped.sum(dim=-1, keepdim=True)
            W_reshaped_sum = torch.clamp(W_reshaped_sum, min=1e-8)
            W_reshaped = W_reshaped / W_reshaped_sum
            
            W = W_reshaped.transpose(1, 2)
        else:
            W = torch.softmax(h, dim=-1)

        w_r, w_t = W[:, :, 0], W[:, :, 1]
        S_f = w_r.unsqueeze(-1) * F_rgb + w_t.unsqueeze(-1) * F_t

        return W, S_f, w_r, w_t




def candidate_elimination(attn: torch.Tensor, tokens: torch.Tensor, lens_t: int, keep_ratio: float, global_index: torch.Tensor, box_mask_z: torch.Tensor):
    """
    Eliminate potential background candidates for computation reduction and noise cancellation.
    Args:
        attn (torch.Tensor): [B, num_heads, L_t + L_s, L_t + L_s], attention weights
        tokens (torch.Tensor):  [B, L_t + L_s, C], template and search region tokens
        lens_t (int): length of template
        keep_ratio (float): keep ratio of search region tokens (candidates)
        global_index (torch.Tensor): global index of search region tokens
        box_mask_z (torch.Tensor): template mask used to accumulate attention weights

    Returns:
        tokens_new (torch.Tensor): tokens after candidate elimination
        keep_index (torch.Tensor): indices of kept search region tokens
        removed_index (torch.Tensor): indices of removed search region tokens
    """
    lens_s = attn.shape[-1] - lens_t    
    bs, hn, _, _ = attn.shape

    lens_keep = math.ceil(keep_ratio * lens_s)
    if lens_keep == lens_s:
        return tokens, global_index, None

    attn_t = attn[:, :, :lens_t, lens_t:]

    


    if box_mask_z is not None:
        box_mask_z = box_mask_z.unsqueeze(1).unsqueeze(-1).expand(-1, attn_t.shape[1], -1, attn_t.shape[-1])
        attn_t = attn_t[box_mask_z]
        attn_t = attn_t.view(bs, hn, -1, lens_s)
        attn_t = attn_t.mean(dim=2).mean(dim=1)

    else:
        attn_t = attn_t.mean(dim=2).mean(dim=1)

    sorted_attn, indices = torch.sort(attn_t, dim=1, descending=True)



    topk_attn, topk_idx = sorted_attn[:, :lens_keep], indices[:, :lens_keep]
    non_topk_attn, non_topk_idx = sorted_attn[:, lens_keep:], indices[:, lens_keep:]
    
    keep_index = global_index.gather(dim=1, index=topk_idx)
    
    removed_index = global_index.gather(dim=1, index=non_topk_idx)
    

    tokens_t = tokens[:, :lens_t]
    tokens_s = tokens[:, lens_t:]

    B, L, C = tokens_s.shape

    attentive_tokens = tokens_s.gather(dim=1, index=topk_idx.unsqueeze(-1).expand(B, -1, C))

    
    tokens_new = torch.cat([tokens_t, attentive_tokens], dim=1)


    return tokens_new, keep_index, removed_index


class CEABlock(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, keep_ratio_search=1.0,):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.keep_ratio_search = keep_ratio_search  

    def forward(self, x, xi, global_index_template, global_index_templatei, global_index_search, global_index_searchi, mask=None, ce_template_mask=None, keep_ratio_search=None,dynamic_template=None,Test=None):
  
        x_attn, attn = self.attn(self.norm1(x), mask, True)   
        x = x + self.drop_path(x_attn)

        xi_attn, i_attn = self.attn(self.norm1(xi), mask,True)
        xi = xi + self.drop_path(xi_attn)
                     
        lens_t = global_index_template.shape[1]

        removed_index_search = None
        removed_index_searchi = None
        if self.keep_ratio_search < 1 and (keep_ratio_search is None or keep_ratio_search < 1):
            keep_ratio_search = self.keep_ratio_search if keep_ratio_search is None else keep_ratio_search
            x, global_index_search, removed_index_search = candidate_elimination(attn, x, lens_t, keep_ratio_search, global_index_search, ce_template_mask)
            xi, global_index_searchi, removed_index_searchi = candidate_elimination(i_attn, xi, lens_t, keep_ratio_search, global_index_searchi, ce_template_mask)

        xori = x
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        xi = xi + self.drop_path(self.mlp(self.norm2(xi)))

        return x, global_index_template, global_index_search, removed_index_search, attn, xi,global_index_templatei, global_index_searchi, removed_index_searchi, i_attn



class CEABlock_INR_Fusion(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, keep_ratio_search=1.0,):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.keep_ratio_search = keep_ratio_search  
        
        self.adap_linear1 = nn.Linear(dim*2, dim)
        self.adap_hyper1 = HyperNetLite()
        self.adap_fusion_module1 = Fusion_Module()

        self.adap_linear2 = nn.Linear(dim*2, dim)
        self.adap_hyper2 = HyperNetLite()
        self.adap_fusion_module2 = Fusion_Module()

    def forward(self, x, xi, global_index_template, global_index_templatei, global_index_search, global_index_searchi, mask=None, ce_template_mask=None, keep_ratio_search=None,dynamic_template=None,Test=None):
  
        template_tokens = 2 * global_index_template.shape[1]
        T, Ti = x[:, :template_tokens], xi[:, :template_tokens]
        S, Si = x[:, template_tokens:], xi[:, template_tokens:]
        T_f = self.adap_linear1(torch.cat([T,Ti],dim=-1))
        gamma, beta = self.adap_hyper1(T_f)

        W, S_f,w_r,w_t= self.adap_fusion_module1(self.norm1(S),self.norm1(Si),self.norm1(T_f), gamma, beta)

        x_f = torch.cat([T_f, S_f], dim=1)

        x_attn, attn = self.attn(self.norm1(x), mask, True)   
        x = x + self.drop_path(x_attn) + self.drop_path((x_f))

        xi_attn, i_attn = self.attn(self.norm1(xi), mask,True)
        xi = xi + self.drop_path(xi_attn) + self.drop_path((x_f))
                     
        lens_t = global_index_template.shape[1]

        removed_index_search = None
        removed_index_searchi = None
        if self.keep_ratio_search < 1 and (keep_ratio_search is None or keep_ratio_search < 1):
            keep_ratio_search = self.keep_ratio_search if keep_ratio_search is None else keep_ratio_search
            x, global_index_search, removed_index_search = candidate_elimination(attn, x, lens_t, keep_ratio_search, global_index_search, ce_template_mask)
            xi, global_index_searchi, removed_index_searchi = candidate_elimination(i_attn, xi, lens_t, keep_ratio_search, global_index_searchi, ce_template_mask)

 
        T, Ti = x[:, :template_tokens], xi[:, :template_tokens]
        S, Si = x[:, template_tokens:], xi[:, template_tokens:]
        T_f = self.adap_linear2(torch.cat([T,Ti],dim=-1))
        gamma, beta = self.adap_hyper2(T_f)

        W, S_f,w_r,w_t= self.adap_fusion_module2(self.norm2(S),self.norm2(Si),self.norm2(T_f), gamma, beta)

        x_f = torch.cat([T_f, S_f], dim=1)

        x = x + self.drop_path(self.mlp(self.norm2(x))) + self.drop_path((x_f))

        xi = xi + self.drop_path(self.mlp(self.norm2(xi)))+ self.drop_path((x_f))

        return x, global_index_template, global_index_search, removed_index_search, attn, xi,global_index_templatei, global_index_searchi, removed_index_searchi, i_attn,w_r,w_t



class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, mask=None):
        x = x + self.drop_path(self.attn(self.norm1(x), mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x
    
