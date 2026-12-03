import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenAggregator(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, X):
        """
        X: [B, N, C]
        return: [B, C]
        """
        w = torch.softmax(self.score(X), dim=1)
        out = (w * X).sum(dim=1)
        return out


class TemplateMultiSummary(nn.Module):
    def __init__(self, dim=768, num_summary_tokens=4):
        super().__init__()
        self.num_summary_tokens = num_summary_tokens

        self.global_score = nn.Linear(dim, 1)
        self.summary_queries = nn.Parameter(torch.randn(1, num_summary_tokens, dim))
        self.scale = dim ** -0.5
        self.norm = nn.LayerNorm(dim)

    def forward(self, T):
        """
        T: [B, Nt, C]
        return:
            global_feat: [B, C]
            local_feats: [B, K, C]
        """
        B, Nt, C = T.shape
        Tn = self.norm(T)

        g_score = self.global_score(Tn)
        g_attn = torch.softmax(g_score, dim=1)
        global_feat = (g_attn * Tn).sum(dim=1)

        Q = self.summary_queries.expand(B, -1, -1)
        attn = torch.matmul(Q, Tn.transpose(1, 2)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        local_feats = torch.matmul(attn, Tn)

        return global_feat, local_feats


class HyperNetLite(nn.Module):
    def __init__(self,
                 dim=768,
                 hidden_dim=256,
                 latent_dim=192,
                 num_summary_tokens=4,
                 scale_limit=0.1):
        super().__init__()

        self.scale_limit = scale_limit

        self.template_encoder = TemplateMultiSummary(
            dim=dim,
            num_summary_tokens=num_summary_tokens
        )

        fusion_in_dim = dim * (1 + num_summary_tokens)
        self.fuse = nn.Sequential(
            nn.Linear(fusion_in_dim, latent_dim),
            nn.GELU(),
            nn.LayerNorm(latent_dim)
        )

        self.shared = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU()
        )

        self.gamma1_head = nn.Linear(latent_dim, hidden_dim)
        self.beta1_head  = nn.Linear(latent_dim, hidden_dim)

        self.gamma2_head = nn.Linear(latent_dim, hidden_dim)
        self.beta2_head  = nn.Linear(latent_dim, hidden_dim)

    def forward(self, T):
        """
        T: [B, Nt, 768]
        """
        global_feat, local_feats = self.template_encoder(T)

        local_flat = local_feats.flatten(1)
        z = torch.cat([global_feat, local_flat], dim=-1)
        z = self.fuse(z)
        z = self.shared(z)

        gamma1 = self.scale_limit * torch.tanh(self.gamma1_head(z))
        beta1  = self.scale_limit * torch.tanh(self.beta1_head(z))

        gamma2 = self.scale_limit * torch.tanh(self.gamma2_head(z))
        beta2  = self.scale_limit * torch.tanh(self.beta2_head(z))

        gamma = [gamma1, gamma2]
        beta  = [beta1, beta2]

        return gamma, beta


class ModalityQualityEstimator(nn.Module):
    def __init__(self, dim=768, hidden_dim=128):
        super().__init__()

        self.template_pool = TokenAggregator(dim)
        self.rgb_pool = TokenAggregator(dim)
        self.tir_pool = TokenAggregator(dim)

        self.template_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU()
        )

        self.rgb_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU()
        )

        self.tir_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU()
        )

        fusion_dim = dim * 4 + 1

        self.rgb_head = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )

        self.tir_head = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )

    def build_quality_feature(self, S_global, T_global):
        diff = torch.abs(S_global - T_global)
        prod = S_global * T_global
        cos_sim = F.cosine_similarity(S_global, T_global, dim=-1, eps=1e-6).unsqueeze(-1)
        feat = torch.cat([S_global, T_global, diff, prod, cos_sim], dim=-1)
        return feat

    def forward(self, F_rgb, F_t, T):
        """
        F_rgb: [B,N,C]
        F_t  : [B,N,C]
        T    : [B,Nt,C]
        """
        T_global   = self.template_proj(self.template_pool(T))
        R_global   = self.rgb_proj(self.rgb_pool(F_rgb))
        TIR_global = self.tir_proj(self.tir_pool(F_t))

        rgb_feat = self.build_quality_feature(R_global, T_global)
        tir_feat = self.build_quality_feature(TIR_global, T_global)

        Q = torch.sigmoid(torch.cat([self.rgb_head(rgb_feat),self.tir_head(tir_feat)], dim=-1))
        q_r, q_t = Q[:, 0], Q[:, 1]
        return q_r, q_t


class Fusion_Module(nn.Module):
    def __init__(self,
                 search_dim=768,
                 proj_dim=64,
                 target_dim=8,
                 hidden_dim=256):
        super().__init__()

        self.rgb_proj = nn.Linear(search_dim, proj_dim)
        self.t_proj   = nn.Linear(search_dim, proj_dim)
        self.target_proj = nn.Linear(search_dim, target_dim)

        in_dim = proj_dim * 2 + target_dim

        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 2)

        self.act = nn.GELU()
        self.template_pool = TokenAggregator(search_dim)


    def build_target_token(self, T, N):
        target = self.template_pool(T)
        target = self.target_proj(target)
        target = target.unsqueeze(1).repeat(1, N, 1)
        return target

    def forward(self, F_rgb, F_t, T, gamma, beta):
        """
        F_rgb: [B,N,C]
        F_t  : [B,N,C]
        T    : [B,Nt,C]
        gamma = [gamma1, gamma2]
        beta  = [beta1, beta2]
        """
        B, N, _ = F_rgb.shape

        Frgb = self.rgb_proj(F_rgb)
        Ft   = self.t_proj(F_t)
        target_token = self.build_target_token(T, N)

        X = torch.cat([Frgb, Ft, target_token], dim=-1)


        h = self.fc1(X)
        h = h * (1 + gamma[0].unsqueeze(1)) + beta[0].unsqueeze(1)
        h = self.act(h)

        h = self.fc2(h)
        h = h * (1 + gamma[1].unsqueeze(1)) + beta[1].unsqueeze(1)
        h = self.act(h)

        local_logits = self.fc3(h)

        w_local = torch.sigmoid(local_logits)
        w_r_local = w_local[:, :, 0]
        w_t_local = w_local[:, :, 1]


        w_r = w_r_local
        w_t = w_t_local

      
        S_f =  w_r.unsqueeze(-1) * F_rgb + w_t.unsqueeze(-1) * F_t 
        S_f = S_f

        W = torch.stack([w_r, w_t], dim=-1)

        return W, S_f, w_r, w_t
