import torch
import torch.nn as nn
import torch.nn.functional as F


class TemplateMultiSummary(nn.Module):
    def __init__(self, dim=768, num_local_tokens=63):
        super().__init__()
        self.num_local_tokens = num_local_tokens
        self.norm = nn.LayerNorm(dim)

        self.global_score = nn.Linear(dim, 1)
        self.local_queries = nn.Parameter(torch.randn(1, num_local_tokens, dim))
        self.scale = dim ** -0.5

        self.out_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.LayerNorm(dim)
        )

    def forward(self, t):
        """
        t: [B, Nt, C]
        return:
            g: [B, C]
            local: [B, K, C]
        """
        b, nt, c = t.shape
        tn = self.norm(t)

        g_score = self.global_score(tn)
        g_attn = torch.softmax(g_score, dim=1)
        g = (g_attn * tn).sum(dim=1)
        g = self.out_proj(g)

        q = self.local_queries.expand(b, -1, -1)
        attn = torch.matmul(q, tn.transpose(1, 2)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        local = torch.matmul(attn, tn)
        local = self.out_proj(local)

        return g, local


class InitialPromptInitializer(nn.Module):
    def __init__(self, dim=768, num_local_tokens=63):
        super().__init__()
        self.summary = TemplateMultiSummary(dim=dim, num_local_tokens=num_local_tokens)
        self.prompt_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.LayerNorm(dim)
        )

    def forward(self, t0):
        """
        t0: [B, Nt, C]
        return:
            p0: [B, 64, C]
        """
        g0, local0 = self.summary(t0)
        p0 = torch.cat([g0.unsqueeze(1), local0], dim=1)
        p0 = self.prompt_proj(p0)
        return p0


class DualTemplateChannelHyperNet(nn.Module):
    def __init__(
        self,
        dim=768,
        latent_dim=192,
        num_summary_tokens=4,
        scale_limit=0.1
    ):
        super().__init__()

        self.scale_limit = scale_limit
        self.num_summary_tokens = num_summary_tokens

        self.template_encoder = TemplateMultiSummary(
            dim=dim,
            num_local_tokens=num_summary_tokens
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

        self.gamma_head = nn.Linear(latent_dim, dim)
        self.beta_head = nn.Linear(latent_dim, dim)

        self._init_identity_friendly()

    def _init_identity_friendly(self):
        nn.init.zeros_(self.gamma_head.weight)
        nn.init.zeros_(self.gamma_head.bias)
        nn.init.zeros_(self.beta_head.weight)
        nn.init.zeros_(self.beta_head.bias)

    def forward(self, t0, td,t_prev=None):
        """
        t0: [B, N0, C]
        td: [B, Nd, C]

        return:
            gamma: [B, C]
            beta : [B, C]
        """
        if t_prev is not None:
            T = torch.cat([t0, td, t_prev], dim=1)
        else:
            T = torch.cat([t0, td], dim=1)
        global_feat, local_feats = self.template_encoder(T)
        local_flat = local_feats.flatten(1)
        z = torch.cat([global_feat, local_flat], dim=-1)

        z = self.fuse(z)
        z = self.shared(z)

        gamma = self.scale_limit * torch.tanh(self.gamma_head(z))
        beta  = self.scale_limit * torch.tanh(self.beta_head(z))

        return gamma, beta


class ChannelCalibrator(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, gamma, beta):
        """
        x: [B, N, C]
        gamma: [B, C]
        beta : [B, C]
        """
        gamma = gamma[:, None, :]
        beta = beta[:, None, :]
        x_cal = x + gamma * x + beta
        return x_cal


class SingleHeadSelfAttentionPropagator(nn.Module):
    """
    输入:
        x: [B, 64+64+64+256, 768] = [B, 448, 768]
           顺序:
             0:64      -> initial template tokens
             64:128    -> dynamic template tokens
             128:192   -> history prompt tokens
             192:448   -> search region tokens

    输出:
        x_out: [B, 448, 768]
    """
    def __init__(
        self,
        dim=768,
        dropout=0.0,
        source_lengths=(64, 64, 64, 256),
    ):
        super().__init__()

        self.dim = dim
        self.source_lengths = tuple(source_lengths)
        self.num_sources = len(self.source_lengths)
        self.total_len = sum(self.source_lengths)
        self.scale = dim ** -0.5

        self.in_norm = nn.LayerNorm(dim)

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

        self.source_embed = nn.Embedding(self.num_sources, dim)
        nn.init.normal_(self.source_embed.weight, std=0.02)

        source_ids = []
        for idx, length in enumerate(self.source_lengths):
            source_ids.extend([idx] * length)
        source_ids = torch.tensor(source_ids, dtype=torch.long)
        self.register_buffer("source_ids", source_ids, persistent=False)

        boundaries = [0]
        cur = 0
        for length in self.source_lengths:
            cur += length
            boundaries.append(cur)
        self.register_buffer("boundaries", torch.tensor(boundaries, dtype=torch.long), persistent=False)

        self.dropout = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(dim)

    def split_outputs(self, x_out):
        """
        x_out: [B, 448, C]

        return:
            init_tokens   : [B, 64, C]
            dynamic_tokens: [B, 64, C]
            history_prompt: [B, 64, C]
            search_tokens : [B, 256, C]
        """
        b0, b1, b2, b3, b4 = self.boundaries.tolist()
        init_tokens = x_out[:, b0:b1, :]
        dynamic_tokens = x_out[:, b1:b2, :]
        history_prompt = x_out[:, b2:b3, :]
        search_tokens = x_out[:, b3:b4, :]
        return init_tokens, dynamic_tokens, history_prompt, search_tokens

    def forward(self, x, source_lengths=None):
        """
        x: [B, 448, 768]
        return:
            x_out: [B, 448, 768]
        """
        if x.dim() != 3:
            raise ValueError(f"Expected x as [B, L, C], but got {x.shape}")
        source_lengths = self.source_lengths if source_lengths is None else tuple(source_lengths)
        if len(source_lengths) != self.num_sources or x.size(1) != sum(source_lengths):
            raise ValueError(
                f"Invalid source lengths {source_lengths} for sequence length {x.size(1)}"
            )
        if x.size(2) != self.dim:
            raise ValueError(
                f"Expected feature dim = {self.dim}, but got {x.size(2)}"
            )

        source_ids = self.source_ids
        if source_lengths != self.source_lengths:
            source_ids = torch.arange(self.num_sources, device=x.device).repeat_interleave(
                torch.as_tensor(source_lengths, device=x.device)
            )
        src_emb = self.source_embed(source_ids).unsqueeze(0)
        x = x + src_emb

        x_res = x
        x = self.in_norm(x)

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        attn = torch.matmul(q, k.transpose(1, 2)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        y = torch.matmul(attn, v)
        y = self.out_proj(y)
        y = self.dropout(y)

        x_out = self.out_norm(x_res + y)
        return x_out,attn


class SpatioTemporalPromptBranch(nn.Module):
    def __init__(
        self,
        dim=768,
        prompt_local_tokens=63,
        latent_dim=256,
        scale_limit=0.1,
        dropout=0.0,
        template_tokens=64,
        search_tokens=256,
    ):
        super().__init__()

        self.hypernet = DualTemplateChannelHyperNet(
            dim=dim,
            latent_dim=latent_dim,
            scale_limit=scale_limit
        )

        self.init_tokenizer = InitialPromptInitializer(
            dim=dim,
            num_local_tokens=prompt_local_tokens
        )

        self.calibrator = ChannelCalibrator(dim=dim)

        self.propagator = SingleHeadSelfAttentionPropagator(
            dim=dim,
            dropout=dropout,
            source_lengths=(template_tokens, template_tokens, 1 + prompt_local_tokens, search_tokens)
        )

    @torch.no_grad()
    def init_state(self, t0):
        """
        t0: [B, Nt, C]
        return:
            state = {
                "history_prompt": [B, 64, C]
            }
        """
        init_prompt = self.init_tokenizer(t0)
        return {"history_prompt": init_prompt}

    def forward(self, t0, td_prev, search_tokens, state=None,d_templates=None,detach_state=False):
        """
        Inputs:
            t0           : [B, 64, C]
            td_prev      : [B, 64, C]
            search_tokens: [B, 256, C]
            state        : {"history_prompt": [B, 64, C]} or None
            detach_state : bool

        Returns:
            search_tokens_for_head: [B, 256, C]
            new_state: {
                "history_prompt": [B, 64, C]
            }
        """
        if state is None:
            state = self.init_state(t0)

        init_prompt = t0
        dynamic_prompt = td_prev
        history_prompt = state["history_prompt"]
        search_prompt = search_tokens

        gamma, beta = self.hypernet(t0, td_prev)
        history_prompt = self.calibrator(history_prompt, gamma, beta)

        t_num = init_prompt.size(1)
        d_num = dynamic_prompt.size(1)
        h_num = history_prompt.size(1)
        s_num = search_prompt.size(1)

        bundle = torch.cat(
            [init_prompt, dynamic_prompt, history_prompt, search_prompt],
            dim=1
        )

        bundle_out, attn = self.propagator(bundle, (t_num, d_num, h_num, s_num))

        new_history_prompt = bundle_out[:, t_num + d_num : t_num + d_num + h_num, :]
        search_tokens_out = bundle_out[:, t_num + d_num + h_num : t_num + d_num + h_num + s_num, :]

        if detach_state:
            new_history_prompt = new_history_prompt.detach()

        new_state = {
            "history_prompt": new_history_prompt
        }

        return search_tokens_out, new_state,attn
