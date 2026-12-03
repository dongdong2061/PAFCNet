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
        Args:
            t: [B, Nt, C]

        Returns:
            g:     [B, C]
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
        self.num_local_tokens = num_local_tokens
        self.prompt_len = 1 + num_local_tokens

        self.summary = TemplateMultiSummary(
            dim=dim,
            num_local_tokens=num_local_tokens
        )

        self.prompt_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.LayerNorm(dim)
        )

    def forward(self, t0):
        """
        Args:
            t0: [B, Nt, C]

        Returns:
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

    def forward(self, t0, td, t_prev=None):
        """
        Args:
            t0:     [B, N0, C]
            td:     [B, Nd, C]
            t_prev: [B, Np, C] or None

        Returns:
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
        beta = self.scale_limit * torch.tanh(self.beta_head(z))

        return gamma, beta


class ChannelCalibrator(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, gamma, beta):
        """
        Args:
            x:     [B, N, C]
            gamma: [B, C]
            beta : [B, C]

        Returns:
            x_cal: [B, N, C]
        """
        gamma = gamma[:, None, :]
        beta = beta[:, None, :]

        x_cal = x + gamma * x + beta
        return x_cal


class SingleHeadSelfAttentionPropagator(nn.Module):
    """
    单头自注意力传播器

    输入:
        x: [B, 448, C]

    token 顺序:
        0:64      -> initial template tokens
        64:128    -> dynamic template tokens
        128:192   -> history prompt tokens
        192:448   -> search region tokens

    输出:
        x_out: [B, 448, C]

    注意力图:
        attn: [B, 1, 448, 448]
    """
    def __init__(
        self,
        dim=768,
        dropout=0.0,
        source_lengths=(64, 64, 64, 256),
    ):
        super().__init__()

        self.dim = dim
        self.num_heads = 1
        self.head_dim = dim
        self.scale = dim ** -0.5

        self.source_lengths = tuple(source_lengths)
        self.num_sources = len(self.source_lengths)
        self.total_len = sum(self.source_lengths)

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

        self.register_buffer(
            "boundaries",
            torch.tensor(boundaries, dtype=torch.long),
            persistent=False
        )

        self.dropout = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(dim)

    def split_outputs(self, x_out):
        """
        Args:
            x_out: [B, 448, C]

        Returns:
            init_tokens:    [B, 64, C]
            dynamic_tokens: [B, 64, C]
            history_prompt: [B, 64, C]
            search_tokens:  [B, 256, C]
        """
        b0, b1, b2, b3, b4 = self.boundaries.tolist()

        init_tokens = x_out[:, b0:b1, :]
        dynamic_tokens = x_out[:, b1:b2, :]
        history_prompt = x_out[:, b2:b3, :]
        search_tokens = x_out[:, b3:b4, :]

        return init_tokens, dynamic_tokens, history_prompt, search_tokens

    def forward(self, x, return_attn=False):
        """
        Args:
            x: [B, 448, C]
            return_attn: 是否返回单头注意力图

        Returns:
            if return_attn:
                x_out: [B, 448, C]
                attn : [B, 1, 448, 448]
            else:
                x_out: [B, 448, C]
        """
        if x.dim() != 3:
            raise ValueError(f"Expected x as [B, L, C], but got {x.shape}")

        if x.size(1) != self.total_len:
            raise ValueError(
                f"Expected sequence length = {self.total_len}, "
                f"but got {x.size(1)}"
            )

        if x.size(2) != self.dim:
            raise ValueError(
                f"Expected feature dim = {self.dim}, "
                f"but got {x.size(2)}"
            )

        src_emb = self.source_embed(self.source_ids).unsqueeze(0)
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

        if return_attn:
            return x_out, attn.unsqueeze(1)

        return x_out


class PostAggregationReliabilityDecoder(nn.Module):
    """
    聚合后可靠性解码器

    Q:
        st_tokens     : [B, 64, C]

    K,V:
        search_tokens : [B, 256, C]

    输出:
        decoded_tokens: [B, 64, C]
        attn          : [B, 1, 64, 256]
    """
    def __init__(
        self,
        dim=768,
        dropout=0.0,
        ffn_ratio=2.0,
        use_query_residual=False
    ):
        super().__init__()

        self.dim = dim
        self.num_heads = 1
        self.head_dim = dim
        self.scale = dim ** -0.5
        self.use_query_residual = use_query_residual

        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

        self.dropout = nn.Dropout(dropout)

        hidden_dim = int(dim * ffn_ratio)

        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

        self.out_norm = nn.LayerNorm(dim)

    def forward(self, st_tokens, search_tokens):
        """
        Args:
            st_tokens:     [B, 64, C]
            search_tokens: [B, 256, C]

        Returns:
            decoded_tokens: [B, 64, C]
            attn:           [B, 1, 64, 256]
        """
        if st_tokens.dim() != 3 or search_tokens.dim() != 3:
            raise ValueError(
                f"Expected st_tokens/search_tokens as [B, N, C], "
                f"but got {st_tokens.shape} and {search_tokens.shape}"
            )

        if st_tokens.size(-1) != self.dim or search_tokens.size(-1) != self.dim:
            raise ValueError(
                f"Feature dim mismatch: expected {self.dim}, "
                f"but got {st_tokens.size(-1)} and {search_tokens.size(-1)}"
            )

        q_input = self.q_norm(st_tokens)
        kv_input = self.kv_norm(search_tokens)

        q = self.q_proj(q_input)
        k = self.k_proj(kv_input)
        v = self.v_proj(kv_input)

        attn = torch.matmul(q, k.transpose(1, 2)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        y = torch.matmul(attn, v)
        y = self.out_proj(y)
        y = self.dropout(y)

        if self.use_query_residual:
            y = y + st_tokens

        y = y + self.ffn(self.ffn_norm(y))
        y = self.out_norm(y)

        return y, attn.unsqueeze(1)


class TemplateConsistencyReliability(nn.Module):
    def __init__(
        self,
        dim=768,
        eps=1e-6,
        gate_mode="sigmoid",
        gate_center=0.2,
        gate_temperature=0.2,
        min_gate=0.0,
        max_gate=1.0
    ):
        super().__init__()

        self.eps = eps
        self.gate_mode = gate_mode
        self.gate_center = gate_center
        self.gate_temperature = gate_temperature
        self.min_gate = min_gate
        self.max_gate = max_gate

        self.dec_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.ref_norm = nn.LayerNorm(dim, elementwise_affine=False)

    def _cos_to_gate(self, cos_value):
        """
        Args:
            cos_value: cosine similarity, range roughly [-1, 1]

        Returns:
            gate: [0, 1] or [min_gate, max_gate]
        """
        if self.gate_mode == "linear":
            gate = (cos_value + 1.0) * 0.5

        elif self.gate_mode == "sigmoid":
            temp = max(self.gate_temperature, self.eps)
            gate = torch.sigmoid((cos_value - self.gate_center) / temp)

        else:
            raise ValueError(f"Unsupported gate_mode: {self.gate_mode}")

        gate = gate.clamp(0.0, 1.0)

        if self.min_gate > 0.0 or self.max_gate < 1.0:
            gate = self.min_gate + (self.max_gate - self.min_gate) * gate

        return gate

    def forward(self, decoded_tokens, template_tokens, visibility_weight=None):
        """
        Args:
            decoded_tokens:    [B, 64, C]
            template_tokens:   [B, 64, C]
            visibility_weight: None or [B]

        Returns:
            reliability_score: [B]
            token_cos:         [B, 64]
            token_gate:        [B, 64, 1]
            seq_gate:          [B, 1, 1]
            reliability_loss:  scalar
        """
        if decoded_tokens.shape != template_tokens.shape:
            raise ValueError(
                f"decoded_tokens and template_tokens should have the same shape, "
                f"but got {decoded_tokens.shape} and {template_tokens.shape}"
            )

        decoded = self.dec_norm(decoded_tokens)
        target = self.ref_norm(template_tokens)

        decoded = F.normalize(decoded, dim=-1, eps=self.eps)
        target = F.normalize(target, dim=-1, eps=self.eps)

        token_cos = (decoded * target).sum(dim=-1)
        seq_cos = token_cos.mean(dim=1)

        token_gate = self._cos_to_gate(token_cos).unsqueeze(-1)
        reliability_score = self._cos_to_gate(seq_cos)
        seq_gate = reliability_score.view(-1, 1, 1)

        loss_per_sample = 1.0 - seq_cos

        if visibility_weight is not None:
            weight = visibility_weight.view(-1).to(loss_per_sample.dtype)
            reliability_loss = (loss_per_sample * weight).sum() / (
                weight.sum() + self.eps
            )
        else:
            reliability_loss = loss_per_sample.mean()

        return reliability_score, token_cos, token_gate, seq_gate, reliability_loss


class SpatioTemporalPromptBranch(nn.Module):
    def __init__(
        self,
        dim=768,
        prompt_local_tokens=63,
        latent_dim=256,
        scale_limit=0.1,
        dropout=0.0,

        decoder_use_query_residual=False,

        gate_mode="sigmoid",
        gate_center=0.2,
        gate_temperature=0.2,
        min_gate=0.0,
        max_gate=1.0,

        use_history_template_fusion=True,
        use_search_residual_fusion=True,

        detach_reliability_for_fusion=True,
    ):
        super().__init__()

        self.dim = dim
        self.prompt_local_tokens = prompt_local_tokens
        self.prompt_len = 1 + prompt_local_tokens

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
            source_lengths=(self.prompt_len, self.prompt_len, self.prompt_len, 256)
        )

        self.reliability_decoder = PostAggregationReliabilityDecoder(
            dim=dim,
            dropout=dropout,
            use_query_residual=decoder_use_query_residual
        )

        self.reliability_estimator = TemplateConsistencyReliability(
            dim=dim,
            gate_mode=gate_mode,
            gate_center=gate_center,
            gate_temperature=gate_temperature,
            min_gate=min_gate,
            max_gate=max_gate
        )

        self.use_history_template_fusion = use_history_template_fusion
        self.use_search_residual_fusion = use_search_residual_fusion
        self.detach_reliability_for_fusion = detach_reliability_for_fusion

    def _ensure_prompt_tokens(self, x):
        """
        如果输入已经是 [B, 64, C]，则直接作为 prompt 使用；
        如果输入不是 64 个 token，则通过 InitialPromptInitializer 压缩为 [B, 64, C]。

        Args:
            x: [B, N, C]

        Returns:
            prompt: [B, 64, C]
        """
        if x.dim() != 3:
            raise ValueError(f"Expected x as [B, N, C], but got {x.shape}")

        if x.size(-1) != self.dim:
            raise ValueError(
                f"Expected feature dim = {self.dim}, but got {x.size(-1)}"
            )

        if x.size(1) == self.prompt_len:
            return x

        return self.init_tokenizer(x)

    @torch.no_grad()
    def init_state(self, t0):
        init_prompt = self._ensure_prompt_tokens(t0)

        return {
            "history_prompt": init_prompt
        }

    def forward(
        self,
        t0,
        td_prev,
        search_tokens,
        state=None,
        d_templates=None,
        detach_state=False,
        visibility_weight=None,
        return_aux=True,
        return_self_attn=False
    ):
        """
        Args:
            t0:
                [B, 64, C] or [B, Nt, C]

            td_prev:
                [B, 64, C] or [B, Nd, C]

            search_tokens:
                [B, 256, C]

            state:
                None or {"history_prompt": [B, 64, C]}

            d_templates:
                保留接口，当前版本不使用。

            detach_state:
                是否截断 new_history_prompt 的梯度。

            visibility_weight:
                None or [B]

            return_aux:
                是否返回辅助信息。

            return_self_attn:
                是否在 aux 中返回自注意力图。

        Returns:
            if return_aux:
                search_tokens_out: [B, 256, C]
                new_state:
                    {
                        "history_prompt": [B, 64, C]
                    }
                aux:
                    {
                        "reliability_score": [B],
                        "token_cos": [B, 64],
                        "token_gate": [B, 64, 1],
                        "seq_gate": [B, 1, 1],
                        "reliability_loss": scalar,
                        "decoded_target_tokens": [B, 64, C],
                        "decoder_attn": [B, 1, 64, 256],
                        "self_attn": [B, 1, 448, 448]  # if return_self_attn=True
                    }

            else:
                search_tokens_out, new_state
        """
        if search_tokens.dim() != 3:
            raise ValueError(
                f"Expected search_tokens as [B, 256, C], but got {search_tokens.shape}"
            )

        if search_tokens.size(-1) != self.dim:
            raise ValueError(
                f"Expected search token dim = {self.dim}, "
                f"but got {search_tokens.size(-1)}"
            )

        if search_tokens.size(1) != 256:
            raise ValueError(
                f"Expected search token length = 256, "
                f"but got {search_tokens.size(1)}"
            )

        init_prompt = self._ensure_prompt_tokens(t0)
        dynamic_prompt = self._ensure_prompt_tokens(td_prev)
        pre_search_tokens = search_tokens

        if state is None:
            state = {
                "history_prompt": init_prompt
            }

        history_prompt = state["history_prompt"]

        if history_prompt.shape != init_prompt.shape:
            raise ValueError(
                f"history_prompt should have shape {init_prompt.shape}, "
                f"but got {history_prompt.shape}"
            )

        gamma, beta = self.hypernet(init_prompt, dynamic_prompt)

        calibrated_history_prompt = self.calibrator(
            history_prompt,
            gamma,
            beta
        )

        bundle = torch.cat(
            [
                init_prompt,
                dynamic_prompt,
                calibrated_history_prompt,
                pre_search_tokens
            ],
            dim=1
        )

        if return_self_attn:
            bundle_out, self_attn = self.propagator(
                bundle,
                return_attn=True
            )
        else:
            bundle_out = self.propagator(
                bundle,
                return_attn=False
            )
            self_attn = None

        (
            post_init_prompt,
            post_dynamic_prompt,
            post_history_prompt,
            post_search_tokens
        ) = self.propagator.split_outputs(bundle_out)

        decoded_target_tokens, decoder_attn = self.reliability_decoder(
            st_tokens=post_history_prompt,
            search_tokens=post_search_tokens
        )

        (
            reliability_score,
            token_cos,
            token_gate,
            seq_gate,
            reliability_loss
        ) = self.reliability_estimator(
            decoded_tokens=decoded_target_tokens,
            template_tokens=init_prompt,
            visibility_weight=visibility_weight
        )

        if self.detach_reliability_for_fusion:
            token_gate_for_fusion = token_gate.detach()
            seq_gate_for_fusion = seq_gate.detach()
        else:
            token_gate_for_fusion = token_gate
            seq_gate_for_fusion = seq_gate

        if self.use_history_template_fusion:
            new_history_prompt = (
                token_gate_for_fusion * post_history_prompt
                + (1.0 - token_gate_for_fusion) * init_prompt
            )
        else:
            new_history_prompt = post_history_prompt

        if self.use_search_residual_fusion:
            search_tokens_out = (
                seq_gate_for_fusion * post_search_tokens
                + (1.0 - seq_gate_for_fusion) * pre_search_tokens
            )
        else:
            search_tokens_out = post_search_tokens

        if detach_state:
            new_history_prompt = new_history_prompt.detach()

        new_state = {
            "history_prompt": new_history_prompt
        }

        if return_aux:
            aux = {
                "reliability_score": reliability_score,
                "token_cos": token_cos,
                "token_gate": token_gate,
                "seq_gate": seq_gate,
                "reliability_loss": reliability_loss,

                "decoded_target_tokens": decoded_target_tokens,
                "decoder_attn": decoder_attn,

                "init_prompt": init_prompt,
                "dynamic_prompt": dynamic_prompt,
                "calibrated_history_prompt": calibrated_history_prompt,
                "pre_search_tokens": pre_search_tokens,

                "post_init_prompt": post_init_prompt,
                "post_dynamic_prompt": post_dynamic_prompt,
                "post_history_prompt": post_history_prompt,
                "post_search_tokens": post_search_tokens,

                "new_history_prompt": new_history_prompt,
                "search_tokens_out": search_tokens_out
            }

            if return_self_attn:
                aux["self_attn"] = self_attn
            loss = aux["reliability_loss"]
            return search_tokens_out, new_state, loss

        return search_tokens_out, new_state
