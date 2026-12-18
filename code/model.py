import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from mamba2 import Mamba2, Mamba2Config
from run import device


def attention_score(query, key, value, mask, gamma):
    # batch head seq seq
    scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(query.shape[-1])

    seq = scores.shape[-1]
    x1 = torch.arange(seq).float().unsqueeze(-1).to(query.device)
    x2 = x1.transpose(0, 1).contiguous()

    with torch.no_grad():
        scores_ = scores.masked_fill(mask, -1e9)
        scores_ = torch.softmax(scores_, dim=-1)

        distcum_scores = torch.cumsum(scores_, dim=-1)
        disttotal_scores = torch.sum(scores_, dim=-1, keepdim=True)
        position_effect = torch.abs(x1 - x2)[None, None, :, :]  # 1 1 seq seq
        dist_scores = torch.clamp(
            (disttotal_scores - distcum_scores) * position_effect, min=0.0
        )
        dist_scores = dist_scores.sqrt().detach()

    gamma = -1.0 * gamma.abs().unsqueeze(0)  # 1 head 1 1
    total_effect = torch.clamp((dist_scores * gamma).exp(), min=1e-5, max=1e5)

    scores = scores * total_effect
    scores = torch.masked_fill(scores, mask, -1e9)
    scores = torch.softmax(scores, dim=-1)
    scores = torch.masked_fill(scores, mask, 0)

    output = torch.matmul(scores, value)

    return output, scores


class MultiHead_Forget_Attn(nn.Module):
    def __init__(self, d, p, head):
        super(MultiHead_Forget_Attn, self).__init__()

        self.q_linear = nn.Linear(d, d)
        self.k_linear = nn.Linear(d, d)
        self.v_linear = nn.Linear(d, d)
        self.linear_out = nn.Linear(d, d)
        self.head = head
        self.gammas = nn.Parameter(torch.zeros(head, 1, 1))
        torch.nn.init.xavier_uniform_(self.gammas)

    def forward(self, query, key, value, mask):
        # query: batch seq d
        batch = query.shape[0]
        origin_d = query.shape[-1]
        d_k = origin_d // self.head
        query = self.q_linear(query).view(batch, -1, self.head, d_k).transpose(1, 2)
        key = self.k_linear(key).view(batch, -1, self.head, d_k).transpose(1, 2)
        value = self.v_linear(value).view(batch, -1, self.head, d_k).transpose(1, 2)
        out, attn = attention_score(query, key, value, mask, self.gammas)
        # out, attn = getAttention(query, key, value, mask)
        # batch head seq d_k
        out = out.transpose(1, 2).contiguous().view(batch, -1, origin_d)
        out = self.linear_out(out)
        return out, attn


class TransformerLayer(nn.Module):
    def __init__(self, d, p, head):
        super(TransformerLayer, self).__init__()

        self.dropout = nn.Dropout(p)

        self.linear1 = nn.Linear(d, d)
        self.linear2 = nn.Linear(d, d)
        self.layer_norm1 = nn.LayerNorm(d)
        self.layer_norm2 = nn.LayerNorm(d)
        self.activation = nn.ReLU()
        self.attn = MultiHead_Forget_Attn(d, p, head)

    def forward(self, q, k, v, mask):
        out, _ = self.attn(q, k, v, mask)
        q = q + self.dropout(out)
        q = self.layer_norm1(q)
        query2 = self.linear2(self.dropout(self.activation(self.linear1(q))))
        q = q + self.dropout((query2))
        q = self.layer_norm2(q)
        return q


class AKT_Transformer(nn.Module):
    def __init__(self, d, p, head):
        super(AKT_Transformer, self).__init__()

        self.encoder = TransformerLayer(d, p, head)
        self.decoder_1 = TransformerLayer(d, p, head)
        self.decoder_2 = TransformerLayer(d, p, head)
        self.dropout = nn.Dropout(p=p)

    def forward(self, q, X):
        seq = X.shape[1]
        device = X.device

        mask = (torch.triu(torch.ones((seq, seq)), 1) == 1).to(device)
        l_mask = (torch.triu(torch.ones((seq, seq)), 0) == 1).to(device)

        encoder_out = self.encoder(q, q, q, mask)
        decoder_1 = self.decoder_1(X, X, X, mask)

        decoder_out_last = self.decoder_2(encoder_out, encoder_out, decoder_1, l_mask)
        decoder_out = self.decoder_2(encoder_out, encoder_out, decoder_1, mask)

        return decoder_out_last, decoder_out


def sample(batch_size, seq, num_step, device):
    p = torch.ones(num_step) / num_step
    indices = torch.multinomial(p, batch_size * seq, replacement=True).to(device)
    return indices.view(batch_size, -1)


def _extract_into_tensor(arr, timesteps, broadcast_shape):
    res = arr.to(timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)


def info_nce_loss(x1, x2, mask, temperature=0.07):
    B, T, D = x1.shape

    x1_norm = F.normalize(x1, dim=-1)  # [B, T, D]
    x2_norm = F.normalize(x2, dim=-1)

    sim = torch.einsum('btd,ntd->btn', x1_norm, x2_norm)  # [B, T, B]
    sim = sim / temperature

    logits = sim.permute(1, 0, 2).reshape(T * B, B)  # [T*B, B]

    labels = torch.arange(B, device=x1.device).unsqueeze(0).repeat(T, 1)
    labels = labels.reshape(T * B)  # [T*B]

    mask = mask.permute(1, 0).reshape(T * B)

    logits = logits[mask]
    labels = labels[mask]

    if logits.shape[0] == 0:
        return torch.tensor(0.0, device=x1.device, requires_grad=True)

    loss = F.cross_entropy(logits, labels)
    return loss


def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(device=timesteps.device)
    args = timesteps[..., None].float() * freqs
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[..., :1])], dim=-1)
    return embedding


class DAKR_Layer(nn.Module):
    def __init__(self, d, head, p=0.2):
        super(DAKR_Layer, self).__init__()
        self.d = d
        self.head = head
        self.d_k = d // head

        self.q_linear = nn.Linear(d, d)
        self.k_linear = nn.Linear(d, d)
        self.v_linear = nn.Linear(d, d)
        self.out_linear = nn.Linear(d, d)

        # ASIKT 记忆衰减参数
        self.lamda = nn.Parameter(torch.rand(head, 1, 1))  # 最小记忆保留率
        self.xi = nn.Parameter(torch.rand(head, 1, 1))  # 衰减速率
        self.eta = 1.0  # 初始记忆
        self.KB = 0.5  # ASIKT 设定的知识偏差常数

        self.dropout = nn.Dropout(p)
        self.layer_norm1 = nn.LayerNorm(d)
        self.layer_norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(d, d)
        )

        self.attn_dropout = nn.Dropout(p=0.1)  # 专门用于注意力矩阵

    def forward(self, embed_seq, skill_seq, ans_seq, pd_q_seq, pd_kc_seq, mask):
        batch, seq, _ = embed_seq.shape

        # 1. 线性映射与分头
        q = self.q_linear(embed_seq).view(batch, seq, self.head, self.d_k).transpose(1, 2)
        k = self.k_linear(embed_seq).view(batch, seq, self.head, self.d_k).transpose(1, 2)
        v = self.v_linear(embed_seq).view(batch, seq, self.head, self.d_k).transpose(1, 2)

        # 2. 基础 Attention Score (Batch, Head, Seq, Seq)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_k)

        # ---- 计算 Exercise Weight (EW) ----
        # 维度扩展以便进行广播机制计算: [B, 1, T_t, 1] vs [B, 1, 1, T_tau] -> [B, 1, T_t, T_tau]
        pd_q_t = pd_q_seq.unsqueeze(1).unsqueeze(-1)
        pd_q_tau = pd_q_seq.unsqueeze(1).unsqueeze(-2)
        pd_kc_tau = pd_kc_seq.unsqueeze(1).unsqueeze(-2)

        sk_t = skill_seq.unsqueeze(1).unsqueeze(-1)
        sk_tau = skill_seq.unsqueeze(1).unsqueeze(-2)
        an_t = ans_seq.unsqueeze(1).unsqueeze(-1)
        an_tau = ans_seq.unsqueeze(1).unsqueeze(-2)

        # 基础难度比值
        base_ratio = pd_q_t / torch.clamp(pd_q_tau, min=1e-9)


        # 规则 1: 概念相同 (AR - 类比推理)
        mask_same_sk = (sk_t == sk_tau).float()
        AR = torch.exp(pd_kc_tau)

        ew_same_sk = base_ratio * AR

        # 规则 2: 概念不同 (KB - 知识偏差)
        mask_diff_sk = (sk_t != sk_tau).float()
        mask_same_an = (an_t == an_tau).float()
        mask_diff_an = (an_t != an_tau).float()

        ew_diff_sk_same_an = base_ratio * self.KB
        ew_diff_sk_diff_an = base_ratio

        # 合并 EW
        EW = mask_same_sk * ew_same_sk + \
             mask_diff_sk * mask_same_an * ew_diff_sk_same_an + \
             mask_diff_sk * mask_diff_an * ew_diff_sk_diff_an

        # ---- 计算 Memory Decay (MD) ----
        time_steps = torch.arange(seq, device=embed_seq.device, dtype=torch.float32)
        dist_matrix = time_steps.unsqueeze(-1) - time_steps.unsqueeze(0)  # [T, T]
        dist_matrix = torch.clamp(dist_matrix, min=0.0).unsqueeze(0).unsqueeze(0)  # [1, 1, T, T]

        lamda_sig = torch.sigmoid(self.lamda)  # 限制在 0~1
        xi_pos = torch.abs(self.xi)  # 确保衰减率为正
        MD = lamda_sig + (1.0 - lamda_sig) * self.eta * torch.exp(-xi_pos * dist_matrix)

        # ---- ASIKT 强干预 ----
        enhanced_scores = scores * EW * MD

        # 屏蔽未来信息
        enhanced_scores = torch.masked_fill(enhanced_scores, mask, -1e9)
        attn_weights = torch.softmax(enhanced_scores, dim=-1)

        attn_weights = self.attn_dropout(attn_weights)

        # 3. 聚合 Value 并加上残差与 FFN
        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(batch, seq, self.d)
        out = self.out_linear(out)

        # 残差和Norm
        embed_seq = self.layer_norm1(embed_seq + self.dropout(out))
        embed_seq = self.layer_norm2(embed_seq + self.ffn(embed_seq))

        return embed_seq


class KSM_Layer(nn.Module):
    def __init__(self, d_model, expand=2):
        super(KSM_Layer, self).__init__()
        self.d_model = d_model

        # ASIKT 结构: 先经过一层 Linear + SiLU
        self.linear_in = nn.Linear(d_model, d_model)
        self.act = nn.SiLU()

        # 初始化 Mamba2Config 并保存 chunk_size
        config = Mamba2Config(d_model=d_model, expand=expand)
        self.mamba = Mamba2(args=config, device=device)  # 必须传入 device
        self.chunk_size = config.chunk_size

        # 残差、归一化与输出映射
        self.layer_norm = nn.LayerNorm(d_model)
        self.linear_out = nn.Linear(d_model, d_model)

    def forward(self, x):
        # x shape: [batch_size, seq_len, d_model]
        batch_size, seq_len, _ = x.shape

        # 1. 预处理 (Linear + SiLU)
        x_proj = self.act(self.linear_in(x))

        # 计算需要补齐的长度
        pad_len = (self.chunk_size - (seq_len % self.chunk_size)) % self.chunk_size
        if pad_len > 0:
            x_proj = F.pad(x_proj, (0, 0, 0, pad_len))

        # 2. Mamba2 极速序列建模
        y_tuple = self.mamba(x_proj)
        y = y_tuple[0]

        if pad_len > 0:
            # 只保留原本的 seq_len 长度
            y = y[:, :seq_len, :]
            x_proj = x_proj[:, :seq_len, :]  # x_proj 也要切回来，保证后续加法维度一致

        # 3. 残差连接 + LayerNorm + Linear (ASIKT Eq. 15)
        h = self.linear_out(self.layer_norm(y + x_proj))

        return h


class HierarchicalKSM_Layer(nn.Module):

    def __init__(self, d_model, expand=2, pool_stride=2, dropout=0.1):
        super(HierarchicalKSM_Layer, self).__init__()
        self.d_model = d_model
        self.pool_stride = pool_stride  # 这里的 stride 也就是块大小 K

        self.linear_in = nn.Linear(d_model, d_model)
        self.act = nn.SiLU()

        # Fast branch
        fast_config = Mamba2Config(d_model=d_model, expand=expand)
        self.fast_mamba = Mamba2(args=fast_config, device=device)
        self.fast_chunk_size = fast_config.chunk_size

        # Slow branch
        slow_config = Mamba2Config(d_model=d_model, expand=expand)
        self.slow_mamba = Mamba2(args=slow_config, device=device)
        self.slow_chunk_size = slow_config.chunk_size

        # 融合门控
        self.fuse_gate = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.Sigmoid()
        )

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        self.linear_out = nn.Linear(d_model, d_model)

    def _pad_to_chunk_multiple(self, x, chunk_size):
        batch_size, seq_len, dim = x.shape
        pad_len = (chunk_size - (seq_len % chunk_size)) % chunk_size
        if pad_len > 0:
            x = F.pad(x, (0, 0, 0, pad_len))
        return x, seq_len, pad_len

    def _run_mamba_branch(self, x, mamba, chunk_size):
        x_pad, original_len, pad_len = self._pad_to_chunk_multiple(x, chunk_size)
        y = mamba(x_pad)[0]
        if pad_len > 0:
            y = y[:, :original_len, :]
        return y

    def forward(self, x):
        """
        x: [B, T, D]
        """
        batch_size, seq_len, _ = x.shape
        x_proj = self.act(self.linear_in(x))

        # =========================================================
        # Branch A: Fast branch
        # =========================================================
        h_fast = self._run_mamba_branch(
            x_proj, self.fast_mamba, self.fast_chunk_size
        )

        # =========================================================
        # Branch B: Slow branch
        # =========================================================
        K = self.pool_stride

        if seq_len > K:
            # 1. 块末端采样：选取索引为 K-1, 2K-1, 3K-1... 的时间步
            sample_indices = torch.arange(K - 1, seq_len, K, device=x.device)
            x_sampled = x_proj[:, sample_indices, :]  # [B, T_slow, D]

            # 2. 喂给 Mamba 获取慢分支状态
            h_sampled = self._run_mamba_branch(
                x_sampled, self.slow_mamba, self.slow_chunk_size
            )  # [B, T_slow, D]

            # 3. 严格右扩散
            zero_pad = torch.zeros(batch_size, 1, self.d_model, device=x.device, dtype=x.dtype)
            h_padded = torch.cat([zero_pad, h_sampled], dim=1)  # [B, T_slow + 1, D]

            # 使用 repeat_interleave 将每个 token 复制 K 份，精确覆盖其右侧的对应块
            h_slow = torch.repeat_interleave(h_padded, repeats=K, dim=1)

            # 截断回原序列长度
            h_slow = h_slow[:, :seq_len, :]
        else:
            # 序列长度甚至不足一个块，直接全用 0 作为 slow context
            h_slow = torch.zeros_like(x_proj)

        # =========================================================
        # Hierarchical fusion
        # =========================================================
        fusion_input = torch.cat([h_fast, h_slow], dim=-1)
        gate = self.fuse_gate(fusion_input)

        # gate 越大越偏向 fast；越小越偏向 slow
        h = gate * h_fast + (1.0 - gate) * h_slow

        h = self.linear_out(self.layer_norm(self.dropout(h) + x_proj))
        return h

class DiffuQKT(nn.Module):
    def __init__(self, pro_max, skill_max, d, p, head, beta_start, beta_end, diff_num_step, lamda_1, lamda_2):
        super(DiffuQKT, self).__init__()

        self.skill_max = skill_max

        self.pro_embed = nn.Parameter(torch.rand(pro_max, d))
        self.skill_embed = nn.Parameter(torch.rand(skill_max, d))
        self.ans_embed = nn.Parameter(torch.rand(2, d))
        self.skill_change = nn.Parameter(torch.rand(skill_max, d))
        # self.pro_diff = nn.Parameter(torch.rand(pro_max, 1))

        self.d = d
        self.dropout = nn.Dropout(p=p)
        self.embed_dropout = nn.Dropout(p=0.2)

        self.lamda_1 = lamda_1
        self.lamda_2 = lamda_2

        self.diff_num_step = diff_num_step


        self.betas = torch.tensor(np.linspace(beta_start, beta_end, diff_num_step, dtype=np.float64))

        self.alpha_bars = torch.cumprod(1 - self.betas, dim=0)

        self.sqrt_alphas_cumprod = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alpha_bars)

        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), self.alpha_bars[:-1]])

        self.posterior_variance = (self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alpha_bars))

        self.posterior_mean_coef1 = (self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alpha_bars))
        self.posterior_mean_coef2 = (
                (1.0 - self.alphas_cumprod_prev) * torch.sqrt(1 - self.betas) / (1.0 - self.alpha_bars))

        # 提前算好 log_variance，全用 torch 运算，避免前向传播时 CPU/GPU 频繁交互
        self.model_log_variance = torch.log(
            torch.cat([self.posterior_variance[1:2], self.betas[1:]])
        ).float()

        self.time_embed = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # self.out = nn.Sequential(
        #     nn.Linear(2 * d, d),
        #     nn.ReLU(),
        #     nn.Dropout(p=p),
        #     nn.Linear(d, 1)
        # )
        # 三大可解释预测头
        # 失误率(Slipping)、猜测率(Guessing)、真实掌握度(Knowledge)
        self.slip_layer = nn.Linear(2 * d, 1)
        self.guess_layer = nn.Linear(2 * d, 1)
        self.k_layer = nn.Linear(2 * d, 1)

        self.dakr = DAKR_Layer(d, head)

        self.ksm = HierarchicalKSM_Layer(d_model=d, expand=2, pool_stride=2)

        self.diffuser = nn.Sequential(
            nn.Linear(3 * d + 1, 2 * d),
            nn.GELU(),
            # nn.Dropout(p=p),
            nn.Linear(2 * d, d))

    def q_sample(self, x_start, t, noise=None, mask=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        x_t = (_extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
               + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
               )
        if mask == None:
            return x_t
        else:
            mask = torch.broadcast_to(mask.unsqueeze(dim=-1), x_start.shape)  ## mask: [0,0,0,1,1,1,1,1]
            return torch.where(mask == 0, x_start, x_t)  ## replace the output_target_seq embedding (x_0) as x_t
        return x_t

    def xstart_model(self, next_skill_embed, x_t, h_last_state, t, mask):
        t_embed = self.time_embed(timestep_embedding(t, self.d))

        rep_x = self.diffuser(torch.cat([next_skill_embed, x_t, h_last_state, t_embed], dim=-1))

        return rep_x

    def q_posterior_mean_variance(self, x_start, x_t, t):

        posterior_mean = (
                _extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
                + _extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )

        return posterior_mean

    def p_mean_variance(self, next_skill_embed, h_state, x_t, t, q_mask):
        model_output = self.xstart_model(next_skill_embed, x_t, h_state, t, q_mask)
        x_0 = model_output

        # 直接使用预处理好的纯 Tensor，不再调用 np.append
        model_log_variance = _extract_into_tensor(self.model_log_variance.to(x_t.device), t, x_t.shape)

        model_mean = self.q_posterior_mean_variance(x_start=x_0, x_t=x_t, t=t)

        return model_mean, model_log_variance

    def p_sample(self, next_skill_embed, h_state, noise_x_t, t, q_mask):

        model_mean, model_log_variance = self.p_mean_variance(next_skill_embed, h_state, noise_x_t, t, q_mask)

        noise = torch.randn_like(noise_x_t)

        nonzero_mask = ((t != 0).float().view(*t.shape, *([1] * (len(noise_x_t.shape) - len(t.shape)))))

        sample_xt = model_mean + nonzero_mask * torch.exp(
            0.5 * model_log_variance) * noise  ## sample x_{t-1} from the \mu(x_{t-1}) distribution based on the reparameter trick

        return sample_xt

    def reverse(self, next_skill_embed, last_state, noise_x_t, q_mask):
        device = last_state.device

        for i in reversed(range(0, self.diff_num_step)):
            t = torch.tensor([i] * last_state.shape[0] * last_state.shape[1], device=device).view(last_state.shape[0],
                                                                                                  -1)
            with torch.no_grad():
                noise_x_t = self.p_sample(next_skill_embed, last_state, noise_x_t, t, q_mask)
        return noise_x_t

    def diffu(self, next_skill_embed, last_state, h_state, q_mask):

        t = sample(last_state.shape[0], last_state.shape[1], self.diff_num_step, last_state.device)
        # batch seq
        noise = torch.randn_like(h_state)
        x_t = self.q_sample(h_state, t, noise=noise)

        x_0 = self.xstart_model(next_skill_embed, x_t, last_state, t, q_mask)

        return x_0

    # 更新参数列表，接收所有难度特征
    def forward(self, last_pro, last_skill, last_ans, last_pd_q, last_pd_kc,
                next_pro, next_skill, next_ans, next_pd_q, next_pd_kc, mask, is_train=True):

        device = last_skill.device
        batch = last_skill.shape[0]
        seq = last_skill.shape[-1]

        # 1. 生成预测目标的 Embedding (注意：next_ans_embed 仅用于损失，绝不能进模型)
        next_skill_embed = F.embedding(next_skill, self.skill_embed)
        next_pro_diff = next_pd_q.unsqueeze(-1)
        next_ans_embed = F.embedding(next_ans.long(), self.ans_embed)
        next_pro_embed = next_skill_embed + next_pro_diff * F.embedding(next_skill, self.skill_change)

        q_mask = mask

        # 1. 初始化三个独立的 loss 变量 (防爆显存，记得加上 device)
        diff_loss = torch.tensor(0.0, device=device)
        cl_loss = torch.tensor(0.0, device=device)

        # 2. 扩散模型生成题目增强表征
        if is_train:
            predict_pro_embed = self.diffu(next_skill_embed, next_pro_diff, next_pro_embed, q_mask)
            diff_loss += ((predict_pro_embed[q_mask] - next_pro_embed[q_mask]) ** 2).mean() * self.lamda_1
        else:
            x_t = torch.randn_like(next_pro_embed).to(device)
            predict_pro_embed = self.reverse(next_skill_embed, next_pro_diff, x_t, q_mask)

        last_skill_embed = F.embedding(last_skill, self.skill_embed)
        last_pro_diff = last_pd_q.unsqueeze(-1)
        last_pro_embed = last_skill_embed + last_pro_diff * F.embedding(last_skill, self.skill_change)
        last_ans_embed = F.embedding(last_ans.long(), self.ans_embed)

        shifted_predict_pro_embed = torch.cat([last_pro_embed[:, 0:1, :], predict_pro_embed[:, :-1, :]], dim=1)
        shifted_origin_pro_embed = torch.cat([last_pro_embed[:, 0:1, :], next_pro_embed[:, :-1, :]], dim=1)

        diffu_input_seq = shifted_predict_pro_embed + last_ans_embed
        origin_input_seq = shifted_origin_pro_embed + last_ans_embed
        # =================================================================

        diffu_input_seq = self.embed_dropout(diffu_input_seq)
        origin_input_seq = self.embed_dropout(origin_input_seq)

        # 3. 掩码合并 (Padding Mask + Causal Mask)
        attn_mask = (torch.triu(torch.ones((seq, seq)), 1) == 1).to(device)
        padding_mask = (~q_mask).unsqueeze(1).unsqueeze(2)  # [batch, 1, 1, seq]
        attn_mask_exp = attn_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq, seq]
        combined_mask = padding_mask | attn_mask_exp

        # 4. DAKR 上下文检索 (注意：必须传 last_ 系列，严格基于历史记录进行检索)
        h_state_enhanced = self.dakr(diffu_input_seq, last_skill, last_ans, last_pd_q, last_pd_kc, combined_mask)
        h_origin_enhanced = self.dakr(origin_input_seq, last_skill, last_ans, last_pd_q, last_pd_kc, combined_mask)

        # 5. Mamba 极速序列建模，得到 t 时刻的真实知识状态
        h_state = self.ksm(h_state_enhanced)
        h_origin_state = self.ksm(h_origin_enhanced)

        # 6. 对比学习损失 (稳定知识状态)
        if is_train:
            cl_loss += info_nce_loss(h_state, h_origin_state, q_mask, 0.3) * self.lamda_2

        # 7. 可解释性预测网络
        # 此时的 h_state 是根据 0~t 的"纯历史"推导出的状态，没看过 t+1 的答案
        # predict_pro_embed 是 t+1 的题目表征
        concat_feat = torch.cat([h_state, predict_pro_embed], dim=-1)

        concat_feat = self.dropout(concat_feat)

        p_s = torch.sigmoid(self.slip_layer(concat_feat)).squeeze(-1)
        p_g = torch.sigmoid(self.guess_layer(concat_feat)).squeeze(-1)
        p_k = torch.sigmoid(self.k_layer(concat_feat)).squeeze(-1)

        # 最终预测概率
        P = (1.0 - p_s) * p_k + (1.0 - p_k) * p_g

        return P, diff_loss, cl_loss