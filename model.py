import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ==========================================
# 1. 距离驱动的 1D 连续型轨迹旋转位置编码 (Distance-only Traj-RoPE)
# ==========================================
def compute_distance_traj_rope(pos: torch.Tensor, head_dim: int, theta: float = 10000.0):
    """
    计算仅基于物理距离的连续型 RoPE
    pos: [Batch, seq_len] 连续的距离标量 (例如：从起点开始的累计行驶米数)
    """
    # 频率基底维度为 head_dim // 2
    freqs_base = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float().to(pos.device) / head_dim))
    
    # 相位矩阵: pos [B, L] 乘以 freqs_base [d] -> [B, L, head_dim // 2]
    phases = torch.einsum("bl,d->bld", pos, freqs_base)
    
    # 转为复数张量 (幅值为1，相位为 phases)
    freqs_cis = torch.polar(torch.ones_like(phases), phases)
    return freqs_cis

def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
    """应用复数旋转以注入距离信息"""
    # xq, xk shape: [B, L, num_heads, head_dim]
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    
    # 扩展 freqs_cis 以匹配注意力头维度
    freqs_cis = freqs_cis.unsqueeze(2) # [B, L, 1, head_dim // 2]
    
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)

# ==========================================
# 2. 包含 Distance-RoPE 的轨迹编码器
# ==========================================
class TrajectorySelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        self.head_dim = d_model // num_heads
        
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, freqs_cis):
        B, L, _ = x.shape
        
        q = self.wq(x).view(B, L, self.num_heads, self.head_dim)
        k = self.wk(x).view(B, L, self.num_heads, self.head_dim)
        v = self.wv(x).view(B, L, self.num_heads, self.head_dim)
        
        # 注入基于距离的 Traj-RoPE
        q, k = apply_rotary_emb(q, k, freqs_cis)
        
        q = q.transpose(1, 2) # [B, num_heads, L, head_dim]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        context = torch.matmul(attn, v)
        context = context.transpose(1, 2).contiguous().view(B, L, self.d_model)
        
        return self.wo(context)

class TrajectoryEncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, ffn_dim, dropout=0.1):
        super().__init__()
        self.attn = TrajectorySelfAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x, freqs_cis):
        x = x + self.attn(self.norm1(x), freqs_cis)
        x = x + self.ffn(self.norm2(x))
        return x

# ==========================================
# 3. Q-Former 压缩层
# ==========================================
class QFormerBlock(nn.Module):
    def __init__(self, hidden_dim=256, num_heads=8, ffn_dim=1024, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim), nn.Dropout(dropout)
        )
        self.norm3 = nn.LayerNorm(hidden_dim)

    def forward(self, query, key, value):
        q_self, _ = self.self_attn(query, query, query)
        query = self.norm1(query + q_self)
        
        q_cross, _ = self.cross_attn(query, key, value)
        query = self.norm2(query + q_cross)
        
        q_ffn = self.ffn(query)
        return self.norm3(query + q_ffn)

# ==========================================
# 4. 顶层架构 (多任务 + 20% 掩码 + 距离RoPE)
# ==========================================
class TrajectoryRepresentationModel(nn.Module):
    def __init__(self, d_input, d_encoder, seq_len, predict_steps, 
                 encoder_layers=3, num_q_tokens=16, q_dim=256, q_layers=4):
        super().__init__()
        self.seq_len = seq_len
        self.predict_steps = predict_steps
        self.d_encoder = d_encoder
        self.num_q_tokens = num_q_tokens
        self.q_dim = q_dim
        
        # 特征映射与可学习的 MASK 向量
        self.input_proj = nn.Linear(d_input, d_encoder)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_encoder))
        
        # 轨迹编码器 (基于纯距离的 RoPE)
        self.encoder_blocks = nn.ModuleList([
            TrajectoryEncoderBlock(d_model=d_encoder, num_heads=8, ffn_dim=d_encoder*4)
            for _ in range(encoder_layers)
        ])
        
        # 维度映射 (用于 Q-Former)
        self.proj_k = nn.Linear(d_encoder, q_dim)
        self.proj_v = nn.Linear(d_encoder, q_dim)
        
        # 16 个 256维的 Query Token
        self.query_tokens = nn.Parameter(torch.randn(1, num_q_tokens, q_dim))
        
        # Q-Former 结构
        self.q_blocks = nn.ModuleList([
            QFormerBlock(hidden_dim=q_dim) for _ in range(q_layers)
        ])
        
        # 多任务头部
        self.predict_head = nn.Sequential(
            nn.Linear(num_q_tokens * q_dim, 512), nn.GELU(),
            nn.Linear(512, predict_steps * d_input)
        )
        self.reconstruct_head = nn.Sequential(
            nn.Linear(num_q_tokens * q_dim, 512), nn.GELU(),
            nn.Linear(512, seq_len * d_input)
        )

    def forward(self, x, pos, mask_ratio=0.2):
        """
        x: [Batch, seq_len, d_input] (其中应已包含 data2vec 处理后的时序特征)
        pos: [Batch, seq_len] 连续的距离标量 (例如累计里程)
        """
        B, L, D_in = x.shape
        device = x.device
        
        # 1. 掩码操作 (20%)
        x_mapped = self.input_proj(x)
        mask = torch.rand(B, L, device=device) < mask_ratio
        x_masked = x_mapped.clone()
        x_masked[mask] = self.mask_token.expand(B, L, -1)[mask]
        
        # 2. 计算基于距离的 RoPE
        head_dim = self.d_encoder // 8
        freqs_cis = compute_distance_traj_rope(pos, head_dim)
        
        # 3. 轨迹自注意力编码
        encoded_traj = x_masked
        for block in self.encoder_blocks:
            encoded_traj = block(encoded_traj, freqs_cis)
            
        # 4. Q-Former 压缩到 16 个 Token
        K = self.proj_k(encoded_traj)
        V = self.proj_v(encoded_traj)
        Q = self.query_tokens.expand(B, -1, -1)
        
        for block in self.q_blocks:
            Q = block(query=Q, key=K, value=V)
            
        # 5. 多任务输出
        Q_flat = Q.reshape(B, -1)
        pred_out = self.predict_head(Q_flat).view(B, self.predict_steps, D_in)
        recon_out = self.reconstruct_head(Q_flat).view(B, self.seq_len, D_in)
        
        # 返回前向预测结果、重构结果以及 boolean 掩码 (用于后续计算 Loss)
        return pred_out, recon_out, mask