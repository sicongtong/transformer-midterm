import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class TokenEmbedding(nn.Module):
    """词嵌入层（带缩放）"""
    def __init__(self, vocab_size: int, emb_size: int):
        super(TokenEmbedding, self).__init__()
        self.embedding = nn.Embedding(vocab_size, emb_size)  # 词嵌入矩阵
        self.emb_size = emb_size  # 嵌入维度

    def forward(self, tokens: Tensor) -> Tensor:
        """返回缩放后的词嵌入：[batch_size, seq_len, emb_size]"""
        return self.embedding(tokens) * math.sqrt(self.emb_size)


class PositionalEncoding(nn.Module):
    """优化的位置编码（带dropout）"""
    def __init__(self, emb_size: int, dropout: float, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        denominator = torch.exp(-torch.arange(0, emb_size, 2) * math.log(10000) / emb_size)
        position = torch.arange(0, max_len).unsqueeze(1)  # [max_len, 1]

        pos_embedding = torch.zeros(max_len, emb_size)
        pos_embedding[:, 0::2] = torch.sin(position * denominator)  # 偶数列用正弦
        pos_embedding[:, 1::2] = torch.cos(position * denominator)  # 奇数列用余弦

        self.register_buffer('pos_embedding', pos_embedding.unsqueeze(0))  # [1, max_len, emb_size]
        self.dropout = nn.Dropout(dropout)

    def forward(self, token_embedding: Tensor) -> Tensor:
        """叠加位置编码（自动适配输入序列长度）"""
        seq_len = token_embedding.size(1)  # 动态获取序列长度
        return self.dropout(token_embedding + self.pos_embedding[:, :seq_len, :])


class MultiHeadAttention(nn.Module):
    """优化的多头注意力（支持动态掩码维度）"""
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super(MultiHeadAttention, self).__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.d_k = d_model // nhead
        assert self.d_k * nhead == d_model, "d_model必须是nhead的整数倍"

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)

    def forward(self, query: Tensor, key: Tensor, value: Tensor, mask: Tensor = None) -> tuple[Tensor, Tensor]:
        """
        query/key/value: [batch_size, seq_len, d_model]
        mask: [batch_size, 1, seq_len_q, seq_len_k]（与scores形状广播兼容）
        """
        batch_size = query.size(0)

        # 线性变换 + 拆分多头：[batch_size, nhead, seq_len, d_k]
        Q = self.w_q(query).view(batch_size, -1, self.nhead, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.nhead, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.nhead, self.d_k).transpose(1, 2)

        # 注意力分数：[batch_size, nhead, seq_len_q, seq_len_k]
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # 应用掩码（关键：确保mask与scores形状兼容）
        if mask is not None:
            # mask形状必须为[batch_size, 1, seq_len_q, seq_len_k]，通过广播适配nhead维度
            scores = scores.masked_fill(mask == float('-inf'), -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        return self.w_o(attn_output), attn_weights


class PositionWiseFFN(nn.Module):
    """位置级前馈网络（使用GELU激活）"""
    def __init__(self, d_model: int, dim_feedforward: int, dropout: float = 0.1):
        super(PositionWiseFFN, self).__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x


class TransformerEncoderLayer(nn.Module):
    """编码器层（明确掩码处理）"""
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super(TransformerEncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = PositionWiseFFN(d_model, dim_feedforward, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src: Tensor, src_mask: Tensor = None) -> Tensor:
        attn_output, _ = self.self_attn(src, src, src, src_mask)
        src = self.norm1(src + self.dropout1(attn_output))
        ffn_output = self.ffn(src)
        src = self.norm2(src + self.dropout2(ffn_output))
        return src


class TransformerDecoderLayer(nn.Module):
    """解码器层（分离掩码类型）"""
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super(TransformerDecoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.cross_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = PositionWiseFFN(d_model, dim_feedforward, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, tgt: Tensor, memory: Tensor, tgt_mask: Tensor = None, memory_mask: Tensor = None) -> tuple[Tensor, dict]:
        # 目标自注意力（带因果掩码）
        self_attn_output, self_attn_weights = self.self_attn(tgt, tgt, tgt, tgt_mask)
        tgt = self.norm1(tgt + self.dropout1(self_attn_output))

        # 交叉注意力（与编码器输出）
        cross_attn_output, cross_attn_weights = self.cross_attn(tgt, memory, memory, memory_mask)
        tgt = self.norm2(tgt + self.dropout2(cross_attn_output))

        # FFN
        ffn_output = self.ffn(tgt)
        tgt = self.norm3(tgt + self.dropout3(ffn_output))

        return tgt, {'self_attn': self_attn_weights, 'cross_attn': cross_attn_weights}


class Transformer(nn.Module):
    """完整的Transformer模型（适配动态序列长度）"""
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, 
                 d_model: int = 128, nhead: int = 4,
                 num_encoder_layers: int = 2, num_decoder_layers: int = 2,
                 dim_feedforward: int = 512, dropout: float = 0.1,
                 max_seq_length: int = 64, pad_idx: int = 0):
        super(Transformer, self).__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 嵌入与位置编码
        self.src_embedding = TokenEmbedding(src_vocab_size, d_model)
        self.tgt_embedding = TokenEmbedding(tgt_vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, dropout, max_seq_length)

        # 编码器/解码器层
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_encoder_layers)
        ])
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_decoder_layers)
        ])

        # 输出投影
        self.generator = nn.Linear(d_model, tgt_vocab_size)
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src: Tensor, src_mask: Tensor = None) -> Tensor:
        src_emb = self.positional_encoding(self.src_embedding(src))
        for layer in self.encoder_layers:
            src_emb = layer(src_emb, src_mask)
        return src_emb

    def forward(self, src: Tensor, tgt: Tensor, 
                src_mask: Tensor = None, tgt_mask: Tensor = None, 
                memory_mask: Tensor = None) -> tuple[Tensor, dict]:
        memory = self.encode(src, src_mask)
        decoder_output = self.positional_encoding(self.tgt_embedding(tgt))  # 初始化解码器输入
        final_attn_weights = None

        for i, layer in enumerate(self.decoder_layers):
            decoder_output, attn = layer(decoder_output, memory, tgt_mask, memory_mask)
            if i == len(self.decoder_layers) - 1:
                final_attn_weights = attn

        output = self.generator(decoder_output)
        return output, {'decoder_layer_final': final_attn_weights}

    # ------------------------------ 核心：动态掩码生成（修正版） ------------------------------
    def generate_square_subsequent_mask(self, seq_len: int) -> Tensor:
        """生成因果掩码：[seq_len, seq_len]，上三角为负无穷（屏蔽未来位置）"""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=self.device), diagonal=1)
        return mask.masked_fill(mask == 1, float('-inf'))  # 仅屏蔽未来位置

    def create_padding_mask(self, seq: Tensor) -> Tensor:
        """
        生成基础填充掩码（仅标记填充位置，不扩展维度）
        输入：[batch_size, seq_len]
        输出：[batch_size, 1, 1, seq_len]（第2、3维为1，便于后续扩展）
        """
        return (seq == self.pad_idx).unsqueeze(1).unsqueeze(2)  # 关键：仅保留1个序列长度维度

    def create_masks(self, src: Tensor, tgt: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """
        生成所有掩码（适配动态长度）
        src: [batch_size, src_seq_len]
        tgt: [batch_size, tgt_seq_len]
        """
        src_seq_len = src.size(1)
        tgt_seq_len = tgt.size(1)
        device = src.device

        # 1. 源序列自注意力掩码（屏蔽填充）
        # 基础填充掩码：[batch_size, 1, 1, src_seq_len]
        src_pad_mask = self.create_padding_mask(src)
        # 扩展为 [batch_size, 1, src_seq_len, src_seq_len]（适配自注意力的Q-K维度）
        src_mask = src_pad_mask.expand(-1, -1, src_seq_len, -1)  # 第2维从1扩展为src_seq_len

        # 2. 目标序列自注意力掩码（合并因果掩码+填充掩码）
        # 2.1 因果掩码：[1, 1, tgt_seq_len, tgt_seq_len]（屏蔽未来位置）
        tgt_causal_mask = self.generate_square_subsequent_mask(tgt_seq_len).unsqueeze(0).unsqueeze(0)
        # 2.2 填充掩码：[batch_size, 1, tgt_seq_len, tgt_seq_len]（屏蔽填充位置）
        tgt_pad_mask = self.create_padding_mask(tgt).expand(-1, -1, tgt_seq_len, -1)  # 第2维从1扩展为tgt_seq_len
        # 2.3 合并掩码：填充和未来位置均屏蔽
        tgt_mask = torch.min(tgt_causal_mask, tgt_pad_mask)  # 形状：[batch_size, 1, tgt_seq_len, tgt_seq_len]

        # 3. 交叉注意力掩码（源填充对目标不可见）
        # 扩展为 [batch_size, 1, tgt_seq_len, src_seq_len]（适配目标-源的Q-K维度）
        memory_mask = src_pad_mask.expand(-1, -1, tgt_seq_len, -1)  # 第2维从1扩展为tgt_seq_len（关键修正）

        return src_mask, tgt_mask, memory_mask