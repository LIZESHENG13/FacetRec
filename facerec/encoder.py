"""Transformer history encoder."""

import torch
from torch import nn


class EncoderLayer(nn.Module):
    def __init__(self, hidden_dim, num_attention_heads=4, dropout_prob=0.5):
        super().__init__()
        self.attention = nn.MultiheadAttention(hidden_dim, num_attention_heads,
                                               dropout=dropout_prob, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout_prob)
        self.dropout2 = nn.Dropout(dropout_prob)

    def forward(self, x, padding=None):
        att_out, _ = self.attention(x, x, x, key_padding_mask=padding, need_weights=padding is None)
        x = x + self.dropout1(att_out)
        x = self.norm1(x)
        ffn_out = self.ffn(x)
        x = x + self.dropout2(ffn_out)
        x = self.norm2(x)
        return x


class Encoder(nn.Module):
    """Encode history items into a single embedding."""

    def __init__(self, hidden_dim, num_encoder_layers, encoder_seq_len,
                 item_size, num_attention_heads=4, dropout_prob=0.5):
        super().__init__()
        self.encoder_seq_len = encoder_seq_len
        self.item_size = item_size + 1  # +1 for padding

        self.position_emb = nn.Embedding(encoder_seq_len, hidden_dim)
        self.item_emb = nn.Embedding(self.item_size, hidden_dim)
        self.encoder = nn.ModuleList([
            EncoderLayer(hidden_dim, num_attention_heads, dropout_prob)
            for _ in range(num_encoder_layers)
        ])
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout_prob)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight.data, a=0.01, nonlinearity="leaky_relu")
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_()

    def get_all_item_emb(self):
        return self.item_emb.weight

    def encode_history(self, history, *, mask_padding=False, layers=None):
        valid = torch.ne(history, 0)
        last_position = valid.sum(dim=1).clamp(min=1).long() - 1

        emb_pos = self.position_emb(torch.arange(self.encoder_seq_len, device=history.device))
        history_emb = self.item_emb(history)
        history_emb = torch.where(valid.unsqueeze(-1), history_emb, torch.zeros_like(history_emb))
        encoder_inputs = history_emb + emb_pos.unsqueeze(0)

        padding = None
        if mask_padding:
            padding = ~valid & valid.any(dim=1, keepdim=True)
        x = self.dropout(self.norm(encoder_inputs))
        for layer in self.encoder if layers is None else self.encoder[:layers]:
            x = layer(x, padding)

        batch_indices = torch.arange(x.size(0), device=history.device)
        return x, x[batch_indices, last_position], valid

    def forward(self, history):
        _, last, _ = self.encode_history(history)
        return last

def build_history_encoder(count, max_len, width=64, depth=2, *, matched=True):
    encoder = Encoder(width, depth, max_len, count, num_attention_heads=2, dropout_prob=0.4)
    if matched:
        nn.init.normal_(encoder.item_emb.weight, std=0.02)
        nn.init.normal_(encoder.position_emb.weight, std=0.02)
        for module in encoder.encoder.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)
            if isinstance(module, nn.MultiheadAttention):
                nn.init.normal_(module.in_proj_weight, std=0.02)
    return encoder
