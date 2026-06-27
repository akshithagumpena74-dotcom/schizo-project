import torch
import torch.nn as nn


class FusionModel(nn.Module):
    def __init__(self, ssl_dim=768, ling_dim=13, hidden_dim=256, num_heads=4):
        super().__init__()

        self.ssl_conv = nn.Sequential(
            nn.Linear(ssl_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.ssl_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, batch_first=True
        )

        self.ling_conv = nn.Sequential(
            nn.Linear(ling_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.ling_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, batch_first=True
        )

        self.fusion_fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, ssl_feat, ling_feat):
        ssl_out = self.ssl_conv(ssl_feat).unsqueeze(1)
        ssl_attn_out, _ = self.ssl_attn(ssl_out, ssl_out, ssl_out)
        ssl_attn_out = ssl_attn_out.squeeze(1)

        ling_out = self.ling_conv(ling_feat).unsqueeze(1)
        ling_attn_out, _ = self.ling_attn(ling_out, ling_out, ling_out)
        ling_attn_out = ling_attn_out.squeeze(1)

        fused = torch.cat([ssl_attn_out, ling_attn_out], dim=1)
        score = self.fusion_fc(fused).squeeze(-1)
        return score