"""M2GTE selector for metric 3D candidates with frozen DINOv3 features."""

import math

import torch
from torch import nn


class DirectionLogCoordinates(nn.Module):
    """Encode each local candidate by its unit direction and log metric range."""

    def forward(self, points):
        distance = points.norm(dim=-1, keepdim=True)
        unit = points / distance.clamp_min(1e-6)
        return torch.cat((unit, torch.log1p(distance)), dim=-1)


class CandidateEncoderLayer(nn.TransformerEncoderLayer):
    """Pre-LN attention without allocating a dense attention-weight output."""

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        value = self.norm1(src)
        # Distinct views select scaled dot-product attention without returning weights.
        attention = self.self_attn(
            value,
            value.view_as(value),
            value.view_as(value),
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
            need_weights=False,
            is_causal=is_causal,
        )[0]
        output = src + self.dropout1(attention)
        return output + self._ff_block(self.norm2(output))


class CandidateTransformer(nn.Module):
    """Score scene candidates using geometry, appearance, and a target token."""

    def __init__(
        self,
        feature_dim=384,
        hidden=128,
        layers=3,
        heads=4,
        ffn=256,
        dropout=0.1,
    ):
        super().__init__()
        if min(feature_dim, hidden, layers, heads, ffn) < 1 or hidden % heads:
            raise ValueError("Invalid Transformer dimensions")
        self.feature_dim = feature_dim

        self.feature_norm = nn.LayerNorm(feature_dim)
        self.feature_projection = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.LayerNorm(hidden, elementwise_affine=False),
        )
        self.position = nn.Sequential(
            DirectionLogCoordinates(),
            nn.Linear(4, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden, elementwise_affine=False),
        )
        self.token_norm = nn.LayerNorm(hidden)
        self.target_token = nn.Parameter(torch.empty(1, 1, hidden))
        nn.init.normal_(self.target_token, std=0.02)

        layer = CandidateEncoderLayer(
            hidden,
            heads,
            ffn,
            dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, layers, norm=nn.LayerNorm(hidden), enable_nested_tensor=False
        )
        # The encoder clones its template. Initialize the cloned layers independently.
        for block in self.encoder.layers:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            for linear in (block.self_attn.out_proj, block.linear1, block.linear2):
                nn.init.xavier_uniform_(linear.weight)
                nn.init.zeros_(linear.bias)
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.key = nn.Linear(hidden, hidden, bias=False)

    def forward(self, points, features, mask):
        """Return logits, probabilities, the selected index, and the local point."""
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError("Candidate points must have shape [B, N, 3]")
        if features.shape != (*points.shape[:2], self.feature_dim):
            raise ValueError("Features must match the batch and candidate dimensions")
        if (
            mask.dtype != torch.bool
            or mask.shape != points.shape[:2]
            or not mask.any(-1).all()
        ):
            raise ValueError("Each occupant requires at least one unmasked candidate")

        # Clear padding before encoding so arbitrary values cannot leak into attention.
        points = torch.where(mask[..., None], points, torch.zeros_like(points))
        features = torch.where(mask[..., None], features, torch.zeros_like(features))
        if not torch.isfinite(points).all() or not torch.isfinite(features).all():
            raise ValueError("Valid candidates and features must be finite")
        appearance = self.feature_projection(self.feature_norm(features))
        candidates = self.token_norm(appearance + self.position(points))
        target_token = self.target_token.expand(len(points), -1, -1)
        sequence = torch.cat((target_token, candidates), dim=1)
        padding = torch.cat((torch.zeros_like(mask[:, :1]), ~mask), dim=1)
        encoded = self.encoder(sequence, src_key_padding_mask=padding)
        target, candidate_tokens = encoded[:, 0], encoded[:, 1:]
        logits = torch.einsum(
            "bd,bnd->bn", self.query(target), self.key(candidate_tokens)
        )
        logits = (logits / math.sqrt(candidates.shape[-1])).masked_fill(
            ~mask, -torch.inf
        )

        index = logits.argmax(dim=-1)
        selected = points[torch.arange(len(points), device=points.device), index]
        return dict(
            logits=logits, probability=logits.softmax(-1), index=index, point=selected
        )
