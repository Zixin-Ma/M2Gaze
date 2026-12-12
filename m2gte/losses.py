"""M2GTE 3D supervision with expected risk and GCD ranking."""

import math

import torch
from torch.nn import functional as F


def m2gte_loss(
    logits,
    points,
    target,
    mask,
    *,
    gt_range,
    gt_direction_local,
    angle_weight=0.2,
    angle_scale_deg=10.0,
    lambda_gcd=0.1,
    tau_d=0.05,
    max_pairs=2048,
    min_pair_gap=0.005,
    anchor_relative_band=0.01,
    max_anchors=16,
    hard_negative_fraction=0.5,
    max_margin=4.0,
    risk_weight=1.0,
):
    """Compute 3D expected risk plus geometric cost-aware ranking.

    `target` and `gt_direction_local` are [B, 3] tensors in the predicted-eye
    frame. `gt_range` is [B] and measures each annotated eye-to-target distance.
    All geometric costs and ranking calculations use float32.
    """
    points = torch.where(mask[..., None], points.float(), 0.0)
    relative_distance = (points - target[:, None].float()).norm(dim=-1)
    relative_distance = relative_distance / gt_range.float()[:, None].clamp_min(1e-6)
    direction = F.normalize(points, dim=-1, eps=1e-8)
    gt = F.normalize(gt_direction_local.float(), dim=-1, eps=1e-8)[:, None]
    cross = torch.linalg.cross(direction, gt.expand_as(direction), dim=-1).norm(dim=-1)
    dot = (direction * gt).sum(dim=-1).clamp(-1, 1)
    angle_deg = torch.atan2(cross, dot) * (180.0 / math.pi)
    cost = relative_distance + angle_weight * angle_deg / angle_scale_deg

    scores = logits.float().masked_fill(~mask, -torch.inf)
    risk = (scores.softmax(-1) * cost.masked_fill(~mask, 0)).sum(dim=-1)
    masked_cost = cost.masked_fill(~mask, torch.inf)
    order = torch.argsort(masked_cost, stable=True)
    sorted_cost, sorted_scores = masked_cost.gather(1, order), scores.gather(1, order)

    # The anchor band is measured from the minimum candidate cost in each event.
    near = (sorted_cost <= sorted_cost[:, :1] + anchor_relative_band) & torch.isfinite(
        sorted_cost
    )
    anchors = min(max_anchors, max_pairs, points.shape[1])
    anchor_valid = near[:, :anchors]
    anchor_count = anchor_valid.sum(-1).clamp_min(1)
    slots = torch.arange(anchors, device=points.device)[None]
    budget = max_pairs // anchor_count[:, None] + (
        slots < (max_pairs % anchor_count)[:, None]
    )
    gap = sorted_cost[:, None] - sorted_cost[:, :anchors, None]
    eligible = (
        (~near[:, None])
        & (sorted_cost[:, None] > sorted_cost[:, :anchors, None] + min_pair_gap)
        & torch.isfinite(sorted_cost[:, None])
        & anchor_valid[:, :, None]
    )
    pair_count = torch.minimum(eligible.sum(-1), budget)

    # Fill the budget with high-score negatives, then sample the remaining cost ranks.
    hard_count = torch.floor(pair_count * hard_negative_fraction + 0.5).long()
    pool_scores = (
        sorted_scores[:, None]
        .expand(-1, anchors, -1)
        .masked_fill(~eligible, -torch.inf)
    )
    score_order = torch.argsort(pool_scores, descending=True, stable=True)
    ranks = torch.arange(points.shape[1], device=points.device)[None, None]
    hard = (
        torch.zeros_like(eligible).scatter(
            2, score_order, ranks < hard_count[:, :, None]
        )
        & eligible
    )
    remaining = eligible & ~hard
    remaining_order = torch.argsort((~remaining).long(), stable=True)
    quota = pair_count - hard_count
    rank_positions = ((2 * ranks + 1) * remaining.sum(-1, keepdim=True)) // (
        2 * quota.clamp_min(1)[:, :, None]
    )
    sampled = remaining_order.gather(2, rank_positions.clamp_max(points.shape[1] - 1))
    weights = torch.zeros_like(pool_scores).scatter_add(
        2, sampled, (ranks < quota[:, :, None]).float()
    )
    weights = weights + hard.float()

    margin = (gap / tau_d).clamp_max(max_margin)
    score_gap = sorted_scores[:, :anchors, None] - sorted_scores[:, None]
    pair_loss = F.softplus(torch.where(weights > 0, margin - score_gap, 0.0))
    per_anchor = (pair_loss * weights).sum(-1) / pair_count.clamp_min(1)
    used = pair_count > 0
    gcd = (per_anchor * used).sum(-1) / used.sum(-1).clamp_min(1)
    return dict(
        total=(risk_weight * risk + lambda_gcd * gcd).mean(),
        risk=risk.mean(),
        gcd=gcd.mean(),
        pairs=pair_count.sum(),
    )
