"""Batch same-sized images and select a batch size with GPU memory headroom."""

from collections import deque

import numpy as np
import torch


def bounded_map(function, items, executor, window):
    if window < 1:
        raise ValueError("Prefetch window must be positive")
    source = iter(items)
    pending = deque()
    for _ in range(window):
        try:
            pending.append(executor.submit(function, next(source)))
        except StopIteration:
            break
    while pending:
        result = pending.popleft().result()
        try:
            pending.append(executor.submit(function, next(source)))
        except StopIteration:
            pass
        yield result


def select_plateau(trials, speed_key, plateau_fraction=0.03):
    if not trials:
        raise ValueError("No safe throughput measurements")
    peak = max(t[speed_key] for t in trials)
    return min(
        (t for t in trials if t[speed_key] >= peak * (1 - plateau_fraction)),
        key=lambda t: t["batch"],
    )


def image_batch(images, device="cuda", normalize=False):
    pixels = np.stack(
        [np.ascontiguousarray(image[..., ::-1].transpose(2, 0, 1)) for image in images]
    )
    value = torch.from_numpy(pixels)
    if device == "cuda":
        value = value.pin_memory()
    value = value.to(device, non_blocking=device == "cuda").float() / 255
    if normalize:
        value = (
            value - value.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        ) / value.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return value
