import math


def wsd_scale(
    tokens_seen,
    total_tokens,
    warmup_tokens=0,
    decay_tokens=0,
    decay_style="linear",
    min_lr_ratio=0.1,
    cooldown_only=False,
):
    if cooldown_only:
        warmup_tokens, decay_tokens = 0, total_tokens
    if (
        total_tokens <= 0
        or min(warmup_tokens, decay_tokens) < 0
        or warmup_tokens + decay_tokens > total_tokens
        or not 0 <= min_lr_ratio <= 1
    ):
        raise ValueError("Invalid token schedule")
    if tokens_seen < warmup_tokens:
        return max(0, tokens_seen) / warmup_tokens
    if not decay_tokens or tokens_seen <= total_tokens - decay_tokens:
        return 1.0
    t = min(1.0, (tokens_seen - total_tokens + decay_tokens) / decay_tokens)
    factor = {
        "linear": 1 - t,
        "1-sqrt": 1 - math.sqrt(t),
        "cosine": 0.5 * (1 + math.cos(math.pi * t)),
    }[decay_style]
    return min_lr_ratio + (1 - min_lr_ratio) * factor
