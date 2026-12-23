"""Train / val / held-out splits. Held-out boulders are NEVER used for training or tuning.
Tune against VAL_SEEDS (never trained on); the success rate on HELDOUT_SEEDS (or held-out
scanned rocks) is the headline number."""
import hashlib

TRAIN_SEEDS = (0, 100_000)
VAL_SEEDS = (500_000, 500_200)
HELDOUT_SEEDS = (1_000_000, 1_000_200)


def is_heldout_name(name: str, frac: float = 0.2) -> bool:
    """Deterministic split for scanned rocks, keyed on the file name so it never changes."""
    h = int(hashlib.sha256(name.encode()).hexdigest(), 16) % 1000
    return h < frac * 1000
