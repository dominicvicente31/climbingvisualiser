# Experiments log

Runs are git-ignored (training/runs/). Selection is by VAL only; held-out is reported once for the final model.

## Spec v2: fall_base retune (heuristic, VAL seeds, 200 episodes)

| fall_base | heuristic val success | mean steps to top |
|-----------|-----------------------|-------------------|
| 0.15 (old) | 0.200 | 20.2 |
| 0.10 | 0.320 | 20.7 |
| 0.07 | 0.365 | 20.8 |
| 0.05 | 0.380 | 20.8 |
| 0.04 (chosen) | 0.420 | 20.9 |
| 0.03 | 0.460 | 20.9 |
| 0.02 | 0.475 | 20.8 |
| 0.01 | 0.505 | 20.9 |
| 0.00 | 0.585 | 21.0 |

The 0.70-0.80 val target is unreachable via fall_base: even with no falls the heuristic tops out at 0.585
(the remaining failures are stuck/truncated episodes, not falls). fall_unstable never fires for the heuristic
(4 limbs attached leaves 3 remaining), so it is not a lever.

Chosen 0.04 from the principle "preserve v1 per-climb fall survival": moves per climb went ~5 -> ~20, so
p = 1 - 0.85^(5/20) = 0.040. Value-only change, no version bump (obs/action layout unchanged). Held-out was not
used. NOTE: superseded by spec v3 (feasibility rule); re-tune/re-verify there.

## Throughput benchmark (MaskablePPO MlpPolicy, n_steps 2048, ~20k steps per 4 envs, no eval)

| vec | n_envs | torch threads | fps |
|-----|--------|---------------|-----|
| dummy | 4 | 1 | 593 |
| subproc | 8 | 1 | 661 |
| subproc | 12 | 1 | **677** |
| subproc | 8 | 2 | 524 |
| subproc | 12 | 4 | 506 |

Fastest: `--vec subproc --n-envs 12 --torch-threads 1` (~680 fps, ~25 min per 1M steps).
Earlier run with torch's default thread count (16) plus 12 workers oversubscribed the CPU and ran at ~12 fps.
`train.py` now defaults `--torch-threads 1`.

Eval note: `train.py` now evaluates 1,000 val episodes at the end and held-out only with `--heldout`.

## Spec v3/v4: feasible moves (fall_base 0.016)

fall_base re-swept on VAL with the v3 heuristic (falls-off ceiling now 96%). 0.016 gives heuristic val
0.755 (200 eps), close to v1's 0.77, so per-climb difficulty matches v1. Value-only change.

| run | spec | change | val success | mean steps to top | wall time |
|-----|------|--------|-------------|-------------------|-----------|
| heuristic | v3/v4 | baseline | 0.789 (1,000 eps) | 34.0 | n/a |
| v3-base | v3 | defaults, 1M steps, 8 dummy envs | 0.315 (200 eps) | 26.9 | ~100 min (36 min lost to laptop standby) |
| v3-base, sampled | v3 | same model, deterministic=False | 0.700 (200 eps) | n/a | n/a |
| v4-base | v4 | revisit moves masked, 1M steps, 8 subproc envs | **0.789** (1,000 eps) | 32.4 | ~35 min |
| v4-3m | v4 | v4-base + 2M steps (`--resume`) | 0.787 (1,000 eps) | 32.7 | ~75 min |

Why v4: deterministic v3-base revisited poses 11,800 times over 200 val climbs (44 truncated). The heuristic
already skipped revisits internally; v4 puts that rule in valid_mask so the memoryless policy gets it too.
The heuristic's choices are unchanged by v4.

Selected (VAL): v4-base (ties v4-3m at a third of the training). Held-out, 1,000 episodes, reported once:

| policy | held-out success | mean steps to top |
|--------|------------------|-------------------|
| heuristic | 0.777 | 35.1 |
| v4-base | 0.789 | 32.4 |

+1.2 points is inside the noise (SE of the difference ~1.8 points): the model matches the heuristic, it does
not clearly beat it, so it was not exported. Side-effect held-out prints from the old train.py (v3-base 0.40,
v4-base 0.755 at 200 eps) were not used for any choice.

Why it plateaus (VAL, 1,000 climbs, deterministic):

| | heuristic | v4-3m |
|---|---|---|
| topout | 789 | 787 |
| fall | 191 | 209 |
| stuck + truncated | 20 | 4 |
| moves per climb | 35.2 | 31.2 |
| mean quality of attached holds | 0.680 | 0.607 |

The model climbs faster on worse holds; the extra falls cancel the saved moves. At fall_base 0.016 a hold's
quality barely changes the per-move fall chance, so greedy is near-optimal and there is little to learn.
A task where planning pays (quality mattering more, or dead ends greedy walks into) is needed to show a gap.

Laptop note: Windows Modern Standby on battery paused both early runs (14:56 and 16:23-16:59). Train plugged in
with standby blocked (SetThreadExecutionState), then subproc envs are safe and ~2.5x faster.
