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

Eval note: `train.py` evaluates 200 val + 200 held-out episodes at the end; this takes minutes.
