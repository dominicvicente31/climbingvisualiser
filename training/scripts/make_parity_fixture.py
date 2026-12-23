"""Write shared/fixtures/parity_v3.json: a boulder, an action sequence, and the masks/observations/
rewards/events Python produced. web/src/sim/ClimbSim.test.ts replays it and must match.
masks[t] is the per-limb valid mask BEFORE action t (masks has one more entry: the final state),
so feasibility parity (reach + body pose + no crossing) is checked at every step.

Run after ANY change to sim.py or sim_spec.json.
"""
import json
from pathlib import Path

from climb.boulder import make_boulder
from climb.sim import SPEC, ClimbSim, InfeasibleStart

OUT = Path(__file__).resolve().parents[2] / "shared" / "fixtures" / "parity_v3.json"
INVALID_AT = 4  # at this step feed an action that is masked out, to check the 'invalid' path


def _new_sim(b):
    return ClimbSim(b.positions, b.normals, b.quality, rng=lambda: 1.0)  # never falls -> deterministic


def main() -> None:
    # pick the first boulder whose heuristic climb is long enough to exercise many moves
    for seed in range(200):
        b = make_boulder(seed, n_holds=SPEC["default_n_holds"])
        try:
            sim = _new_sim(b)
        except InfeasibleStart:
            continue
        n = 0
        while n < 40:
            _, term, trunc, _ = sim.step(sim.heuristic_action())
            n += 1
            if term or trunc:
                break
        if n >= 9:
            break
    sim = _new_sim(b)
    obs, masks, actions, rewards, events = [sim.observation().tolist()], [sim.valid_mask().tolist()], [], [], []
    for t in range(41):
        if t == INVALID_AT:
            masked = [a for a, ok in enumerate(sim.valid_mask().tolist()) if not ok]
            a = masked[0]
        else:
            a = sim.heuristic_action()
        r, term, trunc, info = sim.step(a)
        actions.append(a)
        rewards.append(r)
        events.append(info["event"])
        obs.append(sim.observation().tolist())
        masks.append(sim.valid_mask().tolist())
        if term or trunc:
            break
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {"boulder": b.to_json(), "actions": actions, "obs": obs, "masks": masks, "rewards": rewards, "events": events}
        )
    )
    print(f"wrote {OUT} ({len(actions)} steps, last event: {events[-1]}, invalid steps: {events.count('invalid')})")


if __name__ == "__main__":
    main()
