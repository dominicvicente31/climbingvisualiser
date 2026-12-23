"""Write shared/fixtures/parity_v2.json: a boulder, a heuristic action sequence, and the
observations/rewards Python produced. web/src/sim/ClimbSim.test.ts replays it and must match.

Run after ANY change to sim.py or sim_spec.json.
"""
import json
from pathlib import Path

from climb.boulder import make_boulder
from climb.sim import SPEC, ClimbSim

OUT = Path(__file__).resolve().parents[2] / "shared" / "fixtures" / "parity_v2.json"


def main() -> None:
    # pick the first boulder whose heuristic climb is long enough to exercise many moves
    for seed in range(200):
        b = make_boulder(seed, n_holds=SPEC["default_n_holds"])
        sim = ClimbSim(b.positions, b.normals, b.quality, rng=lambda: 1.0)  # never falls -> deterministic
        n = 0
        while n < 40:
            _, term, trunc, _ = sim.step(sim.heuristic_action())
            n += 1
            if term or trunc:
                break
        if n >= 9:
            break
    sim = ClimbSim(b.positions, b.normals, b.quality, rng=lambda: 1.0)
    obs, actions, rewards, events = [sim.observation().tolist()], [], [], []
    for _ in range(40):
        a = sim.heuristic_action()
        r, term, trunc, info = sim.step(a)
        actions.append(a)
        rewards.append(r)
        events.append(info["event"])
        obs.append(sim.observation().tolist())
        if term or trunc:
            break
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"boulder": b.to_json(), "actions": actions, "obs": obs, "rewards": rewards, "events": events}))
    print(f"wrote {OUT} ({len(actions)} steps, last event: {events[-1]})")


if __name__ == "__main__":
    main()
