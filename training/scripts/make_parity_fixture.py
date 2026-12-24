"""Write shared/fixtures/parity_v5.json: a boulder, an action sequence, and the masks/observations/
rewards/events Python produced. web/src/sim/ClimbSim.test.ts replays it and must match.
masks[t] is the per-limb valid mask BEFORE action t (masks has one more entry: the final state),
so feasibility parity (body pose + foot rule + no crossing + dynos) is checked at every step.

Run after ANY change to sim.py or sim_spec.json.
"""
import json
from pathlib import Path

from climb.boulder import make_boulder
from climb.sim import SPEC, ClimbSim, InfeasibleStart

OUT = Path(__file__).resolve().parents[2] / "shared" / "fixtures" / "parity_v5.json"
INVALID_AT = 4  # at this step feed an action that is masked out, to check the 'invalid' path


class Draws:
    """Scripted rng: returns 1.0 (never falls / never fails a landing) unless a value was queued.
    Every value handed out is recorded in `used`, in order; the TS test replays exactly that list."""

    def __init__(self):
        self.queue: list[float] = []
        self.used: list[float] = []

    def __call__(self) -> float:
        v = self.queue.pop(0) if self.queue else 1.0
        self.used.append(v)
        return v


def _new_sim(b, draws):
    return ClimbSim(b.positions, b.normals, b.quality, rng=draws)


def run(b, max_steps: int, invalid_at: int | None, fail_last_dyno_at: int | None) -> dict:
    """Heuristic episode. invalid_at: feed a masked action at that step. fail_last_dyno_at: if the
    heuristic's action at that step index is a dyno, queue draws [1.0, 0.0] so the fall check passes
    and the landing check fails (event 'dyno_fail')."""
    draws = Draws()
    sim = _new_sim(b, draws)
    obs, masks, energies = [sim.observation().tolist()], [sim.valid_mask().tolist()], [sim.energy]
    actions, rewards, events = [], [], []
    for t in range(max_steps):
        if t == invalid_at:
            a = [a for a, ok in enumerate(sim.valid_mask().tolist()) if not ok][0]
        else:
            a = sim.heuristic_action()
            if fail_last_dyno_at is not None and t == fail_last_dyno_at and sim.move_kind(a) == "dyno":
                draws.queue = [1.0, 0.0]
        r, term, trunc, info = sim.step(a)
        actions.append(a)
        rewards.append(r)
        events.append(info["event"])
        obs.append(sim.observation().tolist())
        masks.append(sim.valid_mask().tolist())
        energies.append(sim.energy)
        if term or trunc:
            break
    return {"actions": actions, "obs": obs, "masks": masks, "rewards": rewards, "events": events,
            "energies": energies, "rng": draws.used}


def main() -> None:
    # Pick the first boulder whose heuristic climb (no falls) has >= 2 dynos in its first 40 steps
    # and whose longer climb ends 'pumped' (so the fixture covers dyno, dyno_fail and pumped).
    for seed in range(400):
        b = make_boulder(seed, n_holds=SPEC["default_n_holds"])
        try:
            probe = run(b, 40, None, None)
            pump = run(b, 80, None, None)
        except InfeasibleStart:
            continue
        if probe["events"].count("dyno") >= 2 and pump["events"][-1] == "pumped":
            break
    else:
        raise SystemExit("no boulder with dynos and a pumped ending found")
    # main episode: ends with a forced dyno_fail at the last dyno of the probe
    inv = run(b, 41, INVALID_AT, None)  # same path with the invalid action inserted
    last_dyno = max(t for t, e in enumerate(inv["events"]) if e == "dyno")
    main_ep = run(b, 41, INVALID_AT, last_dyno)
    assert main_ep["events"][-1] == "dyno_fail" and "invalid" in main_ep["events"]
    out = {"boulder": b.to_json(), **main_ep, "pump": pump}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out))
    print(f"wrote {OUT} (main {len(main_ep['actions'])} steps, events: {sorted(set(main_ep['events']))}, "
          f"last {main_ep['events'][-1]}; pump {len(pump['actions'])} steps, last {pump['events'][-1]}; "
          f"dynos {main_ep['events'].count('dyno') + pump['events'].count('dyno')})")


if __name__ == "__main__":
    main()
