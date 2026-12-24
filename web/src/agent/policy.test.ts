import { describe, expect, it } from 'vitest';
import spec from '../../../shared/sim_spec.json';
import { heldoutSummary, metaMismatch } from './policy';

const ok = { spec_version: spec.version, obs_dim: spec.obs_dim, n_actions: spec.n_actions };

describe('model meta check', () => {
  it('accepts a model trained on the current spec', () => {
    expect(metaMismatch(ok)).toBeNull();
  });

  it('rejects a missing meta file', () => {
    expect(metaMismatch(null)).toMatch(/missing/);
  });

  it('rejects a model from an older spec version', () => {
    expect(metaMismatch({ ...ok, spec_version: spec.version - 1 })).toMatch(/spec v/);
  });

  it('rejects a shape mismatch', () => {
    expect(metaMismatch({ ...ok, obs_dim: ok.obs_dim + 1 })).toMatch(/shape/);
  });
});

describe('held-out summary line', () => {
  const stats = (success_rate: number) => ({ success_rate, episodes: 200, mean_steps_to_top: 30 });

  it('shows the model next to the heuristic', () => {
    expect(heldoutSummary({ heldout: stats(0.625), baseline_heldout: stats(0.54) })).toBe(
      'Held-out boulders: tops out 63% vs heuristic 54% (200 climbs)',
    );
  });

  it('shows the model alone when no baseline was exported', () => {
    expect(heldoutSummary({ heldout: stats(0.7) })).toBe('Held-out boulders: tops out 70% (200 climbs)');
  });

  it('shows nothing without held-out stats', () => {
    expect(heldoutSummary({})).toBeNull();
  });
});
