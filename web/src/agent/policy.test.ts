import { describe, expect, it } from 'vitest';
import spec from '../../../shared/sim_spec.json';
import { metaMismatch } from './policy';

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
