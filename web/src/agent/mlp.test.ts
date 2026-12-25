import { describe, expect, it } from 'vitest';
import fixture from '../../../shared/fixtures/mlp_v1.json';
import { Mlp, type MlpWeightsJson } from './mlp';
import { maskedArgmax } from './policy';

describe('plain-JS policy network (climber.weights.json)', () => {
  it('matches the numpy forward pass from training/scripts/make_mlp_fixture.py', () => {
    const mlp = new Mlp(fixture.weights as MlpWeightsJson);
    fixture.inputs.forEach((x, i) => {
      const got = mlp.forward(x);
      expect(got.length).toBe(fixture.logits[i].length);
      got.forEach((v, k) => expect(Math.abs(v - fixture.logits[i][k])).toBeLessThan(1e-5));
    });
  });

  it('rejects weights whose byte length does not match the layer shape', () => {
    const bad = structuredClone(fixture.weights) as MlpWeightsJson;
    bad.layers[0].w = bad.layers[1].w; // 5x5 floats where 5x7 are expected
    expect(() => new Mlp(bad)).toThrow(/expected/);
  });

  it('picks the highest logit among valid actions only', () => {
    const logits = new Float32Array(96).fill(0);
    logits[3] = 9;
    logits[40] = 5;
    const mask = Array.from({ length: 96 }, (_, a) => a !== 3);
    expect(maskedArgmax(logits, mask)).toBe(40);
  });
});
