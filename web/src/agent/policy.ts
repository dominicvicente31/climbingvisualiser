import { N_ACTIONS, type ClimbSim } from '../sim/ClimbSim';

export interface Policy {
  readonly name: string;
  act(sim: ClimbSim): Promise<number>;
}

/** Greedy baseline. Always available, so the demo works before any model is trained. */
export class HeuristicPolicy implements Policy {
  readonly name = 'heuristic baseline';
  async act(sim: ClimbSim): Promise<number> {
    return sim.heuristicAction();
  }
}

type Ort = typeof import('onnxruntime-web');

/** Runs the exported MaskablePPO policy in the browser (obs -> logits), masking invalid actions. */
export class OnnxPolicy implements Policy {
  readonly name = 'trained policy (ONNX)';
  private constructor(private ort: Ort, private session: import('onnxruntime-web').InferenceSession) {}

  static async load(url: string): Promise<OnnxPolicy | null> {
    try {
      const ort = await import('onnxruntime-web');
      const session = await ort.InferenceSession.create(url);
      return new OnnxPolicy(ort, session);
    } catch {
      return null; // missing/invalid model -> caller falls back to the heuristic
    }
  }

  async act(sim: ClimbSim): Promise<number> {
    const obs = sim.observation();
    const out = await this.session.run({ obs: new this.ort.Tensor('float32', obs, [1, obs.length]) });
    const logits = out.logits.data as Float32Array;
    const mask = sim.validMask();
    let best = -Infinity;
    let bestA = 0;
    for (let a = 0; a < N_ACTIONS; a++) {
      if (mask[a] && logits[a] > best) {
        best = logits[a];
        bestA = a;
      }
    }
    return bestA;
  }
}

export async function loadPolicy(modelUrl?: string): Promise<Policy> {
  if (modelUrl) {
    const p = await OnnxPolicy.load(modelUrl);
    if (p) return p;
  }
  return new HeuristicPolicy();
}
