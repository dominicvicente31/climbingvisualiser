import spec from '../../../shared/sim_spec.json';
import { N_ACTIONS, OBS_DIM, type ClimbSim } from '../sim/ClimbSim';

/** climber.meta.json, written next to the model by training/climb/export_onnx.py. */
export interface ModelMeta {
  spec_version: number;
  obs_dim: number;
  n_actions: number;
  heldout?: { success_rate: number; episodes: number; mean_steps_to_top: number | null };
}

/** A model is only usable if it was trained against this exact sim spec. Returns a reason if not. */
export function metaMismatch(meta: Partial<ModelMeta> | null): string | null {
  if (!meta) return 'missing climber.meta.json';
  if (meta.spec_version !== spec.version) return `model spec v${meta.spec_version}, sim spec v${spec.version}`;
  if (meta.obs_dim !== OBS_DIM || meta.n_actions !== N_ACTIONS) return 'obs/action shape mismatch';
  return null;
}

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
  private constructor(
    private ort: Ort,
    private session: import('onnxruntime-web').InferenceSession,
    readonly meta: ModelMeta,
  ) {}

  static async load(url: string): Promise<OnnxPolicy | null> {
    try {
      // Check the meta before pulling in onnxruntime: a stale model must never drive the climber.
      const res = await fetch(url.replace(/\.onnx$/, '.meta.json'));
      const meta = res.ok ? ((await res.json()) as ModelMeta) : null;
      const why = metaMismatch(meta);
      if (why) {
        console.warn(`[boulder-climber] ignoring ${url}: ${why}`);
        return null;
      }
      const ort = await import('onnxruntime-web');
      const session = await ort.InferenceSession.create(url);
      return new OnnxPolicy(ort, session, meta!);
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
