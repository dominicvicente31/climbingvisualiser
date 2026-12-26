import spec from '../../../shared/sim_spec.json';
import { N_ACTIONS, OBS_DIM, type ClimbSim } from '../sim/ClimbSim';
import { Mlp, type MlpWeightsJson } from './mlp';

/** climber.meta.json, written next to the model by training/climb/export_onnx.py. */
export interface ModelMeta {
  spec_version: number;
  obs_dim: number;
  n_actions: number;
  heldout?: HeldoutStats;
  /** the heuristic baseline on the same held-out boulders */
  baseline_heldout?: HeldoutStats;
}

export interface HeldoutStats {
  success_rate: number;
  episodes: number;
  mean_steps_to_top: number | null;
}

/** One line for the UI: the model's held-out top-out rate, next to the heuristic's when known. */
export function heldoutSummary(meta: Pick<ModelMeta, 'heldout' | 'baseline_heldout'>): string | null {
  if (!meta.heldout) return null;
  const pct = (s: HeldoutStats) => `${Math.round(s.success_rate * 100)}%`;
  const vs = meta.baseline_heldout ? ` vs heuristic ${pct(meta.baseline_heldout)}` : '';
  return `Held-out boulders: tops out ${pct(meta.heldout)}${vs} (${meta.heldout.episodes} climbs)`;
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

/** Highest-logit action among the valid ones, exactly as training masked it. */
export function maskedArgmax(logits: ArrayLike<number>, mask: boolean[]): number {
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

/** The trained policy run from climber.weights.json with a plain-JS forward pass (no onnxruntime). */
export class MlpPolicy implements Policy {
  readonly name = 'trained policy';
  constructor(private mlp: Mlp, readonly meta: ModelMeta) {}

  async act(sim: ClimbSim): Promise<number> {
    return maskedArgmax(this.mlp.forward(sim.observation()), sim.validMask());
  }
}

type Ort = typeof import('onnxruntime-web');

/** onnxruntime only for a model published without climber.weights.json. The library build loads it
 * from the CDN (pinned version) so dist-lib never carries the ~80 MB inlined-wasm bundle. */
async function loadOrt(): Promise<Ort> {
  if (import.meta.env.MODE === 'lib') {
    const ort: Ort = await import(/* @vite-ignore */ `${ORT_CDN}ort.wasm.min.mjs`);
    ort.env.wasm.wasmPaths = ORT_CDN;
    ort.env.wasm.numThreads = 1; // static hosts rarely send COOP/COEP, which threads need
    return ort;
  }
  return import('onnxruntime-web');
}
const ORT_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

/** Runs the exported MaskablePPO policy with onnxruntime (obs -> logits), masking invalid actions. */
export class OnnxPolicy implements Policy {
  readonly name = 'trained policy (ONNX)';
  constructor(
    private ort: Ort,
    private session: import('onnxruntime-web').InferenceSession,
    readonly meta: ModelMeta,
  ) {}

  async act(sim: ClimbSim): Promise<number> {
    const obs = sim.observation();
    const out = await this.session.run({ obs: new this.ort.Tensor('float32', obs, [1, obs.length]) });
    return maskedArgmax(out.logits.data as Float32Array, sim.validMask());
  }
}

export type TrainedPolicy = MlpPolicy | OnnxPolicy;

export function isTrainedPolicy(p: Policy | undefined): p is TrainedPolicy {
  return p instanceof MlpPolicy || p instanceof OnnxPolicy;
}

/**
 * climber.meta.json is checked first: a model trained on another sim spec must never drive the
 * climber. Then climber.weights.json (plain JS, preferred), else climber.onnx via onnxruntime.
 */
export async function loadTrainedPolicy(url: string): Promise<TrainedPolicy | null> {
  try {
    const res = await fetch(url.replace(/\.onnx$/, '.meta.json'));
    const meta = res.ok ? ((await res.json()) as ModelMeta) : null;
    const why = metaMismatch(meta);
    if (why) {
      console.warn(`[boulder-climber] ignoring ${url}: ${why}`);
      return null;
    }
    const wres = await fetch(url.replace(/\.onnx$/, '.weights.json')).catch(() => null);
    if (wres?.ok) {
      const weights = (await wres.json()) as MlpWeightsJson;
      if (weights.spec_version === meta!.spec_version && weights.obs_dim === OBS_DIM && weights.n_actions === N_ACTIONS) {
        return new MlpPolicy(new Mlp(weights), meta!);
      }
      console.warn('[boulder-climber] climber.weights.json does not match the meta; using ONNX');
    }
    const ort = await loadOrt();
    return new OnnxPolicy(ort, await ort.InferenceSession.create(url), meta!);
  } catch {
    return null; // missing/invalid model -> caller falls back to the heuristic
  }
}

export async function loadPolicy(modelUrl?: string): Promise<Policy> {
  if (modelUrl) {
    const p = await loadTrainedPolicy(modelUrl);
    if (p) return p;
  }
  return new HeuristicPolicy();
}
