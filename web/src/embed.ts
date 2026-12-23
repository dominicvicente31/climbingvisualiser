import './styles.css';
import { DEFAULT_PARAMS, generateBoulder, type BoulderParams } from './boulder/generator';
import { loadPolicy, type Policy } from './agent/policy';
import { BoulderScene } from './scene/BoulderScene';
import { ClimbSim } from './sim/ClimbSim';
import { mulberry32 } from './boulder/noise';

export interface BoulderClimberOptions {
  /** URL of the exported ONNX policy. Omit/missing -> heuristic baseline. */
  modelUrl?: string;
  seed?: number;
  showControls?: boolean;
  stepMs?: number;
}

export interface BoulderClimberHandle {
  newBoulder(seed?: number): void;
  restart(): void;
  dispose(): void;
}

/**
 * The public entry point. This is what your website imports:
 *   import { mountBoulderClimber } from './boulder-climber.js'
 *   mountBoulderClimber(document.querySelector('#climber'), { modelUrl: '/models/climber.onnx' })
 */
export function mountBoulderClimber(container: HTMLElement, opts: BoulderClimberOptions = {}): BoulderClimberHandle {
  container.classList.add('bc-root');
  const stage = document.createElement('div');
  stage.className = 'bc-stage';
  container.appendChild(stage);
  const scene = new BoulderScene(stage);

  let params: BoulderParams = { ...DEFAULT_PARAMS, seed: opts.seed ?? DEFAULT_PARAMS.seed };
  let sim: ClimbSim;
  let policy: Policy | undefined;
  let timer: number | undefined;
  let paused = false;
  let disposed = false;
  let status!: HTMLElement;

  const setStatus = (s: string) => status && (status.textContent = s);

  function build(): void {
    const g = generateBoulder(params);
    scene.setBoulder(g);
    sim = new ClimbSim(g.holds, mulberry32(params.seed + 12345));
    scene.syncClimber(sim, true);
    setStatus(`${policy?.name ?? 'loading policy…'} · seed ${params.seed} · ${g.holds.length} holds`);
  }

  function schedule(ms: number): void {
    window.clearTimeout(timer);
    timer = window.setTimeout(loop, ms);
  }

  async function loop(): Promise<void> {
    if (disposed) return;
    if (paused || !policy) return schedule(300);
    const a = await policy.act(sim);
    const r = sim.step(a);
    scene.syncClimber(sim);
    setStatus(`${policy.name} · seed ${params.seed} · step ${sim.steps} · ${r.event}`);
    if (r.terminated || r.truncated) {
      sim.reset();
      scene.syncClimber(sim, true);
      return schedule(1500);
    }
    schedule(opts.stepMs ?? 450);
  }

  function newBoulder(seed?: number): void {
    params = { ...params, seed: seed ?? Math.floor(Math.random() * 1e6) };
    build();
  }

  if (opts.showControls !== false) {
    const panel = document.createElement('div');
    panel.className = 'bc-panel';
    panel.innerHTML = `
      <button data-a="new">New boulder</button>
      <button data-a="restart">Restart climb</button>
      <button data-a="pause">Pause</button>
      <label>Roughness <input data-p="roughness" type="range" min="0" max="0.8" step="0.05" value="${params.roughness}"></label>
      <label>Elongation <input data-p="elongation" type="range" min="0.7" max="1.6" step="0.05" value="${params.elongation}"></label>
      <div class="bc-status"></div>`;
    container.appendChild(panel);
    status = panel.querySelector('.bc-status') as HTMLElement;
    panel.addEventListener('click', (e) => {
      const a = (e.target as HTMLElement).dataset.a;
      if (a === 'new') newBoulder();
      if (a === 'restart') handle.restart();
      if (a === 'pause') {
        paused = !paused;
        (e.target as HTMLElement).textContent = paused ? 'Resume' : 'Pause';
      }
    });
    panel.addEventListener('change', (e) => {
      const el = e.target as HTMLInputElement;
      const key = el.dataset.p as 'roughness' | 'elongation' | undefined;
      if (key) {
        params = { ...params, [key]: Number(el.value) };
        build();
      }
    });
  }

  const handle: BoulderClimberHandle = {
    newBoulder,
    restart() {
      sim.reset();
      scene.syncClimber(sim, true);
    },
    dispose() {
      disposed = true;
      window.clearTimeout(timer);
      scene.dispose();
      container.innerHTML = '';
      container.classList.remove('bc-root');
    },
  };

  build();
  loadPolicy(opts.modelUrl).then((p) => {
    policy = p;
    setStatus(`${p.name} · seed ${params.seed}`);
    schedule(800);
  });
  return handle;
}
