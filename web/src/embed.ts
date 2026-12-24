import './styles.css';
import { DEFAULT_PARAMS, generateBoulder, type BoulderParams } from './boulder/generator';
import { OnnxPolicy, heldoutSummary, loadPolicy, type Policy } from './agent/policy';
import { BoulderScene } from './scene/BoulderScene';
import { ClimbSim, InfeasibleStartError } from './sim/ClimbSim';
import { mulberry32 } from './boulder/noise';
import type { DotStyle } from './scene/dots';
import type { ClimberStyle } from './climber/ClimberRig';

export { DOT_STYLE, type DotStyle } from './scene/dots';

/** Length of the rigid fall animation before the climb resets (skipped under prefers-reduced-motion). */
const FALL_MS = 1100;
/** Containers narrower than this start with the controls panel collapsed. */
const NARROW_PANEL_PX = 560;
/** Sim events that end with the climber coming off the wall. */
const FALL_EVENTS = new Set(['fall', 'stuck', 'dyno_fail', 'pumped']);

export interface BoulderClimberOptions {
  /** URL of the exported ONNX policy. Omit/missing -> heuristic baseline. */
  modelUrl?: string;
  seed?: number;
  showControls?: boolean;
  stepMs?: number;
  /** 'dots' (default): everything drawn as round dots. 'solid': shaded meshes. */
  style?: ClimberStyle;
  /** Retune the dot look (colors, sizes, densities). Total points are always capped at 25,000. */
  dots?: Partial<DotStyle>;
  /** Show the climber's energy bar (default true). */
  showEnergy?: boolean;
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
  const reducedMotion = typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
  const scene = new BoulderScene(stage, { style: opts.style ?? 'dots', dots: opts.dots, reducedMotion });

  let params: BoulderParams = { ...DEFAULT_PARAMS, seed: opts.seed ?? DEFAULT_PARAMS.seed };
  let sim: ClimbSim;
  let policy: Policy | undefined;
  let timer: number | undefined;
  let paused = false;
  let disposed = false;
  let status!: HTMLElement;

  const setStatus = (s: string) => status && (status.textContent = s);

  let energyFill: HTMLElement | undefined;
  if (opts.showEnergy !== false) {
    const bar = document.createElement('div');
    bar.className = 'bc-energy';
    bar.innerHTML = '<span>Energy</span><div class="bc-energy-track"><div class="bc-energy-fill"></div></div>';
    container.appendChild(bar);
    energyFill = bar.querySelector('.bc-energy-fill') as HTMLElement;
  }
  const showEnergy = () => {
    if (!energyFill) return;
    const e = Math.max(0, Math.min(1, sim.energy));
    energyFill.style.width = `${(e * 100).toFixed(1)}%`;
    energyFill.dataset.level = e < 0.25 ? 'low' : e < 0.5 ? 'mid' : 'high';
  };
  const resetClimb = () => {
    sim.reset();
    scene.syncClimber(sim, true);
    showEnergy();
  };

  function build(): void {
    // A boulder with no feasible start pose is skipped deterministically (seed + 1, ...).
    let g = generateBoulder(params);
    let s: ClimbSim | undefined;
    for (let attempt = 0; attempt < 50 && !s; attempt++) {
      try {
        s = new ClimbSim(g.holds, mulberry32(params.seed + 12345));
      } catch (e) {
        if (!(e instanceof InfeasibleStartError)) throw e;
        params = { ...params, seed: params.seed + 1 };
        g.geometry.dispose();
        g = generateBoulder(params);
      }
    }
    if (!s) throw new Error('no climbable boulder found');
    sim = s;
    scene.setBoulder(g);
    scene.syncClimber(sim, true);
    showEnergy();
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
    if (r.event === 'dyno') scene.hop();
    showEnergy();
    setStatus(`${policy.name} · seed ${params.seed} · step ${sim.steps} · ${r.event}`);
    if (r.terminated || r.truncated) {
      if (FALL_EVENTS.has(r.event) && !reducedMotion) {
        scene.fall(); // rigid: the whole figure tips and drops as one piece
        window.clearTimeout(timer);
        timer = window.setTimeout(() => {
          if (disposed) return;
          resetClimb();
          schedule(700);
        }, FALL_MS);
        return;
      }
      resetClimb();
      return schedule(1500);
    }
    schedule(opts.stepMs ?? 450);
  }

  function newBoulder(seed?: number): void {
    params = { ...params, seed: seed ?? Math.floor(Math.random() * 1e6) };
    build();
  }

  if (opts.showControls !== false) {
    // A <details> so narrow (phone) containers start collapsed and keep the boulder visible.
    const panel = document.createElement('details');
    panel.className = 'bc-panel';
    panel.open = (container.clientWidth || 640) >= NARROW_PANEL_PX;
    panel.innerHTML = `
      <summary>Controls</summary>
      <div class="bc-panel-body">
        <button data-a="new">New boulder</button>
        <button data-a="restart">Restart climb</button>
        <button data-a="pause">Pause</button>
        <button data-a="style">${scene.getStyle() === 'dots' ? 'Solid view' : 'Dot view'}</button>
        <label>Roughness <input data-p="roughness" type="range" min="0" max="0.8" step="0.05" value="${params.roughness}"></label>
        <label>Elongation <input data-p="elongation" type="range" min="0.7" max="1.6" step="0.05" value="${params.elongation}"></label>
        <div class="bc-status"></div>
        <div class="bc-result" hidden></div>
      </div>`;
    container.appendChild(panel);
    status = panel.querySelector('.bc-status') as HTMLElement;
    panel.addEventListener('click', (e) => {
      const a = (e.target as HTMLElement).dataset.a;
      if (a === 'new') newBoulder();
      if (a === 'restart') handle.restart();
      if (a === 'style') {
        const next = scene.getStyle() === 'dots' ? 'solid' : 'dots';
        scene.setStyle(next);
        (e.target as HTMLElement).textContent = next === 'dots' ? 'Solid view' : 'Dot view';
      }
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
    restart: resetClimb,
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
    const summary = p instanceof OnnxPolicy ? heldoutSummary(p.meta) : null;
    const result = container.querySelector<HTMLElement>('.bc-result');
    if (summary && result) {
      result.textContent = summary;
      result.hidden = false;
    }
    schedule(800);
  });
  return handle;
}
