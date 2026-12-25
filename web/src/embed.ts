import './styles.css';
import { DEFAULT_PARAMS, generateBoulder, type BoulderParams, type GeneratedBoulder } from './boulder/generator';
import { HeuristicPolicy, heldoutSummary, isTrainedPolicy, loadPolicy, type Policy } from './agent/policy';
import { reachTargets } from './agent/reach';
import { BoulderScene } from './scene/BoulderScene';
import { ClimbSim, InfeasibleStartError, type Hold, type StepResult } from './sim/ClimbSim';
import { mulberry32 } from './boulder/noise';
import type { DotStyle } from './scene/dots';
import type { ClimberStyle } from './climber/ClimberRig';
import { TOPOUT_DURATIONS, type TopoutDurations } from './climber/Skeleton';

export { DOT_STYLE, type DotStyle } from './scene/dots';

/** Length of the rigid fall animation before the climb resets (skipped under prefers-reduced-motion). */
const FALL_MS = 1100;
/** Topout celebration: mantle + summit stand, then hold, then the climb resets (total ms). */
const CELEBRATE_MS = 2500;
/** Compare's topouts play a shorter celebration so the replay doesn't drag. */
const CELEBRATE_COMPARE_MS = 1200;
const COMPARE_TOPOUT: TopoutDurations = { mantle: 0.4, stand: 0.6 };
/** Containers narrower than this start with the controls panel collapsed. */
const NARROW_PANEL_PX = 560;
/** Sim events that end with the climber coming off the wall. */
const FALL_EVENTS = new Set(['fall', 'stuck', 'dyno_fail', 'pumped']);
/** Default time between moves; the reach arcs take REACH_MS of it (both scale together). */
const STEP_MS = 450;
const REACH_MS = 250;
/** Compare looks at the current boulder and up to this many next seeds for one where the climbers differ. */
const COMPARE_SEEDS = 6;
/** ...but stops searching after this long and uses the best boulder found so far. */
const COMPARE_SEARCH_MS = 2500;

export type Difficulty = 'easy' | 'normal' | 'hard';
/** Multiplier on every fall term of the sim. Models are trained on 'normal' (= the spec). */
export const DIFFICULTY_FALL_SCALE: Readonly<Record<Difficulty, number>> = { easy: 0.5, normal: 1, hard: 1.6 };
const DIFFICULTY_LABEL: Record<Difficulty, string> = { easy: 'Easy', normal: 'Normal', hard: 'Hard' };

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
  /** Before each move, ring the holds the climber could move to and mark the chosen one (default false). */
  showReach?: boolean;
  /** Scales every fall probability by 0.5 / 1 / 1.6 (default 'normal', which is what the model was trained on). */
  difficulty?: Difficulty;
  /** On a topout, play a short celebration (mantle onto the summit, arms up, burst) before resetting (default true). */
  celebrate?: boolean;
  /** Wheel / pinch zoom (default true). Set false inside a scrolling page so the wheel scrolls the page. */
  zoom?: boolean;
  /** Drag to orbit the camera (default true). Set false so touch swipes over the widget scroll the page. */
  orbit?: boolean;
  /** Stop rendering and climbing while the widget is off-screen or the tab is hidden (default true). */
  pauseOffscreen?: boolean;
}

export interface BoulderClimberHandle {
  newBoulder(seed?: number): void;
  restart(): void;
  dispose(): void;
}

interface Outcome {
  top: boolean;
  text: string;
}

function describeOutcome(r: StepResult, steps: number): Outcome {
  const text =
    r.event === 'topout' ? `topped out in ${steps} moves`
    : r.event === 'fall' ? `fell at move ${steps}`
    : r.event === 'dyno_fail' ? `missed a dyno at move ${steps}`
    : r.event === 'pumped' ? `pumped out at move ${steps}`
    : r.event === 'stuck' ? `got stuck after ${steps} moves`
    : `ran out of moves (${steps})`;
  return { top: r.event === 'topout', text };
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
  const scene = new BoulderScene(stage, {
    style: opts.style ?? 'dots',
    dots: opts.dots,
    reducedMotion,
    zoom: opts.zoom,
    orbit: opts.orbit,
  });
  const stepMs = opts.stepMs ?? STEP_MS;
  const showReach = opts.showReach === true;
  const celebrate = opts.celebrate !== false;
  const reachMs = showReach ? Math.round(Math.min(REACH_MS * (stepMs / STEP_MS), 0.8 * stepMs)) : 0;

  let params: BoulderParams = { ...DEFAULT_PARAMS, seed: opts.seed ?? DEFAULT_PARAMS.seed };
  let difficulty: Difficulty = opts.difficulty && opts.difficulty in DIFFICULTY_FALL_SCALE ? opts.difficulty : 'normal';
  let sim: ClimbSim;
  let policy: Policy | undefined;
  const heuristic = new HeuristicPolicy();
  let timer: number | undefined;
  let paused = false;
  /** off-screen or tab hidden: rendering stops and the climb waits, as if paused */
  let hidden = false;
  let disposed = false;
  let onScreen = true;
  const updateHidden = () => {
    hidden = opts.pauseOffscreen !== false && (!onScreen || document.visibilityState === 'hidden');
    scene.setRunning(!hidden);
  };
  const io =
    opts.pauseOffscreen !== false && typeof IntersectionObserver === 'function'
      ? new IntersectionObserver((entries) => {
          onScreen = entries.some((e) => e.isIntersecting);
          updateHidden();
        })
      : null;
  io?.observe(container);
  document.addEventListener('visibilitychange', updateHidden);
  /** Bumped on every change that invalidates in-flight work (restart, new boulder, compare, dispose). */
  let gen = 0;
  /** Compare replay: heuristic (phase 0) then trained (phase 1) on the same boulder with the same rng seed. */
  let compare: { phase: 0 | 1; seed: number; lines: string[]; searching: boolean } | null = null;
  let status!: HTMLElement;
  let compareBox: HTMLElement | undefined;
  let compareBtn: HTMLButtonElement | undefined;

  const setStatus = (s: string) => status && (status.textContent = s);
  const runner = (): Policy | undefined => (compare ? (compare.phase === 0 ? heuristic : policy) : policy);
  const statusLine = (extra = '') =>
    `${runner()?.name ?? 'loading policy…'} · ${DIFFICULTY_LABEL[difficulty]} · seed ${params.seed}${extra ? ' · ' + extra : ''}`;

  // onnxruntime-web sessions must not run concurrently: every act() goes through one queue.
  let actQueue: Promise<unknown> = Promise.resolve();
  const act = (p: Policy, s: ClimbSim): Promise<number> => {
    const r = actQueue.then(() => p.act(s));
    actQueue = r.catch(() => undefined);
    return r;
  };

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

  /** Fresh sim for a climb: the rng is seeded per boulder, so equal seeds give equal fall dice. */
  const makeSim = (holds: Hold[], seed: number) =>
    new ClimbSim(holds, mulberry32(seed + 12345), { fallScale: DIFFICULTY_FALL_SCALE[difficulty] });

  /** A boulder with no feasible start pose is skipped deterministically (seed + 1, ...). */
  function findBoulder(p: BoulderParams): { g: GeneratedBoulder; params: BoulderParams; sim: ClimbSim } {
    let g = generateBoulder(p);
    for (let attempt = 0; attempt < 50; attempt++) {
      try {
        return { g, params: p, sim: makeSim(g.holds, p.seed) };
      } catch (e) {
        if (!(e instanceof InfeasibleStartError)) throw e;
        p = { ...p, seed: p.seed + 1 };
        g.geometry.dispose();
        g = generateBoulder(p);
      }
    }
    g.geometry.dispose();
    throw new Error('no climbable boulder found');
  }

  function use(sim_: ClimbSim): void {
    sim = sim_;
    scene.syncClimber(sim, true);
    showEnergy();
  }

  const resetClimb = () => {
    sim.reset();
    scene.syncClimber(sim, true);
    showEnergy();
  };

  function build(): void {
    const b = findBoulder(params);
    params = b.params;
    scene.setBoulder(b.g);
    use(b.sim);
    setStatus(statusLine(`${b.g.holds.length} holds`));
  }

  function schedule(ms: number, fn: () => void = loop): void {
    window.clearTimeout(timer);
    timer = window.setTimeout(fn, ms);
  }

  /** Drop any in-flight step (pending reach arcs, fall timer, awaited action) and restart the loop. */
  function kick(ms: number): void {
    gen++;
    scene.clearReach();
    schedule(ms);
  }

  async function loop(): Promise<void> {
    if (disposed) return;
    const p = runner();
    if (paused || hidden || !p) return schedule(300);
    const g = gen;
    const a = await act(p, sim);
    if (g !== gen || disposed) return;
    if (reachMs > 0) {
      const t = reachTargets(sim, a);
      scene.showReach(t.holds.map((i) => sim.holds[i]), t.chosen >= 0 ? sim.holds[t.chosen] : null, reachMs);
      schedule(reachMs, () => commit(a, g));
    } else commit(a, g);
  }

  function commit(a: number, g: number): void {
    if (g !== gen || disposed) return;
    scene.clearReach();
    const r = sim.step(a);
    scene.syncClimber(sim);
    if (r.event === 'dyno') scene.hop();
    showEnergy();
    setStatus(statusLine(`step ${sim.steps} · ${r.event}`));
    if (!(r.terminated || r.truncated)) return schedule(stepMs - reachMs);

    const next = compare ? compareEpisodeEnded(describeOutcome(r, sim.steps)) : resetClimb;
    if (r.event === 'topout' && celebrate) {
      const d = compare ? COMPARE_TOPOUT : TOPOUT_DURATIONS;
      const steps = sim.steps;
      scene.topout(d);
      holdThen(
        compare ? CELEBRATE_COMPARE_MS : CELEBRATE_MS,
        reducedMotion ? 0 : d.mantle * 1000,
        g,
        () => setStatus(`Topped out in ${steps} moves!`),
        () => {
          next();
          schedule(700);
        },
      );
      return;
    }
    if (FALL_EVENTS.has(r.event) && !reducedMotion) {
      scene.fall(); // rigid: the whole figure tips and drops as one piece
      schedule(FALL_MS, () => {
        if (g !== gen || disposed) return;
        next();
        schedule(700);
      });
      return;
    }
    next();
    schedule(1500);
  }

  /**
   * Pausable wait for the topout celebration: `onPose` once `poseMs` have played (the summit pose),
   * then `done` after `totalMs`. Time spent paused does not count. Dropped when `gen` changes.
   */
  function holdThen(totalMs: number, poseMs: number, g: number, onPose: () => void, done: () => void): void {
    let elapsed = 0, shown = false, last = performance.now();
    const tick = () => {
      if (g !== gen || disposed) return;
      const now = performance.now();
      if (!paused) elapsed += now - last;
      last = now;
      if (!shown && elapsed >= poseMs) {
        shown = true;
        onPose();
      }
      if (elapsed >= totalMs) return done();
      schedule(Math.min(100, Math.max(16, totalMs - elapsed)), tick);
    };
    tick();
  }

  // ---- Compare -------------------------------------------------------------------------------

  function renderCompare(): void {
    if (!compareBox) return;
    if (!compare) return;
    compareBox.hidden = false;
    const head = `Compare · seed ${compare.seed} · ${DIFFICULTY_LABEL[difficulty]}`;
    const body = compare.searching
      ? ['Finding a boulder where they differ…']
      : [...compare.lines, compare.lines.length < 2 ? `${compare.phase === 0 ? 'Heuristic' : 'Trained'}: climbing…` : ''];
    compareBox.textContent = [head, ...body].filter(Boolean).join('\n');
  }

  /** Called when a compare climb ends; returns what to do once its fall animation is over. */
  function compareEpisodeEnded(o: Outcome): () => void {
    const c = compare!;
    c.lines.push(`${c.phase === 0 ? 'Heuristic' : 'Trained'}: ${o.text}`);
    renderCompare();
    return () => {
      if (compare !== c) return;
      if (c.phase === 0) {
        c.phase = 1;
        use(makeSim(sim.holds, params.seed)); // same boulder, same rng seed -> same fall dice
        renderCompare();
        setStatus(statusLine());
      } else {
        compare = null; // both results stay in the box until the next change
        resetClimb();
      }
    };
  }

  function cancelCompare(): void {
    if (!compare) return;
    compare = null;
    if (compareBox) compareBox.hidden = true;
  }

  /** Runs one full climb off-screen (deterministic: same seed, same policy -> same result). */
  async function runHeadless(p: Policy, holds: Hold[], seed: number, g: number): Promise<Outcome | null> {
    const s = makeSim(holds, seed);
    for (;;) {
      const a = await act(p, s);
      if (g !== gen || disposed) return null;
      const r = s.step(a);
      if (r.terminated || r.truncated) return describeOutcome(r, s.steps);
    }
  }

  async function startCompare(): Promise<void> {
    const trained = policy;
    if (!isTrainedPolicy(trained)) return;
    cancelCompare();
    gen++; // drop the running climb; the loop stays idle while we search
    window.clearTimeout(timer);
    scene.clearReach();
    const g = gen;
    const c: NonNullable<typeof compare> = { phase: 0, seed: params.seed, lines: [], searching: true };
    compare = c;
    renderCompare();
    setStatus(statusLine('compare'));
    // Prefer a boulder (current first, then the next seeds) where the trained climber tops out and the
    // heuristic does not. Cheap: both climbs are simulated off-screen; fall back to the current boulder.
    const t0 = performance.now();
    let pick: { g: GeneratedBoulder; params: BoulderParams } | null = null;
    for (let i = 0; i < COMPARE_SEEDS && performance.now() - t0 < COMPARE_SEARCH_MS; i++) {
      const cand = i === 0 ? null : findBoulder({ ...params, seed: params.seed + i });
      const holds = cand ? cand.g.holds : sim.holds;
      const seed = cand ? cand.params.seed : params.seed;
      const h = await runHeadless(heuristic, holds, seed, g);
      const t = h && (await runHeadless(trained, holds, seed, g));
      if (!h || !t || compare !== c) {
        cand?.g.geometry.dispose();
        return; // cancelled
      }
      if (t.top && !h.top) {
        if (cand) pick = cand;
        break;
      }
      cand?.g.geometry.dispose();
    }
    const holds = pick ? pick.g.holds : sim.holds;
    if (pick) {
      params = pick.params;
      scene.setBoulder(pick.g);
    }
    c.seed = params.seed;
    c.searching = false;
    use(makeSim(holds, params.seed));
    renderCompare();
    setStatus(statusLine());
    schedule(600);
  }

  // ---- Controls ------------------------------------------------------------------------------

  function newBoulder(seed?: number): void {
    cancelCompare();
    params = { ...params, seed: seed ?? Math.floor(Math.random() * 1e6) };
    build();
    kick(800);
  }

  function restart(): void {
    cancelCompare();
    resetClimb();
    kick(700);
  }

  function setDifficulty(d: Difficulty, panel?: HTMLElement): void {
    difficulty = d;
    panel?.querySelectorAll<HTMLButtonElement>('[data-d]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.d === d)));
    cancelCompare();
    use(makeSim(sim.holds, params.seed));
    setStatus(statusLine());
    kick(700);
  }

  if (opts.showControls !== false) {
    // A <details> so narrow (phone) containers start collapsed and keep the boulder visible.
    const panel = document.createElement('details');
    panel.className = 'bc-panel';
    panel.open = (container.clientWidth || 640) >= NARROW_PANEL_PX;
    const seg = (Object.keys(DIFFICULTY_LABEL) as Difficulty[])
      .map((d) => `<button data-d="${d}" aria-pressed="${d === difficulty}">${DIFFICULTY_LABEL[d]}</button>`)
      .join('');
    panel.innerHTML = `
      <summary>Controls</summary>
      <div class="bc-panel-body">
        <button data-a="new">New boulder</button>
        <button data-a="restart">Restart climb</button>
        <button data-a="pause">Pause</button>
        <button data-a="style">${scene.getStyle() === 'dots' ? 'Solid view' : 'Dot view'}</button>
        <button data-a="compare" hidden title="Replay this boulder with the same fall dice: heuristic first, then the trained policy">Compare</button>
        <div class="bc-seg"><span>Difficulty</span><div role="group" aria-label="Difficulty">${seg}</div></div>
        <label>Roughness <input data-p="roughness" type="range" min="0" max="0.8" step="0.05" value="${params.roughness}"></label>
        <label>Elongation <input data-p="elongation" type="range" min="0.7" max="1.6" step="0.05" value="${params.elongation}"></label>
        <div class="bc-status" aria-live="polite"></div>
        <div class="bc-compare" hidden></div>
        <div class="bc-result" hidden></div>
      </div>`;
    container.appendChild(panel);
    status = panel.querySelector('.bc-status') as HTMLElement;
    compareBox = panel.querySelector('.bc-compare') as HTMLElement;
    compareBtn = panel.querySelector('[data-a=compare]') as HTMLButtonElement;
    panel.addEventListener('click', (e) => {
      const el = e.target as HTMLElement;
      const a = el.dataset.a;
      if (el.dataset.d) setDifficulty(el.dataset.d as Difficulty, panel);
      if (a === 'new') newBoulder();
      if (a === 'restart') restart();
      if (a === 'compare') void startCompare();
      if (a === 'style') {
        const next = scene.getStyle() === 'dots' ? 'solid' : 'dots';
        scene.setStyle(next);
        el.textContent = next === 'dots' ? 'Solid view' : 'Dot view';
      }
      if (a === 'pause') {
        paused = !paused;
        scene.pauseCelebration(paused);
        el.textContent = paused ? 'Resume' : 'Pause';
      }
    });
    panel.addEventListener('change', (e) => {
      const el = e.target as HTMLInputElement;
      const key = el.dataset.p as 'roughness' | 'elongation' | undefined;
      if (key) {
        cancelCompare();
        params = { ...params, [key]: Number(el.value) };
        build();
        kick(800);
      }
    });
  }

  const handle: BoulderClimberHandle = {
    newBoulder,
    restart,
    dispose() {
      disposed = true;
      gen++;
      io?.disconnect();
      document.removeEventListener('visibilitychange', updateHidden);
      compare = null;
      window.clearTimeout(timer);
      scene.dispose();
      container.innerHTML = '';
      container.classList.remove('bc-root');
    },
  };

  build();
  loadPolicy(opts.modelUrl).then((p) => {
    if (disposed) return;
    policy = p;
    setStatus(statusLine());
    const summary = isTrainedPolicy(p) ? heldoutSummary(p.meta) : null;
    const result = container.querySelector<HTMLElement>('.bc-result');
    if (summary && result) {
      result.textContent = summary;
      result.hidden = false;
    }
    if (compareBtn) compareBtn.hidden = !isTrainedPolicy(p);
    if (!compare) schedule(800);
  });
  return handle;
}
