import { mountBoulderClimber } from './embed';

// Dev page only. On your real site, import mountBoulderClimber from the built library instead.
// Dev-only URL overrides for checking the UI, e.g. ?stepMs=2000&difficulty=hard&style=solid
const q = new URLSearchParams(location.search);
mountBoulderClimber(document.getElementById('app')!, {
  modelUrl: '/models/climber.onnx', // falls back to the heuristic policy if the file is missing
  stepMs: q.has('stepMs') ? Number(q.get('stepMs')) : undefined,
  difficulty: (q.get('difficulty') as 'easy' | 'normal' | 'hard' | null) ?? undefined,
  style: (q.get('style') as 'dots' | 'solid' | null) ?? undefined,
  showReach: q.get('reach') !== '0',
});
