import { mountBoulderClimber } from './embed';

// Dev page only. On your real site, import mountBoulderClimber from the built library instead.
// Dev-only URL overrides for checking the UI, e.g. ?stepMs=2000&difficulty=hard&style=solid&seed=7&celebrate=0
const q = new URLSearchParams(location.search);
mountBoulderClimber(document.getElementById('app')!, {
  // VITE_MODEL_URL (e.g. the Hugging Face resolve URL) overrides the local copy; a missing model falls back to the heuristic
  modelUrl: import.meta.env.VITE_MODEL_URL ?? '/models/climber.onnx',
  seed: q.has('seed') ? Number(q.get('seed')) : undefined,
  stepMs: q.has('stepMs') ? Number(q.get('stepMs')) : undefined,
  celebrate: q.get('celebrate') !== '0',
  difficulty: (q.get('difficulty') as 'easy' | 'normal' | 'hard' | null) ?? undefined,
  style: (q.get('style') as 'dots' | 'solid' | null) ?? undefined,
  showReach: q.get('reach') !== '0',
});
