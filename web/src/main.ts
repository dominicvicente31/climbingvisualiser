import { mountBoulderClimber } from './embed';

// Dev page only. On your real site, import mountBoulderClimber from the built library instead.
// Dev-only URL overrides for checking the UI, e.g. ?stepMs=2000&difficulty=hard&style=solid&seed=7&celebrate=0&reach=1
// ?model=local loads web/public/models/climber.onnx (a freshly exported model) instead of the hosted one.
const q = new URLSearchParams(location.search);
const HOSTED_MODEL = 'https://huggingface.co/domvicente31/boulder-climber/resolve/main/climber.onnx';
mountBoulderClimber(document.getElementById('app')!, {
  // The published model on Hugging Face by default; VITE_MODEL_URL overrides it. A missing model falls back to the heuristic.
  modelUrl: q.get('model') === 'local' ? '/models/climber.onnx' : (import.meta.env.VITE_MODEL_URL ?? HOSTED_MODEL),
  seed: q.has('seed') ? Number(q.get('seed')) : undefined,
  stepMs: q.has('stepMs') ? Number(q.get('stepMs')) : undefined,
  celebrate: q.get('celebrate') !== '0',
  difficulty: (q.get('difficulty') as 'easy' | 'normal' | 'hard' | null) ?? undefined,
  style: (q.get('style') as 'dots' | 'solid' | null) ?? undefined,
  showReach: q.get('reach') === '1',
});
