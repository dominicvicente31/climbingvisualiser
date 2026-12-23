import { mountBoulderClimber } from './embed';

// Dev page only. On your real site, import mountBoulderClimber from the built library instead.
mountBoulderClimber(document.getElementById('app')!, {
  modelUrl: '/models/climber.onnx', // falls back to the heuristic policy if the file is missing
});
