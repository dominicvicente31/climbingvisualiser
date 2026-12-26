import { defineConfig } from 'vitest/config';

// `npm run dev`      -> dev page (index.html)
// `npm run build`    -> static demo site
// `npm run build:lib`-> dist-lib/boulder-climber.js : an ES module exposing mountBoulderClimber()
//                       to drop into your real website (see docs/ARCHITECTURE.md, "Embedding").
export default defineConfig(({ mode }) => ({
  server: { fs: { allow: ['..'] } }, // lets src import ../shared/sim_spec.json
  // Don't pre-bundle onnxruntime-web: in `vite dev` its .wasm would be looked up next to the
  // pre-bundled copy, get index.html back (wrong MIME type) and silently fall back to the heuristic.
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  // the library ships code only: no demo models or baked boulders from public/
  publicDir: mode === 'lib' ? false : 'public',
  build:
    mode === 'lib'
      ? {
          outDir: 'dist-lib',
          lib: { entry: 'src/embed.ts', name: 'BoulderClimber', formats: ['es'], fileName: 'boulder-climber' },
        }
      : {},
  test: { environment: 'node' },
}));
