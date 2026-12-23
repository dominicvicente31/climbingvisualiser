import { defineConfig } from 'vitest/config';

// `npm run dev`      -> dev page (index.html)
// `npm run build`    -> static demo site
// `npm run build:lib`-> dist-lib/boulder-climber.js : an ES module exposing mountBoulderClimber()
//                       to drop into your real website (see docs/ARCHITECTURE.md, "Embedding").
export default defineConfig(({ mode }) => ({
  server: { fs: { allow: ['..'] } }, // lets src import ../shared/sim_spec.json
  build:
    mode === 'lib'
      ? {
          outDir: 'dist-lib',
          lib: { entry: 'src/embed.ts', name: 'BoulderClimber', formats: ['es'], fileName: 'boulder-climber' },
        }
      : {},
  test: { environment: 'node' },
}));
