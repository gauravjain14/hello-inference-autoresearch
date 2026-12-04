import { defineConfig, type Plugin } from 'vite';
import { PRODUCT } from './src/config';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { readdirSync, readFileSync } from 'node:fs';

// The product name lives in src/config.ts only; index.html takes it from there.
const productName = (): Plugin => ({ name: 'product-name', transformIndexHtml: (html) => html.replaceAll('%PRODUCT_NAME%', PRODUCT.name) });

// The app is served on 127.0.0.1:8440. It reads two local APIs through this one origin:
//   /api/v1/*   lane P's launcher API (arc/launcher.py on :8431): runs, preview, launch, stop, resume
//   /api/app/*  the app's read-only additions (arc/app_api.py on :8441): the lead's run, ledger records, live status
// node_modules is a symlink to the inference-observe board's packages (nothing is installed for the app).
const LAUNCHER = process.env.ARC_LAUNCHER ?? 'http://127.0.0.1:8465';
const APP_API = process.env.ARC_APP_API ?? 'http://127.0.0.1:8461';
const UI_PORT = Number(process.env.ARC_UI_PORT ?? 8460);

// the names of the steering tests in this tree (ARC_STEER_TESTS_DIR: another tree, for testing this app against it)
const STEER_DIR = process.env.ARC_STEER_TESTS_DIR ?? join(dirname(fileURLToPath(import.meta.url)), '..', 'arc', 'tests');
const STEER_TESTS = readdirSync(STEER_DIR).filter((f) => /^test_steering.*\.py$/.test(f))
  .filter((f) => !/^pytestmark\b.*(skip|xfail)/m.test(readFileSync(join(STEER_DIR, f), 'utf8')))
  .flatMap((f) => [...readFileSync(join(STEER_DIR, f), 'utf8').matchAll(/((?:^@[^\n]*\n(?:[ \t)][^\n]*\n)*)*)^def (test_\w+)/gm)].filter((m) => !/mark\.(skip|skipif|xfail)/.test(m[1])).map((m) => m[2]));

export default defineConfig({
  define: { __STEER_TESTS__: JSON.stringify(STEER_TESTS) },
  cacheDir: '.vite-cache',
  plugins: [productName()],
  resolve: { preserveSymlinks: true },
  server: {
    fs: { allow: ['..'] },  // the app quotes one of the engine's own documents (src/tested.ts)
    host: '127.0.0.1',
    port: UI_PORT,
    strictPort: true,
    proxy: {
      '/api/v1': { target: LAUNCHER, changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, '') },
      '/api/openapi.json': { target: LAUNCHER, changeOrigin: true, rewrite: () => '/openapi.json' },
      '/api/app': { target: APP_API, changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, '') },
    },
  },
  preview: {
    host: '127.0.0.1',
    port: UI_PORT,
    strictPort: true,
    proxy: {
      '/api/v1': { target: LAUNCHER, changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, '') },
      '/api/openapi.json': { target: LAUNCHER, changeOrigin: true, rewrite: () => '/openapi.json' },
      '/api/app': { target: APP_API, changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, '') },
    },
  },
  build: { target: 'es2022' },
});
