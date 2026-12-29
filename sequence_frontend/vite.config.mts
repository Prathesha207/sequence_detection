import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { createRequire } from 'module';
import path from 'path';
import { fileURLToPath } from 'url';
import { defineConfig } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const { loadAppConfig } = require('./electron/appConfig.cjs');
const appCfg = loadAppConfig();

export default defineConfig(() => {
  return {
    base: './',
    define: {
      __APP_CONFIG__: JSON.stringify(appCfg),
    },
    plugins: [
      react(),
      tailwindcss(),
      {
        name: 'inject-app-config-html',
        transformIndexHtml(html: string) {
          return html
            .replace(/__APP_NAME__/g, appCfg.appName)
            .replace(/__APP_VERSION__/g, appCfg.version)
            .replace(/__APP_DESCRIPTION__/g, appCfg.description);
        },
      },
    ],
    resolve: {
      alias: {
        '@': path.resolve(__dirname, '.'),
      },
    },
    clearScreen: false,
    server: {
      port: 5173,
      strictPort: true,
      // HMR is disabled in AI Studio via DISABLE_HMR env var.
      // Do not modifyâ€”file watching is disabled to prevent flickering during agent edits.
      hmr: process.env.DISABLE_HMR !== 'true',
      // Disable file watching when DISABLE_HMR is true to save CPU during agent edits.
      watch: process.env.DISABLE_HMR === 'true' ? null : {
        ignored: ['**/dist_app/**', '**/release-backend/**', '**/node_modules/**', '**/.venv*/**'],
      },
    },
  };
});
