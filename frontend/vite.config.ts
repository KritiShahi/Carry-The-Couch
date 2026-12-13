import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

// The page calls /api/...; the dev server forwards that to the FastAPI service without the prefix, WebSockets
// included. Same origin in the browser, so the API needs no CORS settings. On Kubernetes the ingress does the same.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        ws: true,
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
});
