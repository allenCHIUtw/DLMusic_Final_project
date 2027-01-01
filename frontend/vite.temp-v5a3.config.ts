import { defineConfig } from 'vite';
import original from './vite.config';

// Preserve existing plugins/hosts; both models now live in the temporary backend.
const target = `http://127.0.0.1:${process.env.V5A3_PORT || '8010'}`;
export default defineConfig({
  ...original,
  define: {
    ...original.define,
    'import.meta.env.VITE_GENERATION_MODE': JSON.stringify('remote'),
    'import.meta.env.VITE_HUMTRANS_MODE': JSON.stringify('remote'),
  },
  server: {
    ...original.server,
    proxy: {
      ...original.server?.proxy,
      '/api': { target, timeout: 300000, proxyTimeout: 300000 },
      '/health': { target },
    },
  },
});
