import { cpSync, mkdirSync } from 'node:fs'
import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({ mode }) => {
  const url = loadEnv(mode, process.cwd()).VITE_API_BASE_URL?.trim()
  if (mode === 'production' && url && url !== '/api') {
    const endpoint = new URL(url)
    if (endpoint.protocol !== 'https:' || endpoint.username || endpoint.password || endpoint.search || endpoint.hash)
      throw new Error('Use an HTTPS API base URL without credentials, query or fragment')
  }
  return {
  plugins: [react(), {
    name: 'bundle-examples',
    apply: 'build',
    writeBundle() {
      if (url) return
      mkdirSync('dist/examples/images', { recursive: true })
      cpSync('demo.json', 'dist/examples/demo.json')
      cpSync('../results/metrics_summary.json', 'dist/examples/summary.json')
      cpSync('../results/figures', 'dist/examples/figures', { recursive: true })
      for (const name of ['politics_conference', 'sports_championship', 'tech_processor', 'disaster_earthquake'])
        cpSync('../data/images/' + name + '.jpg', 'dist/examples/images/' + name + '.jpg')
    },
  }],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
  }
})
