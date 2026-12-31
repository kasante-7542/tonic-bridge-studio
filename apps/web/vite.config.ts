import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

const API_URL = process.env.TB_API_URL ?? 'http://localhost:8000'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    // The browser talks to /api/*; Vite forwards it to FastAPI, so no CORS setup is needed in dev.
    proxy: { '/api': { target: API_URL, changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, '') } },
  },
})
