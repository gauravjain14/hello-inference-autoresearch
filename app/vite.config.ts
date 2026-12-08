import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const LAUNCHER = process.env.ARC_LAUNCHER ?? 'http://127.0.0.1:8465'
const APP_API = process.env.ARC_APP_API ?? 'http://127.0.0.1:8461'
const UI_PORT = Number(process.env.ARC_UI_PORT ?? 8460)

const proxy = {
  '/api': { target: APP_API, changeOrigin: true, rewrite: (p: string) => p.replace(/^\/api/, '') },
  '/launcher': { target: LAUNCHER, changeOrigin: true, rewrite: (p: string) => p.replace(/^\/launcher/, '') },
}

export default defineConfig({
  plugins: [react()],
  server: {
    host: '127.0.0.1',
    port: UI_PORT,
    strictPort: true,
    proxy,
  },
  preview: {
    host: '127.0.0.1',
    port: UI_PORT,
    strictPort: true,
    proxy,
  },
  build: {
    target: 'es2022',
  },
})
