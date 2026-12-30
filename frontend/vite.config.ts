import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, '.', '')
  const proxyTarget = env.VITE_DEV_PROXY_TARGET || 'http://127.0.0.1:8000'

  return {
    plugins: [react(), tailwindcss()],
    server: {
      proxy: {
        '/api': {
          target: proxyTarget,
          changeOrigin: true,
          rewrite: (path) => path.replace(/^\/api/, ''),
          bypass: (req, res) => {
            const reqUrl = req.url ?? ''
            if (/^\/api\/(agent|admin)(\/|$|\?)/i.test(reqUrl)) {
              res.statusCode = 403
              res.setHeader('Content-Type', 'application/json')
              res.end(
                JSON.stringify({
                  detail: 'Restricted agent and admin endpoints are not exposed through the frontend proxy.',
                }),
              )
              return false
            }
            return undefined
          },
        },
      },
    },
  }
})
