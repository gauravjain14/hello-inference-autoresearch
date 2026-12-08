import { useEffect, useState } from 'react'
import { ArcMark, Tip } from './components/ui'
import { useLastUpdate, useNow } from './lib/api'
import { ago } from './lib/format'
import { Fleet } from './pages/Fleet'
import { TargetPage } from './pages/Target'
import { Deploy } from './pages/Deploy'

function useHash() {
  const [h, setH] = useState(location.hash)
  useEffect(() => {
    const f = () => setH(location.hash)
    window.addEventListener('hashchange', f)
    return () => window.removeEventListener('hashchange', f)
  }, [])
  return h
}

function useTheme() {
  const [theme, setTheme] = useState<string>(() => document.documentElement.dataset.theme || 'light')
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try {
      localStorage.setItem('arc-theme', theme)
    } catch {}
  }, [theme])
  return [theme, setTheme] as const
}

export function App() {
  const hash = useHash()
  const [theme, setTheme] = useTheme()
  const { at, errors } = useLastUpdate()
  const now = useNow(5000)
  const path = hash.replace(/^#/, '') || '/'
  const m = path.match(/^\/m\/([^?]+)/)
  const page = m ? 'model' : path.startsWith('/deploy') ? 'deploy' : 'fleet'

  useEffect(() => {
    if (!path.includes('?s=')) window.scrollTo({ top: 0 })
  }, [page, m?.[1]])

  return (
    <>
      <header className="topbar">
        <a href="#/" className="brand">
          <ArcMark />
          Arc
          <span className="pill arc" style={{ height: 20, fontSize: 11, padding: '0 8px' }}>v1.0</span>
        </a>
        <nav className="nav">
          <a href="#/" className={page !== 'deploy' ? 'on' : ''}>Models</a>
          <a href="#/deploy" className={page === 'deploy' ? 'on' : ''}>Deploy &amp; Launch</a>
        </nav>
        <div className="spacer" />
        <Tip text={errors ? 'Some live API endpoints could not be reached; showing the last valid snapshot.' : 'Connected live to Arc API (:8461) and Launcher (:8465).'}>
          <div className="live">
            <span className={`dot ${errors ? 'warn' : 'pulse'}`} />
            {at ? `Live · ${ago(at, now)}` : 'Connecting…'}
          </div>
        </Tip>
        <a href="#/deploy?new=1" className="btn" style={{ height: 32, fontSize: 12.5, background: 'var(--arc)', color: '#fff', borderColor: 'transparent' }}>
          + New climb
        </a>
        <button className="iconbtn" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} aria-label="Toggle theme" title={theme === 'dark' ? 'Light mode' : 'Dark mode'}>
          {theme === 'dark' ? (
            <svg width="16" height="16" viewBox="0 0 16 16"><circle cx="8" cy="8" r="3.2" fill="none" stroke="currentColor" strokeWidth="1.5" /><path d="M8 1v2M8 13v2M1 8h2M13 8h2M3 3l1.4 1.4M11.6 11.6L13 13M3 13l1.4-1.4M11.6 4.4L13 3" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" /></svg>
          ) : (
            <svg width="16" height="16" viewBox="0 0 16 16"><path d="M13.5 9.6A5.6 5.6 0 0 1 6.4 2.5a5.6 5.6 0 1 0 7.1 7.1z" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" /></svg>
          )}
        </button>
      </header>
      {page === 'fleet' && <Fleet />}
      {page === 'model' && <TargetPage tkey={decodeURIComponent(m![1])} />}
      {page === 'deploy' && <Deploy />}
    </>
  )
}
