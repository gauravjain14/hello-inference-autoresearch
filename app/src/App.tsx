import { useEffect, useState } from 'react'
import { ArcMark, Tip } from './components/ui'
import { URLS, useApi, useLastUpdate, useNow } from './lib/api'
import { ago } from './lib/format'
import { Fleet } from './pages/Fleet'
import { TargetPage } from './pages/Target'
import { Deploy } from './pages/Deploy'
import { Optimize } from './pages/Optimize'
import { RunDetailPage } from './pages/RunDetail'
import { RequestModel } from './pages/RequestModel'
import { Benchmarks } from './pages/Benchmarks'
import { PUBLIC, loadManifest } from './lib/public'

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
  const hwQ = useApi<any>(PUBLIC ? null : URLS.hardware, 20000)
  const now = useNow(5000)
  const [snapAt, setSnapAt] = useState<number | undefined>()
  useEffect(() => {
    if (PUBLIC) loadManifest().then((m) => m && setSnapAt(Date.parse(m.generated_at)))
  }, [])
  const path = hash.replace(/^#/, '') || '/'
  const mModel = path.match(/^\/m\/([^?]+)/)
  const mRun = path.match(/^\/r\/([^?]+)/)
  const isLegacyNew = path.startsWith('/deploy') && path.includes('new=1')
  const page = mModel
    ? 'model'
    : mRun
      ? 'run'
      : path.startsWith('/benchmarks')
        ? 'benchmarks'
        : PUBLIC && (path.startsWith('/request') || path.startsWith('/optimize') || isLegacyNew)
          ? 'request'
          : path.startsWith('/optimize') || isLegacyNew
            ? 'optimize'
            : path.startsWith('/deploy')
              ? 'deploy'
              : 'fleet'

  useEffect(() => {
    if (!path.includes('?s=')) window.scrollTo({ top: 0 })
    const title = page === 'deploy'
      ? 'Arc · Deploy & Traffic Governor'
      : page === 'benchmarks'
        ? 'Arc · Inference & Kernels Bench (H200)'
        : page === 'optimize'
          ? 'Arc · Optimize a Model'
          : page === 'request'
            ? 'Arc · Request a model'
            : page === 'run'
              ? `Arc · Mission Control (${decodeURIComponent(mRun![1]).slice(0, 28)})`
              : page === 'model'
                ? `Arc · ${decodeURIComponent(mModel![1]).split('~')[0]}`
                : 'Arc · Autonomous Inference Compiler'
    document.title = title
  }, [page, mModel?.[1], mRun?.[1]])

  const navSection = page === 'deploy' ? 'deploy' : page === 'benchmarks' ? 'benchmarks' : page === 'optimize' || page === 'request' ? 'optimize' : 'models'

  return (
    <>
      <header className="topbar">
        <a href="#/" className="brand">
          <ArcMark />
          Arc
        </a>
        <nav className="nav">
          <a href="#/" className={navSection === 'models' ? 'on' : ''}>Models</a>
          <a href="#/benchmarks" className={navSection === 'benchmarks' ? 'on' : ''}>Benchmarks</a>
          {PUBLIC
            ? <a href="#/request" className={navSection === 'optimize' ? 'on' : ''}>Request<span className="hide-sm"> a model</span></a>
            : <a href="#/optimize" className={navSection === 'optimize' ? 'on' : ''}>Optimize</a>}
          <a href="#/deploy" className={navSection === 'deploy' ? 'on' : ''}>Deploy</a>
        </nav>
        <div className="spacer" />
        {hwQ.data && (
          <Tip text="Live cluster GPU pool currently leased across active autonomous climbs and verification gates.">
            <a href="#/optimize" className="pill outline" style={{ height: 28, fontSize: 12 }}>
              <span className={`dot ${(hwQ.data.in_use ?? 0) > 0 ? 'pulse' : 'idle'}`} />
              <span className="tnum">{hwQ.data.in_use ?? 0}/{hwQ.data.cap ?? '—'} GPUs</span>
            </a>
          </Tip>
        )}
        {PUBLIC ? (
          <Tip text="A read-only copy of Arc's run ledgers, refreshed from the build machine every few minutes.">
            <div className="live">
              <span className="dot idle" />
              {snapAt ? `Updated ${ago(snapAt, now)}` : 'Loading…'}
            </div>
          </Tip>
        ) : (
          <Tip text={errors ? 'Some live telemetry endpoints could not be reached; showing the last valid snapshot.' : 'Connected live to Arc telemetry and autonomous run orchestrator.'}>
            <div className="live">
              <span className={`dot ${errors ? 'warn' : 'pulse'}`} />
              {at ? `Live · ${ago(at, now)}` : 'Connecting…'}
            </div>
          </Tip>
        )}
        <a href={PUBLIC ? '#/request' : '#/optimize'} className="btn primary" style={{ height: 32, fontSize: 12.5 }}>
          {PUBLIC ? 'Request a model' : '+ Optimize model'}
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
      {page === 'benchmarks' && <Benchmarks />}
      {page === 'model' && <TargetPage tkey={decodeURIComponent(mModel![1])} />}
      {page === 'run' && <RunDetailPage rid={decodeURIComponent(mRun![1])} />}
      {page === 'optimize' && <Optimize />}
      {page === 'request' && <RequestModel />}
      {page === 'deploy' && <Deploy />}
    </>
  )
}
