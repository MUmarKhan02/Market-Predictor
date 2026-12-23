'use client'
import { useState, useEffect } from 'react'
import { ResponsiveContainer, ComposedChart, Area, Line, XAxis, YAxis, Tooltip, Legend } from 'recharts'


const QUICK = { stock: ['AAPL', 'TSLA', 'NVDA', 'MSFT', 'GOOGL', 'AMZN', 'META', 'AMD'],
  crypto: ['BTC', 'ETH', 'BNB', 'SOL', 'XRP', 'ADA', 'DOGE', 'LINK'] }
const HORIZONS = { '1W': [5, 7], '2W': [10, 14], '1M': [21, 30] } // [trading days, calendar days]

const MODELS = { 'Gradient boosting': '#fbbf24', Ridge: '#c084fc', 'Random forest': '#f472b6', Momentum: '#fb7185', 'No change': '#94a3b8' }

const money = v => '$' + v.toLocaleString(undefined, { maximumFractionDigits: v < 1 ? 6 : 2 })
const pct = v => (v * 100).toFixed(1) + '%'

async function api(params) {
  const res = await fetch('/api/ml?' + new URLSearchParams(params))
  const data = await res.json()
  if (!res.ok) throw new Error(data.error || data.detail || 'Request failed')
  return data
}

function Chart({ data, lines, height = 260, domain = ['auto', 'auto'] }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={data}>
        <XAxis dataKey="date" stroke="#444" minTickGap={30} />
        <YAxis stroke="#444" domain={domain} width={70} tickFormatter={v => +v.toPrecision(4)} />
        <Tooltip contentStyle={{ background: '#111', border: '1px solid #333' }} />
        <Legend />
        {lines.map(([key, name, color, more]) => <Line key={key} dataKey={key} name={name} stroke={color} dot={false} {...more} />)}
        {data.some(d => d.band) && <Area dataKey="band" name="10–90% range" stroke="none" fill={lines[0][2]} fillOpacity={0.18} />}
      </ComposedChart>
    </ResponsiveContainer>
  )
}

export default function App() {
  const [kind, setKind] = useState('stock')
  const [input, setInput] = useState('')
  const [asset, setAsset] = useState(null)
  const [result, setResult] = useState(null)
  const [horizon, setHorizon] = useState('1W')
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const crypto = kind === 'crypto'
  const color = crypto ? '#f7931a' : '#00d4aa'

  const [matches, setMatches] = useState([])
  const [typing, setTyping] = useState(false)
  useEffect(() => {
    setMatches([])
    if (!typing || !input) return
    let live = true
    const timer = setTimeout(() => api({ path: 'search', q: input, crypto })
      .then(m => live && setMatches(m)).catch(() => {}), 300)
    return () => { live = false; clearTimeout(timer) }
  }, [input, typing, crypto])

  const [risk, setRisk] = useState(null)
  const [model, setModel] = useState('Gradient boosting')
  useEffect(() => {
    setRisk(null)
    if (!asset) return
    let live = true
    api({ path: 'volatility', symbol: asset.ticker, crypto: kind === 'crypto' })
      .then(r => live && setRisk(r)).catch(e => live && setRisk({ error: e.message }))
    return () => { live = false }
  }, [asset])

  async function run(label, job) {
    setBusy(label); setError('')
    try { await job() } catch (e) { setError(e.message) }
    setBusy('')
  }
  const load = symbol => run('load', async () => {
    setTyping(false); setInput(symbol); setAsset(null); setResult(null)
    setAsset(await api({ path: 'asset', symbol, crypto }))
  })
  const predict = () => run('predict', async () => {
    setResult(null)
    setResult(await api({ path: 'predict', symbol: asset.ticker, crypto, steps: HORIZONS[horizon][crypto ? 1 : 0] }))
  })
  const switchTo = k => { if (k === kind) return; setKind(k); clear() }

  // keeps your place through a refresh; a new tab starts clear
  const [restored, setRestored] = useState(false)
  useEffect(() => {
    try {
      const v = JSON.parse(sessionStorage.getItem('mp-state-2'))
      if (v) { setKind(v.kind); setInput(v.input); setHorizon(v.horizon); setAsset(v.asset); setResult(v.result) }
    } catch {}
    setRestored(true)
  }, [])
  useEffect(() => {
    if (!restored) return
    try { sessionStorage.setItem('mp-state-2', JSON.stringify({ kind, input, horizon, asset, result })) } catch {}
  }, [restored, kind, input, horizon, asset, result])

  const clear = () => { setInput(''); setAsset(null); setResult(null); setError('') }

  const last = result && result.predictions[result.predictions.length - 1]
  const change = asset && asset.currentPrice / asset.previousClose - 1
  const rsi = asset && asset.history[asset.history.length - 1].rsi

  // real history, then every model's path from the last close
  const forecasts = result ? result.comparison : []
  const picked = forecasts.find(r => r.model === model)
  const flat = forecasts.find(r => r.model === 'No change')
  const boosted = model === 'Gradient boosting'
  const steps = result ? result.predictions.length : 0
  const start = asset && { ...asset.history[asset.history.length - 1], ...Object.fromEntries(forecasts.map(r => [r.model, asset.currentPrice])) }
  const chart = !asset ? [] : !result ? asset.history : [
    ...asset.history.slice(0, -1),
    boosted ? { ...start, band: [asset.currentPrice, asset.currentPrice] } : start,
    ...result.predictions.map((p, i) => ({ date: `+${i + 1}d`, ...(boosted && { band: [p.lower, p.upper] }),
      ...Object.fromEntries(forecasts.map(r => [r.model, asset.currentPrice * (r.price / asset.currentPrice) ** ((i + 1) / steps)])) })),
  ]
  const forecastLines = forecasts.map(r => [r.model, r.model, MODELS[r.model],
    { strokeDasharray: '5 4', strokeWidth: r.model === model ? 3 : 1, strokeOpacity: r.model === model ? 1 : 0.55 }])

  return (
    <main className={kind}>
      <header>
        <div>
          <h1>Market Predictor</h1>
          <p className="dim">Forecasts that show whether they beat a simple guess</p>
        </div>
        <span className="dim">Models compared walk-forward</span>
      </header>

      <nav className="card bar">
        <div className="seg">
          {['stock', 'crypto'].map(k => <button key={k} disabled={!!busy} aria-pressed={k === kind} className={k === kind ? 'on' : ''} onClick={() => switchTo(k)}>{k === 'stock' ? 'Stocks' : 'Crypto'}</button>)}
        </div>
        <form onSubmit={e => { e.preventDefault(); setTyping(false); if (input && !busy) load(input) }}>
          <input aria-label="Ticker" placeholder={crypto ? 'Coin symbol, e.g. BTC' : 'Ticker, e.g. AAPL'} value={input} autoComplete="off" onChange={e => { setTyping(true); setInput(e.target.value.toUpperCase()) }} onKeyDown={e => e.key === 'Escape' && setTyping(false)} />
          <button className="primary" disabled={!!busy}>{busy === 'load' ? 'Loading…' : 'Load'}</button>
          {(input || asset) && <button type="button" disabled={!!busy} onClick={clear}>Clear</button>}
        </form>
        {matches.length > 0 && <div className="chips matches">{matches.map(m => <button key={m.symbol} disabled={!!busy} onClick={() => load(m.symbol)}><b>{m.symbol}</b> {m.name} <span className="dim">{m.exchange}</span></button>)}</div>}
        <div className="chips">{QUICK[kind].map(t => <button key={t} disabled={!!busy} className={asset?.ticker === t ? 'on' : ''} onClick={() => load(t)}>{t}</button>)}</div>
      </nav>
      {error && <div className="card" role="alert" style={{ color: '#ff6b6b' }}>{error}</div>}

      {restored && !asset && !error && <div className="card empty" style={{ minHeight: 220 }}>{busy === 'load' ? 'Loading…' : `Search a ${crypto ? 'coin' : 'stock'} or pick one above to start`}</div>}
      {asset && <div className="split">
        <div className="card">
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <div><h2 style={{ margin: 0 }}>{asset.ticker}</h2>{asset.name} <span className="dim">{asset.sector}</span></div>
            <div style={{ textAlign: 'right' }}><div style={{ fontSize: 24 }}>{money(asset.currentPrice)}{asset.currency && asset.currency !== 'USD' && <span className="dim" style={{ fontSize: 13 }}> {asset.currency}</span>}</div>
              <span style={{ color: change >= 0 ? color : '#ff6b6b' }}>{change >= 0 ? '▲' : '▼'} {pct(Math.abs(change))}</span></div>
          </div>
          <div className="dim">52w high {money(asset.weekHigh52)} · low {money(asset.weekLow52)}{asset.marketCap && ` · cap ${asset.marketCap}`}</div>
          <div className="stats"><div>
            <span>Expected swing this week</span>
            {!risk ? 'Calculating… (first time takes longer)' : risk.error ? risk.error : <>
              <b>±{pct(risk.swing)}</b>
              {Math.abs(risk.vs_month) < 0.1 ? 'About as choppy as the past month' : `${pct(Math.abs(risk.vs_month))} ${risk.vs_month > 0 ? 'choppier' : 'calmer'} than the past month`}
              <span>Size of the move, not direction. Aims to cover 8 in 10 weeks ({risk.model}).{!risk.tested && ' Not tested on this symbol.'}</span>
            </>}
          </div></div>
          {risk?.models && <>
            <table><thead><tr><th>Swing model</th><th>This week</th><th>Test error (lower is better)</th></tr></thead>
              <tbody>{risk.models.map(r => <tr key={r.model} className={r.model === risk.model ? 'picked' : ''} style={{ cursor: 'default' }}>
                <td>{r.model}{r.model === 'LSTM' && <span className="dim"> (neural)</span>}</td><td>±{pct(r.swing)}</td><td>{r.error.toFixed(3)}</td></tr>)}</tbody></table>
            {!risk.models.some(r => r.model === 'LSTM') && <div className="dim">LSTM not loaded: run python ml/train_lstm.py with PyTorch installed.</div>}
          </>}
        <div className="row" style={{ justifyContent: 'flex-end' }}>
          {Object.keys(HORIZONS).map(h => <button key={h} disabled={!!busy} className={h === horizon ? 'on' : ''} onClick={() => { setHorizon(h); setResult(null) }}>{h}</button>)}
          <button className="on" disabled={!!busy} onClick={predict}>{busy === 'predict' ? 'Training…' : '▶ Train & predict'}</button>
        </div>
          <Chart data={chart} lines={[['price', 'Price', color], ['ma20', 'MA20', '#4a9eff'], ...forecastLines]} />
          <div className="dim">RSI (14): {rsi?.toFixed(1)}</div>
          <Chart data={asset.history} height={110} domain={[0, 100]} lines={[['rsi', 'RSI', '#fbbf24']]} />
        </div>
        <div className="results">
          {!result && <div className="card empty">{busy === 'predict' ? 'Training models…' : 'Pick a horizon, then Train & predict'}</div>}
          {result && picked && <>
        <div className="card">
          <h2>{model}</h2>
          <div className="dim">{model === 'No change' ? 'The baseline: assumes the price stays where it is.' : picked.mae < flat.mae ? 'Lower error than “no change” in past testing. That does not guarantee the future.' : 'Did not beat “no change” in past testing, so don’t act on this forecast.'}</div>
          <div className="stats">
            <div><span>Forecast price</span><b>{money(picked.price)}</b>{pct(picked.price / asset.currentPrice - 1)}</div>
            <div><span>Average error</span><b>{pct(picked.mae)}</b>no change: {pct(flat.mae)}</div>
            {boosted && <div><span>Likely range</span><b>{money(last.lower)}</b>to {money(last.upper)} (held {pct(result.metrics.coverage)})</div>}
          </div>
        </div>
        <div className="card">
          <b>All models for {asset.ticker}</b> <span className="dim">click one to highlight it</span>
          <table><thead><tr><th>Model</th><th>Forecast</th><th>Change</th><th>Error</th><th>Direction</th></tr></thead>
            <tbody>{forecasts.map(r => <tr key={r.model} className={r.model === model ? 'picked' : ''} onClick={() => setModel(r.model)}>
              <td><button className="link" onClick={() => setModel(r.model)}><span style={{ color: MODELS[r.model] }}>■</span> {r.model}</button></td>
              <td>{money(r.price)}</td><td>{pct(r.price / asset.currentPrice - 1)}</td><td>{pct(r.mae)}</td><td>{r.direction === null ? '—' : pct(r.direction)}</td></tr>)}</tbody></table>
          <div className="dim">Error is in log-return terms. Always guessing “up” scores {pct(result.metrics.always_up)} on direction.</div>
        </div>
        <div className="card">
          <b>Backtest of gradient boosting: growth of $1 after costs</b>
          <Chart data={result.equity} lines={[['strategy', 'Model strategy', color], ['hold', 'Buy and hold', '#888']]} />
        </div>
          </>}
        </div>
      </div>}
      <p className="dim">Educational use only. Not financial advice.</p>
    </main>
  )
}