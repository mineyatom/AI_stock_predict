import { useEffect, useRef, useState, type FormEvent } from 'react'
import CandlestickChart from '../components/CandlestickChart'
import './PredictPage.css'

const API = 'http://127.0.0.1:8000'

type PredictionResult = {
  stock_id: string
  stock_name: string
  direction: '上漲' | '下跌'
  confidence: number
  confidence_level: string
  up_probability: number
  down_probability: number
  latest_close: number | null
  price_range: string | null
  top_features: string[]
  positive_factors: string[]
  negative_factors: string[]
  data_date: string | null
  generated_at: string
}

type Connection = 'checking' | 'online' | 'offline'

const stockShortcuts = ['2330', '2454', '2317', '0050']
const formatPrice = (value: number | null) =>
  value === null ? '—' : value.toLocaleString('zh-TW', { maximumFractionDigits: 2 })

function Factors({ title, items, tone }: { title: string; items: string[]; tone: string }) {
  return (
    <div className="predict-factor-group">
      <h3 className={tone}>{title}</h3>
      {items.length ? (
        <ul>{items.map((item, i) => <li key={i + '-' + item}>{item}</li>)}</ul>
      ) : <p className="predict-muted">模型未提供因素</p>}
    </div>
  )
}

export default function PredictPage() {
  const [stockId, setStockId] = useState('')
  const [result, setResult] = useState<PredictionResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [connection, setConnection] = useState<Connection>('checking')
  const [showChart, setShowChart] = useState(false)
  const requestRef = useRef<AbortController | null>(null)

  useEffect(() => {
    let active = true
    let healthController: AbortController | null = null
    let timeout: number | undefined
    const check = async () => {
      healthController?.abort()
      const controller = new AbortController()
      healthController = controller
      timeout = window.setTimeout(() => controller.abort(), 5000)
      try {
        const response = await fetch(API + '/api/health', { signal: controller.signal, cache: 'no-store' })
        if (!response.ok) throw new Error('health failed')
        const data = await response.json()
        if (data.status !== 'online') throw new Error('unexpected health status')
        if (active) setConnection('online')
      } catch {
        if (active) setConnection('offline')
      } finally {
        window.clearTimeout(timeout)
      }
    }

    void check()
    const interval = window.setInterval(check, 30000)
    return () => {
      active = false
      window.clearInterval(interval)
      window.clearTimeout(timeout)
      healthController?.abort()
      const pending = requestRef.current
      requestRef.current = null
      pending?.abort()
    }
  }, [])

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (requestRef.current) return
    const code = stockId.trim().toUpperCase().replace(/\.(TW|TWO)$/, '')
    if (!/^[0-9]{4,6}[A-Z]{0,2}$/.test(code)) {
      setError('請輸入有效的台股代號，例如 2330 或 0050。')
      return
    }

    const controller = new AbortController()
    requestRef.current = controller
    setStockId(code)
    setBusy(true)
    setError('')
    setResult(null)
    setShowChart(false)
    // A network timeout only stops waiting; the server may still finish the computation.
    const timeout = window.setTimeout(() => controller.abort(), 180000)
    try {
      const response = await fetch(API + '/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ stock_id: code }),
        signal: controller.signal,
      })
      const data = await response.json()
      if (!response.ok) {
        throw new Error(typeof data.detail === 'string' ? data.detail : '預測請求失敗（HTTP ' + response.status + '）')
      }
      if (
        data.stock_id !== code ||
        !['上漲', '下跌'].includes(data.direction) ||
        !Number.isFinite(data.confidence) ||
        !Number.isFinite(data.up_probability) ||
        !Number.isFinite(data.down_probability) ||
        !Array.isArray(data.top_features) ||
        !Array.isArray(data.positive_factors) ||
        !Array.isArray(data.negative_factors)
      ) throw new Error('後端回傳的預測資料格式異常。')
      if (requestRef.current === controller) setResult(data as PredictionResult)
    } catch (err) {
      if (requestRef.current === controller) {
        setError(controller.signal.aborted
          ? '等待預測逾時，後端可能仍在執行。請稍後再試。'
          : err instanceof TypeError
            ? '無法連線後端，請確認 FastAPI 是否已啟動。'
            : err instanceof Error ? err.message : '預測失敗，請稍後再試。')
      }
    } finally {
      window.clearTimeout(timeout)
      if (requestRef.current === controller) {
        requestRef.current = null
        setBusy(false)
      }
    }
  }

  const color = connection === 'online' ? '#34d399' : connection === 'offline' ? '#fb7185' : '#fbbf24'
  const directionClass = result?.direction === '上漲' ? 'predict-up' : 'predict-down'

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">AI</div>
          <div><strong>AI 股票預測</strong><span>智慧分析系統</span></div>
        </div>
        <nav className="nav" aria-label="主要導覽">
          <a className="nav-item" href="#/"><span>▦</span>市場儀表板</a>
          <a className="nav-item active" href="#/predict" aria-current="page"><span>⌁</span>股票預測</a>
          <a className="nav-item" href="#/performance"><span>↗</span>預測績效</a>
          <a className="nav-item" href="#/evaluation"><span>◎</span>模型評估</a>
        </nav>
        <div className="sidebar-footer">
          <div className="status-dot" style={{ background: color, boxShadow: '0 0 8px ' + color, animation: 'none' }} />
          <div>
            <strong style={{ color }} aria-live="polite">{connection === 'online' ? '系統已連線' : connection === 'offline' ? '系統未連線' : '連線檢查中'}</strong>
            <span>{connection === 'online' ? '後端連線正常' : connection === 'offline' ? '後端無法連線' : '正在檢查後端'}</span>
          </div>
        </div>
      </aside>

      <main className="main predict-page">
        <header className="predict-header">
          <div>
            <h1>股票預測</h1>
            <p>輸入台股代號，執行現有模型的單股漲跌分析。</p>
          </div>
          <span className="predict-tag">單股預測</span>
        </header>

        <section className="predict-panel predict-search" aria-labelledby="predict-search-title">
          <div>
            <h2 id="predict-search-title">選擇股票</h2>
            <p className="predict-muted">使用 FinMind 資料及現有 XGBoost 預測核心</p>
          </div>
          <form onSubmit={submit}>
            <label htmlFor="predict-stock-id">股票代號</label>
            <div className="predict-search-row">
              <input id="predict-stock-id" value={stockId} onChange={e => setStockId(e.target.value)}
                placeholder="例如 2330" autoComplete="off" maxLength={12} disabled={busy} required />
              <button type="submit" className="predict-primary" disabled={busy}>
                {busy ? '模型運算中…' : '開始預測 →'}
              </button>
            </div>
          </form>
          <div className="predict-shortcuts">
            <span>快速選擇</span>
            {stockShortcuts.map(code => (
              <button key={code} type="button" disabled={busy} onClick={() => setStockId(code)}>{code}</button>
            ))}
          </div>
          <p className="predict-note">單股預測不寫入每日正式預測紀錄，也不呼叫 OpenAI。每次執行仍會使用市場資料 API 與本機運算資源。</p>
        </section>

        {error && <div className="predict-error" role="alert">{error}</div>}

        {busy && (
          <section className="predict-panel predict-empty" role="status" aria-live="polite">
            <div className="predict-spinner" />
            <h2>正在分析 {stockId}</h2>
            <p>取得資料、建立特徵、執行模型及 SHAP 解釋，請耐心等候。</p>
          </section>
        )}

        {!busy && !result && !error && (
          <section className="predict-panel predict-empty">
            <div className="predict-empty-icon">⌁</div>
            <h2>尚未執行股票預測</h2>
            <p>輸入股票代號後，預測結果與模型解釋將顯示於此。</p>
          </section>
        )}

        {!busy && result && (
          <>
            <section className="predict-panel" aria-label="預測結果">
              <div className="predict-result-heading">
                <div>
                  <span className="predict-muted">個股預測結果</span>
                  <h2>{result.stock_id} <span>{result.stock_name !== result.stock_id ? result.stock_name : ''}</span></h2>
                </div>
                <div className="predict-date">
                  <span>預測時間（台灣）</span>
                  <strong>{result.generated_at.slice(0, 19).replace('T', ' ')}</strong>
                  {result.data_date && <span>模型資料日期：{result.data_date}</span>}
                </div>
              </div>
              <div className="predict-metrics">
                <article><span>預測方向</span><strong className={directionClass}>{result.direction === '上漲' ? '↑' : '↓'} {result.direction}</strong></article>
                <article><span>模型信心值</span><strong>{result.confidence.toFixed(2)}%</strong><small>{result.confidence_level}</small></article>
                <article><span>參考收盤價</span><strong>{formatPrice(result.latest_close)}</strong><small>新台幣</small></article>
                <article><span>模型預測區間</span><strong>{result.price_range ?? '—'}</strong><small>新台幣 · 非保證範圍</small></article>
              </div>
              <div className="predict-probabilities">
                <h3>模型漲跌機率</h3>
                <div className="predict-prob-labels"><strong className="predict-up">上漲 {result.up_probability.toFixed(2)}%</strong><strong className="predict-down">下跌 {result.down_probability.toFixed(2)}%</strong></div>
                <div className="predict-prob-bar" aria-label={`上漲 ${result.up_probability}%，下跌 ${result.down_probability}%`}>
                  <span style={{ flex: result.up_probability }} /><span style={{ flex: result.down_probability }} />
                </div>
                <p className="predict-note">信心值是模型對所選方向的預測機率，不代表實際勝率或經校準的成功機率。資料日期若模型未提供，則不推測日期。</p>
              </div>
            </section>

            <section className="predict-panel">
              <div className="predict-section-heading">
                <div><h2>模型解釋（SHAP）</h2><p className="predict-muted">以下為現有模型回傳的因素名稱，未提供貢獻分數時不製作虛構的長條圖。</p></div>
              </div>
              <div className="predict-factors">
                <Factors title="模型回傳的正向因素" items={result.positive_factors} tone="predict-up" />
                <Factors title="模型回傳的負向因素" items={result.negative_factors} tone="predict-down" />
              </div>
              <div className="predict-features">
                <h3>整體重要特徵</h3>
                <div>{result.top_features.length
                  ? result.top_features.map((feature, i) => <span key={i + '-' + feature}>{feature}</span>)
                  : <p className="predict-muted">模型未提供重要特徵</p>}</div>
              </div>
              <p className="predict-note">因素反映模型內部決策，不表示市場因果關係。AI 文字摘要未接入此頁，避免額外消耗 Token。</p>
            </section>

            <section className="predict-panel">
              <div className="predict-section-heading">
                <div><h2>個股走勢</h2><p className="predict-muted">近 90 日歷史 K 線，按需向市場資料 API 讀取。</p></div>
                <button type="button" className="predict-secondary" aria-expanded={showChart} onClick={() => setShowChart(value => !value)}>
                  {showChart ? '收合 K 線' : '查看 K 線'}
                </button>
              </div>
              {showChart && <CandlestickChart key={result.stock_id} stockId={result.stock_id} />}
            </section>
          </>
        )}

        <footer className="predict-footer">本系統為模型研究與預測驗證用途，模型輸出不代表實際市場結果。</footer>
      </main>
    </div>
  )
}
