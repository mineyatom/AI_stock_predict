import { useEffect, useState } from 'react'
import './EvaluationPage.css'

const API = 'http://127.0.0.1:8000'
type Score = { total: number; correct: number; accuracy: number | null }
type Level = 'normal' | 'warning' | 'critical' | 'unknown'
type EvaluationData = {
  generated_at: string
  as_of: string
  total_count: number
  pending_count: number
  overall: Score
  metrics: {
    accuracy: number | null
    binary_accuracy: number | null
    precision: number | null
    recall: number | null
    f1: number | null
    binary_count: number
    flat_count: number
    binary_excluded_count: number
    inconsistent_verdict_count: number
    matrix: { tp: number; tn: number; fp: number; fn: number }
  }
  confidence_bins: (Score & { label: string; mean_confidence: number | null })[]
  missing_confidence_count: number
  invalid_or_future_date_count: number
  latest_validated_date: string | null
  recent7: Score
  recent30: Score
  minimum_monitor_samples: number
  health: { score: number | null; status: string; level: Level }
  trend: { difference: number | null; status: string }
  drift: { difference: number | null; status: string; level: Level }
  daily: (Score & { date: string })[]
}
const pct = (n: number | null) => n === null ? '—' : n.toFixed(2) + '%'
const delta = (n: number | null) => n === null ? '—' : (n > 0 ? '+' : '') + n.toFixed(2) + ' 個百分點'
const levelClass = (level: Level) => 'eval-level-' + level

function Metric({ title, value, detail }: { title: string; value: number | null; detail: string }) {
  return <article className="eval-metric"><span>{title}</span><strong>{pct(value)}</strong><small>{detail}</small></article>
}
function AccuracyTile({ label, value }: { label: string; value: Score }) {
  return <div className="eval-accuracy-tile"><span>{label}</span><strong>{pct(value.accuracy)}</strong><small>{value.correct} / {value.total} 筆正確</small></div>
}

export default function EvaluationPage() {
  const [connection, setConnection] = useState<'checking' | 'online' | 'offline'>('checking')
  const [data, setData] = useState<EvaluationData | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [reload, setReload] = useState(0)
  useEffect(() => {
    let active = true
    let controller: AbortController | null = null
    const check = async () => {
      const current = new AbortController()
      controller?.abort()
      controller = current
      const timeout = window.setTimeout(() => current.abort(), 5000)
      try {
        const r = await fetch(API + '/api/health', { signal: current.signal, cache: 'no-store' })
        if (!r.ok || (await r.json()).status !== 'online') throw new Error('health unavailable')
        if (active && controller === current) setConnection('online')
      } catch {
        if (active && controller === current) setConnection('offline')
      } finally {
        window.clearTimeout(timeout)
      }
    }
    void check()
    const timer = window.setInterval(check, 30000)
    return () => { active = false; controller?.abort(); window.clearInterval(timer) }
  }, [])
  useEffect(() => {
    let active = true
    const controller = new AbortController()
    const timer = window.setTimeout(() => controller.abort(), 15000)
    setLoading(true)
    setError('')
    async function load() {
      try {
        const r = await fetch(API + '/api/evaluation', { signal: controller.signal, cache: 'no-store' })
        const result = await r.json()
        if (!r.ok) throw new Error(typeof result.detail === 'string' ? result.detail : '評估資料取得失敗（HTTP ' + r.status + '）')
        if (!result.metrics || !result.overall || !result.health || !Array.isArray(result.confidence_bins) || !Array.isArray(result.daily)) throw new Error('後端評估資料格式異常')
        if (active) setData(result as EvaluationData)
      } catch (err) {
        if (active) setError(controller.signal.aborted ? '讀取模型評估逾時，請重試。' : err instanceof Error ? err.message : '模型評估讀取失敗')
      } finally {
        window.clearTimeout(timer)
        if (active) setLoading(false)
      }
    }
    void load()
    return () => { active = false; controller.abort(); window.clearTimeout(timer) }
  }, [reload])
  const color = connection === 'online' ? '#34d399' : connection === 'offline' ? '#fb7185' : '#fbbf24'
  const metrics = data?.metrics
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand"><div className="brand-mark">AI</div><div><strong>AI 股票預測</strong><span>智慧分析系統</span></div></div>
        <nav className="nav" aria-label="主要導覽">
          <a className="nav-item" href="#/"><span>▦</span>市場儀表板</a>
          <a className="nav-item" href="#/predict"><span>⌁</span>股票預測</a>
          <a className="nav-item" href="#/performance"><span>↗</span>預測績效</a>
          <a className="nav-item active" href="#/evaluation" aria-current="page"><span>◎</span>模型評估</a>
        </nav>
        <div className="sidebar-footer">
          <div className="status-dot" style={{ background: color, boxShadow: '0 0 8px ' + color, animation: 'none' }} />
          <div><strong style={{ color }} aria-live="polite">{connection === 'online' ? '系統已連線' : connection === 'offline' ? '系統未連線' : '連線檢查中'}</strong><span>{connection === 'online' ? '後端連線正常' : connection === 'offline' ? '後端無法連線' : '正在檢查後端'}</span></div>
        </div>
      </aside>
      <main className="main eval-page">
        <header className="eval-heading">
          <div><h1>模型評估</h1><p>歷史驗證、信心區間及模型穩定性分析</p></div>
          <button type="button" className="eval-refresh" onClick={() => setReload(v => v + 1)} disabled={loading}>{loading ? '讀取中…' : '↻ 更新資料'}</button>
        </header>
        {error && <div className="eval-error" role="alert">{error}{data ? '（以下為上次成功讀取的資料。）' : ''}</div>}
        {!data && loading && <section className="eval-panel eval-empty" role="status">正在讀取模型歷史驗證紀錄…</section>}
        {data && metrics && (
          <>
            <div className="eval-data-line">
              <span>已驗證 {data.overall.total.toLocaleString()} / {data.total_count.toLocaleString()} 筆</span>
              <span>最近已驗證預測日：{data.latest_validated_date ?? '尚無'}</span>
              <span>統計時間（台灣）：{data.generated_at.slice(0,19).replace('T', ' ')}</span>
            </div>
            <section className="eval-metrics" aria-label="模型分類指標">
              <Metric title="準確率 Accuracy" value={metrics.accuracy} detail={`全部已驗證：${data.overall.correct} / ${data.overall.total} 筆正確`} />
              <Metric title="精確率 Precision" value={metrics.precision} detail="預測上漲中，實際上漲的比例" />
              <Metric title="召回率 Recall" value={metrics.recall} detail="實際上漲中，正確抓到的比例" />
              <Metric title="F1 分數" value={metrics.f1} detail="精確率與召回率的調和平均" />
            </section>
            {data.overall.total === 0 && <div className="eval-notice">目前沒有已驗證預測紀錄，無法計算有效的績效指標。</div>}

            <div className="eval-two">
              <section className="eval-panel">
                <div className="eval-panel-title"><h2>混淆矩陣</h2><span>上漲為正類</span></div>
                <table className="eval-matrix">
                  <thead><tr><th scope="col">預測 / 實際</th><th scope="col">實際下跌</th><th scope="col">實際上漲</th></tr></thead>
                  <tbody>
                    <tr><th scope="row">預測下跌</th><td className="eval-correct"><small>TN</small><strong>{metrics.matrix.tn}</strong></td><td className="eval-wrong"><small>FN</small><strong>{metrics.matrix.fn}</strong></td></tr>
                    <tr><th scope="row">預測上漲</th><td className="eval-wrong"><small>FP</small><strong>{metrics.matrix.fp}</strong></td><td className="eval-correct"><small>TP</small><strong>{metrics.matrix.tp}</strong></td></tr>
                  </tbody>
                </table>
                <p className="eval-note">二分類有效 {metrics.binary_count} 筆，二分類準確率 {pct(metrics.binary_accuracy)}。排除 {metrics.binary_excluded_count} 筆非二分類紀錄，其中實際持平 {metrics.flat_count} 筆。首頁式準確率仍以全部已驗證紀錄的正確標記計算。</p>
                {metrics.inconsistent_verdict_count > 0 && <p className="eval-warning">有 {metrics.inconsistent_verdict_count} 筆二分類紀錄的正確標記與方向不一致，請檢查資料。</p>}
              </section>
              <section className="eval-panel">
                <div className="eval-panel-title"><h2>模型健康狀態</h2><span className={levelClass(data.health.level)}>{data.health.status}</span></div>
                <div className="eval-health-score"><strong>{data.health.score === null ? '—' : data.health.score.toFixed(1)}</strong><span>/ 100</span></div>
                {data.health.score !== null && <div className="eval-health-track"><span style={{ width: data.health.score + '%' }} /></div>}
                <div className="eval-health-grid">
                  <AccuracyTile label="近 7 日" value={data.recent7} />
                  <AccuracyTile label="近 30 日" value={data.recent30} />
                  <AccuracyTile label="歷史整體" value={data.overall} />
                  <div className="eval-accuracy-tile"><span>已驗證紀錄</span><strong>{data.overall.total}</strong><small>未驗證 {data.pending_count} 筆</small></div>
                </div>
                <p className="eval-note">沿用歷史版本加權方式：7 日 40%、30 日 30%、整體 20%、樣本量最多 10%。近期需至少 {data.minimum_monitor_samples} 筆；非標準模型準確率。</p>
              </section>
            </div>

            <section className="eval-panel">
              <div className="eval-panel-title"><h2>信心區間準確率</h2><div className="eval-legend"><span><i className="eval-blue" />實際準確率</span><span><i className="eval-gray" />平均信心值</span></div></div>
              <div className="eval-confidence-table">
                <div className="eval-bin-header"><span>信心區間</span><span>信心值與準確率</span><span>正確 / 驗證</span></div>
                {data.confidence_bins.map(bin => (
                  <div className="eval-bin-row" key={bin.label}>
                    <strong>{bin.label}</strong>
                    <div className="eval-bin-bars">
                      {bin.total > 0 ? (
                        <>
                          <div className="eval-bin-line"><div className="eval-bar-track"><span className="eval-blue" style={{ width: (bin.accuracy ?? 0) + '%' }} /></div><span>{pct(bin.accuracy)}</span></div>
                          <div className="eval-bin-line"><div className="eval-bar-track"><span className="eval-gray" style={{ width: (bin.mean_confidence ?? 0) + '%' }} /></div><span>{pct(bin.mean_confidence)}</span></div>
                        </>
                      ) : <span className="eval-muted">無已驗證樣本</span>}
                    </div>
                    <span>{bin.correct} / {bin.total} 筆{bin.total > 0 && bin.total < data.minimum_monitor_samples && <small className="eval-warning">樣本少</small>}</span>
                  </div>
                ))}
              </div>
              <p className="eval-note">比較每組實際準確率與模型平均信心值；信心值不一定是經校準的正確機率。{data.missing_confidence_count > 0 ? `有 ${data.missing_confidence_count} 筆信心值缺失或異常，未納入區間分析。` : ''}</p>
            </section>

            <div className="eval-two">
              <section className="eval-panel">
                <div className="eval-panel-title"><h2>模型績效趨勢</h2><span>{data.trend.status}</span></div>
                <div className="eval-difference">{delta(data.trend.difference)}</div>
                <p className="eval-note">近 7 日準確率減去近 30 日準確率；兩個區間重疊，這是觀察指標。</p>
              </section>
              <section className="eval-panel">
                <div className="eval-panel-title"><h2>績效偏移警示（Drift）</h2><span className={levelClass(data.drift.level)}>{data.drift.status}</span></div>
                <div className="eval-difference">{delta(data.drift.difference)}</div>
                <p className="eval-note">近 7 日與歷史整體準確率差距。絕對差距 ≥3 個百分點警示、≥8 個百分點偏離較大；不代表已證實資料漂移。</p>
              </section>
            </div>
            <section className="eval-panel">
              <div className="eval-panel-title"><h2>近 30 日每日準確率</h2><span>僅顯示有驗證資料的日期</span></div>
              {data.daily.length > 0 ? (
                <div className="eval-chart-wrap" tabIndex={0} aria-label="每日準確率，可水平捲動">
                  <div className="eval-chart">
                    {data.daily.map(day => (
                      <div className="eval-chart-col" key={day.date} title={`${day.date}：${pct(day.accuracy)}，${day.correct}/${day.total} 筆`}>
                        <div className="eval-chart-value">{pct(day.accuracy)}</div>
                        <div className="eval-chart-track"><span style={{ height: (day.accuracy ?? 0) + '%' }} /></div>
                        <small>{day.date.slice(5).replace('-', '/')}</small>
                        <small>{day.correct}/{day.total}</small>
                      </div>
                    ))}
                  </div>
                </div>
              ) : <div className="eval-empty">近 30 日尚無已驗證的預測紀錄。</div>}
              <p className="eval-note">以台灣日期 {data.as_of} 為統計基準，近 7／30 日是日曆天，不是最近 7／30 筆。{data.invalid_or_future_date_count ? `另有 ${data.invalid_or_future_date_count} 筆日期無效或在未來，未納入期間統計。` : ''}</p>
            </section>
            <section className="eval-panel eval-summary">
              <div className="eval-panel-title"><h2>AI 模型評估摘要</h2><span>暫未啟用</span></div>
              <p className="eval-note">保留原有功能位置；目前僅呈現資料庫統計，避免呼叫 OpenAI 消耗額度。</p>
            </section>
          </>
        )}
        <footer className="eval-footer">資料來源：SQLite 歷史預測紀錄。未分離模型版本的歷史資料不視為單一模型的獨立回測結果。</footer>
      </main>
    </div>
  )
}
