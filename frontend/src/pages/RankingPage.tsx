import { useEffect, useState } from 'react'
import './RankingPage.css'
import HistoryPanel from './HistoryPanel'

const API = 'http://127.0.0.1:8000'

type Score = { validated_count: number; correct_count: number; accuracy: number | null }
type StockScore = {
  code: string
  name: string
  total_count: number
  pending_count: number
  overall: Score
  high_confidence: Score
  recent: Record<'10' | '20' | '30', Score>
  latest_validated_date: string | null
}
type RankingResponse = {
  stocks: StockScore[]
  summary: {
    stock_count: number
    total_count: number
    pending_count: number
    overall: Score
    high_confidence: Score
    latest_validated_date: string | null
    skipped_count: number
  }
  high_confidence_threshold: number
  min_rank_samples: number
  generated_at: string
}
type SortMode = 'overall' | 'recent10' | 'recent20' | 'recent30' | 'high' | 'count'
type Connection = 'checking' | 'online' | 'offline'
const options: { value: SortMode; label: string }[] = [
  { value: 'overall', label: '整體準確率' },
  { value: 'recent10', label: '近 10 筆準確率' },
  { value: 'recent20', label: '近 20 筆準確率' },
  { value: 'recent30', label: '近 30 筆準確率' },
  { value: 'high', label: '高信心準確率' },
  { value: 'count', label: '已驗證筆數' },
]

function selectedScore(stock: StockScore, mode: SortMode): Score {
  switch (mode) {
    case 'recent10': return stock.recent['10']
    case 'recent20': return stock.recent['20']
    case 'recent30': return stock.recent['30']
    case 'high': return stock.high_confidence
    default: return stock.overall
  }
}

function formatAccuracy(value: number | null): string {
  return value === null ? '—' : value.toFixed(2) + '%'
}
function ScoreCell({ score, highlight = false }: { score: Score; highlight?: boolean }) {
  return (
    <div className={'ranking-score' + (highlight ? ' ranking-score-active' : '')}>
      <strong>{formatAccuracy(score.accuracy)}</strong>
      <small>{score.correct_count} / {score.validated_count} 筆</small>
      {highlight && score.accuracy !== null && (
        <div className="ranking-bar" aria-hidden="true"><span style={{ width: score.accuracy + '%' }} /></div>
      )}
    </div>
  )
}

export default function RankingPage({ showHistory = false, initialStock = '' }: { showHistory?: boolean; initialStock?: string }) {
  const [connection, setConnection] = useState<Connection>('checking')
  const [data, setData] = useState<RankingResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [reload, setReload] = useState(0)
  const [search, setSearch] = useState('')
  const [sort, setSort] = useState<SortMode>('overall')
  const [hideInsufficient, setHideInsufficient] = useState(false)

  useEffect(() => {
    let active = true
    let controller: AbortController | null = null
    const check = async () => {
      const current = new AbortController()
      controller?.abort()
      controller = current
      const timeout = window.setTimeout(() => current.abort(), 5000)
      try {
        const response = await fetch(API + '/api/health', { signal: current.signal, cache: 'no-store' })
        if (!response.ok || (await response.json()).status !== 'online') throw new Error('health unavailable')
        if (active && controller === current) setConnection('online')
      } catch {
        if (active && controller === current) setConnection('offline')
      } finally {
        window.clearTimeout(timeout)
      }
    }
    void check()
    const interval = window.setInterval(check, 30000)
    return () => {
      active = false
      controller?.abort()
      window.clearInterval(interval)
    }
  }, [])

  useEffect(() => {
    let active = true
    const controller = new AbortController()
    const timeout = window.setTimeout(() => controller.abort(), 15000)
    setLoading(true)
    setError('')
    async function load() {
      try {
        const response = await fetch(API + '/api/ranking', { signal: controller.signal, cache: 'no-store' })
        const result = await response.json()
        if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : '排行資料取得失敗（HTTP ' + response.status + '）')
        if (!Array.isArray(result.stocks) || !result.summary || !Number.isInteger(result.min_rank_samples)) {
          throw new Error('排行資料格式異常')
        }
        if (active) setData(result as RankingResponse)
      } catch (err) {
        if (active) setError(controller.signal.aborted ? '讀取排行資料逾時，請重試。' : err instanceof Error ? err.message : '排行資料取得失敗')
      } finally {
        window.clearTimeout(timeout)
        if (active) setLoading(false)
      }
    }
    void load()
    return () => {
      active = false
      window.clearTimeout(timeout)
      controller.abort()
    }
  }, [reload])

  const minimum = data?.min_rank_samples ?? 10
  const ranked = [...(data?.stocks ?? [])].sort((a, b) => {
    const aa = selectedScore(a, sort)
    const bb = selectedScore(b, sort)
    const aEligible = aa.validated_count >= minimum
    const bEligible = bb.validated_count >= minimum
    if (aEligible !== bEligible) return aEligible ? -1 : 1
    const av = sort === 'count' ? aa.validated_count : aa.validated_count ? aa.correct_count / aa.validated_count : -1
    const bv = sort === 'count' ? bb.validated_count : bb.validated_count ? bb.correct_count / bb.validated_count : -1
    return bv - av || bb.validated_count - aa.validated_count || a.code.localeCompare(b.code)
  }).map((stock, index) => ({
    stock,
    rank: selectedScore(stock, sort).validated_count >= minimum ? index + 1 : null,
  }))
  const query = search.trim().toLowerCase()
  const visible = ranked.filter(({ stock, rank }) =>
    (!hideInsufficient || rank !== null) &&
    (!query || (stock.code + ' ' + stock.name).toLowerCase().includes(query))
  )
  const qualified = ranked.filter(item => item.rank !== null).length
  const color = connection === 'online' ? '#34d399' : connection === 'offline' ? '#fb7185' : '#fbbf24'
  const summary = data?.summary

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">AI</div>
          <div><strong>AI 股票預測</strong><span>智慧分析系統</span></div>
        </div>
        <nav className="nav" aria-label="主要導覽">
          <a className="nav-item" href="#/"><span>▦</span>市場儀表板</a>
          <a className="nav-item" href="#/predict"><span>⌁</span>股票預測</a>
          <a className="nav-item active" href="#/performance" aria-current="page"><span>↗</span>預測績效</a>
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
      <main className="main ranking-page">
        <header className="ranking-heading">
          <div><h1>預測績效</h1><p>個股歷史績效與逐筆預測驗證紀錄。</p></div>
          <button type="button" className="ranking-refresh" onClick={() => setReload(value => value + 1)} disabled={loading}>{loading ? '讀取中…' : '↻ 更新資料'}</button>
        </header>

        {error && <div className="ranking-error" role="alert">{error}{data ? '（以下保留上次成功取得的資料。）' : ''}</div>}
        {!data && loading && <section className="ranking-panel ranking-empty" role="status">正在讀取歷史預測紀錄…</section>}

        {data && summary && (
          <>
            <section className="ranking-metrics" aria-label="歷史預測統計">
              <article><span>涵蓋股票</span><strong>{summary.stock_count.toLocaleString()} <small>檔</small></strong><small>含尚未驗證的股票</small></article>
              <article><span>整體準確率</span><strong>{formatAccuracy(summary.overall.accuracy)}</strong><small>正確 {summary.overall.correct_count} / 已驗證 {summary.overall.validated_count} 筆</small></article>
              <article><span>已驗證紀錄</span><strong>{summary.overall.validated_count.toLocaleString()} <small>筆</small></strong><small>共 {summary.total_count} 筆 · {summary.pending_count} 筆未驗證</small></article>
              <article><span>高信心準確率</span><strong>{formatAccuracy(summary.high_confidence.accuracy)}</strong><small>信心值 ≥ {data.high_confidence_threshold}% · 已驗證 {summary.high_confidence.validated_count} 筆</small></article>
            </section>

          </>
        )}

        <nav className="performance-tabs" aria-label="績效檢視">
          <a href="#/performance" className={!showHistory ? 'active' : ''} aria-current={!showHistory ? 'page' : undefined}>股票排行</a>
          <a href="#/performance?tab=history" className={showHistory ? 'active' : ''} aria-current={showHistory ? 'page' : undefined}>歷史紀錄</a>
        </nav>

        {showHistory ? <HistoryPanel key={initialStock} initialStock={initialStock} refreshToken={reload} /> : data && summary && (
            <section className="ranking-panel">
              <div className="ranking-panel-head">
                <div><h2>個股預測績效</h2><p>依目前排序指標名次排列 · {qualified} 檔符合樣本門檻</p></div>
                <div className="ranking-date">
                  <span>最近驗證日期：{summary.latest_validated_date ?? '尚無'}</span>
                  <span>統計時間：{data.generated_at.slice(0, 19).replace('T', ' ')}</span>
                </div>
              </div>
              {summary.skipped_count > 0 && <p className="ranking-warning">有 {summary.skipped_count} 筆股票代號或預測日期不完整的紀錄未納入排行。</p>}
              <div className="ranking-controls">
                <label className="ranking-search"><span>搜尋股票</span><input value={search} onChange={event => setSearch(event.target.value)} placeholder="輸入代號或名稱" /></label>
                <label><span>排序依據</span><select value={sort} onChange={event => setSort(event.target.value as SortMode)}>{options.map(option => <option key={option.value} value={option.value}>{option.label}</option>)}</select></label>
                <label className="ranking-check"><input type="checkbox" checked={hideInsufficient} onChange={event => setHideInsufficient(event.target.checked)} /> 隱藏樣本不足</label>
              </div>
              <p className="ranking-note">準確率＝正確筆數 ÷ 已驗證筆數。近 10 / 20 / 30 筆以各股最近已驗證紀錄計算，使用實際樣本數；排序指標不足 {minimum} 筆不列名次。搜尋不改變原始名次。</p>

              <div className="ranking-table-wrap" tabIndex={0} aria-label="股票歷史績效表，可水平捲動">
                <table className="ranking-table">
                  <thead>
                    <tr>
                      <th scope="col">名次</th><th scope="col">股票</th><th scope="col">已驗證 / 全部</th>
                      <th scope="col">整體準確率</th><th scope="col">近 10 筆</th><th scope="col">近 20 筆</th><th scope="col">近 30 筆</th><th scope="col">高信心準確率</th>
                    </tr>
                  </thead>
                  <tbody>
                    {visible.map(({ stock, rank }) => (
                      <tr key={stock.code}>
                        <td><div className={'ranking-rank' + (rank !== null && rank <= 3 ? ' ranking-top-rank' : '')}>{rank ?? '—'}</div>{rank === null && <small className="ranking-insufficient">樣本不足</small>}</td>
                        <th scope="row"><a className="ranking-stock ranking-stock-link" href={'#/performance?tab=history&stock=' + encodeURIComponent(stock.code)} title="查看此股的歷史預測"><strong>{stock.code}</strong><span>{stock.name !== stock.code ? stock.name : ''}</span></a></th>
                        <td><div className="ranking-score"><strong>{stock.overall.validated_count} / {stock.total_count}</strong><small>{stock.pending_count} 筆未驗證</small></div></td>
                        <td><ScoreCell score={stock.overall} highlight={sort === 'overall'} /></td>
                        <td><ScoreCell score={stock.recent['10']} highlight={sort === 'recent10'} /></td>
                        <td><ScoreCell score={stock.recent['20']} highlight={sort === 'recent20'} /></td>
                        <td><ScoreCell score={stock.recent['30']} highlight={sort === 'recent30'} /></td>
                        <td><ScoreCell score={stock.high_confidence} highlight={sort === 'high'} /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {visible.length === 0 && <div className="ranking-empty">{data.stocks.length === 0 ? '目前沒有歷史預測紀錄。' : '沒有符合搜尋或篩選條件的股票。'}</div>}
              </div>
              <div className="ranking-table-footer"><span>顯示 {visible.length} / {data.stocks.length} 檔股票</span><span>每格下方為正確 / 已驗證筆數</span></div>
            </section>
        )}
        <footer className="ranking-footer">資料來源：既有 SQLite 預測紀錄。歷史準確率不是投資報酬率，也不保證未來預測表現。</footer>
      </main>
    </div>
  )
}
