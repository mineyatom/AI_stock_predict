import { Fragment, useEffect, useState, type FormEvent } from 'react'
import './HistoryPanel.css'

const API = 'http://127.0.0.1:8000'
type Status = 'all' | 'correct' | 'incorrect' | 'pending'
type Filters = { query: string; exact: string; start: string; end: string; status: Status; confidence: string }
type RecordItem = {
  id: number
  date: string | null
  code: string
  name: string
  direction: string
  confidence: number | null
  up_probability: number | null
  down_probability: number | null
  reference_price: number | null
  lower_price: number | null
  upper_price: number | null
  actual_close: number | null
  actual_direction: string
  verdict: string
  status: Exclude<Status, 'all'>
}
type HistoryData = {
  items: RecordItem[]
  page: number
  page_size: number
  total_pages: number
  total: number
  correct_count: number
  incorrect_count: number
  pending_count: number
  accuracy: number | null
}
type DetailData = { id: number; ai_summary: string | null }
const initialFilters = (stock = ''): Filters => ({ query: stock, exact: stock, start: '', end: '', status: 'all', confidence: '' })
const price = (value: number | null) => value === null ? '—' : value.toLocaleString('zh-TW', { maximumFractionDigits: 2 })
const percent = (value: number | null) => value === null ? '—' : value.toFixed(2) + '%'
const statusLabel = { correct: '正確', incorrect: '錯誤', pending: '未驗證' }

function Direction({ value }: { value: string }) {
  return <span className={value === '上漲' ? 'history-up' : value === '下跌' ? 'history-down' : 'history-muted'}>{value === '上漲' ? '↑ ' : value === '下跌' ? '↓ ' : ''}{value || '—'}</span>
}
export default function HistoryPanel({ initialStock, refreshToken }: { initialStock: string; refreshToken: number }) {
  const [draft, setDraft] = useState<Filters>(() => initialFilters(initialStock))
  const [filters, setFilters] = useState<Filters>(() => initialFilters(initialStock))
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(20)
  const [data, setData] = useState<HistoryData | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [inputError, setInputError] = useState('')
  const [selected, setSelected] = useState<number | null>(null)
  const [detail, setDetail] = useState<DetailData | null>(null)
  const [detailError, setDetailError] = useState('')
  const [detailLoading, setDetailLoading] = useState(false)

  useEffect(() => {
    let active = true
    const controller = new AbortController()
    const timeout = window.setTimeout(() => controller.abort(), 15000)
    setLoading(true)
    setError('')
    setData(null)
    setSelected(null)
    const params = new URLSearchParams({ page: String(page), page_size: String(pageSize), status: filters.status })
    if (filters.exact) params.set('stock', filters.exact)
    else if (filters.query.trim()) params.set('q', filters.query.trim())
    if (filters.start) params.set('start_date', filters.start)
    if (filters.end) params.set('end_date', filters.end)
    if (filters.confidence !== '') params.set('min_confidence', filters.confidence)
    const load = async () => {
      try {
        const response = await fetch(API + '/api/history?' + params.toString(), { signal: controller.signal, cache: 'no-store' })
        const result = await response.json()
        if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : '歷史紀錄讀取失敗（HTTP ' + response.status + '）')
        if (!Array.isArray(result.items) || !Number.isInteger(result.total_pages)) throw new Error('後端紀錄格式異常')
        if (active) setData(result as HistoryData)
      } catch (err) {
        if (active) setError(controller.signal.aborted ? '讀取歷史紀錄逾時，請重試。' : err instanceof Error ? err.message : '歷史紀錄讀取失敗')
      } finally {
        window.clearTimeout(timeout)
        if (active) setLoading(false)
      }
    }
    void load()
    return () => { active = false; controller.abort(); window.clearTimeout(timeout) }
  }, [filters, page, pageSize, refreshToken])

  useEffect(() => {
    if (selected === null) return
    let active = true
    const controller = new AbortController()
    const timeout = window.setTimeout(() => controller.abort(), 10000)
    setDetail(null)
    setDetailError('')
    setDetailLoading(true)
    const load = async () => {
      try {
        const response = await fetch(API + '/api/history/' + selected, { signal: controller.signal, cache: 'no-store' })
        const result = await response.json()
        if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : '歷史分析讀取失敗')
        if (result.id !== selected) throw new Error('歷史分析格式異常')
        if (active) setDetail(result as DetailData)
      } catch (err) {
        if (active) setDetailError(controller.signal.aborted ? '讀取逾時，請收合後重試。' : err instanceof Error ? err.message : '歷史分析讀取失敗')
      } finally {
        window.clearTimeout(timeout)
        if (active) setDetailLoading(false)
      }
    }
    void load()
    return () => { active = false; controller.abort(); window.clearTimeout(timeout) }
  }, [selected])

  function apply(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (draft.start && draft.end && draft.start > draft.end) {
      setInputError('開始日期不能晚於結束日期。')
      return
    }
    if (draft.confidence !== '' && (!Number.isFinite(Number(draft.confidence)) || Number(draft.confidence) < 0 || Number(draft.confidence) > 100)) {
      setInputError('信心值需介於 0 至 100。')
      return
    }
    setInputError('')
    setPage(1)
    setFilters({ ...draft })
  }

  function reset() {
    const empty = initialFilters()
    setDraft(empty)
    setFilters(empty)
    setInputError('')
    setPage(1)
  }

  const setField = <K extends keyof Filters,>(key: K, value: Filters[K]) =>
    setDraft(old => ({ ...old, [key]: value }))

  function toggleDetail(id: number) {
    setDetail(null)
    setDetailError('')
    setDetailLoading(selected !== id)
    setSelected(old => old === id ? null : id)
  }

  return (
    <section className="ranking-panel history-panel" aria-labelledby="history-title">
      <div className="ranking-panel-head">
        <div><h2 id="history-title">歷史預測紀錄</h2><p>查看每筆正式預測、實際收盤及驗證結果；以預測日期篩選。</p></div>
        {data && <span className="history-muted">符合條件 {data.total.toLocaleString()} 筆</span>}
      </div>
      <form className="history-filters" onSubmit={apply}>
        <label><span>股票代號或名稱</span><input value={draft.query} maxLength={100} placeholder="例如 2330 或 台積電" onChange={e => setDraft(v => ({ ...v, query: e.target.value, exact: '' }))} /></label>
        <label><span>開始日期</span><input type="date" value={draft.start} onChange={e => setField('start',e.target.value)} /></label>
        <label><span>結束日期</span><input type="date" value={draft.end} onChange={e => setField('end',e.target.value)} /></label>
        <label><span>驗證結果</span><select value={draft.status} onChange={e => setField('status',e.target.value as Status)}><option value="all">全部</option><option value="correct">正確</option><option value="incorrect">錯誤</option><option value="pending">未驗證</option></select></label>
        <label><span>最低信心值</span><select value={draft.confidence} onChange={e => setField('confidence',e.target.value)}><option value="">不限</option><option value="50">≥ 50%</option><option value="60">≥ 60%</option><option value="70">≥ 70%</option><option value="80">≥ 80%</option><option value="90">≥ 90%</option></select></label>
        <div className="history-actions"><button type="submit" className="history-primary">查詢</button><button type="button" onClick={reset}>清除</button></div>
      </form>
      {draft.exact && <p className="history-note">由股票排行帶入：{draft.exact}（精確代號比對，可重新輸入或清除）</p>}
      {inputError && <p className="history-error" role="alert">{inputError}</p>}
      {error && <p className="history-error" role="alert">{error} 可重新查詢或按上方更新資料。</p>}
      {loading && <div className="ranking-empty" role="status">正在讀取歷史預測資料…</div>}
      {!loading && data && (
        <>
          <div className="history-filter-summary" aria-label="目前查詢結果統計">
            <span>查詢結果 <strong>{data.total}</strong> 筆</span>
            <span>正確 <strong className="history-up">{data.correct_count}</strong></span>
            <span>錯誤 <strong className="history-down">{data.incorrect_count}</strong></span>
            <span>未驗證 <strong>{data.pending_count}</strong></span>
            <span>查詢準確率 <strong>{percent(data.accuracy)}</strong></span>
          </div>
          <div className="history-table-wrap" tabIndex={0} aria-label="歷史紀錄表，可水平捲動">
            <table className="history-table">
              <thead><tr><th scope="col">預測日期</th><th scope="col">股票</th><th scope="col">預測方向</th><th scope="col">信心值</th><th scope="col">參考價</th><th scope="col">預測區間</th><th scope="col">實際收盤</th><th scope="col">實際漲跌</th><th scope="col">驗證結果</th><th scope="col">詳情</th></tr></thead>
              <tbody>
                {data.items.map(item => (
                  <Fragment key={item.id}>
                    <tr>
                      <td>{item.date ?? '—'}</td>
                      <th scope="row"><strong>{item.code || '—'}</strong><small>{item.name !== item.code ? item.name : ''}</small></th>
                      <td><Direction value={item.direction}/></td>
                      <td>{percent(item.confidence)}</td>
                      <td>{price(item.reference_price)}</td>
                      <td>{item.lower_price === null && item.upper_price === null ? '—' : price(item.lower_price) + ' ~ ' + price(item.upper_price)}</td>
                      <td>{price(item.actual_close)}</td>
                      <td><Direction value={item.actual_direction}/></td>
                      <td><span className={'history-badge history-' + item.status} title={item.verdict || undefined}>{statusLabel[item.status]}</span></td>
                      <td><button type="button" className="history-detail-button" aria-expanded={selected === item.id} onClick={() => toggleDetail(item.id)}>{selected === item.id ? '收合' : '查看'}</button></td>
                    </tr>
                    {selected === item.id && (
                      <tr className="history-detail-row"><td colSpan={10}>
                        <div className="history-detail">
                          <div className="history-detail-probs"><strong>模型原始機率</strong><span className="history-up">上漲 {percent(item.up_probability)}</span><span className="history-down">下跌 {percent(item.down_probability)}</span></div>
                          <h3>歷史 AI 分析</h3>
                          {detailLoading ? <p role="status">讀取已儲存摘要…</p> : detailError ? <p role="alert" className="history-error">{detailError}</p> : detail?.id === item.id && <p className="history-summary-text">{detail.ai_summary ?? '此筆紀錄沒有儲存 AI 分析。'}</p>}
                          <p className="history-note">僅顯示當時已儲存的內容，不重新生成。</p>
                        </div>
                      </td></tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
            {data.items.length === 0 && <div className="ranking-empty">沒有符合條件的歷史紀錄。</div>}
          </div>
          <div className="history-pagination">
            <span>{data.total ? (data.page - 1) * data.page_size + 1 : 0}–{Math.min(data.page * data.page_size, data.total)} / {data.total} 筆</span>
            <div className="history-page-controls">
              <label>每頁 <select value={pageSize} onChange={e => { setPageSize(Number(e.target.value)); setPage(1) }}><option value={20}>20</option><option value={50}>50</option><option value={100}>100</option></select> 筆</label>
              <button type="button" disabled={data.page <= 1} onClick={() => setPage(data.page - 1)}>上一頁</button>
              <span>{data.page} / {data.total_pages}</span>
              <button type="button" disabled={data.page >= data.total_pages} onClick={() => setPage(data.page + 1)}>下一頁</button>
            </div>
          </div>
        </>
      )}
    </section>
  )
}
