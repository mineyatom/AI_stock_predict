import { useEffect, useState } from 'react'
import CandlestickChart from '../components/CandlestickChart'
import PredictPage from './PredictPage'
import RankingPage from './RankingPage'
import EvaluationPage from './EvaluationPage'


// ============================================================
// TypeScript 型別
// ============================================================

type Prediction = {
  code: string
  name: string
  direction: string
  confidence: number
  up_probability: number
  down_probability: number
  predict_close: number | null
  lower_price: number | null
  upper_price: number | null
}


type DashboardData = {
  market_factors?: {
    key: string
    label: string
    status: 'positive' | 'negative' | 'neutral' | 'unknown'
    detail: string
    date: string | null
    source: string
  }[]

  latest_date: string | null
  prediction_count: number
  high_confidence_count: number
  accuracy: number
  validated_count: number
  total_count: number
  predictions: Prediction[]

  market_signal: string
  market_signal_class: string

  model_confidence: string
  model_confidence_class: string

  market_summary: string

  market_outlook: {
    up_count: number
    down_count: number
    high_confidence_count: number
    total_stocks: number
  }
}
// TAIEX K 線單筆資料
type MarketCandle = {
  date: string
  open: number
  high: number
  low: number
  close: number
  volume: number
}

// TAIEX K 線 API 回傳格式
type MarketCandleResponse = {
  stock_id: string
  count: number
  data: MarketCandle[]
  error?: string
}


type SectorItem = {
  name: string
  full_name: string
  change_percent: number
  date: string
}

type SectorResponse = {
  date: string | null
  checked_on: string
  source: string
  strong: SectorItem[]
  weak: SectorItem[]
  available_count: number
  cached: boolean
  warning?: string
  error?: string
}

type NewsItem = {
  title: string
  url: string
  published_at: string | null
  source: string
}

type NewsResponse = {
  items: NewsItem[]
  source: string | null
  fetched_at: string | null
  cached: boolean
  stale: boolean
  error?: string
}

type MarketSessionResponse = {
  status: 'open' | 'preopen' | 'closed' | 'holiday' | 'unknown'
  label: string
  detail: string
  checked_at: string
  timezone: string
  session: string
  calendar_source: string | null
  source_url: string
  scheduled_only: boolean
}

type ConnectionStatus = 'checking' | 'online' | 'offline'

type SystemStatusItem = {
  key: string
  name: string
  status: 'normal' | 'warning' | 'error'
  label: string
  detail: string
}

type SystemStatusResponse = {
  overall: 'normal' | 'warning' | 'error'
  checks: SystemStatusItem[]
}




// ============================================================
// Dashboard
// ============================================================

function DashboardHome() {

  // ==========================================================
  // State
  // ==========================================================

  const [
    dashboardData,
    setDashboardData,
  ] = useState<DashboardData | null>(
    null
  )

  const [
    loading,
    setLoading,
  ] = useState(true)

  const [
    error,
    setError,
  ] = useState<string | null>(
    null
  )
  const [
  taiexData,
  setTaiexData,
  ] = useState<MarketCandle[]>([])


  const [
    sectorData,
    setSectorData,
  ] = useState<SectorResponse | null>(null)

  const [
    sectorMode,
    setSectorMode,
  ] = useState<'strong' | 'weak'>('strong')

  const [
    sectorLoading,
    setSectorLoading,
  ] = useState(true)

  const [
    sectorError,
    setSectorError,
  ] = useState<string | null>(null)

  const [newsData, setNewsData] = useState<NewsResponse | null>(null)
  const [newsLoading, setNewsLoading] = useState(true)
  const [newsError, setNewsError] = useState<string | null>(null)
  const [showAllNews, setShowAllNews] = useState(false)
  const [showAllPredictions, setShowAllPredictions] = useState(false)

  const [connectionStatus, setConnectionStatus] =
    useState<ConnectionStatus>('checking')
  const [marketSession, setMarketSession] =
    useState<MarketSessionResponse | null>(null)
  const [marketSessionLoading, setMarketSessionLoading] = useState(true)

  const [systemStatus, setSystemStatus] =
    useState<SystemStatusResponse | null>(null)
  const [systemStatusLoading, setSystemStatusLoading] =
    useState(true)
  const [systemStatusError, setSystemStatusError] =
    useState<string | null>(null)


  // ==========================================================
  // FastAPI Dashboard API
  // ==========================================================

  useEffect(() => {

    const loadDashboard = async () => {

      try {

        setLoading(true)

        const response = await fetch(
          'http://127.0.0.1:8000/api/dashboard'
        )

        if (!response.ok) {

          throw new Error(
            `HTTP ${response.status}`
          )

        }

        const data: DashboardData =
          await response.json()

        setDashboardData(
          data
        )

        setError(
          null
        )

      } catch (err) {

        console.error(
          'Dashboard API 讀取失敗：',
          err
        )

        setError(
          'Dashboard 資料讀取失敗'
        )

      } finally {

        setLoading(
          false
        )

      }

    }


    loadDashboard()

  }, [])
  // ==========================================================
// TAIEX Market API
// ==========================================================

useEffect(() => {

  const loadTaiex = async () => {

    try {

      const response = await fetch(
        'http://127.0.0.1:8000/api/market/candles/TAIEX?days=90'
      )

      if (!response.ok) {
        throw new Error(
          `HTTP ${response.status}`
        )
      }

      const data: MarketCandleResponse =
        await response.json()

      if (data.error) {
        throw new Error(
          data.error
        )
      }

      setTaiexData(
        data.data ?? []
      )

    } catch (err) {

      console.error(
        'TAIEX API 讀取失敗：',
        err
      )

    }

  }

  loadTaiex()

}, [])


// ==========================================================
// TWSE 盤後類股強弱 API
// ==========================================================

const loadSectors = async () => {
  try {
    setSectorLoading(true)

    const response = await fetch(
      'http://127.0.0.1:8000/api/market/sectors'
    )

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`)
    }

    const data: SectorResponse =
      await response.json()

    if (data.error && data.strong.length === 0) {
      throw new Error(data.error)
    }

    setSectorData(data)
    setSectorError(null)

  } catch (err) {
    console.error(
      'Sector API 讀取失敗：',
      err
    )

    setSectorError('類股資料讀取失敗')

  } finally {
    setSectorLoading(false)
  }
}

useEffect(() => {
  loadSectors()
}, [])

// ==========================================================
// System Status API
// ==========================================================

const loadSystemStatus = async () => {
  try {
    setSystemStatusLoading(true)

    const response = await fetch(
      'http://127.0.0.1:8000/api/system/status'
    )

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`)
    }

    const data: SystemStatusResponse = await response.json()

    setSystemStatus(data)
    setSystemStatusError(null)

  } catch (err) {
    console.error('System Status API 讀取失敗：', err)
    setSystemStatus(null)
    setSystemStatusError('系統狀態讀取失敗')

  } finally {
    setSystemStatusLoading(false)
  }
}

useEffect(() => {
  loadSystemStatus()
}, [])

// ==========================================================
// 首頁連線與市場狀態：獨立於預測、新聞、LLM，每 30 秒更新。
// ==========================================================

useEffect(() => {
  let active = true
  const controllers = new Set<AbortController>()
  let healthBusy = false
  let marketBusy = false

  async function requestStatus(path: string, timeoutMs: number): Promise<unknown> {
    const controller = new AbortController()
    controllers.add(controller)
    const timeout = window.setTimeout(() => controller.abort(), timeoutMs)
    try {
      const response = await fetch('http://127.0.0.1:8000' + path, {
        signal: controller.signal,
        cache: 'no-store',
      })
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      return await response.json()
    } finally {
      window.clearTimeout(timeout)
      controllers.delete(controller)
    }
  }

  async function checkHealth() {
    if (healthBusy) return
    healthBusy = true
    try {
      const data = await requestStatus('/api/health', 5000) as { status?: string }
      if (data?.status !== 'online') throw new Error('Health API 格式錯誤')
      if (active) setConnectionStatus('online')
    } catch {
      if (active) setConnectionStatus('offline')
    } finally {
      healthBusy = false
    }
  }

  async function checkMarket() {
    if (marketBusy) return
    marketBusy = true
    try {
      const data = await requestStatus('/api/market/status', 12000) as MarketSessionResponse
      if (!data || !['open', 'preopen', 'closed', 'holiday', 'unknown'].includes(data.status)
          || typeof data.label !== 'string' || data.scheduled_only !== true) {
        throw new Error('Market Status API 格式錯誤')
      }
      if (active) setMarketSession(data)
    } catch {
      if (active) setMarketSession(null)
    } finally {
      marketBusy = false
      if (active) setMarketSessionLoading(false)
    }
  }

  function refresh() {
    void checkHealth()
    void checkMarket()
  }

  refresh()
  const timer = window.setInterval(refresh, 30000)
  // 分頁切回前景時重新檢查
  const onVisible = () => {
    if (document.visibilityState === 'visible') refresh()
  }
  document.addEventListener('visibilitychange', onVisible)
  window.addEventListener('online', refresh)
  return () => {
    active = false
    window.clearInterval(timer)
    document.removeEventListener('visibilitychange', onVisible)
    window.removeEventListener('online', refresh)
    controllers.forEach(controller => controller.abort())
  }
}, [])

// ==========================================================
// 最新消息 API（單獨載入，不影響股票預測）
// ==========================================================

useEffect(() => {
  let active = true
  let inFlight = false
  const controller = new AbortController()

  async function loadNews() {
    if (inFlight) return
    inFlight = true
    try {
      const response = await fetch(
        'http://127.0.0.1:8000/api/market/news',
        { signal: controller.signal },
      )
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      const data: NewsResponse = await response.json()
      if (!Array.isArray(data.items)) throw new Error('新聞回傳格式錯誤')
      if (active) {
        setNewsData(data)
        setNewsError(data.error ?? null)
      }
    } catch (err) {
      if (active) {
        console.error('新聞 API 讀取失敗：', err)
        setNewsError('新聞資料讀取失敗，請稍後再試。')
      }
    } finally {
      inFlight = false
      if (active) setNewsLoading(false)
    }
  }

  loadNews()
  const timer = window.setInterval(loadNews, 600000)
  return () => {
    active = false
    controller.abort()
    window.clearInterval(timer)
  }
}, [])

const connectionLabel = connectionStatus === 'online'
  ? '系統已連線'
  : connectionStatus === 'offline' ? '系統未連線' : '連線檢查中'
const connectionColor = connectionStatus === 'online'
  ? '#34d399'
  : connectionStatus === 'offline' ? '#fb7185' : '#fbbf24'

const visibleMarket = connectionStatus === 'offline' ? null : marketSession
const marketLabel = visibleMarket?.label ??
  (marketSessionLoading && connectionStatus !== 'offline' ? 'Checking...' : '狀態待確認')
const marketColor = visibleMarket?.status === 'open'
  ? '#34d399'
  : visibleMarket?.status === 'preopen' ? '#fbbf24' : '#94a3b8'
const marketTitle = visibleMarket
  ? `${visibleMarket.detail}｜${visibleMarket.calendar_source ?? '行事曆未取得'}｜${visibleMarket.checked_at}｜不含臨時停市及盤後交易`
  : '未取得市場狀態，不推測開休市'

const displayedSectors =
  sectorMode === 'strong'
    ? sectorData?.strong ?? []
    : sectorData?.weak ?? []

const sectorDate =
  sectorData?.date
    ? sectorData.date.replaceAll('-', '/')
    : '--'


  // ==========================================================
  // API 資料
  // ==========================================================

  const predictions =
    dashboardData?.predictions ?? []


  // 今日所有股票預測信心值的平均，用於 AI 市場展望。
  // 注意：這不是上漲機率，也不是歷史模型勝率。
  const averageConfidence =
    predictions.length > 0
      ? predictions.reduce(
          (sum, stock) => sum + Number(stock.confidence || 0),
          0,
        ) / predictions.length
      : 0

  const averageConfidenceLabel =
    averageConfidence >= 70
      ? '高可信度'
      : averageConfidence >= 55
      ? '中可信度'
      : '低可信度'


  // 預設顯示前五筆，使用者可展開全部 API 預測結果。
  const displayPredictions = showAllPredictions
    ? predictions
    : predictions.slice(0, 5)
    // ==========================================================
// TAIEX 最新行情計算
// ==========================================================

const latestTaiex =
  taiexData.length >= 1
    ? taiexData[taiexData.length - 1]
    : null

const previousTaiex =
  taiexData.length >= 2
    ? taiexData[taiexData.length - 2]
    : null

const taiexChange =
  latestTaiex && previousTaiex
    ? latestTaiex.close - previousTaiex.close
    : null

const taiexChangePercent =
  taiexChange !== null && previousTaiex
    ? (taiexChange / previousTaiex.close) * 100
    : null

const taiexIsUp =
  taiexChange !== null
    ? taiexChange >= 0
    : true


  // ==========================================================
  // 日期格式
  // ==========================================================

  const latestDate =
    dashboardData?.latest_date
      ? dashboardData.latest_date.replaceAll(
          '-',
          '/'
        )
      : '--'


  // ==========================================================
  // UI
  // ==========================================================

  return (

    <div className="app-shell">

      {/* ======================================================
          Sidebar
      ====================================================== */}

      <aside className="sidebar">

        <div className="brand">

          <div className="brand-mark">
            AI
          </div>

          <div>

            <strong>
              AI 股票預測
            </strong>

            <span>
              智慧分析系統
            </span>

          </div>

        </div>


        <nav className="nav">

          <a
            className="nav-item active"
            href="#/"
          >
            <span>
              ▦
            </span>

            市場儀表板
          </a>


          <a
            className="nav-item"
            href="#/predict"
          >
            <span>
              ⌁
            </span>

            股票預測
          </a>


          <a
            className="nav-item"
            href="#/performance"
          >
            <span>
              ↗
            </span>
            預測績效
          </a>


          <a
            className="nav-item"
            href="#/evaluation"
          >
            <span>
              ◎
            </span>

            模型評估
          </a>

        </nav>


        <div className="sidebar-footer">

          <div
            className="status-dot"
            style={{ background: connectionColor, boxShadow: `0 0 8px ${connectionColor}`, animation: 'none' }}
          />

          <div>

            <strong style={{ color: connectionColor }} title="僅代表 FastAPI 連線狀態" aria-live="polite">
              {connectionLabel}
            </strong>

            <span>
              {connectionStatus === 'online'
                ? '後端連線正常'
                : connectionStatus === 'offline' ? '後端無法連線' : '正在檢查後端'}
            </span>

          </div>

        </div>

      </aside>


      {/* ======================================================
          Main
      ====================================================== */}

      <main className="main">

        {/* ====================================================
            Header
        ==================================================== */}

        <header className="topbar">

          <div>

            <p className="eyebrow">
              AI STOCK INTELLIGENCE
            </p>

            <h1>
              市場儀表板
            </h1>

          </div>


          <div className="market-open" title={marketTitle} aria-live="polite"
            style={{ color: marketColor, borderColor: marketColor }}>

            <span className="live-dot" style={{
              background: marketColor,
              boxShadow: `0 0 8px ${marketColor}`,
              animation: visibleMarket?.status === 'open' ? undefined : 'none',
            }} />

            {marketLabel}
            {visibleMarket && visibleMarket.status !== 'unknown' && (
              <small style={{ color: marketColor, opacity: .85 }}>依交易日程</small>
            )}

          </div>

        </header>


        {/* ====================================================
            API Error
        ==================================================== */}

        {error && (

          <div
            style={{
              marginBottom: '14px',
              padding: '10px 14px',
              border:
                '1px solid rgba(255, 80, 100, .3)',
              borderRadius: '7px',
              color: '#ff7385',
              background:
                'rgba(255, 80, 100, .06)',
              fontSize: '11px',
            }}
          >
            {error}
          </div>

        )}


        {/* ====================================================
            Overview
        ==================================================== */}

        <section className="overview-grid">

          {/* TAIEX 真實資料 */}

          <article className="metric-card">

            <span className="metric-label">
              TAIEX
            </span>

            <strong>
             {latestTaiex
              ? latestTaiex.close.toLocaleString(
                  'zh-TW',
                  {
                    minimumFractionDigits: 2,
                    maximumFractionDigits: 2,
                },
            )
            : '--'}
            </strong>

            <span className={
              taiexIsUp
                ? 'positive'
                : 'direction-down'
            }
            >
               {taiexChange !== null &&
               taiexChangePercent !== null
              ? `${
                    taiexIsUp ? '▲' : '▼'
                } ${Math.abs(taiexChange).toFixed(2)} (${
                taiexIsUp ? '+' : '-'
                }${Math.abs(
                 taiexChangePercent,
                ).toFixed(2)}%)`
              : '--'}
            </span>

          </article>


          {/* 真實資料 */}

          <article className="metric-card">

            <span className="metric-label">
              今日 AI 預測
            </span>

            <strong>

              {
                loading
                  ? '--'
                  : dashboardData
                      ?.prediction_count ?? 0
              }

            </strong>

            <span className="metric-note">
              支股票
            </span>

          </article>


          {/* 真實資料 */}

          <article className="metric-card">

            <span className="metric-label">
              模型勝率
            </span>

            <strong>

              {
                loading
                  ? '--'
                  : `${dashboardData?.accuracy ?? 0}%`
              }

            </strong>

            <span className="metric-note">

              已驗證 {
                dashboardData
                  ?.validated_count ?? 0
              } 筆

            </span>

          </article>


          {/* 真實資料 */}

          <article className="metric-card">

            <span className="metric-label">
              高信心預測
            </span>

            <strong>

              {
                loading
                  ? '--'
                  : dashboardData
                      ?.high_confidence_count ?? 0
              }

            </strong>

            <span className="metric-note">
              Confidence ≥ 70%
            </span>

          </article>

        </section>


        {/* ====================================================
            Dashboard Columns
        ==================================================== */}

        <div className="dashboard-columns">


          {/* ==================================================
              中央
          ================================================== */}

          <div className="content-column">


            {/* ================================================
                Market + AI Outlook
            ================================================ */}

            <section className="analysis-grid">

              {/* ==============================================
                Interactive Candlestick Chart
                ============================================== */}

          <article className="panel market-trend">

            <div className="panel-heading">

            <div>

            <span className="section-kicker">
                    MARKET TREND
            </span>

              <h2>
                市場走勢
              </h2>

            </div>

           </div>

          <CandlestickChart stockId="TAIEX" />

        </article>
             


              {/* ==============================================
                  AI Outlook
                  市場方向 / 平均模型信心度 / AI 摘要
              ============================================== */}

              <article className="panel ai-outlook">

                <div className="panel-heading">

                  <div>
                    <span className="section-kicker">
                      AI MARKET OUTLOOK
                    </span>

                    <h2>
                      AI 市場展望
                    </h2>
                  </div>

                  <span className="ai-badge">
                    AI
                  </span>

                </div>


                {/* 市場方向 + 模型平均信心度 */}
                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1fr)',
                    gap: '12px',
                    marginTop: '18px',
                    marginBottom: '14px',
                  }}
                >

                  {/* Market Signal */}
                  <div
                    style={{
                      minHeight: '138px',
                      padding: '16px 18px',
                      border: '1px solid rgba(255, 255, 255, .07)',
                      borderRadius: '12px',
                      background:
                        'linear-gradient(145deg, rgba(255,255,255,.025), rgba(255,255,255,.008))',
                      display: 'flex',
                      flexDirection: 'column',
                      justifyContent: 'space-between',
                    }}
                  >
                    <span
                      style={{
                        color: '#718399',
                        fontSize: '9px',
                        fontWeight: 700,
                        letterSpacing: '.12em',
                        textTransform: 'uppercase',
                      }}
                    >
                      MARKET SIGNAL
                    </span>

                    <div>
                      <strong
                        className={
                          dashboardData?.market_signal_class === 'signal-bull'
                            ? 'positive'
                            : dashboardData?.market_signal_class === 'signal-bear'
                            ? 'direction-down'
                            : ''
                        }
                        style={{
                          display: 'block',
                          fontSize: '24px',
                          lineHeight: 1.2,
                          marginBottom: '7px',
                        }}
                      >
                        {loading
                          ? '--'
                          : dashboardData?.market_signal ?? '--'}
                      </strong>

                      <span
                        style={{
                          color: '#60758a',
                          fontSize: '10px',
                        }}
                      >
                        今日模型整體方向
                      </span>
                    </div>
                  </div>


                  {/* Model Confidence */}
                  <div
                    style={{
                      minHeight: '138px',
                      padding: '14px 16px',
                      border: '1px solid rgba(139, 92, 246, .16)',
                      borderRadius: '12px',
                      background:
                        'linear-gradient(145deg, rgba(139,92,246,.055), rgba(255,255,255,.008))',
                    }}
                  >
                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        marginBottom: '10px',
                      }}
                    >
                      <span
                        style={{
                          color: '#718399',
                          fontSize: '9px',
                          fontWeight: 700,
                          letterSpacing: '.12em',
                        }}
                      >
                        MODEL CONFIDENCE
                      </span>

                      <span
                        title="模型平均信心度：此數值為今日所有股票預測信心度的平均值，用於表示模型對本次整體預測結果的信心程度。此數值不代表上漲機率，也不等同於模型歷史預測準確率。"
                        aria-label="模型平均信心度說明"
                        style={{
                          width: '18px',
                          height: '18px',
                          border: '1px solid rgba(139, 92, 246, .45)',
                          borderRadius: '50%',
                          display: 'inline-flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          color: '#a78bfa',
                          cursor: 'help',
                          fontSize: '10px',
                          fontWeight: 800,
                          flexShrink: 0,
                        }}
                      >
                        i
                      </span>
                    </div>

                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: '14px',
                      }}
                    >
                      <div
                        className="confidence-ring"
                        style={{
                          width: '82px',
                          height: '82px',
                          minWidth: '82px',
                          background: loading
                            ? undefined
                            : `conic-gradient(
                                #8b5cf6 ${Math.min(
                                  Math.max(averageConfidence, 0),
                                  100,
                                ) * 3.6}deg,
                                rgba(255, 255, 255, 0.08) 0deg
                              )`,
                        }}
                      >
                        <div
                          style={{
                            width: '76%',
                            height: '76%',
                            borderRadius: '50%',
                            background: '#101827',
                            display: 'flex',
                            flexDirection: 'column',
                            alignItems: 'center',
                            justifyContent: 'center',
                            textAlign: 'center',
                          }}
                        >
                          <strong
                            style={{
                              fontSize: '17px',
                              lineHeight: 1,
                              whiteSpace: 'nowrap',
                            }}
                          >
                            {loading
                              ? '--'
                              : `${averageConfidence.toFixed(1)}%`}
                          </strong>

                          <span
                            style={{
                              marginTop: '5px',
                              color: '#718399',
                              fontSize: '7px',
                              letterSpacing: '.04em',
                              whiteSpace: 'nowrap',
                            }}
                          >
                            平均信心度
                          </span>
                        </div>
                      </div>

                      <div
                        style={{
                          minWidth: 0,
                        }}
                      >
                        <strong
                          style={{
                            display: 'block',
                            marginBottom: '5px',
                            color: '#c4b5fd',
                            fontSize: '13px',
                            whiteSpace: 'nowrap',
                          }}
                        >
                          {loading ? '--' : averageConfidenceLabel}
                        </strong>

                        <span
                          style={{
                            color: '#60758a',
                            fontSize: '9px',
                            lineHeight: 1.5,
                          }}
                        >
                          今日 {predictions.length} 檔
                          <br />
                          預測平均
                        </span>
                      </div>
                    </div>
                  </div>

                </div>


                {/* AI 市場摘要 */}
                <div
                  style={{
                    padding: '15px 16px',
                    border: '1px solid rgba(255, 255, 255, .065)',
                    borderRadius: '11px',
                    background: 'rgba(4, 10, 20, .26)',
                  }}
                >
                  <div
                    style={{
                      marginBottom: '9px',
                      color: '#718399',
                      fontSize: '9px',
                      fontWeight: 700,
                      letterSpacing: '.12em',
                    }}
                  >
                    AI MARKET SUMMARY
                  </div>

                  <p
                    className="ai-summary"
                    style={{
                      margin: 0,
                      lineHeight: 1.85,
                    }}
                  >
                    {loading
                      ? '正在產生 AI 市場分析...'
                      : dashboardData?.market_summary ||
                        '目前沒有 AI 市場分析資料。'}
                  </p>
                </div>


                {/* 市場觀察：真實盤後資料，非模型預測 */}
                <div
                  className="factor-tags"
                  style={{
                    marginTop: '12px',
                    flexWrap: 'wrap',
                  }}
                >
                  {dashboardData?.market_factors?.length ? (
                    dashboardData.market_factors.map((factor) => (
                      <span
                        key={factor.key}
                        title={factor.detail + '｜' + factor.source + '｜' + (factor.date ?? '無日期')}
                        style={{
                          color: factor.status === 'positive'
                            ? '#4ade80'
                            : factor.status === 'negative'
                              ? '#f87171'
                              : '#94a3b8',
                          display: 'inline-flex',
                          flexDirection: 'column',
                          gap: '4px',
                        }}
                      >
                        {factor.label}
                        <small style={{ fontSize: '10px', opacity: 0.85 }}>
                          {factor.source} · {factor.date ?? '無資料'}
                        </small>
                      </span>
                    ))
                  ) : (
                    <span>{loading ? '市場資料載入中...' : '目前無市場觀察資料'}</span>
                  )}
                </div>

              </article>

            </section>


            {/* ================================================
                Today's Predictions
                已接真實 API
            ================================================ */}

            <section className="panel prediction-panel">

              <div className="panel-heading">

                <div>

                  <span className="section-kicker">
                    TODAY'S AI PREDICTIONS
                  </span>

                  <h2>
                    今日 AI 預測
                  </h2>

                </div>


                {predictions.length > 5 && (
                  <button
                    type="button"
                    className="text-button"
                    aria-expanded={showAllPredictions}
                    aria-controls="dashboard-prediction-table"
                    onClick={() => setShowAllPredictions(prev => !prev)}
                  >
                    {showAllPredictions ? '收合 ↑' : '查看全部 →'}
                  </button>
                )}

              </div>


              <div className="prediction-table" id="dashboard-prediction-table">


                {/* Header */}

                <div className="prediction-row prediction-header">

                  <span>
                    股票
                  </span>

                  <span>
                    AI 方向
                  </span>

                  <span>
                    信心值
                  </span>

                  <span>
                    預測區間
                  </span>

                </div>


                {/* Loading */}

                {loading && (

                  <div
                    style={{
                      padding: '30px 10px',
                      color: '#60758a',
                      fontSize: '11px',
                    }}
                  >
                    正在讀取 AI 預測資料...
                  </div>

                )}


                {/* Prediction Data */}

                {!loading &&
                  displayPredictions.map(
                    (stock) => (

                      <div
                        className="prediction-row"
                        key={stock.code}
                      >

                        {/* 股票 */}

                        <div className="stock-cell">

                          <strong>
                            {stock.code}
                          </strong>

                          <span>
                            {stock.name}
                          </span>

                        </div>


                        {/* 方向 */}

                        <span
                          className={
                            stock.direction ===
                            '上漲'
                              ? 'direction-up'
                              : 'direction-down'
                          }
                        >

                          {
                            stock.direction ===
                            '上漲'
                              ? '↑'
                              : '↓'
                          }

                          {' '}

                          {stock.direction}

                        </span>


                        {/* 信心值 */}

                        <div className="confidence-cell">

                          <strong>

                            {
                              stock.confidence
                                .toFixed(2)
                            }%

                          </strong>


                          <div className="confidence-bar">

                            <span
                              style={{
                                width:
                                  `${stock.confidence}%`,
                              }}
                            />

                          </div>

                        </div>


                        {/* 預測區間 */}

                        <span className="price-range">

                          {
                            stock.lower_price ??
                            '-'
                          }

                          {' ~ '}

                          {
                            stock.upper_price ??
                            '-'
                          }

                        </span>

                      </div>

                    )
                  )}


                {/* Empty */}

                {!loading &&
                  displayPredictions.length ===
                    0 && (

                    <div
                      style={{
                        padding: '30px 10px',
                        color: '#60758a',
                        fontSize: '11px',
                      }}
                    >
                      目前沒有預測資料
                    </div>

                  )}

              </div>

            </section>

          </div>


          {/* ==================================================
              Right Intelligence Column
          ================================================== */}

          <aside className="intel-column">


            {/* ================================================
                Latest Prediction Date
            ================================================ */}

            <div className="right-top">

              <div>

                <strong>
                  {latestDate}
                </strong>

                <span>
                  最新預測日期
                </span>

              </div>


              <button className="notification">
                ♢
              </button>

            </div>


            {/* ================================================
                High Confidence
                真實 API
            ================================================ */}

            <section className="side-panel highlight-panel">

              <span>
                高信心預測
              </span>


              <div>

                <strong>

                  {
                    loading
                      ? '--'
                      : dashboardData
                          ?.high_confidence_count ??
                        0
                  }

                </strong>

                <small>
                  檔
                </small>

              </div>


              <p>
                Confidence ≥ 70%
              </p>

            </section>


            {/* ================================================
                Sector Strength
                TWSE 真實盤後資料
            ================================================ */}

            <section className="side-panel">

              <div className="side-heading">

                <h3>
                  盤面強弱族群
                </h3>

              </div>


              <div className="tabs">

                <button
                  className={
                    sectorMode === 'strong'
                      ? 'tab active'
                      : 'tab'
                  }
                  onClick={() => setSectorMode('strong')}
                >
                  強勢族群
                </button>

                <button
                  className={
                    sectorMode === 'weak'
                      ? 'tab active'
                      : 'tab'
                  }
                  onClick={() => setSectorMode('weak')}
                >
                  弱勢族群
                </button>

              </div>


              <div className="sector-list">

                {sectorLoading && (
                  <div
                    style={{
                      padding: '18px 0',
                      color: '#60758a',
                      fontSize: '11px',
                    }}
                  >
                    正在讀取 TWSE 類股資料...
                  </div>
                )}

                {!sectorLoading &&
                  displayedSectors.map(
                    (sector) => {

                      const isUp =
                        sector.change_percent >= 0

                      return (
                        <div
                          className="sector-row"
                          key={sector.full_name}
                        >

                          <span>
                            {sector.name}
                          </span>

                          <strong
                            className={
                              isUp
                                ? 'positive'
                                : 'direction-down'
                            }
                          >
                            {isUp ? '+' : ''}
                            {sector.change_percent.toFixed(2)}%
                          </strong>

                        </div>
                      )
                    }
                  )}

                {!sectorLoading &&
                  displayedSectors.length === 0 && (
                    <div
                      style={{
                        padding: '18px 0',
                        color: '#60758a',
                        fontSize: '11px',
                      }}
                    >
                      {sectorError ?? '目前沒有類股資料'}
                    </div>
                  )}

              </div>


              <div className="source-row">

                <span>
                  資料來源：{sectorData?.source ?? 'TWSE'}
                  {' · '}
                  {sectorDate}
                </span>

                <button
                  onClick={loadSectors}
                  disabled={sectorLoading}
                  title="重新讀取類股資料"
                  aria-label="重新讀取類股資料"
                >
                  ↻
                </button>

              </div>

            </section>


            {/* ================================================
                System Status
                真實後端 API
            ================================================ */}

            <section className="side-panel">

              <div className="side-heading">
                <h3>系統狀態</h3>

                <button
                  onClick={loadSystemStatus}
                  disabled={systemStatusLoading}
                  title="重新讀取系統狀態"
                  aria-label="重新讀取系統狀態"
                >
                  ↻
                </button>
              </div>

              <div className="system-list">

                {systemStatusLoading && (
                  <div
                    style={{
                      padding: '16px 0',
                      color: '#60758a',
                      fontSize: '11px',
                    }}
                  >
                    正在檢查系統狀態...
                  </div>
                )}

                {!systemStatusLoading &&
                  systemStatus?.checks.map((item) => {
                    const statusColor =
                      item.status === 'normal'
                        ? '#34d399'
                        : item.status === 'warning'
                        ? '#fbbf24'
                        : '#fb7185'

                    return (
                      <div
                        className="system-row"
                        key={item.key}
                        title={item.detail}
                      >
                        <span>{item.name}</span>

                        <strong style={{ color: statusColor }}>
                          <i
                            style={{
                              background: statusColor,
                              boxShadow: `0 0 8px ${statusColor}`,
                            }}
                          />
                          {item.label}
                        </strong>
                      </div>
                    )
                  })}

                {!systemStatusLoading &&
                  (!systemStatus ||
                    systemStatus.checks.length === 0) && (
                    <div
                      style={{
                        padding: '16px 0',
                        color: '#fb7185',
                        fontSize: '11px',
                      }}
                    >
                      {systemStatusError ?? '目前沒有系統狀態資料'}
                    </div>
                  )}

              </div>

              {!systemStatusLoading &&
                systemStatus &&
                systemStatus.checks.length > 0 && (
                  <div
                    style={{
                      marginTop: '10px',
                      paddingTop: '10px',
                      borderTop:
                        '1px solid rgba(255, 255, 255, .06)',
                      color: '#60758a',
                      fontSize: '9px',
                      lineHeight: 1.65,
                    }}
                  >
                    {systemStatus.checks.map((item) => (
                      <div key={`${item.key}-detail`}>
                        {item.name}：{item.detail}
                      </div>
                    ))}
                  </div>
                )}

            </section>


            {/* ================================================
                News — 真實財經 RSS
            ================================================ */}

            <section className="side-panel news-panel">

              <div className="side-heading">
                <h3>最新消息</h3>
                {(newsData?.items.length ?? 0) > 3 && (
                  <button onClick={() => setShowAllNews(value => !value)}>
                    {showAllNews ? '收合' : '更多'}
                  </button>
                )}
              </div>

              {newsLoading && (
                <p style={{ color: '#60758a', fontSize: '11px' }}>
                  正在讀取財經新聞...
                </p>
              )}

              {!newsLoading && newsData?.items
                .slice(0, showAllNews ? 10 : 3)
                .map(item => {
                  const published = item.published_at
                  const safeUrl = /^https?:\/\//i.test(item.url) ? item.url : undefined
                  return (
                    <div className="news-item" key={item.url}>
                      <span title={published ?? '未提供發稿時間'}>
                        {published
                          ? published.slice(5, 10).replace('-', '/') + ' ' + published.slice(11, 16)
                          : '時間未提供'}
                      </span>
                      <p>
                        <a
                          href={safeUrl}
                          target="_blank"
                          rel="noopener noreferrer"
                          style={{ color: 'inherit', textDecoration: 'none', lineHeight: 1.5 }}
                        >
                          {item.title}
                        </a>
                        <small style={{ display: 'block', marginTop: '4px', color: '#718399' }}>
                          {item.source}
                        </small>
                      </p>
                    </div>
                  )
                })}

              {!newsLoading && (newsData?.stale || newsError) && (
                <p role="status" style={{ fontSize: '11px', color: '#fbbf24' }}>
                  {newsData?.items.length
                    ? '新聞暫時無法更新，顯示上次取得的資料。'
                    : newsError || '目前沒有新聞資料。'}
                </p>
              )}

              {!newsLoading && !newsError && !newsData?.items.length && (
                <p style={{ color: '#60758a', fontSize: '11px' }}>
                  目前沒有新聞資料。
                </p>
              )}

            </section>

          </aside>

        </div>

      </main>

    </div>

  )

}
// Hash routing: no changes to App.tsx or dependencies.
function Dashboard() {
  const [path, setPath] = useState(window.location.hash)

  useEffect(() => {
    const onHashChange = () => setPath(window.location.hash)
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])

  if (path === '#/predict') return <PredictPage />
  const [route, query = ''] = path.split('?')
  const params = new URLSearchParams(query)
  if (route === '#/ranking' || route === '#/performance' || route === '#/history') {
    const history = route === '#/history' || params.get('tab') === 'history'
    return <RankingPage showHistory={history} initialStock={history ? params.get('stock') ?? '' : ''} />
  }
  if (path === '#/evaluation') return <EvaluationPage />
  return <DashboardHome />
}

export default Dashboard
