import { useEffect, useRef, useState } from 'react'
import {
  CandlestickSeries,
  HistogramSeries,
  ColorType,
  createChart,
  type Time,
} from 'lightweight-charts'

interface CandleApiItem {
  date: string
  open: number
  high: number
  low: number
  close: number
  volume: number
}

interface CandleApiResponse {
  stock_id: string
  count: number
  data: CandleApiItem[]
  error?: string
}

interface CandlestickChartProps {
  stockId?: string
}

function CandlestickChart({
  stockId = '2330',
}: CandlestickChartProps) {
  const chartContainerRef = useRef<HTMLDivElement | null>(null)

  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const container = chartContainerRef.current

    if (!container) {
      return
    }

    let cancelled = false

    const chart = createChart(container, {
      width: container.clientWidth,
      height: 330,

      layout: {
        background: {
          type: ColorType.Solid,
          color: 'transparent',
        },
        textColor: '#8d9bb5',
        attributionLogo: false,
      },

      grid: {
        vertLines: {
          color: 'rgba(255, 255, 255, 0.04)',
        },
        horzLines: {
          color: 'rgba(255, 255, 255, 0.04)',
        },
      },

      crosshair: {
        vertLine: {
          color: 'rgba(148, 163, 184, 0.45)',
          labelBackgroundColor: '#1e293b',
        },
        horzLine: {
          color: 'rgba(148, 163, 184, 0.45)',
          labelBackgroundColor: '#1e293b',
        },
      },

      rightPriceScale: {
        borderColor: 'rgba(255, 255, 255, 0.08)',
      },

      timeScale: {
        borderColor: 'rgba(255, 255, 255, 0.08)',
        timeVisible: true,
        secondsVisible: false,
      },

      handleScroll: {
        mouseWheel: true,
        pressedMouseMove: true,
        horzTouchDrag: true,
        vertTouchDrag: false,
      },

      handleScale: {
        axisPressedMouseMove: true,
        mouseWheel: true,
        pinch: true,
      },
    })

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: '#22c55e',
      downColor: '#ef4444',

      borderUpColor: '#22c55e',
      borderDownColor: '#ef4444',

      wickUpColor: '#22c55e',
      wickDownColor: '#ef4444',

      priceLineVisible: true,
      lastValueVisible: true,
    })

    const volumeSeries = chart.addSeries(HistogramSeries, {
      priceFormat: {
        type: 'volume',
      },

      priceScaleId: '',
    })

    volumeSeries.priceScale().applyOptions({
      scaleMargins: {
        top: 0.78,
        bottom: 0,
      },
    })

    const loadCandles = async () => {
      try {
        setLoading(true)
        setError(null)

        const response = await fetch(
          `http://127.0.0.1:8000/api/market/candles/${stockId}?days=90`,
        )

        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`)
        }

        const result: CandleApiResponse = await response.json()

        if (result.error) {
          throw new Error(result.error)
        }

        if (!result.data || result.data.length === 0) {
          throw new Error('沒有取得 K 線資料')
        }

        if (cancelled) {
          return
        }

        const candleData = result.data.map((item) => ({
          time: item.date as Time,
          open: item.open,
          high: item.high,
          low: item.low,
          close: item.close,
        }))

        const volumeData = result.data.map((item) => ({
          time: item.date as Time,
          value: item.volume,

          color:
            item.close >= item.open
              ? 'rgba(34, 197, 94, 0.35)'
              : 'rgba(239, 68, 68, 0.35)',
        }))

        candleSeries.setData(candleData)
        volumeSeries.setData(volumeData)

        chart.timeScale().fitContent()

        setLoading(false)
      } catch (err) {
        console.error('K 線載入失敗：', err)

        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : 'K 線載入失敗',
          )

          setLoading(false)
        }
      }
    }

    loadCandles()

    const resizeObserver = new ResizeObserver(() => {
      if (!chartContainerRef.current) {
        return
      }

      chart.applyOptions({
        width: chartContainerRef.current.clientWidth,
      })
    })

    resizeObserver.observe(container)

    return () => {
      cancelled = true
      resizeObserver.disconnect()
      chart.remove()
    }
  }, [stockId])

  return (
    <div className="candlestick-chart-wrapper">
      <div className="candlestick-chart-header">
        <div>
          <span className="candlestick-stock-code">
            {stockId}
          </span>

          {stockId === '2330' && (
            <span className="candlestick-stock-name">
              台積電
            </span>
          )}
        </div>

        <span className="candlestick-period">
          近 90 日
        </span>
      </div>

      {loading && (
        <div className="candlestick-message">
          K 線資料載入中...
        </div>
      )}

      {error && (
        <div className="candlestick-message candlestick-error">
          K 線載入失敗：{error}
        </div>
      )}

      <div
        ref={chartContainerRef}
        className="candlestick-chart"
      />
    </div>
  )
}

export default CandlestickChart