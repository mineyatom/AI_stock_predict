"""只替換 Dashboard 的三個 Mock 市場標籤；保留其他區塊並備份原檔。"""
from pathlib import Path
import re
import shutil

path = Path("frontend/src/pages/Dashboard.tsx")
if not path.is_file():
    raise SystemExit("請在 D:\\AI_stock_predict 專案根目錄執行此腳本。")

with path.open("r", encoding="utf-8-sig", newline="") as f:
    original = f.read()
newline = "\r\n" if "\r\n" in original else "\n"
source = original.replace("\r\n", "\n")
if "market_factors?:" in source:
    raise SystemExit("已存在 market_factors 欄位；未修改任何內容。")
type_pattern = r"(\btype\s+DashboardData\s*=\s*\{)"
mock_pattern = (
    r'(?P<opening><div\s+className="factor-tags"[^>]*>)\s*'
    r'<span>\s*半導體強勢\s*</span>\s*'
    r'<span>\s*外資偏多\s*</span>\s*'
    r'<span>\s*科技股動能\s*</span>\s*</div>'
)
if len(re.findall(type_pattern, source)) != 1 or len(re.findall(mock_pattern, source)) != 1:
    raise SystemExit("Dashboard 結構與預期不同，未修改。請提供目前 Dashboard.tsx。")
type_insert = """
  market_factors?: {
    key: string
    label: string
    status: 'positive' | 'negative' | 'neutral' | 'unknown'
    detail: string
    date: string | null
    source: string
  }[]
"""
source = re.sub(type_pattern, lambda m: m.group(1) + type_insert, source, count=1)
replacement = """{dashboardData?.market_factors?.length ? (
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
                </div>"""
source = re.sub(mock_pattern, lambda m: m.group("opening") + "\n                  " + replacement, source, count=1)
source = source.replace("因子標籤：目前仍為 Mock，之後再接真實資料", "市場觀察：真實盤後資料，非模型預測")
backup = path.with_suffix(".tsx.before_market_factors.bak")
if backup.exists():
    raise SystemExit(f"備份已存在：{backup}；請先確認版本，未修改任何內容。")
shutil.copy2(path, backup)
with path.open("w", encoding="utf-8", newline="") as f:
    f.write(source.replace("\n", newline))
print(f"更新完成：{path}")
print(f"原檔備份：{backup}")
