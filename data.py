from pathlib import Path
import pandas as pd
import yfinance as yf

# รายชื่อ Ticker ที่ต้องการดึง (ปรับเพิ่ม/ลดได้)
TICKERS = {
    "gold_futures": "GC=F",       # ราคาทองคำโลก (USD/oz)
    "usd_thb": "THB=X",           # อัตราแลกเปลี่ยน USD/THB
    "dxy": "DX-Y.NYB",            # US Dollar Index
    "us10y": "^TNX",              # US 10Y Treasury Yield
    "vix": "^VIX",                # ดัชนีความผันผวน VIX
    "sp500": "^GSPC",             # ดัชนี S&P 500
    "wti_oil": "CL=F",            # น้ำมันดิบ WTI
    "silver": "SI=F",             # แร่เงิน (Silver)
    "gld_etf": "GLD",             # SPDR Gold ETF
}

START_DATE = "2006-05-01"
END_DATE = "2026-11-10"  # end ของ yfinance ไม่รวมวันสุดท้าย จึงใส่ +1 วัน

out_dir = Path("data/raw")
out_dir.mkdir(parents=True, exist_ok=True)

close_frames = []

for name, ticker in TICKERS.items():
    print(f"Downloading {name} ({ticker})...")
    df = yf.download(ticker, start=START_DATE, end=END_DATE, auto_adjust=False, progress=False)

    # กันปัญหา MultiIndex header ใน yfinance เวอร์ชันใหม่
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

    # 1) เซฟแยกไฟล์เต็ม (Open, High, Low, Close, Adj Close, Volume)
    csv_path = out_dir / f"{name}.csv"
    df.to_csv(csv_path, index=False)
    print(f"  -> Saved {csv_path} ({len(df)} rows)")

    # เก็บราคาปิด (Close) ไว้รวมเป็นไฟล์เดียว
    close_frames.append(df[["Date", "Close"]].rename(columns={"Close": f"{name}_close"}).set_index("Date"))

# 2) เซฟไฟล์รวมราคาปิดทุกตัวเข้าด้วยกันตามวันที่
merged = pd.concat(close_frames, axis=1).sort_index().reset_index()
merged.to_csv(out_dir / "yahoo_merged_close.csv", index=False)
print(f"\nDone! Saved merged file: {out_dir / 'yahoo_merged_close.csv'} ({len(merged)} rows)")