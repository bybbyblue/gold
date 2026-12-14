# ระบบพยากรณ์ราคาทองคำแท่งไทย 96.5% (Thai Gold Price Forecasting)

โปรเจค Machine Learning แบบครบวงจรสำหรับพยากรณ์ผลตอบแทนและราคาปิดวันถัดไปของ **ทองคำแท่ง 96.5% สมาคมค้าทองคำไทย (หน่วย: บาทต่อทอง 1 บาท)** โดยผสานข้อมูลประวัติศาสตร์ยาวกว่า **20 ปี (`2006–2026`)** เข้ากับตัวชี้วัดตลาดการเงินและเศรษฐศาสตร์มหภาคระดับโลก 9 ตัว พร้อมการออกแบบ Pipeline ที่ **ปราศจาก Data Leakage 100%**, การประเมินผลแบบ **Walk-Forward Validation**, การอธิบายโมเดลด้วย **SHAP**, และการทำ **Backtest หักสเปรดร้านทองจริง (100 บาท/รอบ)**

---

## จุดเด่นของโปรเจค (Project Highlights)

- **การตั้งโจทย์แบบมีหลักการ (Stationary Target Formulation):** หลีกเลี่ยงการทายราคาดิบตรงๆ ที่มักได้ค่า $R^2 \approx 0.99$ หลอกตาจากภาวะ Random Walk และ Regime Shift (`10,150 → 81,500` บาท) โดยเปลี่ยนมาทำนาย **Next-Day Log Return** แล้วจึงแปลงกลับเป็นราคาบาท
- **ป้องกัน Data Leakage 100% (Strict Timezone Alignment):** ตลาดสหรัฐฯ ปิดเวลา ~04:00–05:00 น. ตามเวลาไทยของวันถัดไป จึงใช้ `pd.merge_asof(..., direction="backward", allow_exact_matches=False)` บังคับเงื่อนไข **`yahoo_date < trade_date`** ในทุกตัวแปรตลาดโลก พร้อม Runtime Assertion ตรวจสอบทุกแถว
- **Domain-Specific Feature Engineering:** สร้างฟีเจอร์เฉพาะตลาดทองไทย ได้แก่ **Thai Gold Fair Value & 20D Premium Z-Score**, **จำนวนรอบปรับราคาของสมาคมฯ (`revision_count`)**, **Intraday Momentum (`thai_close_open_ret`)**, และ **Gold/Silver Ratio**
- **การประเมินผลแบบ Walk-Forward Validation:** เทรนใหม่ทุกไตรมาสแบบ Expanding Window (`20` ไตรมาส, `1,265` วันทดสอบ Out-of-Sample ช่วงปี `2022–2026`) พร้อมเลือก Hyperparameter ภายในเฉพาะชุด Train เพื่อไม่ให้ข้อมูลอนาคตรั่ว
- **Model Explainability & Realistic Backtest:** อธิบายตัวแปรหลักด้วย **SHAP** บนข้อมูล Out-of-Sample (`2025–2026`) และจำลองกลยุทธ์ลงทุน Long-Only เปรียบเทียบทั้งก่อนและหลังหักสเปรดทองคำแท่งจริง `100 บาท/รอบ`

---

## แหล่งข้อมูลที่ใช้ (Datasets)

| ชุดข้อมูล | แหล่งที่มา | ช่วงเวลา | บทบาทในโปรเจค |
| :--- | :--- | :---: | :--- |
| **ราคาทองคำแท่งไทย 96.5% (ขายออก)** | Goldola.com / สมาคมค้าทองคำ (CC BY 4.0) | 2006-05-01 – 2026-11-09 | Target (`OHLC` + `revision_count`) |
| **Gold Futures (`GC=F`) & `GLD` ETF** | Yahoo Finance | 2006-05-01 – 2026-11-09 | ราคาทองโลกและปริมาณซื้อขายสถาบัน |
| **USD/THB (`THB=X`)** | Yahoo Finance | 2006-05-01 – 2026-11-09 | อัตราแลกเปลี่ยนเงินบาท (คำนวณ Fair Value) |
| **DXY (`DX-Y.NYB`) & US 10Y (`^TNX`)** | Yahoo Finance | 2006-05-01 – 2026-11-09 | ค่าเงินดอลลาร์และผลตอบแทนพันธบัตรสหรัฐฯ |
| **VIX (`^VIX`) & S&P 500 (`^GSPC`)** | Yahoo Finance | 2006-05-01 – 2026-11-09 | ภาวะความเสี่ยงตลาด (Risk-on / Risk-off) |
| **WTI Crude Oil (`CL=F`) & Silver (`SI=F`)** | Yahoo Finance | 2006-05-01 – 2026-11-09 | สัญญาณเงินเฟ้อและ Gold/Silver Ratio |

---

## การทำความสะอาดข้อมูลและข้อค้นพบจาก EDA

1. **การทำความสะอาดข้อมูลจริง (`src/prepare_data.py`):**
   - กรองเฉพาะวันจันทร์–ศุกร์ (`6,288 → 5,216` แถว) เพื่อให้ตรงกับปฏิทินตลาดโลกและตัดความไม่สม่ำเสมอของวันเสาร์–อาทิตย์ (รวมถึงวันเสาร์ที่พิมพ์ผิด `2008-08-30`)
   - แก้ไขค่าผิดปกติของราคาต่ำสุดระหว่างวัน (`low_bar_sell`) วันที่ `2008-10-03` (`12,500 → 13,650` บาท)
   - แทนที่ราคาน้ำมันดิบ `WTI` ติดลบวันที่ `2020-04-20` (`-37.63`) ด้วย `ffill` ก่อนคำนวณ Log Return
   - ได้ชุดข้อมูลพร้อมเทรน **`5,155` แถว × `51` ฟีเจอร์** (`2006-07-31` ถึง `2026-11-06`, Missing Values = `0`)

2. **โครงสร้าง 4 ยุคตลาดและความผันผวน:**
   ราคาทองไทยเปลี่ยนผ่านจากยุคแกว่งตัว (`17,850–22,800` บาท ในปี 2014–2019) สู่ยุคขาขึ้นรุนแรง (`33,450–81,500` บาท ในปี 2024–2026) พร้อมจำนวนรอบปรับราคาของสมาคมฯ ที่พุ่งเฉลี่ยเป็น `13.4` ครั้ง/วัน

   ![ราคาทองคำไทย 20 ปี และความผันผวน](reports/figures/01_gold_price_regimes.png)

3. **Thai Gold Fair Value & ผลกระทบมาตรการกันสำรอง 30% (2007–2008):**
   การวิเคราะห์ Premium ของราคาทองไทยเทียบ Fair Value ตลาดโลก (`0.473 × GC=F × USD/THB`) พบว่าช่วงปี `2007–2008` เกิด Premium พุ่งสูงถึง `+15.6%` จากมาตรการกันสำรอง 30% ของ ธปท. ที่ทำให้อัตราแลกเปลี่ยนบาทนอกประเทศ (`THB=X`) แข็งกว่าในประเทศมาก รวมถึงค่า Premium ที่ค่อยๆ ลดลงในระยะยาว จึงออกแบบฟีเจอร์ **`thai_premium_zscore_20d`** แทนค่า Premium ดิบเพื่อให้มีคุณสมบัติ Stationary

   ![ราคาทองไทยเทียบ Fair Value และ Premium](reports/figures/02_thai_fair_value_premium.png)

4. **การกระจายตัวของผลตอบแทน (Fat Tails & 50-THB Tick Effect) และ Correlation:**
   ผลตอบแทนรายวันมีหางอ้วนชัดเจน (`Excess Kurtosis = 11.8`) และมีวันที่ราคาไม่เปลี่ยน (`0%`) ถึง `16.2%` จากขั้นราคา 50 บาท ส่วนสัญญาณเชิงเส้นที่แรงที่สุดคือ **`thai_close_open_ret` (`r = +0.075`)** ซึ่งสะท้อนโมเมนตัมช่วงตลาดเอเชีย–ยุโรประหว่างวันของไทยก่อนที่ตลาดสหรัฐฯ จะเปิดในคืนนั้น

   ![การกระจายตัวของผลตอบแทนรายวัน](reports/figures/03_return_distribution.png)

   ![ความสัมพันธ์ของฟีเจอร์หลัก](reports/figures/04_correlation_heatmap.png)

---

## ผลการทดลองและเปรียบเทียบโมเดล (Walk-Forward Validation)

ทดสอบแบบ **Expanding-Window Quarterly Walk-Forward** ตั้งแต่ `2022-01-01` ถึง `2026-11-06` (`20` ไตรมาส, `1,265` วันทดสอบ Out-of-Sample):

### 1) ช่วงทดสอบเต็ม 5 ปี (`2022–2026`, 1,265 วัน)

| โมเดล | Return RMSE (bps) ↓ | Price MAE (บาท) ↓ | Price RMSE (บาท) ↓ | Dir. Acc (Non-Zero) ↑ | Out-of-Sample IC ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Persistence (`ret = 0`) | 90.36 | 284.7 | 554.9 | — | — |
| Historical Drift (Expanding Mean) | 90.21 | 285.1 | 554.5 | 54.29% | -0.0108 |
| **Ridge Regression** | **89.94** | **284.2** | **552.8** | **55.19%** | +0.0825 |
| LightGBM Regressor | 90.20 | 284.9 | 554.4 | 54.29% | +0.0768 |
| **Ensemble (Ridge + LightGBM)** | 90.05 | 284.5 | 553.5 | 54.74% | **+0.0866** |

### 2) ช่วงตลาดขาขึ้นผันผวนสูง (`2024–2026 Bull Surge`, 745 วัน)

| โมเดล | Return RMSE (bps) ↓ | Price MAE (บาท) ↓ | Price RMSE (บาท) ↓ | Dir. Acc (Non-Zero) ↑ | Out-of-Sample IC ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Persistence (`ret = 0`) | 108.76 | 403.8 | 709.5 | — | — |
| Historical Drift | 108.57 | 403.5 | 709.0 | 56.98% | -0.0558 |
| **Ridge Regression** | **108.19** | **401.8** | **706.6** | 57.70% | +0.0906 |
| LightGBM Regressor | 108.56 | 403.2 | 708.8 | 56.98% | +0.0863 |
| **Ensemble (Ridge + LightGBM)** | 108.35 | 402.5 | 707.6 | **57.99%** | **+0.0947** |

![เปรียบเทียบโมเดลและราคาพยากรณ์จริง](reports/figures/05_model_comparison.png)

### การอธิบายโมเดลด้วย SHAP (Out-of-Sample 2025–2026)

ปัจจัยที่มีอิทธิพลต่อการพยากรณ์มากที่สุด ได้แก่ โมเมนตัมระยะสั้นของทองไทย (`thai_ret_1d`, `thai_close_to_ma5`, `thai_cum_ret_5d`, `thai_close_open_ret`), ระยะห่างวันหยุด (`days_to_next_trade`), และภาวะตลาดหุ้นสหรัฐฯ (`sp500_ret_5d` ที่พุ่งสูงมักกดดันผลตอบแทนทองคำในวันถัดไป)

![SHAP Feature Importance](reports/figures/06_shap_feature_importance.png)

---

## ผลจำลองกลยุทธ์การลงทุน (Out-of-Sample Backtest: 2022–2026)

จำลองกลยุทธ์ **Long-Only** จากสัญญาณของ `Ensemble (Ridge + LightGBM)` (ถือทองคำเมื่อคาดการณ์ผลตอบแทนพรุ่งนี้ `> 0` นอกนั้นถือเงินสด, อยู่ในตลาด `96.0%` ของเวลา, เทรดไปกลับทั้งหมด `41` รอบ) โดยเทียบทั้งแบบก่อนและหลังหัก **สเปรดรับซื้อ–ขายออกทองคำแท่งของสมาคมฯ 100 บาท/รอบ**:

| กลยุทธ์ | Total Return | CAGR | Annualized Vol | Sharpe Ratio | Max Drawdown |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Buy & Hold ทองคำแท่งไทย | +126.8% | 17.7% | 14.3% | 1.22 | -23.4% |
| Ensemble Long-Only (Gross) | +146.5% | 19.7% | 13.5% | 1.40 | -20.7% |
| **Ensemble Long-Only (Net หลังหักสเปรด 100 บาท)** | **+130.3%** | **18.1%** | **13.5%** | **1.30** | -23.6% |

![ผล Backtest เทียบ Buy & Hold](reports/figures/07_backtest_strategy.png)

> **ข้อสรุปเชิงปฏิบัติ (Key Takeaways):**
> 1. ในข้อมูลการเงินรายวันที่สัญญาณรบกวน (noise) สูง **Ridge Regression** ที่ควบคุมด้วย L2 Regularization ให้ค่า RMSE/MAE ดีที่สุดและชนะทั้ง Naive Baseline และ LightGBM ขณะที่ **Ensemble (Ridge + LightGBM)** ให้ค่า Out-of-Sample IC สูงสุด (`+0.0866` ใน 5 ปี และ `+0.0947` ในช่วงปี 2024–2026)
> 2. ต้นทุนธุรกรรมมีผลสำคัญมาก: แม้กลยุทธ์แบบ Gross จะทำผลตอบแทนเหนือ Buy & Hold ถึง `+19.7%` แต่เมื่อหักสเปรดร้านทองจริง 100 บาท/รอบ ต้นทุนจะลดผลตอบแทนส่วนเกินลงอย่างมีนัยสำคัญ เหลือดีกว่า Buy & Hold เล็กน้อย (`+130.3%` vs `+126.8%`, Sharpe `1.30` vs `1.22` พร้อมความผันผวนที่ต่ำกว่า)

---

## โครงสร้างโปรเจค (Project Structure)

```text
gold/
├── data/
│   ├── raw/                          # ข้อมูลดิบจากสมาคมค้าทองคำและ Yahoo Finance
│   └── processed/
│       ├── gold_features.csv         # ตารางฟีเจอร์พร้อมเทรน (5,155 แถว x 66 คอลัมน์)
│       └── walk_forward_predictions.csv
├── src/
│   ├── prepare_data.py               # Clean, Timezone Alignment, Feature Engineering & EDA
│   ├── eda_plots.py                  # สร้างกราฟ EDA (Figures 01–04)
│   └── train_evaluate.py             # Walk-Forward Validation, SHAP & Backtest (Figures 05–07)
├── reports/
│   ├── model_metrics.csv             # ตารางสรุปตัวชี้วัดทุกโมเดล
│   └── figures/                      # กราฟผลลัพธ์ทั้งหมด 7 รูป
├── data.py                           # สคริปต์ดึงข้อมูลตลาดโลกจาก Yahoo Finance
├── requirements.txt
├── .gitignore
└── README.md
```

---

## วิธีติดตั้งและรันซ้ำ (Reproducibility)

```bash
# 1. สร้าง Virtual Environment และติดตั้งไลบรารี
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt

# 2. (ไม่บังคับ) ดึงข้อมูลตลาดโลกล่าสุดจาก Yahoo Finance
python data.py

# 3. ทำความสะอาดข้อมูล, จัดแนว Timezone และสร้างฟีเจอร์
python src/prepare_data.py

# 4. สร้างกราฟ EDA ลงใน reports/figures/
python src/eda_plots.py

# 5. รัน Walk-Forward Validation, คำนวณ SHAP และ Backtest
python src/train_evaluate.py
```

---

## ข้อจำกัดและแนวทางพัฒนาต่อ (Limitations & Future Work)

- **การเพิ่มปัจจัยมหภาคเชิงลึก:** เพิ่ม **US 10Y Real Yield (`DFII10`)**, **Fed Funds Rate (`FEDFUNDS`)**, และ **US CPI (`CPIAUCSL`)** จากฐานข้อมูล FRED (โดยอ้างอิงวันประกาศจริงเพื่อป้องกัน Look-ahead Bias)
- **ลด Turnover เพื่อสู้กับสเปรดร้านทอง:** ปรับเงื่อนไขการเข้า–ออกสถานะด้วย Hysteresis Threshold (เช่น เข้าเมื่อคาดการณ์ผลตอบแทน `> +0.10%` และออกเมื่อ `< -0.10%`) เพื่อลดจำนวนรอบการเทรดและต้นทุนสเปรด
- **การทำนายความผันผวน (Volatility Forecasting):** ขยายไปสู่การพยากรณ์ Volatility รายวันหรือจำนวนรอบปรับราคา (`revision_count`) ซึ่งมีความสามารถในการทำนายสูงกว่าทิศทางราคาโดยตรง

---

*หมายเหตุ: โปรเจคนี้จัดทำขึ้นเพื่อการศึกษาและวิเคราะห์ข้อมูลเชิงปริมาณเท่านั้น ไม่ใช่คำแนะนำการลงทุน*
