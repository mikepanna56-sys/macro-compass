import io
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import yfinance as yf

# ==============================================================================
# PAGE CONFIG & STYLING
# ==============================================================================
st.set_page_config(
    page_title="Macro Compass — ระบบวิเคราะห์เศรษฐกิจมหภาค 6 บท",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.0rem;
        font-weight: 800;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #475569;
        margin-bottom: 1.2rem;
    }
    .diagnosis-box {
        background-color: #F8FAFC;
        border-left: 5px solid #0284C7;
        padding: 1.1rem 1.3rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        color: #1E293B;
    }
    .alert-box-warn {
        background-color: #FFFBEB;
        border-left: 5px solid #D97706;
        padding: 1rem 1.2rem;
        border-radius: 0.5rem;
        margin-bottom: 0.8rem;
        color: #78350F;
    }
    .alert-box-danger {
        background-color: #FEF2F2;
        border-left: 5px solid #DC2626;
        padding: 1rem 1.2rem;
        border-radius: 0.5rem;
        margin-bottom: 0.8rem;
        color: #7F1D1D;
    }
    .alert-box-ok {
        background-color: #ECFDF5;
        border-left: 5px solid #059669;
        padding: 1rem 1.2rem;
        border-radius: 0.5rem;
        margin-bottom: 0.8rem;
        color: #064E3B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# DATA FETCHING ENGINE (FRED CSV + YAHOO FINANCE)
# ==============================================================================
FRED_SERIES = {
    "DGS2": "US 2Y Yield (%)",
    "DGS10": "US 10Y Yield (%)",
    "T10Y2Y": "10Y-2Y Spread (%)",
    "DFII10": "10Y Real Yield (%)",
    "T10YIE": "10Y Breakeven Inflation (%)",
    "WALCL": "Fed Balance Sheet ($M)",
    "WTREGEN": "TGA Balance ($M)",
    "RRPONTSYD": "ON RRP ($B)",
    "SOFR": "SOFR (%)",
    "IORB": "IORB (%)",
    "BAMLH0A0HYM2": "HY Credit Spread (%)",
    "BAMLH0A3HYC": "CCC Credit Spread (%)",
    "ICSA": "Initial Jobless Claims",
    "IC4WSA": "Jobless Claims 4W MA",
    "PCEPILFE": "Core PCE Index",
    "CPIAUCSL": "Headline CPI Index",
}

YF_TICKERS = {
    "^MOVE": "MOVE Index",
    "^VIX": "VIX Index",
    "DX-Y.NYB": "DXY Index",
    "USDJPY=X": "USD/JPY",
    "HG=F": "Copper Futures",
    "GC=F": "Gold Futures",
    "CL=F": "WTI Crude Oil",
}


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_fred_series(series_id: str) -> pd.Series:
    """Fetch a single series directly from FRED public CSV endpoint."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    headers = {"User-Agent": "Mozilla/5.0 (MacroCompassApp/1.0)"}
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        date_col = df.columns[0]
        val_col = df.columns[1]
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        df = df.dropna(subset=[date_col, val_col]).set_index(date_col)
        s = df[val_col]
        s.name = series_id
        return s
    except Exception:
        return pd.Series(dtype=float, name=series_id)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_yf_series(ticker: str, period: str = "10y") -> pd.Series:
    """Fetch daily close prices from Yahoo Finance."""
    try:
        hist = yf.Ticker(ticker).history(period=period, auto_adjust=True)
        if hist.empty or "Close" not in hist.columns:
            return pd.Series(dtype=float, name=ticker)
        s = hist["Close"].dropna()
        s.index = pd.to_datetime(s.index).tz_localize(None)
        s.name = ticker
        return s
    except Exception:
        return pd.Series(dtype=float, name=ticker)


@st.cache_data(ttl=3600, show_spinner="กำลังดึงข้อมูลสดจาก FRED และตลาดโลก...")
def load_all_macro_data():
    data = {}
    for sid in FRED_SERIES:
        data[sid] = fetch_fred_series(sid)
    for tkr in YF_TICKERS:
        data[tkr] = fetch_yf_series(tkr, period="10y")
    return data


def latest_val(s: pd.Series, offset: int = 0):
    if s is None or s.empty or len(s) <= offset:
        return np.nan, None
    idx = -1 - offset
    return float(s.iloc[idx]), s.index[idx]


def val_n_days_ago(s: pd.Series, days: int):
    if s is None or s.empty:
        return np.nan
    target_date = s.index[-1] - timedelta(days=days)
    past = s[s.index <= target_date]
    if past.empty:
        return float(s.iloc[0])
    return float(past.iloc[-1])


# ==============================================================================
# AUTOMATED 6-MODULE MACRO ANALYTICAL ENGINE
# ==============================================================================
def run_macro_diagnosis(data: dict, ism_mfg_orders: float, ism_srv_orders: float, ism_prices: float, thresholds: dict):
    findings = {}

    # --- MODULE 1: RATES & YIELD CURVE ---
    y2, d_y2 = latest_val(data["DGS2"])
    y10, _ = latest_val(data["DGS10"])
    spread_10_2, _ = latest_val(data["T10Y2Y"])
    real_10, _ = latest_val(data["DFII10"])
    be_10, _ = latest_val(data["T10YIE"])

    y2_20d = val_n_days_ago(data["DGS2"], 30)
    y10_20d = val_n_days_ago(data["DGS10"], 30)
    dy2 = y2 - y2_20d if not np.isnan(y2) and not np.isnan(y2_20d) else 0.0
    dy10 = y10 - y10_20d if not np.isnan(y10) and not np.isnan(y10_20d) else 0.0
    d_spread = dy10 - dy2

    if np.isnan(spread_10_2):
        curve_regime = "ไม่มีข้อมูลเพียงพอ"
        curve_desc = "ไม่สามารถดึงข้อมูล 2Y/10Y ได้"
    else:
        if d_spread > 0.05:
            if dy2 < -0.05 and abs(dy2) > abs(dy10):
                curve_regime = "Bull Steepening (2Y ดิ่งแรงกว่า 10Y)"
                curve_desc = "ตลาดกำลังเดิมพันว่าเศรษฐกิจเริ่มชะลอและ Fed อาจถูกบีบให้ลดดอกเบี้ยเร็วกว่าคาด (ต้องเช็กคู่กับ HY Credit Spread ในบทที่ 4 ทันที)"
            else:
                curve_regime = "Bear Steepening (10Y พุ่งแรงกว่า 2Y)"
                curve_desc = "ตลาดกังวลเงินเฟ้อระยะยาวหรือการขาดดุลคลัง/หนี้สาธารณะ (Term Premium พุ่ง) กดดันสินทรัพย์ระยะยาว"
        elif d_spread < -0.05:
            if dy2 > 0.05 and dy2 > dy10:
                curve_regime = "Bear Flattening (2Y พุ่งเร็วกว่า 10Y)"
                curve_desc = "Fed คุมเข้มดอกเบี้ย (Hawkish) ดันตัวสั้นขึ้นเร็ว กดให้ส่วนต่างแคบลง สะท้อนภาวะปลายวัฏจักร (Late-Cycle)"
            else:
                curve_regime = "Bull Flattening (10Y ลงเร็วกว่า 2Y)"
                curve_desc = "นักลงทุนเริ่มเข้าล็อกผลตอบแทนพันธบัตรระยะยาว มองเงินเฟ้อและการเติบโตระยะยาวชะลอลง"
        else:
            curve_regime = "Sideways / ทรงตัว"
            curve_desc = "เส้น Yield Curve เคลื่อนไหวในกรอบแคบ รอตัวเลขเศรษฐกิจชุดถัดไป"

        if spread_10_2 < 0:
            curve_regime += " [INVERTED: เส้นกลับหัว]"

    findings["m1"] = {
        "y2": y2,
        "y10": y10,
        "spread": spread_10_2,
        "real_10": real_10,
        "be_10": be_10,
        "dy2": dy2,
        "dy10": dy10,
        "regime": curve_regime,
        "desc": curve_desc,
        "date": d_y2,
    }

    # --- MODULE 2: LIQUIDITY PLUMBING ---
    walcl, d_liq = latest_val(data["WALCL"])  # Millions
    tga, _ = latest_val(data["WTREGEN"])     # Millions
    rrp, _ = latest_val(data["RRPONTSYD"])   # Billions
    sofr, _ = latest_val(data["SOFR"])
    iorb, _ = latest_val(data["IORB"])

    net_liq = (walcl / 1e6) - (tga / 1e6) - (rrp / 1e3) if not any(np.isnan([walcl, tga, rrp])) else np.nan
    walcl_30d = val_n_days_ago(data["WALCL"], 30)
    tga_30d = val_n_days_ago(data["WTREGEN"], 30)
    rrp_30d = val_n_days_ago(data["RRPONTSYD"], 30)
    net_liq_30d = (walcl_30d / 1e6) - (tga_30d / 1e6) - (rrp_30d / 1e3) if not any(np.isnan([walcl_30d, tga_30d, rrp_30d])) else np.nan
    d_net_liq = net_liq - net_liq_30d if not np.isnan(net_liq) and not np.isnan(net_liq_30d) else 0.0

    sofr_spread = (sofr - iorb) * 100 if not np.isnan(sofr) and not np.isnan(iorb) else 0.0  # bps
    if sofr_spread > 10:
        plumbing_status = "⚠️ ท่อสภาพคล่องเริ่มตึงตัว (SOFR พุ่งเหนือ IORB)"
        plumbing_level = "danger"
    elif not np.isnan(rrp) and rrp < 150:
        plumbing_status = "🟡 ถังกันชน ON RRP เหลือน้อย (<$150B) — เงินสำรองธนาคารรับแรงดูดโดยตรง"
        plumbing_level = "warn"
    else:
        plumbing_status = "🟢 ท่อสภาพคล่องปกติ (SOFR วิ่งในกรอบ)"
        plumbing_level = "ok"

    findings["m2"] = {
        "net_liq": net_liq,
        "d_net_liq": d_net_liq,
        "walcl_t": walcl / 1e6 if not np.isnan(walcl) else np.nan,
        "tga_b": tga / 1e3 if not np.isnan(tga) else np.nan,
        "rrp_b": rrp,
        "sofr": sofr,
        "iorb": iorb,
        "sofr_spread_bps": sofr_spread,
        "status": plumbing_status,
        "level": plumbing_level,
        "date": d_liq,
    }

    # --- MODULE 3: FX, DOLLAR SMILE & INFLATION ---
    dxy, d_fx = latest_val(data["DX-Y.NYB"])
    dxy_30d = val_n_days_ago(data["DX-Y.NYB"], 30)
    d_dxy = dxy - dxy_30d if not np.isnan(dxy) and not np.isnan(dxy_30d) else 0.0

    usdjpy, _ = latest_val(data["USDJPY=X"])
    usdjpy_14d = val_n_days_ago(data["USDJPY=X"], 14)
    pct_usdjpy_14d = ((usdjpy - usdjpy_14d) / usdjpy_14d * 100) if not np.isnan(usdjpy) and not np.isnan(usdjpy_14d) else 0.0

    pce_s = data["PCEPILFE"]
    cpi_s = data["CPIAUCSL"]
    core_pce_yoy = ((pce_s.iloc[-1] / pce_s.iloc[-13]) - 1) * 100 if len(pce_s) >= 13 else np.nan
    core_pce_mom = ((pce_s.iloc[-1] / pce_s.iloc[-2]) - 1) * 100 if len(pce_s) >= 2 else np.nan
    cpi_yoy = ((cpi_s.iloc[-1] / cpi_s.iloc[-13]) - 1) * 100 if len(cpi_s) >= 13 else np.nan

    # Dollar Smile position
    move_now, _ = latest_val(data["^MOVE"])
    hy_now, _ = latest_val(data["BAMLH0A0HYM2"])
    if d_dxy > 0.5:
        if (not np.isnan(move_now) and move_now > thresholds["move"]) or (not np.isnan(hy_now) and hy_now > thresholds["hy"]) or sofr_spread > 10:
            smile_pos = "มุมปากซ้าย (Dash for Cash — ดอลลาร์แข็งเพราะตลาดกลัว/ขาดสภาพคล่อง)"
        else:
            smile_pos = "มุมปากขวา (Yield Differential — ดอลลาร์แข็งเพราะดอกเบี้ยและเศรษฐกิจสหรัฐฯ เด่น)"
    elif d_dxy < -0.5:
        smile_pos = "ท้องรอยยิ้ม (DXY อ่อนค่า — เงินไหลออกหาสินทรัพย์เสี่ยงและตลาดเกิดใหม่)"
    else:
        smile_pos = "ทรงตัวกึ่งกลาง (รอปัจจัยดอกเบี้ยหรือเงินเฟ้อใหม่)"

    if pct_usdjpy_14d <= -2.5:
        carry_alert = f"🚨 เตือน Yen Carry Trade Unwind! USD/JPY ร่วง {pct_usdjpy_14d:.2f}% ใน 2 สัปดาห์ (เยนแข็งค่าฉับพลัน เสี่ยงกดดันหุ้น Tech/AI)"
    elif usdjpy >= 155:
        carry_alert = f"⚠️ เฝ้าระวังแทรกแซงค่าเงินเยน (USD/JPY อยู่ที่ {usdjpy:.2f} โซนตึงตัวสูง)"
    else:
        carry_alert = f"ปกติ (USD/JPY อยู่ที่ {usdjpy:.2f}, เปลี่ยนแปลง 14 วัน {pct_usdjpy_14d:+.2f}%)"

    findings["m3"] = {
        "dxy": dxy,
        "d_dxy": d_dxy,
        "usdjpy": usdjpy,
        "pct_usdjpy_14d": pct_usdjpy_14d,
        "core_pce_yoy": core_pce_yoy,
        "core_pce_mom": core_pce_mom,
        "cpi_yoy": cpi_yoy,
        "smile_pos": smile_pos,
        "carry_alert": carry_alert,
        "date": d_fx,
    }

    # --- MODULE 4: CREDIT SPREADS & MOVE INDEX ---
    ccc_now, d_cred = latest_val(data["BAMLH0A3HYC"])
    vix_now, _ = latest_val(data["^VIX"])
    hy_30d = val_n_days_ago(data["BAMLH0A0HYM2"], 30)
    d_hy = hy_now - hy_30d if not np.isnan(hy_now) and not np.isnan(hy_30d) else 0.0

    if (not np.isnan(move_now) and move_now >= thresholds["move"]) or (not np.isnan(hy_now) and hy_now >= thresholds["hy"]):
        credit_verdict = "🚨 สัญญาณเตือนวิกฤตสินเชื่อ / หลักประกัน (HY Spread หรือ MOVE ทะลุเพดานเฝ้าระวัง)"
        credit_level = "danger"
    elif (not np.isnan(ccc_now) and ccc_now >= 9.5) or d_hy >= 0.40:
        credit_verdict = "🟡 รอยร้าวปลายวัฏจักร (HY ภาพรวมยังคุมได้ แต่กลุ่มหนี้ท่วม CCC หรือ Spread เริ่มถ่างขึ้น)"
        credit_level = "warn"
    else:
        credit_verdict = "🟢 ตลาดสินเชื่อและหลักประกันยังแข็งแรง (หากหุ้นย่อตัว มักเป็นการปรับฐานธรรมดา)"
        credit_level = "ok"

    findings["m4"] = {
        "hy": hy_now,
        "d_hy": d_hy,
        "ccc": ccc_now,
        "move": move_now,
        "vix": vix_now,
        "verdict": credit_verdict,
        "level": credit_level,
        "date": d_cred,
    }

    # --- MODULE 5 & 6: LEADING INDICATORS, GEOPOLITICS & CYCLE ---
    claims_now, d_claims = latest_val(data["ICSA"])
    claims_4w, _ = latest_val(data["IC4WSA"])
    copper_now, _ = latest_val(data["HG=F"])
    gold_now, _ = latest_val(data["GC=F"])
    oil_now, _ = latest_val(data["CL=F"])

    cg_series = (data["HG=F"] / data["GC=F"] * 1000).dropna()
    cg_now, _ = latest_val(cg_series)
    cg_30d = val_n_days_ago(cg_series, 30)
    pct_cg_30d = ((cg_now - cg_30d) / cg_30d * 100) if not np.isnan(cg_now) and not np.isnan(cg_30d) else 0.0

    # Cycle Classification
    recession_signals = 0
    late_cycle_signals = 0

    if not np.isnan(claims_4w) and claims_4w >= thresholds["claims"]:
        recession_signals += 1
    elif not np.isnan(claims_4w) and claims_4w >= 230000:
        late_cycle_signals += 1

    if ism_mfg_orders < 48 or ism_srv_orders < 49:
        recession_signals += 1
    elif ism_mfg_orders < 52:
        late_cycle_signals += 1

    if not np.isnan(hy_now) and hy_now >= thresholds["hy"]:
        recession_signals += 1
    elif (not np.isnan(spread_10_2) and spread_10_2 < 0.35) or (not np.isnan(ccc_now) and ccc_now > 9.0):
        late_cycle_signals += 1

    if recession_signals >= 2:
        cycle_phase = "🔴 เข้าสู่โซนเสี่ยงเศรษฐกิจถดถอย (Recession / Breaking Point)"
    elif late_cycle_signals >= 1 or (not np.isnan(y2) and y2 > 4.25):
        cycle_phase = "🟠 ปลายวัฏจักร (Late-Cycle — เศรษฐกิจยังประคองตัวได้ แต่ดอกเบี้ยสูงกำลังกดดัน)"
    else:
        cycle_phase = "🟢 กลางวัฏจักร / ฟื้นตัว (Mid / Early-Cycle Expansion)"

    # Stagflation / Geopolitical Check
    if (not np.isnan(oil_now) and oil_now >= thresholds["oil"]) and ism_prices >= 65 and ism_mfg_orders < 50:
        geo_status = "🚨 เตือนความเสี่ยง Stagflation! น้ำมันแพง + ต้นทุนสูง แต่ยอดสั่งซื้อหดตัว"
    elif (not np.isnan(oil_now) and oil_now >= thresholds["oil"]) or ism_prices >= 65:
        geo_status = "🟡 แรงกดดันต้นทุนพลังงาน/เงินเฟ้อค้างสูง (จับตา CPI และ 2Y Yield)"
    else:
        geo_status = "🟢 แรงกดดันด้านพลังงานและซัพพลายอยู่ในเกณฑ์ควบคุมได้"

    findings["m56"] = {
        "claims": claims_now,
        "claims_4w": claims_4w,
        "copper": copper_now,
        "gold": gold_now,
        "cg_ratio": cg_now,
        "pct_cg_30d": pct_cg_30d,
        "oil": oil_now,
        "cycle_phase": cycle_phase,
        "geo_status": geo_status,
        "date": d_claims,
    }

    return findings


# ==============================================================================
# MAIN APP UI
# ==============================================================================
st.markdown('<div class="main-header">🧭 Macro Compass — ระบบดึงข้อมูลและวิเคราะห์เศรษฐกิจมหภาค</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">วิเคราะห์ตลาดสดอัตโนมัติครบทั้ง 6 บทเรียน (ดอกเบี้ย • ท่อสภาพคล่อง • ค่าเงิน • สินเชื่อ • ตัวชี้วัดชี้นำ • ภูมิรัฐศาสตร์)</div>',
    unsafe_allow_html=True,
)

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("⚙️ ตั้งค่าและกรอกข้อมูลรายเดือน")
    if st.button("🔄 ดึงข้อมูลตลาดล่าสุด (Clear Cache)", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    timeframe = st.selectbox(
        "ช่วงเวลาย้อนหลังบนกราฟ",
        options=["6M", "1Y", "2Y", "5Y", "10Y"],
        index=2,
    )
    tf_days = {"6M": 180, "1Y": 365, "2Y": 730, "5Y": 1825, "10Y": 3650}[timeframe]

    st.divider()
    st.subheader("📝 ตัวเลข ISM PMI (อัปเดตเดือนละ 1 ครั้ง)")
    st.caption("เนื่องจากสถาบัน ISM ติดลิขสิทธิ์จึงไม่เปิดให้ดึงฟรีอัตโนมัติ คุณสามารถอัปเดตตัวเลขล่าสุดตรงนี้ได้ทันที:")
    ism_mfg_orders = st.number_input("ISM Mfg. New Orders (เส้นแบ่ง = 50)", min_value=20.0, max_value=80.0, value=56.9, step=0.1)
    ism_srv_orders = st.number_input("ISM Services New Orders (เส้นแบ่ง = 50)", min_value=20.0, max_value=80.0, value=61.9, step=0.1)
    ism_prices = st.number_input("ISM Mfg. Prices Paid (ต้นทุนราคา)", min_value=20.0, max_value=95.0, value=70.2, step=0.1)

    st.divider()
    st.subheader("🚨 เกณฑ์แจ้งเตือนวิกฤต (Thresholds)")
    th_hy = st.slider("HY Credit Spread เตือนภัย (%)", 3.5, 8.0, 5.0, 0.25)
    th_move = st.slider("MOVE Index เตือนภัยหลักประกัน", 80, 160, 115, 5)
    th_claims = st.slider("Jobless Claims 4W เตือนแรงงาน (ราย)", 210000, 350000, 255000, 5000)
    th_oil = st.slider("WTI Crude Oil เตือนเงินเฟ้อ ($/บาร์เรล)", 65, 130, 90, 5)

thresholds = {"hy": th_hy, "move": th_move, "claims": th_claims, "oil": th_oil}

# --- LOAD DATA ---
data = load_all_macro_data()
res = run_macro_diagnosis(data, ism_mfg_orders, ism_srv_orders, ism_prices, thresholds)

# --- TOP KPI METRICS ---
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric(
        label="US 2Y / 10Y (10Y-2Y Spread)",
        value=f"{res['m1']['y2']:.2f}% / {res['m1']['y10']:.2f}%",
        delta=f"Spread {res['m1']['spread']:+.2f}% (30D: {res['m1']['dy10']-res['m1']['dy2']:+.2f}%)",
    )
with c2:
    st.metric(
        label="Net Liquidity (สภาพคล่องสุทธิ)",
        value=f"${res['m2']['net_liq']:.2f}T" if not np.isnan(res["m2"]["net_liq"]) else "N/A",
        delta=f"{res['m2']['d_net_liq']:+.2f}T (ใน 30 วัน) | ON RRP ${res['m2']['rrp_b']:.0f}B",
    )
with c3:
    st.metric(
        label="HY Credit Spread & MOVE",
        value=f"{res['m4']['hy']:.2f}% | MOVE {res['m4']['move']:.1f}",
        delta=f"HY 30D: {res['m4']['d_hy']:+.2f}% | CCC: {res['m4']['ccc']:.2f}%",
        delta_color="inverse",
    )
with c4:
    st.metric(
        label="Jobless Claims (4W) & Oil",
        value=f"{res['m56']['claims_4w']:,.0f} ราย" if not np.isnan(res["m56"]["claims_4w"]) else "N/A",
        delta=f"WTI ${res['m56']['oil']:.1f} | Gold ${res['m56']['gold']:,.0f}",
        delta_color="inverse",
    )

# --- EXECUTIVE AUTO-DIAGNOSIS REPORT ---
st.subheader("📋 บทสรุปการวินิจฉัยตลาดอัตโนมัติ (ตามกรอบ 6 บทเรียน)")

st.markdown(
    f"""
    <div class="diagnosis-box">
        <strong>ตำแหน่งวัฏจักรปัจจุบัน:</strong> {res['m56']['cycle_phase']}<br>
        <strong>ท่าของเส้น Yield Curve (บทที่ 1):</strong> <b>{res['m1']['regime']}</b> — {res['m1']['desc']}<br>
        <strong>ตำแหน่งบน Dollar Smile & Carry Trade (บทที่ 3):</strong> DXY อยู่ที่ <b>{res['m3']['dxy']:.2f}</b> ({res['m3']['smile_pos']}) | {res['m3']['carry_alert']}
    </div>
    """,
    unsafe_allow_html=True,
)

col_a, col_b, col_c = st.columns(3)
with col_a:
    box_cls = f"alert-box-{res['m2']['level']}"
    st.markdown(
        f'<div class="{box_cls}"><strong>บทที่ 2 (ท่อสภาพคล่อง):</strong><br>{res["m2"]["status"]}<br><small>SOFR: {res["m2"]["sofr"]:.2f}% vs IORB: {res["m2"]["iorb"]:.2f}% (ส่วนต่าง {res["m2"]["sofr_spread_bps"]:+.1f} bps)</small></div>',
        unsafe_allow_html=True,
    )
with col_b:
    box_cls = f"alert-box-{res['m4']['level']}"
    st.markdown(
        f'<div class="{box_cls}"><strong>บทที่ 4 (สินเชื่อ & หลักประกัน):</strong><br>{res["m4"]["verdict"]}<br><small>HY Spread: {res["m4"]["hy"]:.2f}% | CCC: {res["m4"]["ccc"]:.2f}% | MOVE: {res["m4"]["move"]:.1f}</small></div>',
        unsafe_allow_html=True,
    )
with col_c:
    st.markdown(
        f'<div class="diagnosis-box"><strong>บทที่ 5–6 (ชี้นำ & ภูมิรัฐศาสตร์):</strong><br>{res["m56"]["geo_status"]}<br><small>ISM New Orders (Mfg/Srv): {ism_mfg_orders} / {ism_srv_orders} | Copper/Gold 30D: {res["m56"]["pct_cg_30d"]:+.2f}%</small></div>',
        unsafe_allow_html=True,
    )

st.divider()

# ==============================================================================
# HELPER TO SLICE SERIES BY TIMEFRAME
# ==============================================================================
def slice_tf(s: pd.Series, days: int) -> pd.Series:
    if s is None or s.empty:
        return pd.Series(dtype=float)
    cutoff = s.index[-1] - timedelta(days=days)
    return s[s.index >= cutoff]


# ==============================================================================
# 6 INTERACTIVE MODULE TABS
# ==============================================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1️⃣ ดอกเบี้ย & Yield Curve",
        "2️⃣ ท่อสภาพคล่อง (Plumbing)",
        "3️⃣ ค่าเงิน & เงินเฟ้อ",
        "4️⃣ สินเชื่อ & หลักประกัน",
        "5️⃣ ตัวชี้วัดชี้นำ (Leading)",
        "6️⃣ พลังงาน & วัฏจักรใหญ่",
    ]
)

# --- TAB 1 ---
with tab1:
    st.markdown("### บทที่ 1: โครงสร้างดอกเบี้ย เส้น Yield Curve และไส้ใน 10Y")
    fig1 = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("US 2Y Yield vs. US 10Y Yield (%)", "ส่วนต่าง 10Y - 2Y Spread (%) — ต่ำกว่า 0 = Inverted Curve"),
    )
    s_y2 = slice_tf(data["DGS2"], tf_days)
    s_y10 = slice_tf(data["DGS10"], tf_days)
    s_sp = slice_tf(data["T10Y2Y"], tf_days)

    fig1.add_trace(go.Scatter(x=s_y2.index, y=s_y2, name="US 2Y Yield (คุมโดย Fed)", line=dict(color="#DC2626", width=2)), row=1, col=1)
    fig1.add_trace(go.Scatter(x=s_y10.index, y=s_y10, name="US 10Y Yield (ภาพยาว)", line=dict(color="#0284C7", width=2)), row=1, col=1)
    fig1.add_trace(go.Scatter(x=s_sp.index, y=s_sp, name="10Y - 2Y Spread", fill="tozeroy", line=dict(color="#0F766E", width=2)), row=2, col=1)
    fig1.add_hline(y=0, line_dash="dash", line_color="#64748B", row=2, col=1)
    fig1.update_layout(height=520, hovermode="x unified", margin=dict(t=40, b=20))
    st.plotly_chart(fig1, use_container_width=True)

    st.markdown("#### แยกไส้ใน US 10Y Yield: ดอกเบี้ยแท้จริง (Real Yield) vs. เงินเฟ้อคาดการณ์ (Breakeven)")
    fig1b = go.Figure()
    s_real = slice_tf(data["DFII10"], tf_days)
    s_be = slice_tf(data["T10YIE"], tf_days)
    fig1b.add_trace(go.Scatter(x=s_real.index, y=s_real, name="10Y Real Yield (ตัวกดดันราคาทองคำ)", line=dict(color="#D97706", width=2.2)))
    fig1b.add_trace(go.Scatter(x=s_be.index, y=s_be, name="10Y Breakeven Inflation", line=dict(color="#4F46E5", width=2)))
    fig1b.update_layout(height=320, hovermode="x unified", margin=dict(t=20, b=20))
    st.plotly_chart(fig1b, use_container_width=True)

# --- TAB 2 ---
with tab2:
    st.markdown("### บทที่ 2: ท่อสภาพคล่องโลก (Net Liquidity = Fed Balance Sheet - TGA - ON RRP)")
    df_liq = pd.DataFrame(
        {
            "WALCL": data["WALCL"] / 1e6,
            "TGA": data["WTREGEN"] / 1e6,
            "RRP": data["RRPONTSYD"] / 1e3,
        }
    ).ffill().dropna()
    df_liq["Net_Liquidity"] = df_liq["WALCL"] - df_liq["TGA"] - df_liq["RRP"]
    df_liq_tf = df_liq[df_liq.index >= (df_liq.index[-1] - timedelta(days=tf_days))]

    fig2 = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=("Net Liquidity สภาพคล่องสุทธิในระบบ ($ Trillion)", "ถังกันชน ON RRP ($B) และ บัญชีคลัง TGA ($B)"),
    )
    fig2.add_trace(go.Scatter(x=df_liq_tf.index, y=df_liq_tf["Net_Liquidity"], name="Net Liquidity ($T)", line=dict(color="#059669", width=2.5)), row=1, col=1)
    fig2.add_trace(go.Scatter(x=df_liq_tf.index, y=df_liq_tf["RRP"] * 1000, name="ON RRP ($B — ถังกันชน)", line=dict(color="#0284C7", width=2)), row=2, col=1)
    fig2.add_trace(go.Scatter(x=df_liq_tf.index, y=df_liq_tf["TGA"] * 1000, name="TGA ($B — กระเป๋าเงินคลัง)", line=dict(color="#D97706", width=2)), row=2, col=1)
    fig2.update_layout(height=500, hovermode="x unified", margin=dict(t=40, b=20))
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### เช็กอาการท่อเงินตัน: SOFR เทียบกับ IORB (%)")
    fig2b = go.Figure()
    s_sofr = slice_tf(data["SOFR"], tf_days)
    s_iorb = slice_tf(data["IORB"], tf_days)
    fig2b.add_trace(go.Scatter(x=s_sofr.index, y=s_sofr, name="SOFR (ดอกเบี้ย Repo ข้ามคืน)", line=dict(color="#DC2626", width=2)))
    fig2b.add_trace(go.Scatter(x=s_iorb.index, y=s_iorb, name="IORB (ดอกเบี้ยเงินสำรอง Fed)", line=dict(color="#334155", dash="dot", width=2)))
    fig2b.update_layout(height=300, hovermode="x unified", margin=dict(t=20, b=20))
    st.plotly_chart(fig2b, use_container_width=True)

# --- TAB 3 ---
with tab3:
    st.markdown("### บทที่ 3: ค่าเงินโลก (DXY & USD/JPY) และเงินเฟ้อ (Core PCE vs. CPI)")
    fig3 = make_subplots(specs=[[{"secondary_y": True}]])
    s_dxy = slice_tf(data["DX-Y.NYB"], tf_days)
    s_jpy = slice_tf(data["USDJPY=X"], tf_days)
    fig3.add_trace(go.Scatter(x=s_dxy.index, y=s_dxy, name="DXY Index (แกนซ้าย)", line=dict(color="#1E3A8A", width=2.2)), secondary_y=False)
    fig3.add_trace(go.Scatter(x=s_jpy.index, y=s_jpy, name="USD/JPY (แกนขวา — ร่วง = เยนแข็ง)", line=dict(color="#DC2626", width=2)), secondary_y=True)
    fig3.update_layout(title="DXY Index vs. USD/JPY", height=380, hovermode="x unified", margin=dict(t=40, b=20))
    st.plotly_chart(fig3, use_container_width=True)

    pce_yoy_s = data["PCEPILFE"].pct_change(12) * 100
    cpi_yoy_s = data["CPIAUCSL"].pct_change(12) * 100
    fig3b = go.Figure()
    fig3b.add_trace(go.Scatter(x=slice_tf(pce_yoy_s, tf_days).index, y=slice_tf(pce_yoy_s, tf_days), name="Core PCE YoY % (ตัวหลักที่ Fed ดู)", line=dict(color="#059669", width=2.5)))
    fig3b.add_trace(go.Scatter(x=slice_tf(cpi_yoy_s, tf_days).index, y=slice_tf(cpi_yoy_s, tf_days), name="Headline CPI YoY %", line=dict(color="#D97706", width=2)))
    fig3b.add_hline(y=2.0, line_dash="dash", line_color="#DC2626", annotation_text="เป้าเงินเฟ้อ Fed 2.0%")
    fig3b.update_layout(title="อัตราเงินเฟ้อรายปี: Core PCE vs. Headline CPI (%)", height=340, hovermode="x unified", margin=dict(t=40, b=20))
    st.plotly_chart(fig3b, use_container_width=True)

# --- TAB 4 ---
with tab4:
    st.markdown("### บทที่ 4: ตลาดสินเชื่อเอกชน (Credit Spreads) และความผันผวนหลักประกัน (MOVE Index)")
    fig4 = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=("US High Yield Credit Spread (%) & CCC Spread (%)", "MOVE Index (VIX ตลาดบอนด์) vs. VIX (ตลาดหุ้น)"),
    )
    s_hy = slice_tf(data["BAMLH0A0HYM2"], tf_days)
    s_ccc = slice_tf(data["BAMLH0A3HYC"], tf_days)
    s_move = slice_tf(data["^MOVE"], tf_days)
    s_vix = slice_tf(data["^VIX"], tf_days)

    fig4.add_trace(go.Scatter(x=s_hy.index, y=s_hy, name="HY Credit Spread (%)", line=dict(color="#DC2626", width=2.3)), row=1, col=1)
    fig4.add_trace(go.Scatter(x=s_ccc.index, y=s_ccc, name="CCC Spread (ฐานล่างสุด, %)", line=dict(color="#7C3AED", width=1.8)), row=1, col=1)
    fig4.add_hline(y=th_hy, line_dash="dash", line_color="#DC2626", row=1, col=1)

    fig4.add_trace(go.Scatter(x=s_move.index, y=s_move, name="MOVE Index", line=dict(color="#0284C7", width=2.2)), row=2, col=1)
    fig4.add_trace(go.Scatter(x=s_vix.index, y=s_vix, name="VIX Index", line=dict(color="#64748B", width=1.8)), row=2, col=1)
    fig4.add_hline(y=th_move, line_dash="dash", line_color="#0284C7", row=2, col=1)

    fig4.update_layout(height=520, hovermode="x unified", margin=dict(t=40, b=20))
    st.plotly_chart(fig4, use_container_width=True)

# --- TAB 5 ---
with tab5:
    st.markdown("### บทที่ 5: ตัวชี้วัดชี้นำ (Leading Indicators — ดักทางล่วงหน้า)")
    fig5 = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=("Initial Jobless Claims รายสัปดาห์ & ค่าเฉลี่ย 4 สัปดาห์ (ราย)", "Copper / Gold Ratio เทียบกับ US 10Y Yield"),
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )
    s_cl = slice_tf(data["ICSA"], tf_days)
    s_cl4 = slice_tf(data["IC4WSA"], tf_days)
    s_cg = slice_tf(cg_series, tf_days)

    fig5.add_trace(go.Scatter(x=s_cl.index, y=s_cl, name="Weekly Claims", line=dict(color="#94A3B8", width=1.3)), row=1, col=1)
    fig5.add_trace(go.Scatter(x=s_cl4.index, y=s_cl4, name="4-Week Moving Average", line=dict(color="#DC2626", width=2.3)), row=1, col=1)
    fig5.add_hline(y=th_claims, line_dash="dash", line_color="#DC2626", row=1, col=1)

    fig5.add_trace(go.Scatter(x=s_cg.index, y=s_cg, name="Copper/Gold Ratio (x1000, แกนซ้าย)", line=dict(color="#D97706", width=2.2)), row=2, col=1, secondary_y=False)
    fig5.add_trace(go.Scatter(x=s_y10.index, y=s_y10, name="US 10Y Yield (%, แกนขวา)", line=dict(color="#0284C7", width=2)), row=2, col=1, secondary_y=True)

    fig5.update_layout(height=520, hovermode="x unified", margin=dict(t=40, b=20))
    st.plotly_chart(fig5, use_container_width=True)

# --- TAB 6 ---
with tab6:
    st.markdown("### บทที่ 6: พลังงาน (Supply Shock) และทองคำ (Big Cycle & ทุนสำรองโลก)")
    fig6 = make_subplots(specs=[[{"secondary_y": True}]])
    s_oil = slice_tf(data["CL=F"], tf_days)
    s_gold = slice_tf(data["GC=F"], tf_days)

    fig6.add_trace(go.Scatter(x=s_oil.index, y=s_oil, name="WTI Crude Oil ($/บาร์เรล, แกนซ้าย)", line=dict(color="#0F172A", width=2.2)), secondary_y=False)
    fig6.add_trace(go.Scatter(x=s_gold.index, y=s_gold, name="Gold Futures ($/ออนซ์, แกนขวา)", line=dict(color="#D97706", width=2.4)), secondary_y=True)
    fig6.add_hline(y=th_oil, line_dash="dash", line_color="#DC2626", secondary_y=False, annotation_text="เกณฑ์เตือนเงินเฟ้อพลังงาน")
    fig6.update_layout(title="ราคาน้ำมันดิบ WTI vs. ราคาทองคำโลก", height=420, hovermode="x unified", margin=dict(t=40, b=20))
    st.plotly_chart(fig6, use_container_width=True)
