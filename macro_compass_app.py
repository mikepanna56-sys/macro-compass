import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import streamlit as st
import yfinance as yf

# ==============================================================================
# PAGE CONFIG & STYLING
# ==============================================================================
st.set_page_config(
    page_title="Macro Compass v3 (Live Data) — ระบบวิเคราะห์เศรษฐกิจมหภาค 6 บท",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 1.85rem;
        font-weight: 800;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 0.96rem;
        color: #475569;
        margin-bottom: 1.0rem;
    }
    .diagnosis-box {
        background-color: #F8FAFC;
        border-left: 5px solid #0284C7;
        padding: 1.05rem 1.25rem;
        border-radius: 0.5rem;
        margin-bottom: 0.9rem;
        color: #1E293B;
        line-height: 1.6;
    }
    .alert-box-warn {
        background-color: #FFFBEB;
        border-left: 5px solid #D97706;
        padding: 0.95rem 1.15rem;
        border-radius: 0.5rem;
        margin-bottom: 0.8rem;
        color: #78350F;
        line-height: 1.55;
    }
    .alert-box-danger {
        background-color: #FEF2F2;
        border-left: 5px solid #DC2626;
        padding: 0.95rem 1.15rem;
        border-radius: 0.5rem;
        margin-bottom: 0.8rem;
        color: #7F1D1D;
        line-height: 1.55;
    }
    .alert-box-ok {
        background-color: #ECFDF5;
        border-left: 5px solid #059669;
        padding: 0.95rem 1.15rem;
        border-radius: 0.5rem;
        margin-bottom: 0.8rem;
        color: #064E3B;
        line-height: 1.55;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# SERIES DEFINITIONS
# ==============================================================================
FRED_SERIES = {
    "DGS2": "US 2Y Yield (%)",
    "DGS10": "US 10Y Yield (%)",
    "T10Y2Y": "10Y-2Y Spread (%)",
    "DFII10": "10Y Real Yield (%)",
    "T10YIE": "10Y Breakeven Inflation (%)",
    "WALCL": "Fed Balance Sheet ($M)",
    "WRESBAL": "Bank Reserves ($M)",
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


# ==============================================================================
# ROBUST LIVE DATA FETCHING ENGINE (NO FAKE FALLBACK IN LIVE MODE)
# ==============================================================================
def _create_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.8,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
            "Accept": "text/csv,application/json,text/plain,*/*",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    return session


def _fetch_one_fred(series_id: str, start_date: str, fred_api_key: str = "") -> tuple[str, pd.Series, str, str]:
    """
    Fetch real FRED data.
    1) If fred_api_key is provided, uses official FRED JSON API (fastest, never rate-limited by CSV blocks).
    2) Otherwise uses FRED public CSV endpoint with `cosd` start_date filter to keep payload tiny and fast.
    """
    session = _create_session()

    # Method A: Official FRED API (if key provided)
    if fred_api_key:
        try:
            url = "https://api.stlouisfed.org/fred/series/observations"
            params = {
                "series_id": series_id,
                "api_key": fred_api_key.strip(),
                "file_type": "json",
                "observation_start": start_date,
            }
            resp = session.get(url, params=params, timeout=18)
            resp.raise_for_status()
            obs = resp.json().get("observations", [])
            if not obs:
                raise ValueError("Empty API response")
            df = pd.DataFrame(obs)[["date", "value"]]
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df["value"] = pd.to_numeric(df["value"], errors="coerce")
            df = df.dropna(subset=["date", "value"]).set_index("date")
            s = df["value"]
            if s.empty:
                raise ValueError("No numeric values")
            s.name = series_id
            return series_id, s, "LIVE (API)", ""
        except Exception as e:
            return series_id, pd.Series(dtype=float, name=series_id), "ERROR", str(e)[:80]

    # Method B: Public FRED CSV with `cosd` date filter (tiny payload, much faster)
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start_date}"
    last_err = ""
    for attempt in range(2):
        try:
            resp = session.get(url, timeout=18)
            resp.raise_for_status()
            text = resp.text.strip()
            if not text or "<html" in text.lower():
                raise ValueError("Blocked or HTML returned")
            df = pd.read_csv(io.StringIO(text))
            if df.shape[1] < 2:
                raise ValueError("Invalid CSV structure")
            date_col, val_col = df.columns[0], df.columns[1]
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
            df = df.dropna(subset=[date_col, val_col]).set_index(date_col)
            s = df[val_col]
            if s.empty:
                raise ValueError("Empty series")
            s.name = series_id
            return series_id, s, "LIVE", ""
        except Exception as e:
            last_err = str(e)[:80]
            time.sleep(0.7 * (attempt + 1))

    return series_id, pd.Series(dtype=float, name=series_id), "ERROR", last_err


def _fetch_all_yf(tickers: list[str], period: str = "5y") -> tuple[dict[str, pd.Series], dict[str, str], dict[str, str]]:
    data = {}
    status_map = {}
    err_map = {}

    # Try fast batch download first
    try:
        raw = yf.download(
            tickers=tickers,
            period=period,
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
            timeout=15,
        )
        for tkr in tickers:
            s = pd.Series(dtype=float, name=tkr)
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if tkr in raw.columns.get_level_values(0) and "Close" in raw[tkr].columns:
                        s = raw[tkr]["Close"].dropna()
                elif "Close" in raw.columns:
                    s = raw["Close"].dropna()
                if not s.empty:
                    s.index = pd.to_datetime(s.index).tz_localize(None)
                    s.name = tkr
                    data[tkr] = s
                    status_map[tkr] = "LIVE"
                    err_map[tkr] = ""
            except Exception as e:
                err_map[tkr] = str(e)[:80]
    except Exception as e:
        for tkr in tickers:
            err_map[tkr] = str(e)[:80]

    # Retry any missing ticker individually
    for tkr in tickers:
        if tkr not in data or data[tkr].empty:
            try:
                hist = yf.Ticker(tkr).history(period=period, auto_adjust=True)
                if not hist.empty and "Close" in hist.columns:
                    s = hist["Close"].dropna()
                    s.index = pd.to_datetime(s.index).tz_localize(None)
                    s.name = tkr
                    data[tkr] = s
                    status_map[tkr] = "LIVE"
                    err_map[tkr] = ""
                else:
                    data[tkr] = pd.Series(dtype=float, name=tkr)
                    status_map[tkr] = "ERROR"
                    err_map[tkr] = "Empty history"
            except Exception as e:
                data[tkr] = pd.Series(dtype=float, name=tkr)
                status_map[tkr] = "ERROR"
                err_map[tkr] = str(e)[:80]

    return data, status_map, err_map


@st.cache_data(ttl=1800, show_spinner=False)
def load_all_macro_data(fred_api_key: str = ""):
    data = {}
    status_map = {}
    err_map = {}

    # Request only last ~6 years from FRED so CSV files are super light & fast
    start_date = (datetime.today() - timedelta(days=365 * 6)).strftime("%Y-%m-%d")

    # Polite concurrency (4 workers) prevents FRED from rate-limiting cloud IPs
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(_fetch_one_fred, sid, start_date, fred_api_key) for sid in FRED_SERIES]
        for fut in as_completed(futures):
            sid, s, st_flag, err_msg = fut.result()
            data[sid] = s
            status_map[sid] = st_flag
            err_map[sid] = err_msg

    # Yahoo Finance batch + individual retry
    yf_data, yf_status, yf_err = _fetch_all_yf(list(YF_TICKERS.keys()), period="5y")
    data.update(yf_data)
    status_map.update(yf_status)
    err_map.update(yf_err)

    return data, status_map, err_map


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


def fmt_num(val: float, decimals: int = 2, prefix: str = "", suffix: str = "") -> str:
    if val is None or np.isnan(val):
        return "N/A"
    return f"{prefix}{val:,.{decimals}f}{suffix}"


def fmt_signed(val: float, decimals: int = 2, suffix: str = "") -> str:
    if val is None or np.isnan(val):
        return "N/A"
    return f"{val:+.{decimals}f}{suffix}"


# ==============================================================================
# AUTOMATED 6-MODULE MACRO ANALYTICAL ENGINE
# ==============================================================================
def run_macro_diagnosis(data: dict, ism_mfg_orders: float, ism_srv_orders: float, ism_prices: float, thresholds: dict):
    findings = {}

    # --- MODULE 1: RATES & YIELD CURVE ---
    y2, d_y2 = latest_val(data["DGS2"])
    y10, _ = latest_val(data["DGS10"])
    spread_10_2, _ = latest_val(data["T10Y2Y"])
    if np.isnan(spread_10_2) and not np.isnan(y10) and not np.isnan(y2):
        spread_10_2 = y10 - y2
    real_10, _ = latest_val(data["DFII10"])
    be_10, _ = latest_val(data["T10YIE"])

    y2_30d = val_n_days_ago(data["DGS2"], 30)
    y10_30d = val_n_days_ago(data["DGS10"], 30)
    dy2 = y2 - y2_30d if not np.isnan(y2) and not np.isnan(y2_30d) else np.nan
    dy10 = y10 - y10_30d if not np.isnan(y10) and not np.isnan(y10_30d) else np.nan
    d_spread = dy10 - dy2 if not np.isnan(dy10) and not np.isnan(dy2) else np.nan

    if np.isnan(spread_10_2) or np.isnan(d_spread):
        curve_regime = "รอข้อมูลสดจาก FRED"
        curve_desc = "ยังไม่สามารถดึงข้อมูล DGS2 / DGS10 ได้ครบถ้วน"
    else:
        if d_spread > 0.04:
            if dy2 < -0.04 and abs(dy2) > abs(dy10):
                curve_regime = "Bull Steepening (2Y ดิ่งแรงกว่า 10Y)"
                curve_desc = "ตลาดเดิมพันว่าเศรษฐกิจเริ่มชะลอและ Fed อาจถูกบีบให้ลดดอกเบี้ยเร็วกว่าคาด (เช็กคู่กับ HY Credit Spread ในบทที่ 4 ทันที)"
            else:
                curve_regime = "Bear Steepening (10Y พุ่งแรงกว่า 2Y)"
                curve_desc = "ตลาดกังวลเงินเฟ้อระยะยาวหรือการขาดดุลคลัง/หนี้สาธารณะ (Term Premium พุ่ง) กดดันสินทรัพย์ระยะยาว"
        elif d_spread < -0.04:
            if dy2 > 0.04 and dy2 > dy10:
                curve_regime = "Bear Flattening (2Y พุ่งเร็วกว่า 10Y)"
                curve_desc = "Fed คุมเข้มดอกเบี้ย (Hawkish) ดันตัวสั้นขึ้นเร็ว กดให้ส่วนต่างแคบลง สะท้อนภาวะปลายวัฏจักร (Late-Cycle)"
            else:
                curve_regime = "Bull Flattening (10Y ลงเร็วกว่า 2Y)"
                curve_desc = "นักลงทุนเข้าล็อกผลตอบแทนพันธบัตรระยะยาว มองเงินเฟ้อและการเติบโตระยะยาวชะลอลง"
        else:
            curve_regime = "Sideways / ทรงตัวในกรอบแคบ"
            curve_desc = "เส้น Yield Curve ยังไม่เปลี่ยนทรงชัดเจน รอตัวเลขเงินเฟ้อและการจ้างงานชุดถัดไป"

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
        "d_spread": d_spread,
        "regime": curve_regime,
        "desc": curve_desc,
        "date": d_y2,
    }

    # --- MODULE 2: LIQUIDITY PLUMBING ---
    walcl, d_liq = latest_val(data["WALCL"])     # Millions
    wresbal, _ = latest_val(data["WRESBAL"])     # Millions
    tga, _ = latest_val(data["WTREGEN"])         # Millions
    rrp, _ = latest_val(data["RRPONTSYD"])       # Billions
    sofr, _ = latest_val(data["SOFR"])
    iorb, _ = latest_val(data["IORB"])

    net_liq = (walcl / 1e6) - (tga / 1e6) - (rrp / 1e3) if not any(np.isnan([walcl, tga, rrp])) else np.nan
    walcl_30d = val_n_days_ago(data["WALCL"], 30)
    tga_30d = val_n_days_ago(data["WTREGEN"], 30)
    rrp_30d = val_n_days_ago(data["RRPONTSYD"], 30)
    net_liq_30d = (walcl_30d / 1e6) - (tga_30d / 1e6) - (rrp_30d / 1e3) if not any(np.isnan([walcl_30d, tga_30d, rrp_30d])) else np.nan
    d_net_liq = net_liq - net_liq_30d if not np.isnan(net_liq) and not np.isnan(net_liq_30d) else np.nan

    sofr_spread = (sofr - iorb) * 100 if not np.isnan(sofr) and not np.isnan(iorb) else np.nan
    if np.isnan(net_liq) and np.isnan(sofr_spread):
        plumbing_status = "⚠️ รอข้อมูลท่อสภาพคล่องจาก FRED"
        plumbing_level = "warn"
    elif not np.isnan(sofr_spread) and sofr_spread > 10:
        plumbing_status = "🚨 ท่อสภาพคล่องตึงตัว (SOFR พุ่งเหนือ IORB > 10 bps)"
        plumbing_level = "danger"
    elif not np.isnan(rrp) and rrp < 100:
        plumbing_status = f"🟡 ถังกันชน ON RRP เหลือน้อยมาก (${rrp:.1f}B) — เงินสำรองธนาคารรับแรงดูดโดยตรง"
        plumbing_level = "warn"
    else:
        plumbing_status = "🟢 ท่อสภาพคล่องปกติ (SOFR วิ่งในกรอบ)"
        plumbing_level = "ok"

    findings["m2"] = {
        "net_liq": net_liq,
        "d_net_liq": d_net_liq,
        "walcl_t": walcl / 1e6 if not np.isnan(walcl) else np.nan,
        "reserves_t": wresbal / 1e6 if not np.isnan(wresbal) else np.nan,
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
    d_dxy = dxy - dxy_30d if not np.isnan(dxy) and not np.isnan(dxy_30d) else np.nan

    usdjpy, _ = latest_val(data["USDJPY=X"])
    usdjpy_14d = val_n_days_ago(data["USDJPY=X"], 14)
    pct_usdjpy_14d = ((usdjpy - usdjpy_14d) / usdjpy_14d * 100) if not np.isnan(usdjpy) and not np.isnan(usdjpy_14d) else np.nan

    pce_s = data["PCEPILFE"]
    cpi_s = data["CPIAUCSL"]
    core_pce_yoy = ((pce_s.iloc[-1] / pce_s.iloc[-13]) - 1) * 100 if len(pce_s) >= 13 else np.nan
    cpi_yoy = ((cpi_s.iloc[-1] / cpi_s.iloc[-13]) - 1) * 100 if len(cpi_s) >= 13 else np.nan

    move_now, _ = latest_val(data["^MOVE"])
    hy_now, _ = latest_val(data["BAMLH0A0HYM2"])
    if np.isnan(d_dxy):
        smile_pos = "รอข้อมูล DXY"
    elif d_dxy > 0.4:
        if (not np.isnan(move_now) and move_now > thresholds["move"]) or (not np.isnan(hy_now) and hy_now > thresholds["hy"]) or (not np.isnan(sofr_spread) and sofr_spread > 10):
            smile_pos = "มุมปากซ้าย (Dash for Cash — ดอลลาร์แข็งเพราะตลาดกลัว/ขาดสภาพคล่อง)"
        else:
            smile_pos = "มุมปากขวา (Yield Differential — ดอลลาร์แข็งเพราะดอกเบี้ยและเศรษฐกิจสหรัฐฯ เด่น)"
    elif d_dxy < -0.4:
        smile_pos = "ท้องรอยยิ้ม (DXY อ่อนค่า — เงินไหลออกหาสินทรัพย์เสี่ยงและตลาดเกิดใหม่)"
    else:
        smile_pos = "ทรงตัวกึ่งกลาง (รอปัจจัยดอกเบี้ยหรือเงินเฟ้อใหม่)"

    if np.isnan(usdjpy):
        carry_alert = "รอข้อมูล USD/JPY"
    elif not np.isnan(pct_usdjpy_14d) and pct_usdjpy_14d <= -2.5:
        carry_alert = f"🚨 เตือน Yen Carry Trade Unwind! USD/JPY ร่วง {pct_usdjpy_14d:.2f}% ใน 2 สัปดาห์ (เยนแข็งค่าฉับพลัน)"
    elif usdjpy >= 155:
        carry_alert = f"⚠️ โซนตึงตัวสูง / ระวังแทรกแซง (USD/JPY อยู่ที่ {usdjpy:.2f})"
    else:
        carry_alert = f"ปกติ (USD/JPY อยู่ที่ {usdjpy:.2f}, 14 วัน {fmt_signed(pct_usdjpy_14d, 2, '%')})"

    findings["m3"] = {
        "dxy": dxy,
        "d_dxy": d_dxy,
        "usdjpy": usdjpy,
        "pct_usdjpy_14d": pct_usdjpy_14d,
        "core_pce_yoy": core_pce_yoy,
        "cpi_yoy": cpi_yoy,
        "smile_pos": smile_pos,
        "carry_alert": carry_alert,
        "date": d_fx,
    }

    # --- MODULE 4: CREDIT SPREADS & MOVE INDEX ---
    ccc_now, d_cred = latest_val(data["BAMLH0A3HYC"])
    vix_now, _ = latest_val(data["^VIX"])
    hy_30d = val_n_days_ago(data["BAMLH0A0HYM2"], 30)
    d_hy = hy_now - hy_30d if not np.isnan(hy_now) and not np.isnan(hy_30d) else np.nan

    if np.isnan(hy_now) and np.isnan(move_now):
        credit_verdict = "⚠️ รอข้อมูลสินเชื่อและ MOVE Index"
        credit_level = "warn"
    elif (not np.isnan(move_now) and move_now >= thresholds["move"]) or (not np.isnan(hy_now) and hy_now >= thresholds["hy"]):
        credit_verdict = "🚨 สัญญาณเตือนวิกฤตสินเชื่อ / หลักประกัน (HY Spread หรือ MOVE ทะลุเพดาน)"
        credit_level = "danger"
    elif (not np.isnan(ccc_now) and ccc_now >= 9.5) or (not np.isnan(d_hy) and d_hy >= 0.40):
        credit_verdict = "🟡 รอยร้าวปลายวัฏจักร (HY ภาพรวมยังคุมได้ แต่กลุ่มหนี้ท่วม CCC ตึงตัวสูง)"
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

    if not data["HG=F"].empty and not data["GC=F"].empty:
        cg_series = (data["HG=F"] / data["GC=F"] * 1000).dropna()
    else:
        cg_series = pd.Series(dtype=float)

    cg_now, _ = latest_val(cg_series)
    cg_30d = val_n_days_ago(cg_series, 30)
    pct_cg_30d = ((cg_now - cg_30d) / cg_30d * 100) if not np.isnan(cg_now) and not np.isnan(cg_30d) else np.nan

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
        "cg_series": cg_series,
    }

    return findings


# ==============================================================================
# MAIN APP UI
# ==============================================================================
st.markdown('<div class="main-header">🧭 Macro Compass v3 — ระบบวิเคราะห์เศรษฐกิจมหภาค (Live Data 100%)</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">ดึงข้อมูลจริงล่าสุดจาก FRED และตลาดโลกเท่านั้น (ตัดข้อมูลจำลองออกทั้งหมดเพื่อความแม่นยำในการวิเคราะห์)</div>',
    unsafe_allow_html=True,
)

# Check if FRED_API_KEY exists in Streamlit Secrets
secret_fred_key = ""
try:
    if "FRED_API_KEY" in st.secrets:
        secret_fred_key = st.secrets["FRED_API_KEY"]
except Exception:
    secret_fred_key = ""

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("⚙️ ตั้งค่าและเชื่อมต่อข้อมูลสด")
    if st.button("🔄 ดึงข้อมูลตลาดล่าสุด (Refresh)", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    fred_api_key_input = st.text_input(
        "🔑 FRED API Key (ใส่ฟรี — แนะนำสำหรับ Cloud)",
        value=secret_fred_key,
        type="password",
        help="ขอฟรีที่ fred.stlouisfed.org -> My Account -> API Keys จะทำให้ดึงข้อมูลจาก FRED ติด 100% เร็วมาก และไม่โดนบล็อก IP บน Cloud",
    )

    timeframe = st.selectbox(
        "ช่วงเวลาย้อนหลังบนกราฟ",
        options=["6M", "1Y", "2Y", "5Y"],
        index=1,
    )
    tf_days = {"6M": 180, "1Y": 365, "2Y": 730, "5Y": 1825}[timeframe]

    st.divider()
    st.subheader("📝 ตัวเลข ISM PMI (อัปเดตเดือนละ 1 ครั้ง)")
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

# --- LOAD LIVE DATA ---
with st.spinner("กำลังดึงข้อมูลจริงล่าสุดจาก FRED และตลาดโลก..."):
    data, status_map, err_map = load_all_macro_data(fred_api_key=fred_api_key_input)

live_count = sum(1 for v in status_map.values() if v.startswith("LIVE"))
total_count = len(status_map)
failed_fred = [k for k in FRED_SERIES if not status_map.get(k, "").startswith("LIVE")]

if live_count == total_count:
    st.success(f"🟢 เชื่อมต่อข้อมูลจริงสำเร็จครบทั้ง {live_count}/{total_count} ตัวชี้วัด (อัปเดตล่าสุดจาก FRED & Yahoo Finance)")
elif live_count > 0:
    st.warning(
        f"🟡 ดึงข้อมูลจริงสำเร็จ {live_count}/{total_count} ตัวชี้วัด (เชื่อมต่อไม่ได้ {total_count - live_count} ตัว — หากตัวที่หลุดเป็นข้อมูล FRED แนะนำให้ใส่ **FRED API Key ฟรี** ในแถบเมนูซ้ายหรือใน Streamlit Secrets เพื่อดึงติด 100%)"
    )
else:
    st.error("🔴 ไม่สามารถเชื่อมต่อแหล่งข้อมูลได้ชั่วคราว กรุณากดปุ่ม 'ดึงข้อมูลตลาดล่าสุด' หรือใส่ FRED API Key ฟรีในแถบด้านซ้าย")

res = run_macro_diagnosis(data, ism_mfg_orders, ism_srv_orders, ism_prices, thresholds)

# --- TOP KPI METRICS ---
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric(
        label="US 2Y / 10Y (10Y-2Y Spread)",
        value=f"{fmt_num(res['m1']['y2'], 2, '', '%')} / {fmt_num(res['m1']['y10'], 2, '', '%')}",
        delta=f"Spread {fmt_signed(res['m1']['spread'], 2, '%')} (30D: {fmt_signed(res['m1']['d_spread'], 2, '%')})",
    )
with c2:
    st.metric(
        label="Net Liquidity & Bank Reserves",
        value=f"{fmt_num(res['m2']['net_liq'], 2, '$', 'T')} | Res {fmt_num(res['m2']['reserves_t'], 2, '$', 'T')}",
        delta=f"Net 30D: {fmt_signed(res['m2']['d_net_liq'], 2, 'T')} | RRP ${fmt_num(res['m2']['rrp_b'], 1)}B",
    )
with c3:
    st.metric(
        label="HY Credit Spread & MOVE",
        value=f"{fmt_num(res['m4']['hy'], 2, '', '%')} | MOVE {fmt_num(res['m4']['move'], 1)}",
        delta=f"HY 30D: {fmt_signed(res['m4']['d_hy'], 2, '%')} | CCC: {fmt_num(res['m4']['ccc'], 2, '', '%')}",
        delta_color="inverse",
    )
with c4:
    st.metric(
        label="Jobless Claims (4W) & Oil",
        value=fmt_num(res["m56"]["claims_4w"], 0, "", " ราย"),
        delta=f"WTI ${fmt_num(res['m56']['oil'], 1)} | Gold ${fmt_num(res['m56']['gold'], 0)}",
        delta_color="inverse",
    )

# --- EXECUTIVE AUTO-DIAGNOSIS REPORT ---
st.subheader("📋 บทสรุปการวินิจฉัยตลาดอัตโนมัติ (จากข้อมูลจริงล่าสุด)")

st.markdown(
    f"""
    <div class="diagnosis-box">
        <strong>ตำแหน่งวัฏจักรปัจจุบัน:</strong> {res['m56']['cycle_phase']}<br>
        <strong>ท่าของเส้น Yield Curve (บทที่ 1):</strong> <b>{res['m1']['regime']}</b> — {res['m1']['desc']}<br>
        <strong>ตำแหน่งบน Dollar Smile & Carry Trade (บทที่ 3):</strong> DXY อยู่ที่ <b>{fmt_num(res['m3']['dxy'])}</b> ({res['m3']['smile_pos']}) | {res['m3']['carry_alert']}
    </div>
    """,
    unsafe_allow_html=True,
)

col_a, col_b, col_c = st.columns(3)
with col_a:
    box_cls = f"alert-box-{res['m2']['level']}"
    st.markdown(
        f'<div class="{box_cls}"><strong>บทที่ 2 (ท่อสภาพคล่อง):</strong><br>{res["m2"]["status"]}<br><small>WALCL: {fmt_num(res["m2"]["walcl_t"], 2, "$", "T")} | TGA: {fmt_num(res["m2"]["tga_b"], 0, "$", "B")} | SOFR-IORB: {fmt_signed(res["m2"]["sofr_spread_bps"], 1, " bps")}</small></div>',
        unsafe_allow_html=True,
    )
with col_b:
    box_cls = f"alert-box-{res['m4']['level']}"
    st.markdown(
        f'<div class="{box_cls}"><strong>บทที่ 4 (สินเชื่อ & หลักประกัน):</strong><br>{res["m4"]["verdict"]}<br><small>HY Spread: {fmt_num(res["m4"]["hy"])}% | CCC: {fmt_num(res["m4"]["ccc"])}% | MOVE: {fmt_num(res["m4"]["move"], 1)}</small></div>',
        unsafe_allow_html=True,
    )
with col_c:
    st.markdown(
        f'<div class="diagnosis-box"><strong>บทที่ 5–6 (ชี้นำ & ภูมิรัฐศาสตร์):</strong><br>{res["m56"]["geo_status"]}<br><small>ISM New Orders (Mfg/Srv): {ism_mfg_orders} / {ism_srv_orders} | Copper/Gold 30D: {fmt_signed(res["m56"]["pct_cg_30d"], 2, "%")}</small></div>',
        unsafe_allow_html=True,
    )

with st.expander("🔍 ตรวจสอบสถานะการเชื่อมต่อข้อมูลสดรายตัว (วันที่และค่าล่าสุด)"):
    status_rows = []
    all_names = {**FRED_SERIES, **YF_TICKERS}
    for k, label in all_names.items():
        val, dt = latest_val(data[k])
        st_txt = status_map.get(k, "ERROR")
        status_rows.append(
            {
                "รหัส": k,
                "ชื่อตัวชี้วัด": label,
                "สถานะ": f"🟢 {st_txt}" if st_txt.startswith("LIVE") else f"🔴 {st_txt}",
                "ค่าล่าสุด": fmt_num(val),
                "วันที่ข้อมูล": dt.strftime("%Y-%m-%d") if dt is not None else "N/A",
                "หมายเหตุ": err_map.get(k, ""),
            }
        )
    st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)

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

with tab1:
    st.markdown("### บทที่ 1: โครงสร้างดอกเบี้ย เส้น Yield Curve และไส้ใน 10Y")
    s_y2 = slice_tf(data["DGS2"], tf_days)
    s_y10 = slice_tf(data["DGS10"], tf_days)
    s_sp = slice_tf(data["T10Y2Y"], tf_days)

    if not s_y2.empty and not s_y10.empty:
        fig1 = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            subplot_titles=("US 2Y Yield vs. US 10Y Yield (%)", "ส่วนต่าง 10Y - 2Y Spread (%) — ต่ำกว่า 0 = Inverted Curve"),
        )
        fig1.add_trace(go.Scatter(x=s_y2.index, y=s_y2, name="US 2Y Yield (คุมโดย Fed)", line=dict(color="#DC2626", width=2)), row=1, col=1)
        fig1.add_trace(go.Scatter(x=s_y10.index, y=s_y10, name="US 10Y Yield (ภาพยาว)", line=dict(color="#0284C7", width=2)), row=1, col=1)
        if not s_sp.empty:
            fig1.add_trace(go.Scatter(x=s_sp.index, y=s_sp, name="10Y - 2Y Spread", fill="tozeroy", line=dict(color="#0F766E", width=2)), row=2, col=1)
        fig1.add_hline(y=0, line_dash="dash", line_color="#64748B", row=2, col=1)
        fig1.update_layout(height=500, hovermode="x unified", margin=dict(t=40, b=20))
        st.plotly_chart(fig1, use_container_width=True)
    else:
        st.warning("ไม่สามารถดึงข้อมูลสดของ DGS2 / DGS10 จาก FRED ได้ในขณะนี้")

    st.markdown("#### แยกไส้ใน US 10Y Yield: ดอกเบี้ยแท้จริง (Real Yield) vs. เงินเฟ้อคาดการณ์ (Breakeven)")
    s_real = slice_tf(data["DFII10"], tf_days)
    s_be = slice_tf(data["T10YIE"], tf_days)
    if not s_real.empty or not s_be.empty:
        fig1b = go.Figure()
        if not s_real.empty:
            fig1b.add_trace(go.Scatter(x=s_real.index, y=s_real, name="10Y Real Yield (ตัวกดดันราคาทองคำ)", line=dict(color="#D97706", width=2.2)))
        if not s_be.empty:
            fig1b.add_trace(go.Scatter(x=s_be.index, y=s_be, name="10Y Breakeven Inflation", line=dict(color="#4F46E5", width=2)))
        fig1b.update_layout(height=300, hovermode="x unified", margin=dict(t=20, b=20))
        st.plotly_chart(fig1b, use_container_width=True)
    else:
        st.warning("ไม่สามารถดึงข้อมูลสดของ DFII10 / T10YIE จาก FRED ได้ในขณะนี้")

with tab2:
    st.markdown("### บทที่ 2: ท่อสภาพคล่องโลก (Net Liquidity, Bank Reserves, TGA & ON RRP)")
    if not data["WALCL"].empty and not data["WTREGEN"].empty and not data["RRPONTSYD"].empty:
        df_liq = pd.DataFrame(
            {
                "WALCL": data["WALCL"] / 1e6,
                "Reserves": data["WRESBAL"] / 1e6 if not data["WRESBAL"].empty else np.nan,
                "TGA": data["WTREGEN"] / 1e6,
                "RRP": data["RRPONTSYD"] / 1e3,
            }
        ).ffill().dropna(subset=["WALCL", "TGA", "RRP"])

        df_liq["Net_Liquidity"] = df_liq["WALCL"] - df_liq["TGA"] - df_liq["RRP"]
        df_liq_tf = df_liq[df_liq.index >= (df_liq.index[-1] - timedelta(days=tf_days))]

        fig2 = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            subplot_titles=(
                "Net Liquidity สภาพคล่องสุทธิในระบบ ($ Trillion) = WALCL - TGA - ON RRP",
                "Fed Balance Sheet (WALCL) & เงินสำรองธนาคาร Bank Reserves ($ Trillion)",
                "ถังกันชน ON RRP ($B) และ บัญชีคลัง TGA ($B)",
            ),
        )
        fig2.add_trace(go.Scatter(x=df_liq_tf.index, y=df_liq_tf["Net_Liquidity"], name="Net Liquidity ($T)", line=dict(color="#059669", width=2.5)), row=1, col=1)
        fig2.add_trace(go.Scatter(x=df_liq_tf.index, y=df_liq_tf["WALCL"], name="Fed Balance Sheet ($T)", line=dict(color="#1E3A8A", width=2)), row=2, col=1)
        if "Reserves" in df_liq_tf.columns and not df_liq_tf["Reserves"].isna().all():
            fig2.add_trace(go.Scatter(x=df_liq_tf.index, y=df_liq_tf["Reserves"], name="Bank Reserves ($T)", line=dict(color="#7C3AED", width=2.2)), row=2, col=1)
        fig2.add_trace(go.Scatter(x=df_liq_tf.index, y=df_liq_tf["RRP"] * 1000, name="ON RRP ($B — ถังกันชน)", line=dict(color="#0284C7", width=2)), row=3, col=1)
        fig2.add_trace(go.Scatter(x=df_liq_tf.index, y=df_liq_tf["TGA"] * 1000, name="TGA ($B — กระเป๋าเงินคลัง)", line=dict(color="#D97706", width=2)), row=3, col=1)
        fig2.update_layout(height=680, hovermode="x unified", margin=dict(t=40, b=20))
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.warning("ไม่สามารถดึงข้อมูลสดของ WALCL / WTREGEN / RRPONTSYD จาก FRED ได้ในขณะนี้ (แนะนำให้ใส่ FRED API Key ฟรีทางแถบซ้าย)")

    st.markdown("#### เช็กอาการท่อเงินตัน: SOFR เทียบกับ IORB (%)")
    s_sofr = slice_tf(data["SOFR"], tf_days)
    s_iorb = slice_tf(data["IORB"], tf_days)
    if not s_sofr.empty or not s_iorb.empty:
        fig2b = go.Figure()
        if not s_sofr.empty:
            fig2b.add_trace(go.Scatter(x=s_sofr.index, y=s_sofr, name="SOFR (ดอกเบี้ย Repo ข้ามคืน)", line=dict(color="#DC2626", width=2)))
        if not s_iorb.empty:
            fig2b.add_trace(go.Scatter(x=s_iorb.index, y=s_iorb, name="IORB (ดอกเบี้ยเงินสำรอง Fed)", line=dict(color="#334155", dash="dot", width=2)))
        fig2b.update_layout(height=280, hovermode="x unified", margin=dict(t=20, b=20))
        st.plotly_chart(fig2b, use_container_width=True)
    else:
        st.warning("ไม่สามารถดึงข้อมูลสดของ SOFR / IORB จาก FRED ได้ในขณะนี้")

with tab3:
    st.markdown("### บทที่ 3: ค่าเงินโลก (DXY & USD/JPY) และเงินเฟ้อ (Core PCE vs. CPI)")
    s_dxy = slice_tf(data["DX-Y.NYB"], tf_days)
    s_jpy = slice_tf(data["USDJPY=X"], tf_days)
    if not s_dxy.empty or not s_jpy.empty:
        fig3 = make_subplots(specs=[[{"secondary_y": True}]])
        if not s_dxy.empty:
            fig3.add_trace(go.Scatter(x=s_dxy.index, y=s_dxy, name="DXY Index (แกนซ้าย)", line=dict(color="#1E3A8A", width=2.2)), secondary_y=False)
        if not s_jpy.empty:
            fig3.add_trace(go.Scatter(x=s_jpy.index, y=s_jpy, name="USD/JPY (แกนขวา — ร่วง = เยนแข็ง)", line=dict(color="#DC2626", width=2)), secondary_y=True)
        fig3.update_layout(title="DXY Index vs. USD/JPY", height=360, hovermode="x unified", margin=dict(t=40, b=20))
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.warning("ไม่สามารถดึงข้อมูลสดของ DXY / USDJPY ได้ในขณะนี้")

    pce_yoy_s = data["PCEPILFE"].pct_change(12) * 100 if len(data["PCEPILFE"]) >= 13 else pd.Series(dtype=float)
    cpi_yoy_s = data["CPIAUCSL"].pct_change(12) * 100 if len(data["CPIAUCSL"]) >= 13 else pd.Series(dtype=float)
    if not pce_yoy_s.empty or not cpi_yoy_s.empty:
        fig3b = go.Figure()
        if not pce_yoy_s.empty:
            s_pce_tf = slice_tf(pce_yoy_s.dropna(), tf_days)
            fig3b.add_trace(go.Scatter(x=s_pce_tf.index, y=s_pce_tf, name="Core PCE YoY % (ตัวหลักที่ Fed ดู)", line=dict(color="#059669", width=2.5)))
        if not cpi_yoy_s.empty:
            s_cpi_tf = slice_tf(cpi_yoy_s.dropna(), tf_days)
            fig3b.add_trace(go.Scatter(x=s_cpi_tf.index, y=s_cpi_tf, name="Headline CPI YoY %", line=dict(color="#D97706", width=2)))
        fig3b.add_hline(y=2.0, line_dash="dash", line_color="#DC2626", annotation_text="เป้าเงินเฟ้อ Fed 2.0%")
        fig3b.update_layout(title="อัตราเงินเฟ้อรายปี: Core PCE vs. Headline CPI (%)", height=320, hovermode="x unified", margin=dict(t=40, b=20))
        st.plotly_chart(fig3b, use_container_width=True)
    else:
        st.warning("ไม่สามารถดึงข้อมูลสดของ Core PCE / CPI จาก FRED ได้ในขณะนี้")

with tab4:
    st.markdown("### บทที่ 4: ตลาดสินเชื่อเอกชน (Credit Spreads) และความผันผวนหลักประกัน (MOVE Index)")
    s_hy = slice_tf(data["BAMLH0A0HYM2"], tf_days)
    s_ccc = slice_tf(data["BAMLH0A3HYC"], tf_days)
    s_move = slice_tf(data["^MOVE"], tf_days)
    s_vix = slice_tf(data["^VIX"], tf_days)

    fig4 = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=("US High Yield Credit Spread (%) & CCC Spread (%)", "MOVE Index (VIX ตลาดบอนด์) vs. VIX (ตลาดหุ้น)"),
    )
    if not s_hy.empty:
        fig4.add_trace(go.Scatter(x=s_hy.index, y=s_hy, name="HY Credit Spread (%)", line=dict(color="#DC2626", width=2.3)), row=1, col=1)
    if not s_ccc.empty:
        fig4.add_trace(go.Scatter(x=s_ccc.index, y=s_ccc, name="CCC Spread (ฐานล่างสุด, %)", line=dict(color="#7C3AED", width=1.8)), row=1, col=1)
    fig4.add_hline(y=th_hy, line_dash="dash", line_color="#DC2626", row=1, col=1)

    if not s_move.empty:
        fig4.add_trace(go.Scatter(x=s_move.index, y=s_move, name="MOVE Index", line=dict(color="#0284C7", width=2.2)), row=2, col=1)
    if not s_vix.empty:
        fig4.add_trace(go.Scatter(x=s_vix.index, y=s_vix, name="VIX Index", line=dict(color="#64748B", width=1.8)), row=2, col=1)
    fig4.add_hline(y=th_move, line_dash="dash", line_color="#0284C7", row=2, col=1)

    fig4.update_layout(height=500, hovermode="x unified", margin=dict(t=40, b=20))
    st.plotly_chart(fig4, use_container_width=True)

with tab5:
    st.markdown("### บทที่ 5: ตัวชี้วัดชี้นำ (Leading Indicators — ดักทางล่วงหน้า)")
    s_cl = slice_tf(data["ICSA"], tf_days)
    s_cl4 = slice_tf(data["IC4WSA"], tf_days)
    s_cg = slice_tf(res["m56"]["cg_series"], tf_days)

    fig5 = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=("Initial Jobless Claims รายสัปดาห์ & ค่าเฉลี่ย 4 สัปดาห์ (ราย)", "Copper / Gold Ratio เทียบกับ US 10Y Yield"),
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )
    if not s_cl.empty:
        fig5.add_trace(go.Scatter(x=s_cl.index, y=s_cl, name="Weekly Claims", line=dict(color="#94A3B8", width=1.3)), row=1, col=1)
    if not s_cl4.empty:
        fig5.add_trace(go.Scatter(x=s_cl4.index, y=s_cl4, name="4-Week Moving Average", line=dict(color="#DC2626", width=2.3)), row=1, col=1)
    fig5.add_hline(y=th_claims, line_dash="dash", line_color="#DC2626", row=1, col=1)

    if not s_cg.empty:
        fig5.add_trace(go.Scatter(x=s_cg.index, y=s_cg, name="Copper/Gold Ratio (x1000, แกนซ้าย)", line=dict(color="#D97706", width=2.2)), row=2, col=1, secondary_y=False)
    if not s_y10.empty:
        fig5.add_trace(go.Scatter(x=s_y10.index, y=s_y10, name="US 10Y Yield (%, แกนขวา)", line=dict(color="#0284C7", width=2)), row=2, col=1, secondary_y=True)

    fig5.update_layout(height=500, hovermode="x unified", margin=dict(t=40, b=20))
    st.plotly_chart(fig5, use_container_width=True)

with tab6:
    st.markdown("### บทที่ 6: พลังงาน (Supply Shock) และทองคำ (Big Cycle & ทุนสำรองโลก)")
    s_oil = slice_tf(data["CL=F"], tf_days)
    s_gold = slice_tf(data["GC=F"], tf_days)
    if not s_oil.empty or not s_gold.empty:
        fig6 = make_subplots(specs=[[{"secondary_y": True}]])
        if not s_oil.empty:
            fig6.add_trace(go.Scatter(x=s_oil.index, y=s_oil, name="WTI Crude Oil ($/บาร์เรล, แกนซ้าย)", line=dict(color="#0F172A", width=2.2)), secondary_y=False)
        if not s_gold.empty:
            fig6.add_trace(go.Scatter(x=s_gold.index, y=s_gold, name="Gold Futures ($/ออนซ์, แกนขวา)", line=dict(color="#D97706", width=2.4)), secondary_y=True)
        fig6.add_hline(y=th_oil, line_dash="dash", line_color="#DC2626", secondary_y=False, annotation_text="เกณฑ์เตือนเงินเฟ้อพลังงาน")
        fig6.update_layout(title="ราคาน้ำมันดิบ WTI vs. ราคาทองคำโลก", height=400, hovermode="x unified", margin=dict(t=40, b=20))
        st.plotly_chart(fig6, use_container_width=True)
    else:
        st.warning("ไม่สามารถดึงข้อมูลสดของ WTI Crude Oil / Gold ได้ในขณะนี้")
