# TPScanner6 — Streamlit edition
# UI migration only: scanner gates, scoring, AI learning, outcome tracking,
# caching and F&O calculations are inherited unchanged from the supplied source.
#
# FIX (Tab 1): the five-year download no longer loops forever on symbols that
# can never be satisfied (newly listed stocks with <200 rows, renamed/delisted
# tickers, halted stocks with stale data). Every attempt is now recorded in
# download_metadata.json, such symbols are classified as "skipped" instead of
# "missing", and the gate-tuning section unlocks as soon as enough usable
# history exists — it is never blocked by a handful of problem symbols.

import streamlit as st
import html as _html
import io
import zipfile
import re as _re
try:
    import streamlit.components.v1 as components
except Exception:      # newer Streamlit may drop this; auto-switch to Tab 2 then simply doesn't happen
    components = None
import threading
import pandas as pd
import yfinance as yf
import numpy as np
from datetime import date, timedelta, datetime
import time
import warnings
import sys
import os
import requests
import json
from pathlib import Path
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from river import forest as river_forest
import joblib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import matplotlib.ticker as mticker
from matplotlib.ticker import MaxNLocator
from scipy.stats import norm, spearmanr
from scipy.optimize import brentq
from nse import NSE as NSEBhavClient
import platform
import hashlib

warnings.filterwarnings("ignore")

# ── INITIAL PALETTE SETTINGS (DYNAMIC CONFIGURATION) ───────────────────────────
IS_DARK_MODE = True

def update_theme_palette():
    global BG_DEEP, BG_PANEL, BG_HEADER, BG_LOG, BG_CHART, BORDER
    global ACCENT_BUY, ACCENT_SEL, ACCENT_ACT, TEXT_PRI, TEXT_SEC, TEXT_HDR, GOLD
    if IS_DARK_MODE:
        BG_DEEP    = "#0d1117"   # main window
        BG_PANEL   = "#131920"   # side panels
        BG_HEADER  = "#0d1117"   # header bar
        BG_LOG     = "#0a0e13"   # log area
        BG_CHART   = "#131920"   # chart bg
        BORDER     = "#1e2d3d"   # subtle 1-px borders
        TEXT_PRI   = "#d1d4dc"   # primary text
        TEXT_SEC   = "#787b86"   # secondary / dim
        TEXT_HDR   = "#5d6673"   # column headers
    else:
        BG_DEEP    = "#f0f2f5"   
        BG_PANEL   = "#ffffff"   
        BG_HEADER  = "#e4e6eb"   
        BG_LOG     = "#f5f6f8"   
        BG_CHART   = "#ffffff"   
        BORDER     = "#ccd0d5"   
        TEXT_PRI   = "#1c1e21"   
        TEXT_SEC   = "#606770"   
        TEXT_HDR   = "#444950"   
    
    ACCENT_BUY = "#089981"   # green (TV green)
    ACCENT_SEL = "#f23645"   # red  (TV red)
    ACCENT_ACT = "#2962ff"   # action blue
    GOLD       = "#b8972a"   # top-3 highlight

update_theme_palette()

# ── TICKERS ────────────────────────────────────────────────────────────────────
TICKER_LIST = [
    'HDFCLIFE', 'AUBANK', 'ZYDUSLIFE', 'RBLBANK', 'SOLARINDS', 'PNB', 'HYUNDAI', 'BRITANNIA',
    'SWIGGY', 'TVSMOTOR', 'UNIONBANK', 'KFINTECH', 'BANDHANBNK', 'ICICIBANK', 'DELHIVERY',
    'PIDILITIND', 'ADANIENT', 'IEX', 'TCS', 'MOTILALOFS', 'TATASTEEL', 'IDFCFIRSTB',
    'PATANJALI', 'SBIN', 'INDIANB', 'PNBHOUSING', 'GRASIM', 'COLPAL', 'NHPC', 'SUPREMEIND',
    'OBEROIRLTY', 'DIVISLAB', 'ICICIGI', 'LODHA', 'JSWENERGY', 'ABB', 'SBICARD', 'MANKIND',
    'SONACOMS', 'ONGC', 'BDL', 'UNITDSPR', 'PETRONET', 'INDUSTOWER', 'UNOMINDA', 'HDFCAMC',
    'TITAN', 'LT', 'GODREJPROP', 'NBCC', 'AXISBANK', 'NMDC', 'ASIANPAINT', 'BSE', 'UPL',
    'IDEA', 'MUTHOOTFIN', 'MARUTI', 'BEL', 'TORNTPHARM', 'NAM-INDIA', 'GLENMARK', 'PAGEIND',
    'NAUKRI', 'PAYTM', 'WAAREEENER', 'JIOFIN', 'INFY', 'AMBER', 'RELIANCE', 'ITC', 'LICI',
    'CAMS', 'POWERINDIA', 'TIINDIA', 'COFORGE', 'BAJAJFINSV', 'PERSISTENT', 'HDFCBANK',
    '360ONE', 'MARICO', 'NESTLEIND', 'FORTIS', 'WIPRO', 'CUMMINSIND', 'ABCAPITAL', 'TATAPOWER',
    'DALBHARAT', 'ASHOKLEY', 'ALKEM', 'AMBUJACEM', 'DABUR', 'CANBK', 'AUROPHARMA', 'TECHM',
    'ADANIPORTS', 'SAMMAANCAP', 'FEDERALBNK', 'INDUSINDBK', 'DMART', 'MAZDOCK', 'SHRIRAMFIN',
    'VBL', 'ICICIPRULI', 'CONCOR', 'BOSCHLTD', 'BHEL', 'SAIL', 'RECLTD', 'DIXON', 'SUNPHARMA',
    'CGPOWER', 'MOTHERSON', 'PRESTIGE', 'KEI', 'KALYANKJIL', 'ETERNAL', 'APOLLOHOSP',
    'TATAELXSI', 'LTF', 'INOXWIND', 'BANKINDIA', 'HINDUNILVR', 'IRFC', 'NATIONALUM',
    'KPITTECH', 'YESBANK', 'CHOLAFIN', 'TRENT', 'PREMIERENE', 'ASTRAL', 'ADANIENSOL',
    'JUBLFOOD', 'SHREECEM', 'PIIND', 'BPCL', 'LTM', 'VOLTAS', 'HEROMOTOCO', 'ADANIPOWER',
    'BHARATFORG', 'MAXHEALTH', 'RVNL', 'VEDL', 'VMM', 'M-M', 'GMRAIRPORT', 'MPHASIS',
    'COCHINSHIP', 'DLF', 'NYKAA', 'BHARTIARTL', 'BANKBARODA', 'MANAPPURAM', 'TATACONSUM',
    'OFSS', 'BIOCON', 'IREDA', 'ADANIGREEN', 'CROMPTON', 'MFSL', 'HAL', 'INDIGO', 'IOC',
    'BAJFINANCE', 'TMPV', 'BAJAJHLDNG', 'APLAPOLLO', 'HAVELLS', 'EXIDEIND', 'PHOENIXLTD',
    'FORCEMOT', 'CIPLA', 'HCLTECH', 'BLUESTARCO', 'HINDALCO', 'NTPC', 'NUVAMA', 'POLYCAB',
    'KAYNES', 'SIEMENS', 'LAURUSLABS', 'COALINDIA', 'ANGELONE', 'SRF', 'CDSL', 'HINDZINC',
    'KOTAKBANK', 'JINDALSTEL', 'INDHOTEL', 'ULTRACEMCO', 'SUZLON', 'BAJAJ-AUTO', 'POLICYBZR',
    'HINDPETRO', 'POWERGRID', 'GAIL', 'JSWSTEEL', 'EICHERMOT', 'GODFRYPHLP', 'MCX',
    'GODREJCP', 'LICHSGFIN', 'OIL', 'LUPIN', 'PFC', 'DRREDDY', 'SBILIFE', 'PGEL'
]

TICKER_MAP = {'M-M': 'M&M.NS', 'BAJAJ-AUTO': 'BAJAJ-AUTO.NS'}
CACHE_DIR = Path("scan_cache")
CACHE_DIR.mkdir(exist_ok=True)
HISTORICAL_DATA_DIR = Path("historical_5y")
HISTORICAL_DATA_DIR.mkdir(exist_ok=True)
HISTORICAL_META_PATH = HISTORICAL_DATA_DIR / "download_metadata.json"
GATE_CONFIG_PATH = HISTORICAL_DATA_DIR / "active_gate.json"
BACKTEST_REPORT_PATH = HISTORICAL_DATA_DIR / "backtest_report.json"
YF_SESSION = requests.Session()

# ── FIVE-YEAR HISTORY RULES (Tab 1) ───────────────────────────────────────────
HIST_MIN_ROWS_FULL        = 200   # rows needed to count as "full" history
HIST_MIN_ROWS_USABLE      = 60    # shorter (recent listings) is still usable, but flagged
HIST_STALE_DAYS           = 15    # last candle older than this = stale (halted/delisted/renamed)
HIST_RETRY_HOURS          = 24    # a failed symbol is not auto-retried inside this window
HIST_MIN_USABLE_FOR_GATE  = 20    # gate tuning unlocks once this many symbols are usable


# ── SHARED HELPERS ────────────────────────────────────────────────────────────
# The scanner gate is the ORIGINAL 8-condition weekly/monthly Heikin-Ashi gate and
# is never modified. The AI only scores the candidates that gate produces.
GATE_KEYS = ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"]
GATE_WARMUP_ROWS = 210          # history rows needed before a signal is scored / backtested


def _read_json(path, default):
    try:
        if Path(path).exists():
            return json.loads(Path(path).read_text())
    except Exception:
        pass
    return default

# ── SIGNAL OUTCOME TRACKING (separate from scan_cache; feeds the learning loop below) ──
SIGNAL_HISTORY_DIR = Path("signal_history")
SIGNAL_HISTORY_DIR.mkdir(exist_ok=True)
SIGNAL_LOG_PATH = SIGNAL_HISTORY_DIR / "signal_log.json"
OUTCOME_LOOKBACK_DAYS   = 4   # minimum calendar-day wait; trading-day count is checked separately
HOLD_TRADING_DAYS       = 4   # evaluate the next four completed daily candles
OUTCOME_MIN_THRESHOLD   = None  # no arbitrary percentage threshold; candle follow-through defines outcome

# ── F&O ENGINE (NSE F&O bhavcopy, on-demand only) ────────────────────────────
# Deliberately NEVER called during the bulk scan loop — only when a person
# clicks a specific candidate to open its chart.
#
# NSE's LIVE option-chain JSON API sits behind Akamai Bot Manager with a
# JS-challenge layer — confirmed blocked (returns an empty stub, HTTP 200)
# against both a hand-rolled requests.Session() AND the actively-maintained
# `nsepython` library, which rules out header/cookie tuning as a fix; no
# amount of library-swapping helps without actually executing NSE's
# JavaScript, which a plain HTTP client structurally cannot do.
#
# Instead, this uses NSE's daily F&O BHAVCOPY — a static end-of-day report
# file (one file, covering every F&O stock's entire chain) served from a
# different NSE subdomain than the live API, via the actively-maintained
# `nse` PyPI package. This means: (a) the read is END-OF-DAY, not live
# intraday — fine for a scanner that runs once a day and holds signals for
# ~5 days, but worth knowing explicitly; (b) it's fetched fresh over the
# network on-demand, same as before — nothing here is a manual/offline
# step; (c) because ONE file covers every stock, it only needs fetching
# ONCE PER DAY total (cached in memory after that), which is an even safer
# request shape than the earlier per-symbol design — not "one NSE hit per
# candidate clicked", but "one NSE hit per day, period".
FNO_BHAV_DIR = Path("fno_bhavcopy")
FNO_BHAV_DIR.mkdir(exist_ok=True)
NSE_RISK_FREE_RATE  = 0.065      # ~ current repo-rate ballpark, used for Black-Scholes
FNO_DELTA_BAND = (0.60, 0.80)    # "moderately ITM" band (absolute value; puts mirror this negative)

# ── AI MODELS — KNN / RF / NN ───────────────────────────────────────────────
# (ANM/anomaly detector was removed — it never predicted a direction, so it
# couldn't be honestly graded alongside the other three, and wasn't earning
# its place in the score.)
# All three now share ONE feature vector per stock (see extract_feature_vector).
# Every time a past signal resolves (see _check_pending_outcomes), its real
# outcome is fed back in via _append_feedback:
#   - KNN has no separate model — its "model" IS the growing shared dataset,
#     so it improves automatically as more real outcomes accumulate.
#   - NN (MLPClassifier) supports true one-sample-at-a-time online learning
#     via partial_fit — updated immediately on every resolved signal.
#   - RF is an Adaptive Random Forest (river.forest.ARFClassifier), NOT a
#     sklearn RandomForestClassifier. Ordinary random forests have no
#     incremental-update API, which is why this used to be a periodic batch
#     retrain. ARF is a genuinely online tree ensemble — each resolved
#     signal updates it immediately via learn_one(), same cadence as NN —
#     and it carries built-in drift detectors per tree that replace trees
#     which stop matching current market behaviour, instead of relying on a
#     retrain schedule to eventually catch up. Requires `pip install river`.
MODEL_DIR = Path("ai_models")
MODEL_DIR.mkdir(exist_ok=True)

# Two scorers can exist side by side so one can always be reverted to the other:
#   "base"    — the original 18 price-momentum features, the original 4-candle target, one model set per side
#   "refined" — settings chosen by the walk-forward study (label, horizon, training universe), features picked by
#               L1-regularised logistic regression from 56 candidates (base + SMC/pattern + market context)
# Each scorer keeps a SEPARATE model set for BUY and for SELL (the edge is not the same on both sides).
# scorer_config.json says which scorer the daily scan uses; it is read from disk on every call.
FEATURE_SETS = {"refined": "Refined scorer (SMC + market context)", "base": "Base momentum scorer"}
SCORER_CONFIG_PATH = MODEL_DIR / "scorer_config.json"


def _active_feature_set():
    fs = _read_json(SCORER_CONFIG_PATH, {}).get("feature_set", "refined")
    fs = "refined" if fs == "smc" else fs
    return fs if fs in FEATURE_SETS else "refined"


def _sp(fs=None, side=None):
    """Paths for one scorer (defaults to the one in force). With `side` ('BUY'/'SELL') the per-side model files."""
    fs = fs or _active_feature_set()
    d = MODEL_DIR / fs
    d.mkdir(exist_ok=True)
    out = {"fs": fs, "dir": d, "stats": d / "model_stats.json", "archive": SIGNAL_HISTORY_DIR / f"live_stats_archive_{fs}.json"}
    if side:
        sd = d / side.lower()
        sd.mkdir(exist_ok=True)
        out.update({"spec": sd / "spec.json", "buffer": sd / "feature_buffer.json", "rf": sd / "pattern_rf.joblib", "lr": sd / "pattern_lr.joblib"})
    return out


MIN_SAMPLES_TO_LEARN = 30   # need at least this many resolved outcomes before models are trusted
BUFFER_CAP = 5000           # cap on how many past samples are kept

# ── HISTORY BOOTSTRAP ───────────────────────────────────────────────────────
# The scanner already downloads 1 year of daily data for every ticker, every
# scan — this mines that (already in memory, no extra download) for practice
# examples ("here's what this stock looked like on some past day, here's
# what happened 5 days later") so the models don't have to wait weeks for
# real signals to trickle in and resolve. Done ONCE per ticker (tracked in
# BOOTSTRAP_TRACKED_PATH) — not repeated every scan. Kept fully separate from
# the live performance-grading stats, which only ever score real signals the
# scanner actually flagged.
BOOTSTRAP_TRACKED_PATH = MODEL_DIR / "bootstrapped_tickers.json"
BOOTSTRAP_SAMPLES_PER_TICKER = 25

# Score weights across the 3 models — equal thirds by default (no strong
# prior reason to favor one over another until real learned weights take
# over), loaded through a function so a future reweighting step can drop a
# learned_weights.json file in signal_history/ and have it take over
# automatically, with no code changes.
DEFAULT_SCORE_WEIGHTS = {'k': 0.34, 'rf': 0.33, 'lr': 0.33}
LEARNED_WEIGHTS_PATH = SIGNAL_HISTORY_DIR / "learned_weights.json"

# How the learned weights are actually derived (see _resultant_f1 /
# _update_learned_weights): each model's 1-Year History F1 is a fixed
# baseline set once during bootstrap; its Live F1 keeps moving as real
# signals resolve. LIVE_WEIGHT_MATURITY_SAMPLES is how many live-resolved
# outcomes it takes before Live F1 fully takes over the blend from History
# F1. WEIGHT_FLOOR keeps a model from being zeroed out of the ensemble
# entirely during a rough patch — it always keeps at least this much say.
LIVE_WEIGHT_MATURITY_SAMPLES = 30
WEIGHT_FLOOR = 0.10

def load_score_weights():
    try:
        if LEARNED_WEIGHTS_PATH.exists():
            with open(LEARNED_WEIGHTS_PATH, "r") as f:
                w = json.load(f)
            if all(k in w for k in ('k', 'rf', 'lr')):
                return w
    except:
        pass
    return DEFAULT_SCORE_WEIGHTS

# ══════════════════════════════════════════════════════════════════════════════
#  LOOK & FEEL — matches the desktop edition (same palette, fonts, compact strips)
# ══════════════════════════════════════════════════════════════════════════════
_MONO = 'Consolas,"SF Mono",Menlo,"DejaVu Sans Mono",monospace'
_NUMLIKE = _re.compile(r"^[+\-−]?[₹]?[\d,]*\.?\d+(%| pts)?$|^—$")


def _esc(x):
    return _html.escape(str(x))


def _inject_theme_css():
    css = """<style>
    :root{--bg:%BG%;--panel:%PANEL%;--bord:%BORDER%;--pri:%PRI%;--sec:%SEC%;--hdr:%HDR%;
          --buy:%BUY%;--sel:%SEL%;--act:%ACT%;--gold:%GOLD%;--mono:%MONO%}
    .stApp,[data-testid="stAppViewContainer"],[data-testid="stHeader"]{background:var(--bg)!important;color:var(--pri)}
    [data-testid="stSidebar"]{background:var(--panel)!important;border-right:1px solid var(--bord)}
    html,body,.stApp,[data-testid="stMarkdownContainer"],label,button,input,select,textarea{font-family:Arial,Helvetica,sans-serif}
    .block-container{padding:.8rem 1.3rem 2rem!important;max-width:1800px}
    .stApp p,.stApp li,[data-testid="stMarkdownContainer"] p{font-size:12.5px;line-height:1.45}
    [data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{font-size:11px!important;color:var(--sec)!important}
    h1,h2,h3,h4,h5{font-family:Arial,Helvetica,sans-serif!important;color:var(--pri)!important;letter-spacing:.05em}
    h2,h3{font-size:12.5px!important;font-weight:700!important;text-transform:uppercase;border-left:3px solid var(--act);
          padding:0 0 0 9px!important;margin:16px 0 8px!important}
    h4,h5{font-size:11.5px!important;font-weight:700!important;text-transform:uppercase;color:var(--sec)!important;margin:12px 0 6px!important}
    button[data-baseweb="tab"]{font-size:12px!important;font-weight:700!important;padding:6px 16px!important}
    [data-baseweb="tab-list"]{border-bottom:1px solid var(--bord)}
    .stButton>button,.stFormSubmitButton>button{font-size:11.5px!important;font-weight:700!important;border-radius:3px!important;
          padding:.3rem .95rem!important;min-height:0!important;background:var(--panel);border:1px solid var(--bord);color:var(--pri)}
    .stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primary"]{background:var(--act)!important;border-color:var(--act)!important;color:#fff!important}
    [data-testid="stAlert"]{padding:8px 12px!important;border-radius:3px!important}
    [data-testid="stAlert"] p{font-size:12px!important}
    [data-testid="stExpander"]{border:1px solid var(--bord)!important;background:var(--panel);border-radius:3px}
    [data-testid="stExpander"] summary,[data-testid="stExpander"] summary p{font-size:12px!important}
    [data-testid="stMetric"]{background:var(--panel);border:1px solid var(--bord);border-radius:3px;padding:6px 12px}
    [data-testid="stMetricLabel"]{font-size:10px!important;color:var(--hdr)!important}
    [data-testid="stMetricValue"]{font-family:var(--mono)!important;font-size:14px!important;white-space:normal!important;overflow:visible!important;text-overflow:clip!important}
    [data-baseweb="select"] *,[data-baseweb="input"] *{font-size:12px!important}
    [data-testid="stCheckbox"] p{font-size:12px!important}
    /* ── custom components ── */
    .tp-bar{display:flex;align-items:baseline;gap:12px;background:var(--bg);border-bottom:1px solid var(--bord);padding:4px 2px 10px;margin-bottom:6px}
    .tp-brand{font:700 14px Arial;color:var(--pri);letter-spacing:.04em}
    .tp-sub{font:11px Arial;color:var(--sec);letter-spacing:.08em}
    .tp-attr{font:10px Arial;color:var(--sec);margin-left:auto}
    .tp-strip{display:flex;flex-wrap:wrap;background:var(--panel);border:1px solid var(--bord);border-radius:3px;margin:6px 0 10px}
    .tp-cell{padding:7px 16px;border-right:1px solid var(--bord)}
    .tp-cell:last-child{border-right:none}
    .tp-lbl{font:700 9px %MONO%;color:var(--hdr);letter-spacing:.09em;text-transform:uppercase}
    .tp-val{font:700 14px %MONO%;margin-top:3px;white-space:nowrap}
    .tp-msg{background:var(--panel);border:1px solid var(--bord);border-radius:3px;padding:14px;margin:6px 0 10px;
            text-align:center;font:12px Arial;color:var(--sec)}
    .tp-sec{display:flex;align-items:stretch;background:var(--panel);margin-top:8px;border:1px solid var(--bord);border-bottom:none}
    .tp-sec i{width:3px;display:block}
    .tp-sec b{font:700 11px Arial;color:var(--pri);padding:8px 12px;letter-spacing:.06em}
    .tp-sec span{margin-left:auto;padding:9px 12px;font:10px %MONO%;color:var(--hdr)}
    .tp-list{background:var(--panel);border:1px solid var(--bord);max-height:330px;overflow-y:auto;margin-bottom:10px}
    .tp-row{display:flex;font:12px %MONO%;padding:4px 10px;color:var(--pri)}
    .tp-row.tp-h{background:var(--bg);font-size:9px;color:var(--hdr);letter-spacing:.08em;padding:5px 10px;position:sticky;top:0}
    .tp-row span{flex:0.8 1 0;text-align:right}
    .tp-row span:first-child{flex:1.7 1 0;text-align:left}
    .tp-empty{padding:14px;text-align:center;font:11px Arial;color:var(--sec)}
    .tp-panel{background:var(--panel);border:1px solid var(--bord);padding:2px 0 6px;margin-bottom:10px}
    .tp-mrow{display:flex;align-items:baseline;font:700 11px %MONO%;padding:2px 14px}
    .tp-mrow .n{width:42px;color:var(--sec)}
    .tp-mrow .f{width:92px}
    .tp-mrow .d{font-weight:400;font-size:10px;color:var(--hdr)}
    .tp-mdiv{height:1px;background:var(--bord);margin:4px 14px}
    .tp-chart-hdr{display:flex;align-items:baseline;gap:14px;background:var(--panel);border:1px solid var(--bord);padding:9px 14px;margin-top:4px}
    .tp-chart-title{font:700 14px Arial;color:var(--pri)}
    .tp-badge{font:10px %MONO%;color:var(--sec)}
    .tp-tblwrap{overflow-x:auto;border:1px solid var(--bord);background:var(--panel);margin:4px 0 10px}
    table.tp-tbl{border-collapse:collapse;width:100%;font-size:12px}
    .tp-tbl th{font:700 9px %MONO%;color:var(--hdr);letter-spacing:.08em;text-transform:uppercase;background:var(--bg);text-align:left;padding:6px 10px;white-space:nowrap}
    .tp-tbl td{padding:5px 10px;border-top:1px solid var(--bord);color:var(--pri);white-space:nowrap}
    .tp-tbl td.n{text-align:right;font-family:%MONO%}
    .tp-tbl th.n{text-align:right}
    </style>"""
    for k, v in {"%BG%": BG_DEEP, "%PANEL%": BG_PANEL, "%BORDER%": BORDER, "%PRI%": TEXT_PRI, "%SEC%": TEXT_SEC,
                 "%HDR%": TEXT_HDR, "%BUY%": ACCENT_BUY, "%SEL%": ACCENT_SEL, "%ACT%": ACCENT_ACT, "%GOLD%": GOLD,
                 "%MONO%": _MONO}.items():
        css = css.replace(k, v)
    st.markdown(css, unsafe_allow_html=True)


def _render_header():
    st.markdown('<div class="tp-bar"><span class="tp-brand">NSE PRECISION AI</span>'
                '<span class="tp-sub">MASTER SCANNER</span>'
                '<span class="tp-attr">Designed &amp; Conceived by TPS</span></div>', unsafe_allow_html=True)


def _chip_strip(items):
    """items: [(label, value, colour-or-None)] → one compact strip, never truncated."""
    cells = "".join(f'<div class="tp-cell"><div class="tp-lbl">{_esc(l)}</div>'
                    f'<div class="tp-val" style="color:{c or TEXT_PRI}">{_esc(v)}</div></div>' for l, v, c in items)
    st.markdown(f'<div class="tp-strip">{cells}</div>', unsafe_allow_html=True)


def _table(data, **_ignored):
    """Compact HTML table in the app palette (drop-in for st.dataframe)."""
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    if df.empty:
        st.markdown('<div class="tp-msg">No data.</div>', unsafe_allow_html=True)
        return
    num_cols = []
    for c in df.columns:
        vals = [str(v) for v in df[c].tolist() if v is not None and str(v) != "nan"]
        num_cols.append(bool(vals) and all(_NUMLIKE.match(v.strip()) for v in vals))
    head = "".join(f'<th class="{"n" if n else ""}">{_esc(c)}</th>' for c, n in zip(df.columns, num_cols))
    body = []
    for _, row in df.iterrows():
        tds = []
        for v, n in zip(row.tolist(), num_cols):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                v = "—"
            elif isinstance(v, float):
                v = f"{v:.4g}"
            tds.append(f'<td class="{"n" if n else ""}">{_esc(v)}</td>')
        body.append("<tr>" + "".join(tds) + "</tr>")
    st.markdown(f'<div class="tp-tblwrap"><table class="tp-tbl"><thead><tr>{head}</tr></thead>'
                f'<tbody>{"".join(body)}</tbody></table></div>', unsafe_allow_html=True)


def _render_results_table(rows, buy=True, note=None):
    accent = ACCENT_BUY if buy else ACCENT_SEL
    title = "BULLISH PICKS" if buy else "BEARISH PICKS"
    top_bg, top_fg = ("#0d2116", ACCENT_BUY) if buy else ("#200d0d", ACCENT_SEL)
    st.markdown(f'<div class="tp-sec"><i style="background:{accent}"></i><b>{title}</b><span>{(_esc(note) + " · ") if note else ""}{len(rows)}</span></div>',
                unsafe_allow_html=True)
    if not rows:
        st.markdown('<div class="tp-list"><div class="tp-empty">No candidates in this section for the current scan.</div></div>',
                    unsafe_allow_html=True)
        return
    out = ['<div class="tp-list"><div class="tp-row tp-h"><span>TICKER</span><span>SCORE</span><span>KNN</span><span>RF</span><span>LR</span></div>']
    for i, x in enumerate(sorted(rows, key=lambda d: d.get("tot", 0), reverse=True)):
        if i == 0:   style = f"background:{top_bg};color:{top_fg}"
        elif i < 3:  style = "background:#1a1f2e"
        else:        style = ""
        out.append(f'<div class="tp-row" style="{style}"><span>{_esc(x["t"])}</span><span>{x.get("tot",0):.1f}</span>'
                   f'<span>{x.get("k",0):.0f}</span><span>{x.get("rf",0):.0f}</span><span>{x.get("lr",0):.0f}</span></div>')
    out.append("</div>")
    st.markdown("".join(out), unsafe_allow_html=True)


def _model_stats_html(stats, sections):
    out = ['<div class="tp-panel">']
    for si, (section, title, accent, default) in enumerate(sections):
        if si:
            out.append('<div class="tp-mdiv"></div>')
        out.append(f'<div class="tp-sec" style="border:none;margin:0"><i style="background:{accent}"></i><b>{title}</b></div>')
        for key, name in (("knn", "KNN"), ("rf", "RF"), ("lr", "LR")):
            s = stats.get(section, {}).get(key)
            if not s or (s["tp"] + s["fp"] + s["tn"] + s["fn"]) == 0:
                f1, color, detail = "F1: —", TEXT_SEC, default
            else:
                trend = s.get("trend")
                color = ACCENT_BUY if trend == "up" else (ACCENT_SEL if trend == "down" else TEXT_PRI)
                f1 = f"F1: {(s.get('last_f1') or 0.0):.2f}"
                detail = f"TP{s['tp']} FP{s['fp']} TN{s['tn']} FN{s['fn']}"
            out.append(f'<div class="tp-mrow"><span class="n">{name}</span><span class="f" style="color:{color}">{f1}</span>'
                       f'<span class="d">{_esc(detail)}</span></div>')
    out.append("</div>")
    return "".join(out)


def _show_model_stats(scanner):
    st.markdown(_model_stats_html(scanner._load_model_stats(), [
        ("history", "1-YEAR HISTORY (batch, on bootstrap)", GOLD, "not enough data yet"),
        ("live", "LIVE SIGNALS (incremental, real-time)", ACCENT_ACT, "not enough real data yet")]),
        unsafe_allow_html=True)


def _chart_header(title):
    st.markdown(f'<div class="tp-chart-hdr"><span class="tp-chart-title">{_esc(title)}</span>'
                f'<span class="tp-badge">1D  ·  NSE  ·  EMA 50/100</span></div>', unsafe_allow_html=True)


def _pd_date(s):
    try:
        return pd.to_datetime(s).date()
    except Exception:
        return None


def _show_fno(data):
    """Same chip strip as the desktop F&O panel: CONTRACT · DELTA · EXPIRY · 1 LOT COST · OI SIGNAL · PCR · AS OF (EOD)."""
    status = data.get("status")
    reason = data.get("reason")
    if status != "ok":
        if data.get("message"):            msg = data["message"]
        elif status == "not_fno":          msg = "Not an F&O-eligible stock"
        elif reason == "no_itm_band_match": msg = "No moderately-ITM strike (|Delta| 0.60–0.80) in the nearest monthly expiry"
        elif reason == "no_bhavcopy":      msg = "NSE F&O bhavcopy could not be downloaded — see Activity log (retries in ~10 min)"
        elif reason == "layout":           msg = "Bhavcopy column layout not recognised — see Activity log"
        elif reason == "error":            msg = "F&O lookup raised an error — see Activity log"
        elif status == "idle":             msg = "Select a candidate to see its option-chain read"
        else:                              msg = "F&O data unavailable right now"
        st.markdown(f'<div class="tp-msg">{_esc(msg)}</div>', unsafe_allow_html=True)
        return
    is_ce = data.get("type") == "CE"
    head_c = ACCENT_BUY if is_ce else ACCENT_SEL
    exp = _pd_date(data.get("expiry"))
    exp_s = exp.strftime("%d %b").upper() if exp else str(data.get("expiry"))
    sig = data.get("oi_signal", "—")
    sig_c = ACCENT_BUY if sig in ("Long Buildup", "Short Covering") else ACCENT_SEL
    pcr = data.get("pcr")
    if pcr is not None:
        tag = "PUT-HEAVY" if pcr > 1.2 else ("CALL-HEAVY" if pcr < 0.8 else "BALANCED")
        pcr_s, pcr_c = f"{pcr:.2f}  {tag}", (GOLD if tag != "BALANCED" else TEXT_PRI)
    else:
        pcr_s, pcr_c = "—", TEXT_SEC
    asof = _pd_date(data.get("as_of")) if data.get("as_of") else None
    _chip_strip([
        ("Contract", f"{data['strike']:,.0f} {data['type']}", head_c),
        ("Delta", f"{data['delta']:+.2f}", None),
        ("Expiry", exp_s, None),
        ("1 lot cost", f"₹{data['cost']:,.0f}" if data.get("cost") else "lot n/a", None if data.get("cost") else TEXT_SEC),
        ("OI signal", sig.upper(), sig_c),
        ("PCR", pcr_s, pcr_c),
        ("As of (EOD)", asof.strftime("%d %b").upper() if asof else "—", GOLD if asof else TEXT_SEC)])


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — FIVE-YEAR HISTORY + GATE  (FIXED SECTION)
# ══════════════════════════════════════════════════════════════════════════════
# Root cause of the "keeps downloading forever" problem:
#   * A symbol was only "valid" if its CSV had >= 200 rows AND a candle within
#     15 days. Newly listed stocks (e.g. recent IPOs in the list), renamed or
#     delisted tickers, or halted stocks can NEVER satisfy that, so they were
#     counted as "missing" on every run, the download button stayed enabled,
#     and each click re-downloaded them (then st.rerun() wiped the result).
#   * Nothing remembered that a symbol had already been tried.
# Fix: every attempt is recorded; each symbol ends in exactly one of
#   ok / short (usable) · skipped (tried, can't be used) · pending (never tried).
# Only "pending" blocks anything — and it never blocks gate tuning.

def _load_historical_metadata():
    try:
        if HISTORICAL_META_PATH.exists():
            meta = json.loads(HISTORICAL_META_PATH.read_text())
            meta.setdefault("symbols", {})
            meta.setdefault("attempts", {})
            meta.setdefault("period", "5y")
            return meta
    except Exception:
        pass
    return {"last_download": None, "symbols": {}, "attempts": {}, "period": "5y"}


def _save_historical_metadata(meta):
    try:
        HISTORICAL_META_PATH.write_text(json.dumps(meta, indent=2))
    except Exception:
        pass


def _inspect_historical_file(path):
    """Returns (status, rows, last_date) for one cached CSV.
    status: ok | short | too_short | stale | corrupt"""
    try:
        frame = pd.read_csv(path)
        frame.columns = [str(c).strip().title() for c in frame.columns]
        required = {"Open", "High", "Low", "Close", "Volume"}
        if not required.issubset(set(frame.columns)):
            return "corrupt", 0, None
        date_col = "Date" if "Date" in frame.columns else frame.columns[0]
        dates = pd.to_datetime(frame[date_col], errors="coerce").dropna()
        if dates.empty:
            return "corrupt", 0, None
        rows = int(len(frame))
        last = dates.max().date()
        # Age is deliberately NOT a reason to reject a stored file: stored history is reused
        # as it is and only replaced when the person presses the refresh button.
        if rows >= HIST_MIN_ROWS_FULL:
            return "ok", rows, last
        if rows >= HIST_MIN_ROWS_USABLE:
            return "short", rows, last
        return "too_short", rows, last
    except Exception:
        return "corrupt", 0, None


def _is_valid_historical_cache(path):
    """Kept for compatibility: usable = full OR short-but-usable history."""
    return _inspect_historical_file(path)[0] in ("ok", "short")


def _attempt_is_recent(att):
    try:
        at = datetime.fromisoformat(att.get("at"))
        now = datetime.now(at.tzinfo) if at.tzinfo else datetime.now()
        return (now - at) < timedelta(hours=HIST_RETRY_HOURS)
    except Exception:
        return False


_SKIP_REASONS = {
    "empty": "No data returned by Yahoo (ticker renamed, delisted or not yet listed)",
    "error": "Download error (network / Yahoo rate limit)",
    "too_short": f"Fewer than {HIST_MIN_ROWS_USABLE} daily candles (too recently listed)",
    "stale": f"Last candle older than {HIST_STALE_DAYS} days (halted / delisted / renamed)",
    "corrupt": "Cached file unreadable or missing OHLCV columns",
}


def _classify_symbol(symbol, meta):
    path = HISTORICAL_DATA_DIR / f"{symbol}.csv"
    file_status, rows, last = (None, 0, None)
    if path.exists():
        file_status, rows, last = _inspect_historical_file(path)
        if file_status in ("ok", "short"):
            return {"symbol": symbol, "state": file_status, "rows": rows,
                    "last_date": last.isoformat() if last else None, "reason": ""}
    att = meta.get("attempts", {}).get(symbol)
    if att and _attempt_is_recent(att):
        code = file_status or att.get("result", "error")
        if code in ("ok", "short"):          # attempt said OK but file now bad
            code = "corrupt"
        return {"symbol": symbol, "state": "skipped", "rows": rows or att.get("rows", 0),
                "last_date": last.isoformat() if last else None,
                "reason": _SKIP_REASONS.get(code, code), "code": code}
    return {"symbol": symbol, "state": "pending", "rows": rows,
            "last_date": last.isoformat() if last else None, "reason": ""}


def _historical_cache_summary():
    """Returns (meta, rows) where rows has one classified dict per ticker."""
    meta = _load_historical_metadata()
    return meta, [_classify_symbol(s, meta) for s in TICKER_LIST]


def _download_index_history():
    """Nifty 50 (5 years) — needed for the market-context features. Stored next to the stock files."""
    try:
        d = yf.download("^NSEI", period="5y", interval="1d", progress=False, auto_adjust=False, threads=False)
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d[["Open", "High", "Low", "Close"]].astype(float).dropna()
        d.index = pd.to_datetime(d.index).tz_localize(None)
        if len(d) < 300:
            return False
        d.to_csv(INDEX_PATH, index_label="Date")
        return True
    except Exception:
        return False


def _download_five_year_history(symbols, progress_callback=None, full_refresh=False):
    """Download five-year daily OHLCV for the given symbols only. A stored file is only
    overwritten when the new download is valid, so a failed refresh never destroys good data.
    Every attempt — success or failure — is recorded so a bad symbol is never
    retried automatically inside HIST_RETRY_HOURS. Metadata is flushed every
    20 symbols so an interrupted run does not lose progress."""
    meta = _load_historical_metadata()
    symbol_meta = meta.setdefault("symbols", {})
    attempts = meta.setdefault("attempts", {})
    out = {"downloaded": [], "short": [], "skipped": []}
    total = len(symbols)
    required = ["Open", "High", "Low", "Close", "Volume"]
    try:
        for i, symbol in enumerate(symbols, start=1):
            result, rows = "error", 0
            frame = None
            for attempt in range(2):                       # one quick retry on network errors
                try:
                    yf_symbol = TICKER_MAP.get(symbol, f"{symbol}.NS")
                    frame = yf.download(yf_symbol, period="5y", interval="1d",
                                        progress=False, auto_adjust=False, threads=False)
                    break
                except Exception:
                    frame = None
                    time.sleep(1.0)
            try:
                if frame is not None:
                    if isinstance(frame.columns, pd.MultiIndex):
                        frame.columns = frame.columns.get_level_values(0)
                    if frame.empty or not all(c in frame.columns for c in required):
                        result = "empty"
                    else:
                        frame = frame[required].dropna(subset=["Open", "High", "Low", "Close"])
                        frame.index = pd.to_datetime(frame.index).tz_localize(None)
                        rows = int(len(frame))
                        if rows < HIST_MIN_ROWS_USABLE:
                            result = "too_short"
                        else:
                            frame.to_csv(HISTORICAL_DATA_DIR / f"{symbol}.csv", index_label="Date")
                            last_date = frame.index.max().date()
                            if rows >= HIST_MIN_ROWS_FULL:
                                result = "ok"
                            else:
                                result = "short"
                            symbol_meta[symbol] = {
                                "downloaded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                                "first_date": frame.index.min().date().isoformat(),
                                "last_date": last_date.isoformat(),
                                "rows": rows,
                            }
            except Exception:
                result = "error"

            attempts[symbol] = {"at": datetime.now().astimezone().isoformat(timespec="seconds"),
                                "result": result, "rows": rows}
            if result == "ok":
                out["downloaded"].append(symbol)
            elif result == "short":
                out["short"].append(symbol)
            else:
                out["skipped"].append((symbol, _SKIP_REASONS.get(result, result)))

            if i % 20 == 0:
                _save_historical_metadata(meta)
            if progress_callback:
                progress_callback(i / max(total, 1), symbol)
            time.sleep(0.15)
        if full_refresh or not INDEX_PATH.exists():
            out["index_ok"] = _download_index_history()
    finally:
        meta["last_download"] = datetime.now().astimezone().isoformat(timespec="seconds")
        if full_refresh:
            meta["last_full_refresh"] = meta["last_download"]
        meta["period"] = "5y"
        meta["skipped_symbols"] = [s for s, _ in out["skipped"]]
        _save_historical_metadata(meta)
    return out


# ── fast evaluator for the ORIGINAL gate (verified identical to the scanner's gate logic) ──

def _load_hist_frame(symbol):
    frame = pd.read_csv(HISTORICAL_DATA_DIR / f"{symbol}.csv")
    frame.columns = [str(c).strip().title() for c in frame.columns]
    date_col = "Date" if "Date" in frame.columns else frame.columns[0]
    frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
    frame = frame.dropna(subset=[date_col]).set_index(date_col).sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    if "Volume" not in frame.columns:
        frame["Volume"] = 0.0
    frame["Volume"] = frame["Volume"].fillna(0.0)
    frame = frame[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    return frame.dropna(subset=["Open", "High", "Low", "Close"])


def _gate_bar_state(df, freq):
    """Per-day weekly ('W') or monthly ('M') bar state, including the
    still-forming current bar, for the Heikin-Ashi EMA5 gate."""
    per = df.index.to_period("W-FRI") if freq == "W" else df.index.to_period("M")
    k, _ = pd.factorize(per)
    g = df.groupby(k)
    bo = g["Open"].first().values; bh = g["High"].max().values
    bl = g["Low"].min().values;    bc = g["Close"].last().values
    nb = len(bo)
    ha_c = (bo + bh + bl + bc) / 4.0
    ha_o = np.empty(nb); ha_o[0] = (bo[0] + bc[0]) / 2.0
    for j in range(1, nb):
        ha_o[j] = (ha_o[j - 1] + ha_c[j - 1]) / 2.0
    a = 2.0 / (5 + 1)
    e_o = np.empty(nb); e_c = np.empty(nb); e_o[0] = ha_o[0]; e_c[0] = ha_c[0]
    for j in range(1, nb):
        e_o[j] = a * ha_o[j] + (1 - a) * e_o[j - 1]
        e_c[j] = a * ha_c[j] + (1 - a) * e_c[j - 1]
    o_d = g["Open"].transform("first").values
    h_d = g["High"].cummax().values
    l_d = g["Low"].cummin().values
    c_d = df["Close"].values
    hac_d = (o_d + h_d + l_d + c_d) / 4.0
    prev = np.maximum(k - 1, 0)
    eo_d = a * ha_o[k] + (1 - a) * e_o[prev]
    ec_d = a * hac_d + (1 - a) * e_c[prev]
    k3 = np.maximum(k - 3, 0)                       # iloc[-4] in the live gate
    return {"o": o_d, "c": c_d, "eo": eo_d, "ec": ec_d,
            "prior_o_gt_c": e_o[k3] > e_c[k3], "prior_o_lt_c": e_o[k3] < e_c[k3],
            "valid": k >= 9}                        # live gate needs >= 10 bars


def _gate_condition_arrays(df):
    W = _gate_bar_state(df, "W"); M = _gate_bar_state(df, "M")
    close = df["Close"].values
    buy = {"c1": W["c"] > W["o"], "c2": M["c"] > M["o"], "c3": W["eo"] < W["ec"], "c4": M["eo"] < M["ec"],
           "c5": W["prior_o_gt_c"], "c6": M["prior_o_gt_c"], "c7": close > W["ec"], "c8": close > M["ec"]}
    sell = {"c1": W["c"] < W["o"], "c2": M["c"] < M["o"], "c3": W["eo"] > W["ec"], "c4": M["eo"] > M["ec"],
            "c5": W["prior_o_lt_c"], "c6": M["prior_o_lt_c"], "c7": close < W["ec"], "c8": close < M["ec"]}
    return buy, sell, (W["valid"] & M["valid"])



# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE ENGINE v2 — vectorised, identical in training and in the live scan
# ══════════════════════════════════════════════════════════════════════════════
# 56 numeric features per stock-day, all computable from data up to that day's close:
#   18 base momentum features · 23 SMC / pre-breakout pattern features · 15 MARKET-CONTEXT features
# (index trend and volatility, market breadth, the stock's strength relative to the index and to its sector).
# Every moving average uses a trailing 250-row window (see _ema_fir), so a value computed
# on five years of stored history equals the value computed on the live scan's one-year download.
SWING_N = 3
EMA_WINDOW = 250
PANEL_WARMUP = 230          # rows needed before a day can be a training example / replay trigger

SECTOR_MAP = {}
for _sec, _names in {
    "BANKS": "AUBANK RBLBANK PNB UNIONBANK BANDHANBNK ICICIBANK IDFCFIRSTB SBIN INDIANB AXISBANK CANBK FEDERALBNK INDUSINDBK BANKINDIA YESBANK BANKBARODA KOTAKBANK HDFCBANK",
    "FIN": "HDFCLIFE KFINTECH IEX MOTILALOFS PNBHOUSING ICICIGI SBICARD HDFCAMC BSE MUTHOOTFIN NAM-INDIA JIOFIN LICI CAMS BAJAJFINSV 360ONE ABCAPITAL SAMMAANCAP SHRIRAMFIN ICICIPRULI RECLTD LTF IRFC CHOLAFIN MFSL IREDA BAJFINANCE BAJAJHLDNG NUVAMA ANGELONE CDSL MCX LICHSGFIN PFC SBILIFE MANAPPURAM",
    "IT": "TCS INFY COFORGE PERSISTENT WIPRO TECHM TATAELXSI KPITTECH LTM MPHASIS OFSS HCLTECH",
    "PHARMA": "ZYDUSLIFE DIVISLAB MANKIND TORNTPHARM GLENMARK ALKEM AUROPHARMA SUNPHARMA CIPLA LAURUSLABS LUPIN DRREDDY BIOCON FORTIS APOLLOHOSP MAXHEALTH",
    "AUTO": "HYUNDAI TVSMOTOR SONACOMS UNOMINDA MARUTI TIINDIA ASHOKLEY BOSCHLTD MOTHERSON HEROMOTOCO BHARATFORG M-M TMPV EXIDEIND FORCEMOT BAJAJ-AUTO EICHERMOT",
    "METALS": "TATASTEEL NMDC SAIL NATIONALUM VEDL HINDALCO APLAPOLLO COALINDIA HINDZINC JINDALSTEL JSWSTEEL",
    "OILGAS": "ONGC PETRONET RELIANCE BPCL IOC HINDPETRO GAIL OIL",
    "POWER": "NHPC JSWENERGY TATAPOWER ADANIENSOL ADANIPOWER ADANIGREEN NTPC POWERGRID WAAREEENER INOXWIND PREMIERENE SUZLON",
    "CAPGOODS": "SOLARINDS ABB BDL LT NBCC BEL POWERINDIA CUMMINSIND MAZDOCK BHEL CGPOWER KEI RVNL COCHINSHIP HAL HAVELLS POLYCAB KAYNES SIEMENS",
    "FMCG": "BRITANNIA PATANJALI COLPAL UNITDSPR ITC MARICO NESTLEIND DABUR VBL HINDUNILVR TATACONSUM GODFRYPHLP GODREJCP",
    "CONSUMER": "SWIGGY TITAN ASIANPAINT PAGEIND NAUKRI PAYTM AMBER DMART DIXON KALYANKJIL ETERNAL TRENT JUBLFOOD VOLTAS VMM NYKAA CROMPTON BLUESTARCO INDHOTEL POLICYBZR PGEL",
    "REALTY": "OBEROIRLTY LODHA GODREJPROP PRESTIGE DLF PHOENIXLTD",
    "CHEMICALS": "PIDILITIND SUPREMEIND UPL ASTRAL PIIND SRF",
    "CEMENT": "GRASIM DALBHARAT AMBUJACEM SHREECEM ULTRACEMCO",
    "TELECOM": "INDUSTOWER IDEA BHARTIARTL",
    "INFRA": "DELHIVERY ADANIENT ADANIPORTS CONCOR GMRAIRPORT INDIGO",
}.items():
    for _n in _names.split():
        SECTOR_MAP[_n] = _sec

BASE_KEYS = ["ret5", "ret10", "ret20", "vol_chg5", "vol_chg20", "atr_pct", "ext_ema20_atr", "trend_r2", "trend_slope_norm",
             "er_recent", "eff_delta", "rsi14", "range_pct", "gap_pct", "ma_pos_50", "ma_pos_100", "ma_struct", "close_pos"]
BASE_FEATURE_COUNT = len(BASE_KEYS)
EXTRA_FEATURE_NAMES = [
    "smc_struct", "smc_dist_sh", "smc_dist_sl", "smc_bos", "smc_choch", "smc_fvg_up", "smc_fvg_dn",
    "smc_ob_up", "smc_ob_dn", "smc_sweep", "smc_pd",
    "pat_atr_ratio", "pat_bbw_pct", "pat_nr", "pat_vol_dry", "pat_base_tight", "pat_hi_slope",
    "pat_lo_slope", "pat_converge", "pat_dist_res", "pat_dist_sup", "pat_close_loc5", "pat_close_tight"]
CTX_KEYS = ["idx_ret5", "idx_ret20", "idx_px_ema50", "idx_ema50_200", "idx_atr_pct", "idx_vol_ratio", "idx_dd",
            "brd_50", "brd_200", "brd_adv5", "mkt_ret20", "rs_20", "rs_60", "sec_rel20", "sec_brd50"]
FEATURE_KEYS = BASE_KEYS + EXTRA_FEATURE_NAMES + CTX_KEYS
N_FEATURES = len(FEATURE_KEYS)
GATE_FLAG_COL = N_FEATURES                      # extra column used only when learning from all days

FEATURE_LABELS = {
    "ret5": "return 5d", "ret10": "return 10d", "ret20": "return 20d", "vol_chg5": "volume vs 5d avg", "vol_chg20": "volume vs 20d avg",
    "atr_pct": "ATR %", "ext_ema20_atr": "stretch from EMA20 (ATR)", "trend_r2": "trend R² (20d)", "trend_slope_norm": "trend slope (20d)",
    "er_recent": "efficiency ratio (30d)", "eff_delta": "efficiency change", "rsi14": "RSI 14", "range_pct": "day range %", "gap_pct": "gap %",
    "ma_pos_50": "price vs EMA50", "ma_pos_100": "price vs EMA100", "ma_struct": "EMA50 vs EMA200", "close_pos": "close position in range",
    "smc_struct": "SMC structure (+1 HH/HL, −1 LH/LL)", "smc_dist_sh": "distance below last swing high (ATR)",
    "smc_dist_sl": "distance above last swing low (ATR)", "smc_bos": "SMC break of structure (10d)", "smc_choch": "SMC change of character (10d)",
    "smc_fvg_up": "unfilled bullish fair-value gap", "smc_fvg_dn": "unfilled bearish fair-value gap", "smc_ob_up": "bullish order block held",
    "smc_ob_dn": "bearish order block held", "smc_sweep": "liquidity sweep (3d)", "smc_pd": "premium/discount (50d range)",
    "pat_atr_ratio": "volatility squeeze (ATR14/ATR50)", "pat_bbw_pct": "Bollinger width percentile (100d)", "pat_nr": "narrow-range rank (7d)",
    "pat_vol_dry": "volume dry-up (10d/50d)", "pat_base_tight": "15-day base tightness", "pat_hi_slope": "highs slope (15d)",
    "pat_lo_slope": "lows slope (15d)", "pat_converge": "highs/lows convergence", "pat_dist_res": "distance to 20d resistance (ATR)",
    "pat_dist_sup": "distance to 20d support (ATR)", "pat_close_loc5": "avg close location (5d)", "pat_close_tight": "close clustering (5d)",
    "idx_ret5": "Nifty return 5d", "idx_ret20": "Nifty return 20d", "idx_px_ema50": "Nifty vs its EMA50", "idx_ema50_200": "Nifty EMA50 vs EMA200",
    "idx_atr_pct": "Nifty volatility (ATR %)", "idx_vol_ratio": "Nifty volatility expansion (ATR14/50)", "idx_dd": "Nifty drawdown from 1y high",
    "brd_50": "breadth: % stocks above 50-day avg", "brd_200": "breadth: % stocks above 200-day avg", "brd_adv5": "breadth: % stocks up over 5d",
    "mkt_ret20": "average stock return 20d", "rs_20": "relative strength vs Nifty 20d", "rs_60": "relative strength vs Nifty 60d",
    "sec_rel20": "sector (peers) return vs market 20d", "sec_brd50": "sector breadth above 50-day avg", "gate_flag": "gate fired today"}
FEATURE_GROUP = {**{k: "Base momentum" for k in BASE_KEYS}, **{k: "SMC / pattern" for k in EXTRA_FEATURE_NAMES},
                 **{k: "Market context" for k in CTX_KEYS}, "gate_flag": "Gate"}


def _ema_fir(x, span, window=EMA_WINDOW):
    """EMA (adjust=True) over a trailing `window`-row window at every bar. Computing it this way on 5 years
    of data gives exactly what pandas ewm gives on a 250-row download, so training and live agree."""
    x = np.asarray(x, float)
    alpha = 2.0 / (span + 1.0)
    w = (1.0 - alpha) ** np.arange(window)
    num = np.convolve(np.nan_to_num(x), w, mode="full")[:len(x)]
    den = np.cumsum(w)[np.minimum(np.arange(len(x)), window - 1)]
    return num / den


def _base_feature_matrix(df):
    """The 18 base features for every row (vectorised). Same definitions as the original per-row function."""
    o = df["Open"].values.astype(float); h = df["High"].values.astype(float); l = df["Low"].values.astype(float)
    c = df["Close"].values.astype(float); v = df["Volume"].values.astype(float) if "Volume" in df.columns else np.zeros(len(df))
    N = len(c); S = pd.Series
    cp = np.r_[np.nan, c[:-1]]
    def shift(a, k): return np.r_[np.full(k, np.nan), a[:-k]] if k < len(a) else np.full(len(a), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ret5 = c / shift(c, 5) - 1; ret10 = c / shift(c, 10) - 1; ret20 = c / shift(c, 20) - 1
        vol5 = v / (S(v).rolling(5).mean().values + 1e-9) - 1; vol20 = v / (S(v).rolling(20).mean().values + 1e-9) - 1
        tr = np.maximum.reduce([h - l, np.abs(h - cp), np.abs(l - cp)]); tr[0] = h[0] - l[0]
        atr14 = S(tr).rolling(14).mean().values
        atr_pct = atr14 / (c + 1e-9)
        ema20 = _ema_fir(c, 20); ema50 = _ema_fir(c, 50); ema100 = _ema_fir(c, 100); ema200 = _ema_fir(c, 200)
        ext = (c - ema20) / (atr14 + 1e-9)
        W = 20
        x = np.arange(W) - (W - 1) / 2.0; sxx = float(np.sum(x ** 2))
        sxy = np.full(N, np.nan); sxy[W - 1:] = np.convolve(c, x[::-1], mode="valid")
        sy = S(c).rolling(W).sum().values; sy2 = S(c * c).rolling(W).sum().values
        syy = sy2 - sy ** 2 / W
        slope = sxy / sxx
        ss_res = syy - sxy ** 2 / sxx
        r2 = np.maximum(0.0, 1.0 - ss_res / (syy + 1e-9))
        slope_norm = slope / (c + 1e-9) * 100
        absd = np.abs(c - cp)
        path29 = S(absd).rolling(29).sum().values
        er = np.abs(c - shift(c, 29)) / (path29 + 1e-9)
        eff_delta = er - shift(er, 30)
        d = S(c).diff(); gain = d.clip(lower=0).rolling(14).mean(); loss = (-d.clip(upper=0)).rolling(14).mean()
        rsi = (100 - 100 / (1 + gain / (loss + 1e-9))).fillna(50.0).values
        range_pct = (h - l) / (c + 1e-9); gap_pct = (o - cp) / (cp + 1e-9)
        ma50 = c / (ema50 + 1e-9) - 1; ma100 = c / (ema100 + 1e-9) - 1; ma_struct = ema50 / (ema200 + 1e-9) - 1
        close_pos = (c - l) / ((h - l) + 1e-9)
    cols = [ret5, ret10, ret20, vol5, vol20, atr_pct, ext, r2, slope_norm, er, eff_delta, rsi, range_pct, gap_pct, ma50, ma100, ma_struct, close_pos]
    return pd.DataFrame(np.column_stack(cols), index=df.index, columns=BASE_KEYS)


def _recent_any(ev, window):
    return pd.Series(ev.astype(float)).rolling(window, min_periods=1).max().values > 0


def _roll_slope(y, w):
    """Least-squares slope of the last w values at every bar (vectorised)."""
    x = np.arange(w) - (w - 1) / 2.0
    k = x[::-1] / np.sum(x ** 2)
    out = np.full(len(y), np.nan)
    if len(y) >= w:
        out[w - 1:] = np.convolve(y, k, mode="valid")
    return out


def _smc_pattern_matrix(df):
    """Dict name -> array (one value per bar) for every EXTRA feature."""
    o = df["Open"].values; h = df["High"].values; l = df["Low"].values; c = df["Close"].values
    v = df["Volume"].values.astype(float) if "Volume" in df.columns else np.zeros(len(df))
    N = len(df); n = SWING_N
    S = pd.Series
    hs, ls_ = S(h), S(l)

    # swing points, usable only n bars after they form
    ph = (hs == hs.rolling(2 * n + 1, center=True).max()).values
    pl = (ls_ == ls_.rolling(2 * n + 1, center=True).min()).values
    sh_conf = np.full(N, np.nan); sl_conf = np.full(N, np.nan)
    pj = np.where(ph)[0]; pj = pj[pj + n < N]; sh_conf[pj + n] = h[pj]
    qj = np.where(pl)[0]; qj = qj[qj + n < N]; sl_conf[qj + n] = l[qj]
    sh_s, sl_s = S(sh_conf), S(sl_conf)
    last_sh = sh_s.ffill().values; last_sl = sl_s.ffill().values
    prev_sh = sh_s.dropna().shift(1).reindex(sh_s.index).ffill().values
    prev_sl = sl_s.dropna().shift(1).reindex(sl_s.index).ffill().values

    c_prev = np.r_[np.nan, c[:-1]]
    tr = np.maximum.reduce([h - l, np.abs(h - c_prev), np.abs(l - c_prev)])
    tr[0] = h[0] - l[0]
    atr14 = S(tr).rolling(14).mean().values
    atr50 = S(tr).rolling(50).mean().values
    atr_safe = np.where(atr14 > 0, atr14, np.nan)

    with np.errstate(invalid="ignore", divide="ignore"):
        struct_up = (last_sh > prev_sh) & (last_sl > prev_sl)
        struct_dn = (last_sh < prev_sh) & (last_sl < prev_sl)
        lsh_prev = np.r_[np.nan, last_sh[:-1]]; lsl_prev = np.r_[np.nan, last_sl[:-1]]
        bos_up = (c > lsh_prev) & (c_prev <= lsh_prev)
        bos_dn = (c < lsl_prev) & (c_prev >= lsl_prev)
        sd_prev = np.r_[False, struct_dn[:-1]]; su_prev = np.r_[False, struct_up[:-1]]
        choch_up = bos_up & sd_prev; choch_dn = bos_dn & su_prev
        hh = S(h).rolling(50).max().values; ll = S(l).rolling(50).min().values
        pos = (c - ll) / np.where((hh - ll) > 0, hh - ll, np.nan)
        pmin = S(l).shift(1).rolling(10).min().values; pmax = S(h).shift(1).rolling(10).max().values
        sweep_up = (l < pmin) & (c > pmin); sweep_dn = (h > pmax) & (c < pmax)

    fvg_b = np.zeros(N); fvg_s = np.zeros(N); ob_b = np.zeros(N); ob_s = np.zeros(N)
    gb, gs, obb, obs = [], [], [], []
    for t in range(N):
        if t >= 2:
            if l[t] > h[t - 2]: gb.append((t, h[t - 2]))
            if h[t] < l[t - 2]: gs.append((t, l[t - 2]))
        gb = [g for g in gb if t - g[0] <= 20 and c[t] >= g[1]]
        gs = [g for g in gs if t - g[0] <= 20 and c[t] <= g[1]]
        fvg_b[t] = 1.0 if gb else 0.0; fvg_s[t] = 1.0 if gs else 0.0
        if t >= 1 and atr14[t - 1] == atr14[t - 1]:
            a_ = atr14[t - 1]
            if c[t] > o[t] and (c[t] - o[t]) > 1.0 * a_:
                j = t - 1
                while j >= max(t - 3, 0) and not (c[j] < o[j]): j -= 1
                if j >= max(t - 3, 0) and c[j] < o[j]: obb.append((t, l[j], h[j]))
            if c[t] < o[t] and (o[t] - c[t]) > 1.0 * a_:
                j = t - 1
                while j >= max(t - 3, 0) and not (c[j] > o[j]): j -= 1
                if j >= max(t - 3, 0) and c[j] > o[j]: obs.append((t, l[j], h[j]))
        obb = [x for x in obb if t - x[0] <= 20 and c[t] >= x[1]]
        obs = [x for x in obs if t - x[0] <= 20 and c[t] <= x[2]]
        for (tf, lo_, hi_) in obb:
            if t > tf and l[max(t - 4, tf + 1):t + 1].min() <= hi_:
                ob_b[t] = 1.0; break
        for (tf, lo_, hi_) in obs:
            if t > tf and h[max(t - 4, tf + 1):t + 1].max() >= lo_:
                ob_s[t] = 1.0; break

    # pre-breakout / pre-breakdown pattern formation
    with np.errstate(invalid="ignore", divide="ignore"):
        ma20 = S(c).rolling(20).mean(); sd20 = S(c).rolling(20).std()
        bbw = (4 * sd20 / ma20)
        bbw_pct = bbw.rolling(100).apply(lambda w: (w <= w[-1]).mean(), raw=True).values
        rng_ = h - l
        nr = S(rng_).rolling(7).apply(lambda w: (w <= w[-1]).mean(), raw=True).values
        vol_dry = (S(v).rolling(10).mean() / S(v).rolling(50).mean()).replace([np.inf, -np.inf], np.nan).fillna(1.0).values
        base_tight = (S(h).rolling(15).max() - S(l).rolling(15).min()).values / c
        hi_slope = _roll_slope(h, 15) / atr_safe
        lo_slope = _roll_slope(l, 15) / atr_safe
        dist_res = (S(h).rolling(20).max().values - c) / atr_safe
        dist_sup = (c - S(l).rolling(20).min().values) / atr_safe
        loc = (c - l) / np.where(rng_ > 0, rng_, np.nan)
        close_loc5 = S(loc).rolling(5).mean().values
        close_tight = S(c).rolling(5).std().values / atr_safe
        atr_ratio = atr14 / np.where(atr50 > 0, atr50, np.nan)

    def clip(x, lo, hi): return np.clip(x, lo, hi)
    return {
        "smc_struct": struct_up.astype(float) - struct_dn.astype(float),
        "smc_dist_sh": clip((last_sh - c) / atr_safe, -10, 10), "smc_dist_sl": clip((c - last_sl) / atr_safe, -10, 10),
        "smc_bos": _recent_any(bos_up, 10).astype(float) - _recent_any(bos_dn, 10).astype(float),
        "smc_choch": _recent_any(choch_up, 10).astype(float) - _recent_any(choch_dn, 10).astype(float),
        "smc_fvg_up": fvg_b, "smc_fvg_dn": fvg_s, "smc_ob_up": ob_b, "smc_ob_dn": ob_s,
        "smc_sweep": _recent_any(sweep_up, 3).astype(float) - _recent_any(sweep_dn, 3).astype(float),
        "smc_pd": clip(np.nan_to_num(pos, nan=0.5), 0, 1),
        "pat_atr_ratio": clip(atr_ratio, 0, 3), "pat_bbw_pct": bbw_pct, "pat_nr": nr,
        "pat_vol_dry": clip(vol_dry, 0, 3), "pat_base_tight": clip(base_tight, 0, 1),
        "pat_hi_slope": clip(hi_slope, -3, 3), "pat_lo_slope": clip(lo_slope, -3, 3),
        "pat_converge": clip(lo_slope - hi_slope, -6, 6),
        "pat_dist_res": clip(dist_res, 0, 10), "pat_dist_sup": clip(dist_sup, 0, 10),
        "pat_close_loc5": clip(close_loc5, 0, 1), "pat_close_tight": clip(close_tight, 0, 5)}



INDEX_PATH = HISTORICAL_DATA_DIR / "_NIFTY50.csv"


def _load_index_ohlc():
    """Stored Nifty 50 history (Open/High/Low/Close) or None."""
    try:
        if not INDEX_PATH.exists():
            return None
        d = pd.read_csv(INDEX_PATH)
        d.columns = [str(c).strip().title() for c in d.columns]
        dc = "Date" if "Date" in d.columns else d.columns[0]
        d[dc] = pd.to_datetime(d[dc], errors="coerce")
        d = d.dropna(subset=[dc]).set_index(dc).sort_index()
        d = d[~d.index.duplicated(keep="last")]
        return d[["Open", "High", "Low", "Close"]].astype(float).dropna()
    except Exception:
        return None


class _MarketContext:
    """Per-day market-context features for every stock: index trend/volatility, breadth, relative strength vs the
    index and vs the stock's sector. Built from a (dates × stocks) table of closes plus the index; the very same class is
    used on five years of stored data (training) and on the live scan's one-year downloads."""

    def __init__(self, closes, idx, sector_map=None):
        sector_map = sector_map or SECTOR_MAP
        self.closes = closes
        ic = idx["Close"].reindex(closes.index) if idx is not None else pd.Series(np.nan, index=closes.index)
        if idx is not None:
            ih, il = idx["High"].reindex(closes.index), idx["Low"].reindex(closes.index)
            icv = ic.values
            tr = np.maximum.reduce([(ih - il).values, np.abs(ih.values - np.r_[np.nan, icv[:-1]]), np.abs(il.values - np.r_[np.nan, icv[:-1]])])
            atr14 = pd.Series(tr, index=ic.index).rolling(14).mean(); atr50 = pd.Series(tr, index=ic.index).rolling(50).mean()
            g = pd.DataFrame(index=closes.index)
            g["idx_ret5"] = ic.pct_change(5); g["idx_ret20"] = ic.pct_change(20)
            e50, e200 = _ema_fir(icv, 50), _ema_fir(icv, 200)
            g["idx_px_ema50"] = icv / e50 - 1; g["idx_ema50_200"] = e50 / e200 - 1
            g["idx_atr_pct"] = atr14 / ic; g["idx_vol_ratio"] = atr14 / atr50
            g["idx_dd"] = ic / ic.rolling(250, min_periods=1).max() - 1
            idx_ret60 = ic.pct_change(60)
        else:
            g = pd.DataFrame(np.nan, index=closes.index, columns=CTX_KEYS[:7]); idx_ret60 = pd.Series(np.nan, index=closes.index)
        ret5 = closes.pct_change(5); ret20 = closes.pct_change(20); ret60 = closes.pct_change(60)
        sma50, sma200 = closes.rolling(50).mean(), closes.rolling(200).mean()
        ab50 = (closes > sma50).astype(float).where(sma50.notna()); ab200 = (closes > sma200).astype(float).where(sma200.notna())
        g["brd_50"] = ab50.mean(axis=1); g["brd_200"] = ab200.mean(axis=1)
        g["brd_adv5"] = (ret5 > 0).astype(float).where(ret5.notna()).mean(axis=1)
        g["mkt_ret20"] = ret20.mean(axis=1)
        self.glob = g
        self.rs20 = ret20.sub(g["idx_ret20"], axis=0); self.rs60 = ret60.sub(idx_ret60, axis=0)
        self.sec_rel = pd.DataFrame(np.nan, index=closes.index, columns=closes.columns)
        self.sec_brd = pd.DataFrame(np.nan, index=closes.index, columns=closes.columns)
        groups = {}
        for s in closes.columns:
            groups.setdefault(sector_map.get(s, "OTHER"), []).append(s)
        for sec, members in groups.items():
            if len(members) < 4:
                continue
            r = ret20[members]; a = ab50[members]
            rs_sum, rn = r.fillna(0).sum(axis=1), r.notna().sum(axis=1)
            as_sum, an = a.fillna(0).sum(axis=1), a.notna().sum(axis=1)
            for s in members:
                self_r = r[s].fillna(0); self_n = r[s].notna().astype(int)
                den = (rn - self_n).where((rn - self_n) >= 3)
                self.sec_rel[s] = (rs_sum - self_r) / den - g["mkt_ret20"]
                self_a = a[s].fillna(0); self_an = a[s].notna().astype(int)
                den2 = (an - self_an).where((an - self_an) >= 3)
                self.sec_brd[s] = (as_sum - self_a) / den2

    def for_symbol(self, sym, index):
        """DataFrame (len(index) × 15) of context features for one stock, aligned to `index`."""
        out = self.glob.reindex(index).copy()
        for name, tab in (("rs_20", self.rs20), ("rs_60", self.rs60), ("sec_rel20", self.sec_rel), ("sec_brd50", self.sec_brd)):
            out[name] = tab[sym].reindex(index).values if sym in tab.columns else np.nan
        return out[CTX_KEYS]


def _feature_frame(df, ctx_df):
    """(rows × 56) feature table for one stock. `ctx_df` = _MarketContext.for_symbol(...)."""
    base = _base_feature_matrix(df)
    M = _smc_pattern_matrix(df)
    ex = pd.DataFrame({k: M[k] for k in EXTRA_FEATURE_NAMES}, index=df.index)
    ctx = ctx_df.reindex(df.index)
    return pd.concat([base, ex, ctx], axis=1)[FEATURE_KEYS]


def _feature_row(df, ctx_row):
    """The 56 features for the LAST bar of df (live scan), or None if any is unavailable."""
    base = _base_feature_matrix(df).iloc[-1].values
    M = _smc_pattern_matrix(df)
    ex = np.array([float(M[k][-1]) for k in EXTRA_FEATURE_NAMES])
    row = np.concatenate([base, ex, np.asarray(ctx_row, float)])
    return [float(x) for x in row] if np.all(np.isfinite(row)) else None


# ══════════════════════════════════════════════════════════════════════════════
#  RESEARCH ENGINE — panel, labels, walk-forward study, per-side models, untouched holdout
# ══════════════════════════════════════════════════════════════════════════════
# What a "label" is (what the AI is asked to predict for a gate candidate):
#   candle  — at least 75% of the next h daily candle bodies close in the trade's direction (h=4 → 3 of 4: the original rule)
#   return  — the h-day return in the trade's direction, after round-trip costs, is positive
#   barrier — price reaches +1 ATR in the trade's direction before −1 ATR, within h days
# Protocol (this is "item 7"):
#   • the newest 20% of dates is a HOLDOUT that no choice (features, label, horizon, settings) ever sees;
#   • everything else is DEVELOPMENT, evaluated by walk-forward: train on the past, test on the next chunk, roll forward;
#   • rows whose outcome window overlaps the test period are purged from training (no leakage);
#   • the holdout is scored exactly once, at the end, by models trained on development data only;
#   • the models that go live are then retrained on everything.
from numpy.lib.stride_tricks import sliding_window_view

HOLD_MAX = 10
LABEL_TYPES = ["candle", "return", "barrier"]
HORIZONS = [2, 3, 4, 5, 10]
LABEL_TEXT = {"candle": "≥75% of candles in direction", "return": "positive return after costs", "barrier": "+1 ATR before −1 ATR"}
SETTINGS_PATH = MODEL_DIR / "scorer_settings.json"
AI_MIN_TRAIN_ROWS, AI_MIN_HOLDOUT = 150, 60
PURGE_DAYS = 16          # calendar days: longest outcome window (10 trading days) plus margin
DEFAULT_COST_PCT = 0.15


def _cost_pct():
    try:
        return float(_read_json(SETTINGS_PATH, {}).get("cost_pct", DEFAULT_COST_PCT))
    except Exception:
        return DEFAULT_COST_PCT


def build_panel(progress_cb=None, stride=3):
    """Every stored stock-day (every `stride`-th day, plus every day the ORIGINAL gate fired) with its 56 features,
    the next 10 candles, and the gate flags."""
    _, rows = _historical_cache_summary()
    symbols = [r["symbol"] for r in rows if r["state"] in ("ok", "short")]
    idx = _load_index_ohlc()
    if idx is None:
        raise RuntimeError("Nifty 50 index history is missing — press 'Download pending symbols' in Tab 1 to fetch it.")
    frames = {}
    for s in symbols:
        try:
            d = _load_hist_frame(s)
            if len(d) >= 300:
                frames[s] = d
        except Exception:
            pass
    if len(frames) < 20:
        raise RuntimeError("Fewer than 20 stocks have enough stored history to train.")
    closes = pd.DataFrame({s: f["Close"] for s, f in frames.items()}).sort_index()
    ctx = _MarketContext(closes, idx)
    parts = {k: [] for k in ("F", "date", "sym", "pos", "entry", "atr", "gb", "gs", "fo", "fh", "fl", "fc")}
    names = list(frames)
    for n_done, sym in enumerate(names, 1):
        try:
            df = frames[sym]; n = len(df)
            F = _feature_frame(df, ctx.for_symbol(sym, df.index)).values
            buy_c, sell_c, valid = _gate_condition_arrays(df)
            pos = np.arange(n)
            okrow = (pos >= PANEL_WARMUP) & np.isfinite(F).all(axis=1)
            gb = valid & okrow; gs = valid & okrow
            for k in GATE_KEYS:
                gb &= buy_c[k]; gs &= sell_c[k]
            keep = okrow & ((pos % stride == 0) | gb | gs)
            ix = np.where(keep)[0]
            if len(ix) == 0:
                continue
            op, hi, lo, cl = (df[c].values.astype(float) for c in ("Open", "High", "Low", "Close"))
            cp = np.r_[np.nan, cl[:-1]]
            tr = np.maximum.reduce([hi - lo, np.abs(hi - cp), np.abs(lo - cp)]); tr[0] = hi[0] - lo[0]
            atr = pd.Series(tr).rolling(14).mean().values
            def fut(a):
                return sliding_window_view(np.concatenate([a, np.full(HOLD_MAX, np.nan)]), HOLD_MAX)[ix + 1]
            parts["F"].append(F[ix].astype(np.float32)); parts["date"].append(df.index.values[ix].astype("datetime64[D]").astype(np.int64))
            parts["sym"].append(np.full(len(ix), len(parts["sym"]), np.int32)); parts["pos"].append(ix)
            parts["entry"].append(cl[ix]); parts["atr"].append(atr[ix]); parts["gb"].append(gb[ix]); parts["gs"].append(gs[ix])
            parts["fo"].append(fut(op)); parts["fh"].append(fut(hi)); parts["fl"].append(fut(lo)); parts["fc"].append(fut(cl))
        except Exception:
            pass
        if progress_cb:
            progress_cb(n_done / len(names), sym)
    P = {k: np.concatenate(v) for k, v in parts.items() if v}
    if not P or len(P["date"]) < 1000:
        raise RuntimeError("Too little data to build a training panel.")
    P["names"] = names
    P["gate_any"] = P["gb"] | P["gs"]
    return P


def _labels(P, sgn, typ, h, cost):
    """(label 0/1 with NaN where the future is not yet known, net return % after costs) for every panel row."""
    fo, fh, fl, fc = (P[k][:, :h] for k in ("fo", "fh", "fl", "fc"))
    entry = P["entry"]
    valid = ~np.isnan(fc[:, h - 1])
    net = sgn * (fc[:, h - 1] / entry - 1.0) * 100.0 - cost
    if typ == "return":
        y = (net > 0).astype(float)
    elif typ == "candle":
        d = (fc > fo) if sgn > 0 else (fc < fo)
        y = (d.sum(axis=1) >= int(np.ceil(0.75 * h))).astype(float)
    else:
        atr = P["atr"]; y = np.zeros(len(entry)); done = np.zeros(len(entry), bool)
        for d_ in range(h):
            if sgn > 0:
                ht, hs = fh[:, d_] >= entry + atr, fl[:, d_] <= entry - atr
            else:
                ht, hs = fl[:, d_] <= entry - atr, fh[:, d_] >= entry + atr
            win = ht & ~hs & ~done; loss = hs & ~done
            y[win] = 1.0; done |= (win | loss)
    y = np.where(valid, y, np.nan); net = np.where(valid, net, np.nan)
    return y, net


def _robust_scaler(X):
    center = np.median(X, axis=0)
    q75, q25 = np.percentile(X, [75, 25], axis=0)
    scale = (q75 - q25) / 1.349
    sd = X.std(axis=0)
    return center, np.where(scale > 1e-9, scale, np.where(sd > 1e-9, sd, 1.0))


def _make_folds(P, n_chunks=5, hold_frac=0.20):
    d = P["date"]; ud = np.unique(d)
    hold_start = int(ud[int(len(ud) * (1 - hold_frac))])
    dev_dates = ud[ud < hold_start]
    chunks = np.array_split(dev_dates, n_chunks)
    folds = []
    for k in range(1, n_chunks):
        lo, hi = int(chunks[k][0]), int(chunks[k][-1])
        folds.append({"train": d < lo - PURGE_DAYS, "test": (d >= lo) & (d <= hi), "from": lo, "to": hi})
    hold = {"train": d < hold_start - PURGE_DAYS, "test": d >= hold_start, "from": hold_start, "to": int(ud[-1])}
    return folds, hold, hold_start


def _day_to_str(n):
    return (datetime(1970, 1, 1) + timedelta(days=int(n))).date().isoformat()


def _uplift(score, net, groups):
    """Top third (by score, within each fold) vs the rest: mean net return difference and its t-statistic."""
    top = np.zeros(len(score), bool)
    for g in np.unique(groups):
        m = groups == g
        top[m] = score[m] >= np.quantile(score[m], 2 / 3)
    a, b = net[top], net[~top]
    if len(a) < 20 or len(b) < 20:
        return None
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return {"n": int(len(score)), "top_net": float(a.mean()), "rest_net": float(b.mean()), "uplift": float(a.mean() - b.mean()),
            "t": float((a.mean() - b.mean()) / se) if se > 0 else 0.0}


def run_label_study(P, cost, progress_cb=None):
    """Development-only walk-forward study of every (side × training universe × label × horizon) with a plain
    logistic regression on all 56 features. Scores each by how much better the top third of OUT-OF-FOLD gate
    candidates earned (net of costs) than the rest."""
    folds, hold, hold_start = _make_folds(P)
    F = P["F"]; gate_flag = {"BUY": P["gb"], "SELL": P["gs"]}
    rows = []
    combos = [(s, u, t, h) for s in ("SELL", "BUY") for u in ("gate", "all") for t in LABEL_TYPES for h in HORIZONS]
    for ci, (side, uni, typ, h) in enumerate(combos):
        sgn = 1.0 if side == "BUY" else -1.0
        y, net = _labels(P, sgn, typ, h, cost)
        ok = ~np.isnan(y); gmask = gate_flag[side] & ok
        sc_all, net_all, grp = [], [], []
        for fi, f in enumerate(folds):
            tr = f["train"] & ok & (gmask if uni == "gate" else np.ones(len(y), bool))
            te = f["test"] & gmask
            if tr.sum() < AI_MIN_TRAIN_ROWS or te.sum() < 30 or len(np.unique(y[tr])) < 2:
                continue
            X = np.column_stack([F[tr], gate_flag[side][tr]]) if uni == "all" else F[tr]
            c_, s_ = _robust_scaler(X)
            lr = LogisticRegression(C=0.05, max_iter=200).fit(np.clip((X - c_) / s_, -5, 5), y[tr])
            Xt = np.column_stack([F[te], gate_flag[side][te]]) if uni == "all" else F[te]
            sc_all.append(lr.predict_proba(np.clip((Xt - c_) / s_, -5, 5))[:, 1]); net_all.append(net[te]); grp.append(np.full(te.sum(), fi))
        if sc_all:
            u = _uplift(np.concatenate(sc_all), np.concatenate(net_all), np.concatenate(grp))
            if u:
                rows.append({"side": side, "universe": uni, "label": typ, "h": h, **u})
        if progress_cb:
            progress_cb((ci + 1) / len(combos), f"label study {side} · {uni} · {typ} · {h}d")
    return pd.DataFrame(rows)


MAX_SELECTED = 15


def _select_features(Z, y, cols):
    """L1-regularised logistic regression on training rows only. The penalty is chosen by the 1-standard-error rule
    (the strongest penalty whose validation log-loss is statistically as good as the best), then at most MAX_SELECTED
    features survive. Fewer, stronger features are less likely to be noise."""
    n = len(y)
    if n > 8000:
        step = int(np.ceil(n / 8000)); Z, y = Z[::step], y[::step]; n = len(y)
    cuts = [int(n * 0.4), int(n * 0.6), int(n * 0.8)]
    grid = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3)
    stats = {}
    for C in grid:
        lls = []
        for k, c in enumerate(cuts):
            end = cuts[k + 1] if k + 1 < len(cuts) else n
            if len(np.unique(y[:c])) < 2 or end - c < 30:
                continue
            m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=200).fit(Z[:c][:, cols], y[:c])
            pv = np.clip(m.predict_proba(Z[c:end][:, cols])[:, 1], 1e-4, 1 - 1e-4)
            lls.append(-np.mean(y[c:end] * np.log(pv) + (1 - y[c:end]) * np.log(1 - pv)))
        if lls:
            stats[C] = (float(np.mean(lls)), float(np.std(lls) / np.sqrt(len(lls))) if len(lls) > 1 else 0.0)
    if stats:
        best_C = min(stats, key=lambda c: stats[c][0]); bm, bse = stats[best_C]
        chosen = min([c for c in stats if stats[c][0] <= bm + bse])
    else:
        chosen = 0.02
    for C in (chosen, chosen * 2, chosen * 5, 1.0):
        m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=200).fit(Z[:, cols], y)
        coef = np.abs(m.coef_[0])
        nz = np.where(coef > 1e-8)[0]
        if len(nz) >= 3:
            nz = nz[np.argsort(-coef[nz])][:MAX_SELECTED]
            return sorted(cols[i] for i in nz)
    return sorted(cols[i] for i in np.argsort(-coef)[:3])


def _fit_side(P, side, cfg, train_mask, cost, select=True, cols=None):
    """Train the three models for one side on `train_mask` rows. cfg = {type, h, universe}."""
    sgn = 1.0 if side == "BUY" else -1.0
    gf = P["gb"] if side == "BUY" else P["gs"]
    y, net = _labels(P, sgn, cfg["type"], cfg["h"], cost)
    ok = ~np.isnan(y); F = P["F"]
    gate_rows = train_mask & gf & ok
    uni_rows = (train_mask & ok) if cfg["universe"] == "all" else gate_rows
    if gate_rows.sum() < 60 or len(np.unique(y[gate_rows])) < 2:
        return None
    center, scale = _robust_scaler(F[uni_rows].astype(float))
    Zu = np.clip((F[uni_rows] - center) / scale, -5, 5)
    pool = list(cols) if cols is not None else list(range(N_FEATURES))
    sel = _select_features(Zu, y[uni_rows], pool) if select else pool
    use_flag = cfg["universe"] == "all"
    lr_cols = sel + ([N_FEATURES] if use_flag else [])
    XL = np.column_stack([Zu, gf[uni_rows].astype(float)]) if use_flag else Zu
    lr = LogisticRegression(C=0.05, max_iter=300).fit(XL[:, lr_cols], y[uni_rows])
    Zg = np.clip((F[gate_rows] - center) / scale, -5, 5)[:, sel]
    yg = y[gate_rows].astype(int)
    XLg = np.column_stack([np.clip((F[gate_rows] - center) / scale, -5, 5), np.ones(gate_rows.sum())]) if use_flag else np.clip((F[gate_rows] - center) / scale, -5, 5)
    ref_lr = float(np.mean(lr.predict_proba(XLg[:, lr_cols])[:, 1]))
    rf = river_forest.ARFClassifier(n_models=10, seed=42)
    order = np.argsort(P["date"][gate_rows], kind="stable")
    for z, yy in zip(Zg[order], yg[order]):
        rf.learn_one({f"f{i}": float(v) for i, v in enumerate(z)}, int(yy))
    knn = NearestNeighbors(n_neighbors=min(25, len(Zg)), metric="euclidean").fit(Zg)
    return {"cfg": dict(cfg), "side": side, "center": center, "scale": scale, "sel": [int(i) for i in sel], "lr_cols": [int(i) for i in lr_cols],
            "use_flag": use_flag, "lr": lr, "rf": rf, "knn": knn, "Zg": Zg, "yg": yg, "ref_gate": float(yg.mean()), "ref_lr": ref_lr,
            "n_gate": int(gate_rows.sum()), "n_universe": int(uni_rows.sum()), "Fg": F[gate_rows], "dates_g": P["date"][gate_rows]}


def _odds(p, ref):
    p = np.clip(np.asarray(p, float), 0.02, 0.98)
    if ref and 0 < ref < 1:
        o = (p / (1 - p)) / (ref / (1 - ref)); p = o / (1 + o)
    return p * 100.0


def _score_side(M, F_rows):
    """KNN / RF / LR scores (0–100, 50 = an average gate candidate) for raw feature rows (gate rows)."""
    Z = np.clip((np.asarray(F_rows, float) - M["center"]) / M["scale"], -5, 5)
    Zs = Z[:, M["sel"]]
    dist, ix = M["knn"].kneighbors(Zs)
    w = 1.0 / (dist + 1e-6)
    p_knn = (M["yg"][ix] * w).sum(axis=1) / (w.sum(axis=1) + 1e-9)
    p_rf = np.array([M["rf"].predict_proba_one({f"f{i}": float(v) for i, v in enumerate(z)}).get(1, 0.0) for z in Zs])
    XL = np.column_stack([Z, np.ones(len(Z))]) if M["use_flag"] else Z
    p_lr = M["lr"].predict_proba(XL[:, M["lr_cols"]])[:, 1]
    return {"knn": _odds(p_knn, M["ref_gate"]), "rf": _odds(p_rf, M["ref_gate"]), "lr": _odds(p_lr, M["ref_lr"])}


def _composite(sc):
    return (sc["knn"] + sc["rf"] + sc["lr"]) / 3.0



# ══════════════════════════════════════════════════════════════════════════════
#  TRAINING ORCHESTRATION — study → settings per side → walk-forward → holdout → persist
# ══════════════════════════════════════════════════════════════════════════════
AI_REPORT_PATH = HISTORICAL_DATA_DIR / "ai_scorer_report.json"
AI_SIGNALS_PATH = HISTORICAL_DATA_DIR / "ai_scorer_holdout_signals.csv"
BASE_CFG = {"type": "candle", "h": 4, "universe": "gate"}      # the original rule and design


def _one_sided_p(s1, n1, s2, n2):
    """P-value that group 1's success rate is higher than group 2's (independent groups)."""
    if n1 == 0 or n2 == 0:
        return 1.0
    pp = (s1 + s2) / (n1 + n2)
    se = float(np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2)))
    return 1.0 if se == 0 else float(1 - norm.cdf((s1 / n1 - s2 / n2) / se))


def _group_stats(g):
    n = int(len(g))
    if n == 0:
        return {"signals": 0, "success": 0, "success_rate": None, "avg_net": None, "median_net": None, "win_net": None, "symbols": 0}
    s = int(g["y"].sum())
    return {"signals": n, "success": s, "success_rate": s / n, "avg_net": float(g["net"].mean()),
            "median_net": float(g["net"].median()), "win_net": float((g["net"] > 0).mean()), "symbols": int(g["symbol"].nunique())}


def _tiers(score):
    r = pd.Series(score).rank(method="first")
    return pd.qcut(r, 3, labels=["bottom", "mid", "top"]).astype(str).values if len(score) >= 3 else np.array(["mid"] * len(score))


def _persist_side(fs, side, M, validated, label_info):
    """Write one side of one scorer where the daily scan reads it."""
    p = _sp(fs, side)
    sel_names = [FEATURE_KEYS[i] for i in M["sel"]]
    coefs = {}
    for ci, col in enumerate(M["lr_cols"]):
        nm = "gate_flag" if col == N_FEATURES else FEATURE_KEYS[col]
        coefs[nm] = float(M["lr"].coef_[0][ci])
    spec = {"feature_set": fs, "side": side, "label": {"type": M["cfg"]["type"], "h": int(M["cfg"]["h"]), "cost_pct": label_info["cost"]},
            "universe": M["cfg"]["universe"], "center": [float(v) for v in M["center"]], "scale": [float(v) for v in M["scale"]],
            "sel": M["sel"], "lr_cols": M["lr_cols"], "use_flag": bool(M["use_flag"]), "ref_gate": M["ref_gate"], "ref_lr": M["ref_lr"],
            "selected": sel_names, "lr_coefficients": coefs, "validated": bool(validated), "n_gate": M["n_gate"], "n_universe": M["n_universe"],
            "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"), "n_features": N_FEATURES}
    p["spec"].write_text(json.dumps(spec))
    order = np.argsort(M["dates_g"], kind="stable")[-BUFFER_CAP:]
    p["buffer"].write_text(json.dumps([{"features": [float(v) for v in M["Fg"][i]], "label": int(M["yg"][i])} for i in order]))
    joblib.dump(M["rf"], p["rf"]); joblib.dump(M["lr"], p["lr"])
    return spec


def _f1_block(pred, actual):
    pred = np.asarray(pred, bool); actual = np.asarray(actual, bool)
    tp = int((pred & actual).sum()); fp = int((pred & ~actual).sum()); tn = int((~pred & ~actual).sum()); fn = int((~pred & actual).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "last_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "trend": None}


def _holdout_frame(P, M_ref, M_base, side, cfg, cost, hold):
    sgn = 1.0 if side == "BUY" else -1.0
    gf = P["gb"] if side == "BUY" else P["gs"]
    y, net = _labels(P, sgn, cfg["type"], cfg["h"], cost)
    m = hold["test"] & gf & ~np.isnan(y)
    if m.sum() < AI_MIN_HOLDOUT or M_ref is None or M_base is None:
        return None
    F = P["F"][m]
    sr, sb = _score_side(M_ref, F), _score_side(M_base, F)
    df = pd.DataFrame({"symbol": [P["names"][i] for i in P["sym"][m]], "date": [_day_to_str(d) for d in P["date"][m]], "side": side,
                       "entry": P["entry"][m], "y": y[m].astype(int), "net": net[m],
                       "score_ref": _composite(sr), "score_base": _composite(sb)})
    for k in ("knn", "rf", "lr"):
        df[f"ref_{k}"] = sr[k]; df[f"base_{k}"] = sb[k]
    df["tier_ref"] = _tiers(df["score_ref"].values); df["tier_base"] = _tiers(df["score_base"].values)
    return df


def _side_verdict(h, side):
    al = h["groups"]["unscored"]
    out = {}
    for fs in ("ref", "base"):
        top, bot = h["groups"][f"{fs}_top"], h["groups"][f"{fs}_bottom"]
        p = _one_sided_p(top["success"], top["signals"], bot["success"], bot["signals"])
        out[fs] = {"p_tb": p, "ok": bool(top["success_rate"] is not None and top["success_rate"] > al["success_rate"] and p < 0.10
                                         and top["avg_net"] > al["avg_net"])}
    rt, bt = h["groups"]["ref_top"], h["groups"]["base_top"]
    d = rt["success_rate"] - bt["success_rate"]
    hi, lo = (rt, bt) if d >= 0 else (bt, rt)
    out["p_direct"] = _one_sided_p(hi["success"], hi["signals"], lo["success"], lo["signals"])
    out["d_top"] = d
    return out


def _overall_verdict(report):
    d, better, worse, ok_any, sides_ok = [], [], [], False, []
    cfg = report["config"]
    for side in ("SELL", "BUY"):
        h = report["holdout"].get(side)
        if not h:
            d.append(f"{side}: not enough holdout signals to judge."); continue
        v = h["verdict"]; g = h["groups"]; al = g["unscored"]
        c = cfg[side]
        d.append(f"{side} (label: {LABEL_TEXT[c['type']]}, {c['h']}d, after {report['cost_pct']:.2f}% costs): unscored gate {al['success_rate']:.1%} success, "
                 f"{al['avg_net']:+.2f}% avg net · refined top third {g['ref_top']['success_rate']:.1%} / {g['ref_top']['avg_net']:+.2f}% "
                 f"vs bottom third {g['ref_bottom']['success_rate']:.1%} (top-vs-bottom p = {v['ref']['p_tb']:.3f}) · "
                 f"base top third {g['base_top']['success_rate']:.1%} / {g['base_top']['avg_net']:+.2f}% (p = {v['base']['p_tb']:.3f}) · "
                 f"refined vs base {v['d_top']*100:+.1f} pts (p = {v['p_direct']:.2f}).")
        if v["ref"]["ok"]: sides_ok.append(side)
        ok_any = ok_any or v["ref"]["ok"] or v["base"]["ok"]
        if v["p_direct"] < 0.10 and v["d_top"] > 0 and v["ref"]["ok"]: better.append(side)
        if v["p_direct"] < 0.10 and v["d_top"] < 0 and v["base"]["ok"]: worse.append(side)
        if not v["ref"]["ok"]:
            d.append(f"⚠ The refined scorer is NOT validated on {side} signals — its scores there should be treated as unscored.")
    d.append(f"All figures are from the untouched holdout period (from {report['hold_start']}). The newest 20% of dates were never used for any choice. "
             "Signals on the same day are correlated, so p-values are somewhat optimistic.")
    if better and not worse:
        return {"winner": "refined", "action": "adopt", "level": "success",
                "headline": f"REFINED SCORER IS RELIABLY BETTER ({' & '.join(better)}) — recommended to adopt.", "details": d}
    if worse and not better:
        return {"winner": "base", "action": "keep_old", "level": "error",
                "headline": f"BASE SCORER IS RELIABLY BETTER ({' & '.join(worse)}) — keep or revert to it.", "details": d}
    if ok_any:
        return {"winner": "none", "action": "keep_old", "level": "warning",
                "headline": "AI SCORING HELPS, BUT THE REFINED SCORER IS NOT RELIABLY BETTER THAN THE BASE ONE — prefer the simpler base scorer.", "details": d}
    return {"winner": "none", "action": "keep_old", "level": "warning",
            "headline": "NEITHER SCORER SHOWS A RELIABLE EDGE ON THE HOLDOUT — scores do not yet separate winners from losers.", "details": d}


def run_ai_training(progress_cb=None):
    cb = (lambda f, m: progress_cb(f, m)) if progress_cb else (lambda f, m: None)
    cost = _cost_pct()
    P = build_panel(lambda f, s: cb(0.20 * f, f"building features · {s}"))
    folds, hold, hold_start = _make_folds(P)
    study = run_label_study(P, cost, lambda f, m: cb(0.20 + 0.25 * f, m))
    if study.empty:
        raise RuntimeError("Not enough gate signals to run the label study.")
    config, walk, holdout, models = {}, {"BUY": [], "SELL": []}, {}, {}
    hold_frames = {}
    sides = ("SELL", "BUY")
    for si, side in enumerate(sides):
        sub = study[(study["side"] == side) & (study["n"] >= AI_MIN_TRAIN_ROWS)]
        if sub.empty:
            sub = study[study["side"] == side]
        sub = sub.assign(per_day=sub["uplift"] / sub["h"], solid=sub["t"] >= 2.0)
        best = sub.sort_values(["solid", "per_day"], ascending=False).iloc[0]   # clears t>=2, then most net return per holding day
        cfg = {"type": best["label"], "h": int(best["h"]), "universe": best["universe"]}
        config[side] = {**cfg, "study_t": float(best["t"]), "study_uplift": float(best["uplift"]), "study_per_day": float(best["per_day"]), "study_n": int(best["n"])}
        sgn = 1.0 if side == "BUY" else -1.0
        gf = P["gb"] if side == "BUY" else P["gs"]
        y, net = _labels(P, sgn, cfg["type"], cfg["h"], cost)
        # ---- walk-forward on development data (refined scorer) ----
        for fi, f in enumerate(folds):
            cb(0.45 + 0.30 * (si * len(folds) + fi) / (2 * len(folds)), f"walk-forward {side} fold {fi + 1}/{len(folds)}")
            M = _fit_side(P, side, cfg, f["train"], cost)
            te = f["test"] & gf & ~np.isnan(y)
            if M is None or te.sum() < 30:
                continue
            sc = _composite(_score_side(M, P["F"][te]))
            up = _uplift(sc, net[te], np.zeros(te.sum()))
            top = sc >= np.quantile(sc, 2 / 3)
            walk[side].append({"fold": fi + 1, "from": _day_to_str(f["from"]), "to": _day_to_str(f["to"]), "signals": int(te.sum()),
                               "top_success": float(y[te][top].mean()), "rest_success": float(y[te][~top].mean()),
                               "top_net": float(net[te][top].mean()), "rest_net": float(net[te][~top].mean()), "t": up["t"] if up else None})
        # ---- the single holdout evaluation: models trained on development data only ----
        cb(0.78 + 0.07 * si, f"holdout {side}")
        M_ref = _fit_side(P, side, cfg, hold["train"], cost)
        M_base = _fit_side(P, side, BASE_CFG, hold["train"], cost, select=False, cols=list(range(BASE_FEATURE_COUNT)))
        hf = _holdout_frame(P, M_ref, M_base, side, cfg, cost, hold)
        hold_frames[side] = hf
        if hf is not None:
            groups = {"unscored": _group_stats(hf)}
            for fs in ("ref", "base"):
                for t in ("top", "mid", "bottom"):
                    groups[f"{fs}_{t}"] = _group_stats(hf[hf[f"tier_{fs}"] == t])
            corr = {}
            for fs in ("ref", "base"):
                r1, p1 = spearmanr(hf[f"score_{fs}"], hf["net"]); r2, p2 = spearmanr(hf[f"score_{fs}"], hf["y"])
                corr[fs] = {"rho_net": float(r1) if np.isfinite(r1) else 0.0, "rho_success": float(r2) if np.isfinite(r2) else 0.0,
                            "p_success": float(p2) if np.isfinite(p2) else 1.0}
            h = {"groups": groups, "corr": corr}
            h["verdict"] = _side_verdict(h, side)
            holdout[side] = h
        models[(side, "holdout")] = (M_ref, M_base)
    # ---- final models: retrained on ALL data, saved for the daily scan ----
    f1_hist = {"refined": {"knn": ([], []), "rf": ([], []), "lr": ([], [])}, "base": {"knn": ([], []), "rf": ([], []), "lr": ([], [])}}
    allrows = np.ones(len(P["date"]), bool)
    for si, side in enumerate(sides):
        cb(0.88 + 0.10 * si / 2, f"final models {side}")
        cfg = {k: config[side][k] for k in ("type", "h", "universe")}
        validated = bool(holdout.get(side, {}).get("verdict", {}).get("ref", {}).get("ok"))
        validated_base = bool(holdout.get(side, {}).get("verdict", {}).get("base", {}).get("ok"))
        Mr = _fit_side(P, side, cfg, allrows, cost)
        Mb = _fit_side(P, side, BASE_CFG, allrows, cost, select=False, cols=list(range(BASE_FEATURE_COUNT)))
        if Mr is not None:
            spec = _persist_side("refined", side, Mr, validated, {"cost": cost})
            config[side]["selected"] = spec["selected"]; config[side]["coefficients"] = spec["lr_coefficients"]
        if Mb is not None:
            _persist_side("base", side, Mb, validated_base, {"cost": cost})
        hf = hold_frames.get(side)
        if hf is not None:
            for k in ("knn", "rf", "lr"):
                f1_hist["refined"][k][0].extend((hf[f"ref_{k}"] >= 50).tolist()); f1_hist["refined"][k][1].extend((hf["y"] == 1).tolist())
                f1_hist["base"][k][0].extend((hf[f"base_{k}"] >= 50).tolist()); f1_hist["base"][k][1].extend((hf["y"] == 1).tolist())
    for fs in ("refined", "base"):
        p = _sp(fs)
        stats = _read_json(p["stats"], None)
        blank = lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "last_f1": None, "trend": None}
        if not stats or "live" not in stats:
            stats = {"live": _read_json(p["archive"], {k: blank() for k in ("knn", "rf", "lr")}), "history": {k: blank() for k in ("knn", "rf", "lr")}}
        for k in ("knn", "rf", "lr"):
            pr, ac = f1_hist[fs][k]
            stats["history"][k] = _f1_block(pr, ac) if pr else blank()
        p["stats"].write_text(json.dumps(stats, indent=2))
    _write_env_fingerprint()
    # ---- report ----
    top_study = study.sort_values("t", ascending=False).groupby("side").head(8)
    allhold = pd.concat([f for f in hold_frames.values() if f is not None], ignore_index=True) if any(f is not None for f in hold_frames.values()) else pd.DataFrame()
    report = {"run_at": datetime.now().astimezone().isoformat(timespec="seconds"), "cost_pct": cost, "hold_start": _day_to_str(hold_start),
              "dev_from": _day_to_str(P["date"].min()), "data_to": _day_to_str(P["date"].max()), "stocks": len(P["names"]),
              "rows": int(len(P["date"])), "gate_buy": int(P["gb"].sum()), "gate_sell": int(P["gs"].sum()),
              "study": top_study.to_dict("records"), "study_all": study.to_dict("records"), "config": config, "walk_forward": walk, "holdout": holdout}
    report["verdict"] = _overall_verdict(report)
    if len(allhold):
        allhold.to_csv(AI_SIGNALS_PATH, index=False)
    AI_REPORT_PATH.write_text(json.dumps(report, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    cb(1.0, "done")
    return report


class StockAnalyticsGUI:
    """Scanner engine: the original gate scan, AI scoring, outcome tracking, F&O read and chart.
    (The desktop Tk widgets of the original edition are not needed here and have been dropped.)"""

    def _load_signal_log(self):
        try:
            if SIGNAL_LOG_PATH.exists():
                with open(SIGNAL_LOG_PATH, "r") as f:
                    return json.load(f)
            return []
        except:
            return []

    def _save_signal_log(self, records):
        try:
            with open(SIGNAL_LOG_PATH, "w") as f:
                json.dump(records, f, indent=2)
        except:
            pass

    def _empty_stat_block(self):
        return {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "last_f1": None, "trend": None}

    def _save_model_stats(self, stats):
        try:
            with open(_sp()["stats"], "w") as f:
                json.dump(stats, f, indent=2)
            # Also persist the Live section to the archive in signal_history/
            # so it survives model resets (model_stats.json gets deleted,
            # signal_history/ never does)
            with open(_sp()["archive"], "w") as f:
                json.dump(stats.get("live", {}), f, indent=2)
        except:
            pass

    def _f1_from_counts(self, tp, fp, fn):
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        return (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    def _record_confusion(self, s, predicted_up, actual_up):
        """Updates one model's TP/FP/TN/FN block in place and recomputes its
        F1 + up/down/same trend vs its own previous measurement."""
        if predicted_up and actual_up:
            s["tp"] += 1
        elif predicted_up and not actual_up:
            s["fp"] += 1
        elif not predicted_up and actual_up:
            s["fn"] += 1
        else:
            s["tn"] += 1
        new_f1 = self._f1_from_counts(s["tp"], s["fp"], s["fn"])
        old_f1 = s.get("last_f1")
        if old_f1 is None:
            s["trend"] = None
        elif new_f1 > old_f1:
            s["trend"] = "up"
        elif new_f1 < old_f1:
            s["trend"] = "down"
        else:
            s["trend"] = "same"
        s["last_f1"] = new_f1

    def _resultant_f1(self, history_f1, live_f1, live_n):
        """Blends a model's fixed 1-Year History F1 (its bootstrap baseline)
        with its Live F1 (which keeps moving as real signals resolve).
        Live counts for more as more real outcomes accumulate — full
        weight once live_n reaches LIVE_WEIGHT_MATURITY_SAMPLES — since
        live performance is what actually matters going forward, while
        History F1 acts as a stable prior early on when live samples are
        still scarce and noisy."""
        if history_f1 is None and live_f1 is None:
            return 0.5   # no evidence either way yet — fully neutral
        if history_f1 is None:
            return live_f1
        if live_f1 is None:
            return history_f1
        maturity = min(1.0, live_n / LIVE_WEIGHT_MATURITY_SAMPLES)
        return maturity * live_f1 + (1 - maturity) * history_f1

    def get_visual_sha(self, df):
        sO = df['Open'].ewm(span=5).mean()
        sC = df['Close'].ewm(span=5).mean()
        sH = df['High'].ewm(span=5).mean()
        sL = df['Low'].ewm(span=5).mean()
        sha = df.copy()
        sha['Close'] = (sO + sH + sL + sC) / 4
        ha_o = [sO.iloc[0]]
        for i in range(1, len(df)):
            ha_o.append((ha_o[i-1] + sha['Close'].iloc[i-1]) / 2)
        sha['Open'] = ha_o
        sha['Open']  = sha['Open'].ewm(span=3).mean()
        sha['Close'] = sha['Close'].ewm(span=3).mean()
        return sha

    def _generate_market_session_id(self):
        """Creates a validation signature partitioning pre-market runs from post-market settlements."""
        now = time.localtime()
        today_str = date.today().isoformat()
        if now.tm_hour >= 16:
            return f"{today_str}_POST_MARKET"
        else:
            return f"{today_str}_PRE_MARKET"

    def _get_cache_path(self):
        session_id = self._generate_market_session_id()
        return CACHE_DIR / f"scan_{session_id}.json"

    def _save_cache(self, buys, sells):
        try:
            payload = {
                "session_id": self._generate_market_session_id(),
                "date": date.today().isoformat(),
                "buys": buys,
                "sells": sells
            }
            with open(self._get_cache_path(), "w") as f:
                json.dump(payload, f)
        except:
            pass

    def _bhav_disk_cache_path(self, d):
        return FNO_BHAV_DIR / f"bhavcopy_{d.isoformat()}.csv"

    def _fetch_bhavcopy_for_date(self, d, quiet=False):
        """Fetches (or loads from permanent disk cache) the F&O bhavcopy
        for one EXACT calendar date `d`. Unlike the live 'today' path
        below, this does NOT walk back to nearby days — a miss here
        (holiday/weekend/no report) means exactly that. Historical
        bhavcopy data never changes once published, so once a date is
        cached to disk it's cached forever — this is what makes the
        backtest's ~250-file historical pull a one-time cost rather than
        something repeated on every run. Returns a DataFrame or None."""
        cache_path = self._bhav_disk_cache_path(d)
        if cache_path.exists():
            try:
                return pd.read_csv(cache_path)
            except:
                pass
        try:
            client = NSEBhavClient(download_folder=str(FNO_BHAV_DIR))
            try:
                # `nse` renamed fnoBhavcopy -> fno_bhavcopy in 5.x (and now returns a Path).
                # Support both so it works whichever version the host installs.
                if hasattr(client, "fno_bhavcopy"):
                    path = client.fno_bhavcopy(d)
                else:
                    path = client.fnoBhavcopy(datetime.combine(d, datetime.min.time()))
            finally:
                try:
                    client.exit()
                except Exception:
                    pass
            df = pd.read_csv(path)
            df.columns = [c.strip() for c in df.columns]
            try:
                df.to_csv(cache_path, index=False)
            except:
                pass
            return df
        except Exception as e:
            if not quiet:
                self.log(f"F&O bhavcopy: no report for {d.isoformat()} — {type(e).__name__}: {e}")
            return None

    def _get_fno_bhavcopy_df(self):
        """LIVE path: fetches today's (or the most recent available) F&O
        bhavcopy and caches it in memory for the rest of this app run —
        every candidate clicked afterward is served with ZERO further
        network calls. Walks back up to 5 calendar days if today's report
        isn't published yet (weekends, holidays, or before today's EOD
        upload). Tries only once per calendar day — if it fails, we don't
        hammer NSE again on every subsequent click, only retry the next
        day (or on app restart)."""
        today = date.today()
        if getattr(self, "_fno_bhav_df", None) is not None and getattr(self, "_fno_bhav_date", None) == today:
            return self._fno_bhav_df
        last_try = getattr(self, "_fno_bhav_attempted_at", None)
        if last_try is not None and (time.time() - last_try) < 600:
            return None   # just failed — don't hammer NSE, but retry in 10 minutes (not tomorrow)

        self._fno_bhav_attempted_at = time.time()
        for days_back in range(6):
            d = today - timedelta(days=days_back)
            df = self._fetch_bhavcopy_for_date(d)
            if df is not None:
                self._fno_bhav_df = df
                self._fno_bhav_date = today
                self._fno_bhav_asof = d
                self.log(f"F&O bhavcopy loaded: {len(df)} rows, dated {d.isoformat()}. "
                          f"Columns: {list(df.columns)}")
                return df

        self.log("F&O bhavcopy: could not fetch a report for any of the last 6 days — giving up for today.")
        self._fno_bhav_df = None
        return None

    def _bs_price(self, spot, strike, t_years, iv, option_type):
        """Black-Scholes option price — used only to back out implied
        volatility from bhavcopy's settlement price (bhavcopy doesn't
        carry IV directly, unlike the live chain API)."""
        d1 = (np.log(spot / strike) + (NSE_RISK_FREE_RATE + 0.5 * iv ** 2) * t_years) / (iv * np.sqrt(t_years))
        d2 = d1 - iv * np.sqrt(t_years)
        disc = strike * np.exp(-NSE_RISK_FREE_RATE * t_years)
        if option_type == "CE":
            return spot * norm.cdf(d1) - disc * norm.cdf(d2)
        return disc * norm.cdf(-d2) - spot * norm.cdf(-d1)

    def _implied_vol(self, spot, strike, t_years, market_price, option_type):
        """Solves for the IV that makes Black-Scholes match the bhavcopy
        settlement price, via root-finding (Brent's method). Returns None
        for bad/stale rows (e.g. price below intrinsic value)."""
        try:
            if market_price <= 0 or spot <= 0 or strike <= 0 or t_years <= 0:
                return None
            intrinsic = max(spot - strike, 0) if option_type == "CE" else max(strike - spot, 0)
            if market_price < intrinsic:
                return None
            f = lambda sigma: self._bs_price(spot, strike, t_years, sigma, option_type) - market_price
            return brentq(f, 1e-4, 5.0, maxiter=100)
        except Exception:
            return None

    def _bs_delta(self, spot, strike, t_years, iv, option_type):
        """Black-Scholes Delta — a genuine Greek, computed from IV solved
        out of the bhavcopy settlement price above."""
        try:
            if spot <= 0 or strike <= 0 or t_years <= 0 or iv <= 0:
                return None
            d1 = (np.log(spot / strike) + (NSE_RISK_FREE_RATE + 0.5 * iv ** 2) * t_years) / (iv * np.sqrt(t_years))
            return float(norm.cdf(d1)) if option_type == "CE" else float(norm.cdf(d1) - 1)
        except:
            return None

    def _parse_any_date(self, s):
        """Parses a date that may arrive as a 'DD-Mon-YYYY'/'DD-MM-YYYY'/
        'YYYY-MM-DD' string, or as a pandas/py datetime-like value —
        bhavcopy and the live chain API don't agree on a single format.
        Returns a plain date object, or None if nothing matched."""
        if isinstance(s, str):
            for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d"):
                try:
                    return datetime.strptime(s.strip(), fmt).date()
                except:
                    continue
            return None
        try:
            return pd.to_datetime(s).date()
        except:
            return None

    def _nearest_monthly_expiry(self, expiry_dates, as_of_date=None):
        """NSE doesn't label expiries weekly vs monthly — the monthly one
        is the LAST expiry date that falls in each calendar month. Returns
        the nearest such date on/after `as_of_date` (defaults to today —
        the backtest passes a historical date instead, so 'nearest' means
        'nearest as of that point in time', not 'nearest to today').
        `expiry_dates` may be either 'DD-Mon-YYYY' strings or pandas/py
        datetime-like values."""
        try:
            parsed = []
            for s in expiry_dates:
                d = self._parse_any_date(s)
                if d is not None:
                    parsed.append((d, s))
            if not parsed:
                return None
            by_month = {}
            for d, s in parsed:
                key = (d.year, d.month)
                if key not in by_month or d > by_month[key][0]:
                    by_month[key] = (d, s)
            monthlies = sorted(by_month.values())
            ref = as_of_date or date.today()
            future = [ds for ds in monthlies if ds[0] >= ref]
            return (future[0][1] if future else monthlies[-1][1]) if monthlies else None
        except:
            return None

    def _analyze_fno_bhav(self, symbol, spot_fallback, is_bullish, price_up):
        """LIVE wrapper: runs the F&O read against today's (cached) bhavcopy.
        See _analyze_fno_from_df for the actual logic — this just supplies
        the live DataFrame and 'today' as the as-of date."""
        df = self._get_fno_bhavcopy_df()
        as_of = getattr(self, "_fno_bhav_asof", None)
        result = self._analyze_fno_from_df(df, symbol, spot_fallback, is_bullish, price_up,
                                            as_of_date=(as_of or date.today()))
        if result.get("status") == "ok":
            result["as_of"] = as_of.isoformat() if as_of else None
        return result

    def _analyze_fno_from_df(self, df, symbol, spot_fallback, is_bullish, price_up, as_of_date):
        """The actual F&O read, parameterized over WHICH bhavcopy (`df`)
        and WHICH date it represents (`as_of_date`) — this is what makes
        it reusable for both the live 'today' path (via _analyze_fno_bhav
        above) and the historical backtest (which calls this directly
        against a past day's bhavcopy), with zero duplicated logic to
        keep in sync. Picks the nearest monthly expiry as of `as_of_date`,
        solves IV from the settlement price, computes real Delta per
        strike, keeps only moderately-ITM strikes (Delta 0.60–0.80 /
        mirrored for puts), and reports the most liquid one — plus an
        OI-buildup read and a near-the-money PCR as sentiment context, not
        ranking inputs. Returns a dict with a 'status' key: 'ok' /
        'not_fno' / 'unavailable'."""
        if df is None:
            return {"status": "unavailable", "reason": "no_bhavcopy"}

        try:
            required = {"TckrSymb", "OptnTp", "XpryDt", "StrkPric", "UndrlygPric",
                        "SttlmPric", "OpnIntrst", "ChngInOpnIntrst", "NewBrdLotQty"}
            if not required.issubset(df.columns):
                self.log(f"F&O bhavcopy: unexpected column layout — missing {required - set(df.columns)}. "
                          f"Got: {list(df.columns)}")
                return {"status": "unavailable", "reason": "layout"}

            rows = df[(df["TckrSymb"] == symbol) & (df["OptnTp"].isin(["CE", "PE"]))]
            if rows.empty:
                return {"status": "not_fno"}

            expiry = self._nearest_monthly_expiry(rows["XpryDt"].unique().tolist(), as_of_date=as_of_date)
            if not expiry:
                return {"status": "unavailable"}

            exp_rows = rows[rows["XpryDt"] == expiry]
            if exp_rows.empty:
                return {"status": "unavailable"}

            exp_date = self._parse_any_date(expiry)
            if exp_date is None:
                return {"status": "unavailable"}
            t_years = max((exp_date - as_of_date).days, 1) / 365.0

            spot = float(exp_rows["UndrlygPric"].iloc[0]) if not exp_rows["UndrlygPric"].isna().all() else spot_fallback
            side = "CE" if is_bullish else "PE"
            side_rows = exp_rows[exp_rows["OptnTp"] == side]

            candidates = []
            for _, r in side_rows.iterrows():
                strike = r["StrkPric"]
                premium = r["SttlmPric"]
                if pd.isna(strike) or pd.isna(premium) or premium <= 0:
                    continue
                if is_bullish and strike >= spot:      # ITM calls: strike below spot
                    continue
                if not is_bullish and strike <= spot:  # ITM puts: strike above spot
                    continue
                iv = self._implied_vol(spot, strike, t_years, premium, side)
                if iv is None:
                    continue
                delta = self._bs_delta(spot, strike, t_years, iv, side)
                if delta is None or not (FNO_DELTA_BAND[0] <= abs(delta) <= FNO_DELTA_BAND[1]):
                    continue
                candidates.append({
                    "strike": float(strike), "delta": delta, "premium": float(premium),
                    "oi": float(r["OpnIntrst"]) if not pd.isna(r["OpnIntrst"]) else 0,
                    "oi_chg": float(r["ChngInOpnIntrst"]) if not pd.isna(r["ChngInOpnIntrst"]) else 0,
                    "lot": int(r["NewBrdLotQty"]) if not pd.isna(r["NewBrdLotQty"]) else 0,
                })

            if not candidates:
                return {"status": "unavailable", "reason": "no_itm_band_match"}

            best = max(candidates, key=lambda c: c["oi"])   # most liquid within the ITM Delta band

            oi_up = best["oi_chg"] > 0
            if price_up and oi_up:       oi_signal = "Long Buildup"
            elif price_up and not oi_up: oi_signal = "Short Covering"
            elif not price_up and oi_up: oi_signal = "Short Buildup"
            else:                        oi_signal = "Long Unwinding"

            # PCR across strikes within 10% of spot — a same-expiry
            # sentiment cross-check shown alongside the pick, not used to
            # choose it.
            near = exp_rows[(exp_rows["StrkPric"] - spot).abs() / spot <= 0.10]
            put_oi  = near[near["OptnTp"] == "PE"]["OpnIntrst"].sum()
            call_oi = near[near["OptnTp"] == "CE"]["OpnIntrst"].sum()
            pcr = round(put_oi / call_oi, 2) if call_oi > 0 else None

            lot = best["lot"] or 0
            cost = (best["premium"] * lot) if lot else None

            return {
                "status": "ok", "type": side, "strike": best["strike"], "delta": best["delta"],
                "premium": best["premium"], "expiry": str(expiry), "oi": best["oi"],
                "oi_signal": oi_signal, "pcr": pcr, "lot": lot, "cost": cost,
            }
        except Exception as e:
            self.log(f"F&O [{symbol}]: analysis error — {type(e).__name__}: {e}")
            return {"status": "unavailable"}

    def _to_nse_symbol(self, ticker):
        """Converts our internal ticker (e.g. 'M-M') or a yfinance-style
        one (e.g. 'RELIANCE.NS') into NSE's plain symbol (e.g. 'M&M',
        'RELIANCE') — used for both the live chart's F&O lookup and the
        backtest, so there's one conversion rule to keep correct."""
        t_yf = TICKER_MAP.get(ticker, f"{ticker}.NS")
        return t_yf[:-3] if t_yf.endswith(".NS") else t_yf

    def draw_expert_chart(self, ticker, is_bullish=True):
        try:
            t_yf = TICKER_MAP.get(ticker, f"{ticker}.NS")

            # Reuse the dataframe already pulled during the scan if we have
            # it — avoids a redundant ~1y download just to open a chart for
            # a ticker we just scanned seconds ago.
            df = self.ticker_df_cache.get(ticker)
            if df is None or df.empty:
                df = yf.download(t_yf, period="1y", interval="1d", progress=False, auto_adjust=False, threads=False)
                if df is None or df.empty: return
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                self.ticker_df_cache[ticker] = df.copy()
            else:
                df = df.copy()

            df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
            df['E50']  = df['Close'].ewm(span=50).mean()
            df['E100'] = df['Close'].ewm(span=100).mean()
            sha = self.get_visual_sha(df)

            # Draw the candlestick chart right away — don't make the user
            # wait on the option-chain lookup below (that's the slow part).
            self.root.after(0, lambda: self._render_chart(ticker, df, sha))
            self.root.after(0, lambda: self._show_fno_message("Loading F&O bhavcopy…"))

            # ── F&O read (on-demand only — see F&O ENGINE above) ──────────
            try:
                nse_symbol = self._to_nse_symbol(ticker)
                last_close = float(df['Close'].iloc[-1])
                prev_close = float(df['Close'].iloc[-2]) if len(df) > 1 else last_close
                price_up = last_close >= prev_close
                fno_data = self._analyze_fno_bhav(nse_symbol, last_close, is_bullish, price_up)
            except Exception as ex_fno:
                self.log(f"F&O lookup failed for {ticker}: {type(ex_fno).__name__}: {ex_fno}")
                fno_data = {"status": "unavailable", "reason": "error"}

            self.root.after(0, lambda: self._update_fno_panel(fno_data))
        except Exception as ex:
            self.log(f"Chart runtime failure for stock ticker {ticker}: {ex}")

    def _render_chart(self, ticker, df, sha):
        self.ax.clear()
        self.ax2.clear()
        self.ax.set_facecolor(BG_CHART)
        self.ax2.set_facecolor(BG_CHART)

        d = df.tail(90).dropna()
        s = sha.tail(90).dropna()
        x = np.arange(len(d))
        n = len(d)

        if 'Volume' in d.columns:
            vol = d['Volume'].values
            vol_max = vol.max()
            for i in range(n):
                row = d.iloc[i]
                vc = ACCENT_BUY if row['Close'] >= row['Open'] else ACCENT_SEL
                self.ax2.bar(x[i], vol[i], color=vc, alpha=0.25, width=0.7)
            self.ax2.set_ylim(0, vol_max * 5.5)
            self.ax2.set_yticks([])
            self.ax2.set_xticks([])
            for spine in self.ax2.spines.values():
                spine.set_visible(False)

        current_ui_mode = getattr(self, 'current_theme', 'DARK')
        ha_alpha = 0.45 if current_ui_mode == "DARK" else 0.18
        for i in range(len(s)):
            row = s.iloc[i]
            color = ACCENT_BUY if row['Close'] >= row['Open'] else ACCENT_SEL
            body_h = abs(row['Open'] - row['Close'])
            if body_h < 0.001: body_h = 0.001
            self.ax.add_patch(Rectangle((i - 0.42, min(row['Open'], row['Close'])), 0.84, body_h, color=color, alpha=ha_alpha, zorder=1, linewidth=0))

        for i in range(n):
            row = d.iloc[i]
            bull = row['Close'] >= row['Open']
            face = ACCENT_BUY if bull else ACCENT_SEL
            body_h = abs(row['Open'] - row['Close'])
            if body_h < 0.001: body_h = row['Close'] * 0.001
            self.ax.vlines(x[i], row['Low'], row['High'], color=face, linewidth=0.7, zorder=2, alpha=0.85)
            self.ax.add_patch(Rectangle((x[i] - 0.35, min(row['Open'], row['Close'])), 0.70, body_h, facecolor=face if not bull else BG_CHART, edgecolor=face, linewidth=0.9, zorder=3))

        e50  = d['E50'].values
        e100 = d['E100'].values
        self.ax.plot(x, e50,  color="#2962ff", linewidth=1.2, zorder=4, alpha=0.9)
        self.ax.plot(x, e100, color="#b39ddb", linewidth=1.2, zorder=5, alpha=0.9)

        self.ax.annotate(f"EMA 50  {e50[-1]:,.1f}", xy=(x[-1], e50[-1]), xytext=(6, 0), textcoords="offset points", color="#2962ff", fontsize=7, va='center', fontfamily=['DejaVu Sans Mono', 'monospace'])
        self.ax.annotate(f"EMA 100  {e100[-1]:,.1f}", xy=(x[-1], e100[-1]), xytext=(6, 0), textcoords="offset points", color="#b39ddb", fontsize=7, va='center', fontfamily=['DejaVu Sans Mono', 'monospace'])

        last_close = d['Close'].iloc[-1]
        bull_last  = d['Close'].iloc[-1] >= d['Open'].iloc[-1]
        label_color = ACCENT_BUY if bull_last else ACCENT_SEL
        self.ax.annotate(f" {last_close:,.2f} ", xy=(x[-1], last_close), xytext=(6, 0), textcoords="offset points", color="white", fontsize=7.5, fontfamily=['DejaVu Sans Mono', 'monospace'], fontweight='bold', va='center', bbox=dict(boxstyle="round,pad=0.2", fc=label_color, ec="none"))

        self.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        self.ax.yaxis.tick_right()
        self.ax.yaxis.set_label_position("right")
        self.ax.tick_params(axis='y', colors=TEXT_SEC, labelsize=7.5, length=0, right=True, left=False)
        self.ax.tick_params(axis='x', colors=TEXT_SEC, labelsize=7, length=0)

        step = max(1, n // 8)
        self.ax.set_xticks(x[::step])
        self.ax.set_xticklabels([d.index[j].strftime('%d %b') for j in range(0, n, step)], rotation=0, ha='center')

        for spine in self.ax.spines.values():
            spine.set_edgecolor(BORDER); spine.set_linewidth(0.5)
        self.ax.spines['top'].set_visible(False)
        self.ax.spines['left'].set_visible(False)
        self.ax.grid(True, color=BORDER, linewidth=0.4, alpha=0.8, zorder=0)
        self.ax.set_xlim(-1, n + 9)
        self.fig.subplots_adjust(left=0.01, right=0.90, top=0.96, bottom=0.07)

        self._update_chart_title(ticker, d)
        self.root.after(0, self.canvas.draw)

    def _update_chart_title(self, ticker, d):
        last_close = d['Close'].iloc[-1]
        chg = ((d['Close'].iloc[-1] / d['Close'].iloc[-2]) - 1) * 100
        sign = "▲" if chg >= 0 else "▼"
        self.chart_title_var.set(f"{ticker}  ·  ₹{last_close:,.2f}   {sign} {abs(chg):.2f}%")

    def _load_model_stats(self):
        default = {"live": {k: self._empty_stat_block() for k in ("knn", "rf", "lr")},
                   "history": {k: self._empty_stat_block() for k in ("knn", "rf", "lr")}}
        try:
            if _sp()["stats"].exists():
                with open(_sp()["stats"], "r") as f:
                    data = json.load(f)
                if "live" in data and "history" in data:
                    return data
        except:
            pass
        # model_stats.json was deleted (model reset) — restore Live stats
        # from the persistent archive so the Live counter never resets
        try:
            if _sp()["archive"].exists():
                with open(_sp()["archive"], "r") as f:
                    archived_live = json.load(f)
                default["live"] = archived_live
                self.log("Live signal stats restored from archive after model reset.")
        except:
            pass
        return default

    def _update_learned_weights(self):
        """Recomputes score weights once per scan from each model's
        resultant F1 (see _resultant_f1), so a model that's actually
        performing better earns more say in each candidate's composite
        score — instead of the static equal-thirds default. Writes
        learned_weights.json, which load_score_weights() already knows to
        prefer over DEFAULT_SCORE_WEIGHTS when present."""
        try:
            stats = self._load_model_stats()
            resultants = {}
            for key in ("knn", "rf", "lr"):
                hist = stats["history"].get(key, {})
                live = stats["live"].get(key, {})
                history_f1 = hist.get("last_f1")
                live_f1 = live.get("last_f1")
                live_n = live.get("tp", 0) + live.get("fp", 0) + live.get("tn", 0) + live.get("fn", 0)
                r = self._resultant_f1(history_f1, live_f1, live_n)
                resultants[key] = max(r, WEIGHT_FLOOR)   # floor so no model gets zeroed out

            total = sum(resultants.values())
            if total <= 0:
                return
            weights = {
                "k":  resultants["knn"] / total,
                "rf": resultants["rf"]  / total,
                "lr": resultants["lr"]  / total,
            }
            with open(LEARNED_WEIGHTS_PATH, "w") as f:
                json.dump(weights, f)
        except:
            pass

    def _load_cache(self):
        try:
            path = self._get_cache_path()
            if not path.exists():
                return None
            with open(path, "r") as f:
                data = json.load(f)

            # Guard against a stale cache written by an older version of this
            # script (e.g. before the KNN/RF/NN scoring revamp) — if any
            # cached row is missing the current expected keys, treat the
            # whole cache as invalid rather than crash the GUI on load.
            required_keys = {'t', 'tot', 'k', 'rf', 'lr'}
            for row in (data.get("buys", []) + data.get("sells", [])):
                if not required_keys.issubset(row.keys()):
                    return None
            return data
        except:
            return None

    def worker(self):
        self.log("Master Scanner initialised — executing precision HA-EMA momentum scan…")
        self._check_pending_outcomes()  # resolves any past signals now old enough to score
        self._update_learned_weights()  # blend History+Live F1 into fresh per-model weights
        sw = load_score_weights()  # {'k':.., 'rf':.., 'lr':..} — defaults to equal thirds (0.34/0.33/0.33)
        if not (_sp(None, "SELL")["spec"].exists() or _sp(None, "BUY")["spec"].exists()):
            self.log(f"AI scorer '{_active_feature_set()}' is not trained yet — scores stay neutral (50). Train it in Tab 1.")
        else:
            self.log(f"AI scorer in force: {FEATURE_SETS[_active_feature_set()]} (original gate unchanged).")
        total = len(TICKER_LIST)
        f_buys, f_sells = [], []
        candidates = []   # gate hits; scored AFTER every stock is downloaded, so market breadth can be measured

        def get_ha_ema5(resampled_df):
            if len(resampled_df) < 10:
                return None
            try:
                ha = pd.DataFrame(index=resampled_df.index)
                ha['Close'] = (resampled_df['Open'] + resampled_df['High'] + resampled_df['Low'] + resampled_df['Close']) / 4
                
                ha_open = [(resampled_df['Open'].iloc[0] + resampled_df['Close'].iloc[0]) / 2]
                for i in range(1, len(resampled_df)):
                    ha_open.append((ha_open[i-1] + ha['Close'].iloc[i-1]) / 2)
                ha['Open'] = ha_open
                
                ha['Open_EMA5']  = ha['Open'].ewm(span=5, adjust=False).mean()
                ha['Close_EMA5'] = ha['Close'].ewm(span=5, adjust=False).mean()
                return ha
            except:
                return None

        for i, t in enumerate(TICKER_LIST):
            try:
                t_yf = TICKER_MAP.get(t, f"{t}.NS")
                df = yf.download(
                    t_yf,
                    period="1y",
                    interval="1d",
                    progress=False,
                    auto_adjust=False,
                    threads=False
                )

                time.sleep(0.5)  # 500ms gap between each ticker to protect API limits
                if df.empty or len(df) < 150:
                    continue
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)

                # Cache the raw OHLCV we just pulled so selecting this ticker
                # from the buy/sell list later draws instantly instead of
                # re-downloading it from Yahoo.
                self.ticker_df_cache[t] = df.copy()

                w = df.resample('W-FRI').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}).dropna()
                m = df.resample('ME').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}).dropna()

                if len(w) < 10 or len(m) < 10:
                    continue

                w_ha = get_ha_ema5(w)
                m_ha = get_ha_ema5(m)

                if w_ha is None or m_ha is None:
                    continue

                cond_1 = w['Close'].iloc[-1] > w['Open'].iloc[-1]
                cond_2 = m['Close'].iloc[-1] > m['Open'].iloc[-1]
                cond_3 = w_ha['Open_EMA5'].iloc[-1] < w_ha['Close_EMA5'].iloc[-1]
                cond_4 = m_ha['Open_EMA5'].iloc[-1] < m_ha['Close_EMA5'].iloc[-1]
                cond_5 = w_ha['Open_EMA5'].iloc[-4] > w_ha['Close_EMA5'].iloc[-4]
                cond_6 = m_ha['Open_EMA5'].iloc[-4] > m_ha['Close_EMA5'].iloc[-4]
                cond_7 = w['Close'].iloc[-1] > w_ha['Close_EMA5'].iloc[-1]
                cond_8 = m['Close'].iloc[-1] > m_ha['Close_EMA5'].iloc[-1]
                buy = cond_1 and cond_2 and cond_3 and cond_4 and cond_5 and cond_6 and cond_7 and cond_8

                s_cond_1 = w['Close'].iloc[-1] < w['Open'].iloc[-1]
                s_cond_2 = m['Close'].iloc[-1] < m['Open'].iloc[-1]
                s_cond_3 = w_ha['Open_EMA5'].iloc[-1] > w_ha['Close_EMA5'].iloc[-1]
                s_cond_4 = m_ha['Open_EMA5'].iloc[-1] > m_ha['Close_EMA5'].iloc[-1]
                s_cond_5 = w_ha['Open_EMA5'].iloc[-4] < w_ha['Close_EMA5'].iloc[-4]
                s_cond_6 = m_ha['Open_EMA5'].iloc[-4] < m_ha['Close_EMA5'].iloc[-4]
                s_cond_7 = w['Close'].iloc[-1] < w_ha['Close_EMA5'].iloc[-1]
                s_cond_8 = m['Close'].iloc[-1] < m_ha['Close_EMA5'].iloc[-1]
                sell = s_cond_1 and s_cond_2 and s_cond_3 and s_cond_4 and s_cond_5 and s_cond_6 and s_cond_7 and s_cond_8

                if buy:
                    candidates.append((t, True, df))
                if sell:
                    candidates.append((t, False, df))

            except:
                pass

            self.root.after(0, lambda v=((i + 1) / total) * 100, s=t: (
                self.progress.configure(value=v),
                self.set_status(f"  {s}", TEXT_SEC)
            ))

        if candidates:
            self.log(f"Gate flagged {len(candidates)} candidates — scoring them with market context…")
            ctx = self._live_context()
            if ctx is None:
                self.log("Nifty index / market context unavailable — scores stay neutral (50) this run.")
            for (t, is_buy, df) in candidates:
                try:
                    row = self._score_candidate(t, is_buy, df, ctx, sw)
                except Exception:
                    row = {'t': t, 'tot': 50.0, 'k': 50.0, 'rf': 50.0, 'lr': 50.0}
                (f_buys if is_buy else f_sells).append(row)

        self._save_cache(f_buys, f_sells)
        self.root.after(0, lambda: self._finalize(f_buys, f_sells))

    # ══ AI SCORING (v2): per-side models, features chosen by the study, labels per spec ═══════════
    def log(self, msg): pass
    def set_status(self, text, color=None): pass
    def _refresh_stats_panel(self): pass

    def _spec(self, is_buy):
        """The saved settings of the scorer in force for one side (label, horizon, features, scaler), or None if untrained."""
        side = "BUY" if is_buy else "SELL"
        try:
            p = _sp(None, side)["spec"]
            if not p.exists():
                return None
            key = (str(p), p.stat().st_mtime)
            cache = self.__dict__.setdefault("_spec_cache", {})
            if cache.get(side, (None,))[0] != key:
                d = json.loads(p.read_text())
                d["center"] = np.array(d["center"], float); d["scale"] = np.array(d["scale"], float)
                cache[side] = (key, d)
            return cache[side][1]
        except Exception:
            return None

    def _z(self, feat, spec):
        if feat is None or len(feat) != N_FEATURES or spec is None or spec.get("n_features") != N_FEATURES:
            return None
        return np.clip((np.array(feat, float) - spec["center"]) / spec["scale"], -5.0, 5.0)

    def _load_feature_buffer(self, is_buy=True):
        try:
            p = _sp(None, "BUY" if is_buy else "SELL")["buffer"]
            return json.loads(p.read_text()) if p.exists() else []
        except Exception:
            return []

    def _save_feature_buffer(self, buf, is_buy=True):
        try:
            _sp(None, "BUY" if is_buy else "SELL")["buffer"].write_text(json.dumps(buf))
        except Exception:
            pass

    def _get_knn_index(self, is_buy):
        side = "BUY" if is_buy else "SELL"
        spec = self._spec(is_buy)
        if spec is None:
            return None, None
        bp = _sp(None, side)["buffer"]
        key = (str(bp), bp.stat().st_mtime if bp.exists() else None, spec["trained_at"])
        cache = self.__dict__.setdefault("_knn_cache", {})
        if cache.get(side, (None,))[0] != key:
            buf = self._load_feature_buffer(is_buy)
            F = np.array([r["features"] for r in buf if len(r["features"]) == N_FEATURES], float) if buf else np.zeros((0, N_FEATURES))
            y = np.array([r["label"] for r in buf if len(r["features"]) == N_FEATURES], int) if buf else np.zeros(0, int)
            if len(F) < MIN_SAMPLES_TO_LEARN:
                cache[side] = (key, (None, None))
            else:
                Z = np.clip((F - spec["center"]) / spec["scale"], -5, 5)[:, spec["sel"]]
                cache[side] = (key, (NearestNeighbors(n_neighbors=min(25, len(Z)), metric="euclidean").fit(Z), y))
        return cache[side][1]

    def get_knn(self, feat, is_buy=True):
        """KNN: no model of its own — the reference set is the pool of past gate candidates and what really happened."""
        try:
            spec = self._spec(is_buy); z = self._z(feat, spec)
            if z is None:
                return 50.0
            knn, y = self._get_knn_index(is_buy)
            if knn is None:
                return 50.0
            dist, ix = knn.kneighbors(z[spec["sel"]].reshape(1, -1))
            w = 1.0 / (dist.flatten() + 1e-6)
            return float(_odds(float(np.sum(y[ix.flatten()] * w) / (np.sum(w) + 1e-9)), spec["ref_gate"]))
        except Exception:
            return 50.0

    def _joblib_cached(self, kind, is_buy):
        side = "BUY" if is_buy else "SELL"
        p = _sp(None, side)[kind]
        if not p.exists():
            return None
        key = (str(p), p.stat().st_mtime)
        cache = self.__dict__.setdefault("_model_cache", {})
        if cache.get((kind, side), (None,))[0] != key:
            cache[(kind, side)] = (key, joblib.load(p))
        return cache[(kind, side)][1]

    def get_pattern_rf(self, feat, is_buy):
        """Adaptive Random Forest — trained on the stored history, then updated by every resolved real signal."""
        try:
            spec = self._spec(is_buy); z = self._z(feat, spec); rf = self._joblib_cached("rf", is_buy)
            if z is None or rf is None:
                return 50.0
            p = rf.predict_proba_one({f"f{i}": float(v) for i, v in enumerate(z[spec["sel"]])}).get(1, 0.0)
            return float(_odds(p, spec["ref_gate"]))
        except Exception:
            return 50.0

    def get_pattern_lr(self, feat, is_buy):
        """Regularised logistic regression — the simple, hard-to-overfit voice of the ensemble."""
        try:
            spec = self._spec(is_buy); z = self._z(feat, spec); lr = self._joblib_cached("lr", is_buy)
            if z is None or lr is None:
                return 50.0
            x = np.append(z, 1.0)[spec["lr_cols"]]
            return float(_odds(lr.predict_proba(x.reshape(1, -1))[0][1], spec["ref_lr"]))
        except Exception:
            return 50.0

    def extract_feature_vector(self, df, ctx_row=None):
        """The 56 features for the last bar of df (needs the market-context row), or None."""
        try:
            return None if ctx_row is None else _feature_row(df, ctx_row)
        except Exception:
            return None

    def _append_feedback(self, features, label, is_buy=True):
        """Learning hook, called once per resolved real signal: the label (1 = success on the scorer's own target)
        grows the KNN reference set and updates the online forest immediately."""
        try:
            spec = self._spec(is_buy); z = self._z(features, spec)
            if z is None:
                return
            buf = self._load_feature_buffer(is_buy) + [{"features": [float(v) for v in features], "label": int(label)}]
            self._save_feature_buffer(buf[-BUFFER_CAP:], is_buy)
            rf = self._joblib_cached("rf", is_buy)
            if rf is not None:
                rf.learn_one({f"f{i}": float(v) for i, v in enumerate(z[spec["sel"]])}, int(label))
                joblib.dump(rf, _sp(None, "BUY" if is_buy else "SELL")["rf"])
        except Exception:
            pass

    def _log_signal(self, ticker, direction, entry_price, k, rf, lr, tot, features, atr=None):
        """One record per fired signal, with the scorer's own target spec so it can be graded the way it was trained."""
        try:
            spec = self._spec(direction == "buy")
            label = ({"type": spec["label"]["type"], "h": spec["label"]["h"], "cost_pct": spec["label"].get("cost_pct", 0.0)}
                     if spec else {"type": "candle", "h": HOLD_TRADING_DAYS, "cost_pct": 0.0})
            records = self._load_signal_log()
            records.append({
                "ticker": ticker, "direction": direction, "signal_date": date.today().isoformat(),
                "entry_price": float(entry_price), "atr": None if atr is None or not np.isfinite(atr) else float(atr),
                "k": float(k), "rf": float(rf), "lr": float(lr), "tot": float(tot),
                "features": features, "model_scores": {"knn": float(k), "rf": float(rf), "lr": float(lr)},
                "label_spec": label, "outcome_rule_version": "spec_v2", "scorer": _active_feature_set(),
                "resolved": False, "outcome_date": None, "exit_price": None, "return_pct": None, "correct": None})
            self._save_signal_log(records)
        except Exception:
            pass

    def _check_pending_outcomes(self):
        """Resolve signals once their own horizon has passed, using the target the scorer was trained on
        (candle count, net return after costs, or ATR barrier). Partial = one candle short of success (candle label only).
        F1 is graded only on clear successes/failures, using the scores stored at signal time."""
        try:
            records = self._load_signal_log()
            if not records:
                return
            today = date.today(); updated = False
            stats = self._load_model_stats(); stats_changed = False
            for rec in records:
                if rec.get("resolved"):
                    continue
                try:
                    sig_date = date.fromisoformat(rec["signal_date"])
                except Exception:
                    continue
                spec = rec.get("label_spec") or {"type": "candle", "h": HOLD_TRADING_DAYS, "cost_pct": 0.0}
                hh = int(spec["h"])
                if (today - sig_date).days < max(OUTCOME_LOOKBACK_DAYS, int(hh * 1.0)):
                    continue
                t_yf = TICKER_MAP.get(rec["ticker"], f"{rec['ticker']}.NS")
                try:
                    recent = yf.download(t_yf, period="40d", interval="1d", progress=False, auto_adjust=False, threads=False)
                    if recent.empty:
                        continue
                    if isinstance(recent.columns, pd.MultiIndex):
                        recent.columns = recent.columns.get_level_values(0)
                    recent.index = pd.to_datetime(recent.index).normalize()
                    after = recent[recent.index > pd.Timestamp(sig_date)]
                    if len(after) < hh:
                        continue
                    w = after.iloc[:hh]
                    is_buy = rec.get("direction") == "buy"; sgn = 1.0 if is_buy else -1.0
                    entry = float(rec["entry_price"]); exit_price = float(w["Close"].iloc[-1])
                    y, net, outcome, cnt = _resolve_label(spec, sgn, entry, w["Open"].values, w["High"].values, w["Low"].values,
                                                          w["Close"].values, rec.get("atr"))
                except Exception:
                    continue
                rec.update({"resolved": True, "outcome_date": today.isoformat(), "exit_price": exit_price,
                            "return_pct": round((exit_price / entry - 1.0) * 100.0, 3), "net_return_pct": round(net, 3),
                            "directional_candles": cnt, "outcome": outcome, "correct": outcome == "success"})
                updated = True
                same_scorer = rec.get("scorer") == _active_feature_set()
                if outcome in ("success", "failure") and same_scorer:
                    ms = rec.get("model_scores") or {"knn": rec.get("k"), "rf": rec.get("rf"), "lr": rec.get("lr")}
                    for key in ("knn", "rf", "lr"):
                        sc = ms.get(key)
                        if sc is None:
                            continue
                        self._record_confusion(stats["live"].setdefault(key, self._empty_stat_block()), float(sc) >= 50.0, outcome == "success")
                        stats_changed = True
                self.log(f"Outcome — {rec['ticker']} ({rec['direction'].upper()}, {spec['type']} {hh}d): {net:+.2f}% net → {outcome.upper()}")
                if rec.get("features") and same_scorer:
                    self._append_feedback(rec["features"], 1 if outcome == "success" else 0, is_buy=is_buy)
            if updated:
                self._save_signal_log(records)
            if stats_changed:
                self._save_model_stats(stats)
                self.root.after(0, self._refresh_stats_panel)
        except Exception as exc:
            self.log(f"Outcome processing warning: {type(exc).__name__}: {exc}")

    def _live_context(self):
        """Market context for the live scan, built from the one-year downloads of every stock plus the Nifty index."""
        try:
            closes = pd.DataFrame({s: d["Close"] for s, d in self.ticker_df_cache.items() if d is not None and len(d)}).sort_index()
            idx = yf.download("^NSEI", period="1y", interval="1d", progress=False, auto_adjust=False, threads=False)
            if idx is None or idx.empty:
                return None
            if isinstance(idx.columns, pd.MultiIndex):
                idx.columns = idx.columns.get_level_values(0)
            idx.index = pd.to_datetime(idx.index).tz_localize(None).normalize()
            return _MarketContext(closes, idx[["Open", "High", "Low", "Close"]].astype(float).dropna())
        except Exception as exc:
            self.log(f"Market context unavailable: {type(exc).__name__}: {exc}")
            return None

    def _score_candidate(self, t, is_buy, df, ctx, sw):
        feat, atr = None, None
        try:
            if ctx is not None:
                feat = self.extract_feature_vector(df, ctx.for_symbol(t, df.index).iloc[-1].values)
            h_, l_, c_ = df["High"].astype(float), df["Low"].astype(float), df["Close"].astype(float)
            tr = pd.concat([h_ - l_, (h_ - c_.shift()).abs(), (l_ - c_.shift()).abs()], axis=1).max(axis=1)
            atr = float(tr.rolling(14).mean().iloc[-1])
        except Exception:
            pass
        k = rf = lr = 50.0
        if feat is not None:
            k, rf, lr = self.get_knn(feat, is_buy), self.get_pattern_rf(feat, is_buy), self.get_pattern_lr(feat, is_buy)
        score = k * sw["k"] + rf * sw["rf"] + lr * sw["lr"]
        self._log_signal(t, "buy" if is_buy else "sell", df["Close"].iloc[-1], k, rf, lr, score, feat, atr)
        return {"t": t, "tot": score, "k": k, "rf": rf, "lr": lr}





def _resolve_label(spec, sgn, entry, o, h, l, c, atr):
    """Outcome of one trade for a scorer's own target. Returns (label 0/1, net return %, outcome word, candle count or None).
    Identical in meaning to the vectorised labels used in training (see _labels)."""
    typ, n, cost = spec["type"], int(spec["h"]), float(spec.get("cost_pct", 0.0) or 0.0)
    o, h, l, c = (np.asarray(a, float)[:n] for a in (o, h, l, c))
    net = sgn * (c[n - 1] / entry - 1.0) * 100.0 - cost
    if typ == "return":
        y = net > 0; return int(y), net, ("success" if y else "failure"), None
    if typ == "candle":
        cnt = int(((c > o) if sgn > 0 else (c < o)).sum()); thr = int(np.ceil(0.75 * n)); y = cnt >= thr
        return int(y), net, ("success" if y else ("partial" if cnt == thr - 1 else "failure")), cnt
    if atr is None or not np.isfinite(atr):
        y = net > 0; return int(y), net, ("success" if y else "failure"), None
    y = 0
    for d in range(n):
        if sgn > 0: ht, hs = h[d] >= entry + atr, l[d] <= entry - atr
        else:       ht, hs = l[d] <= entry - atr, h[d] >= entry + atr
        if ht and not hs: y = 1; break
        if hs: break
    return int(y), net, ("success" if y else "failure"), None


# ── ENTRY POINT SYSTEM execution ──────────────────────────────────────────────


class _ImmediateRoot:
    """Compatibility shim for the original worker's root.after callbacks."""
    def after(self, _delay, callback=None):
        if callback is not None:
            return callback()

class _ProgressAdapter:
    def __init__(self, widget): self.widget = widget
    def configure(self, value=None, **kwargs):
        if value is not None:
            self.widget.progress(max(0.0, min(1.0, float(value) / 100.0)))

class _ValueAdapter:
    def __init__(self, value=""): self.value=value
    def set(self, value): self.value=value

class StreamlitScanner(StockAnalyticsGUI):
    """Headless adapter around the original scanner engine."""
    def __init__(self, progress_widget=None, status_widget=None, log_widget=None):
        self.root = _ImmediateRoot()
        self.current_theme = "DARK"
        self.ticker_df_cache = {}
        self._knn_mtime = self._knn_model = self._knn_X = self._knn_Y = None
        self._rf_mtime = self._rf_model = None
        self._nn_mtime = self._nn_model = None
        self.progress = _ProgressAdapter(progress_widget) if progress_widget else None
        self._status_widget = status_widget
        self._log_widget = log_widget
        self.logs = []
        self.buys, self.sells = [], []
        self.fno_data = {"status":"idle"}
        self.fno_message = "Select a candidate to see its option-chain read"
        self.chart_title_var = _ValueAdapter("Select a ticker to view chart")
        self.fig = Figure(figsize=(12, 6), dpi=110, facecolor=BG_CHART)
        self.ax = self.fig.add_subplot(111, facecolor=BG_CHART)
        self.ax2 = self.ax.twinx()
        class _Canvas:
            def draw(inner_self): pass
        self.canvas = _Canvas()

    def log(self, msg):
        stamp = time.strftime('%H:%M:%S')
        self.logs.append(f"{stamp}  {msg}")
        if self._log_widget is not None:
            self._log_widget.text("\n".join(self.logs[-12:]))

    def set_status(self, text, color=None):
        if self._status_widget is not None:
            self._status_widget.markdown(f"**{text.strip()}**")

    def _inject(self, x, buy):
        # Candidate rows are collected by worker() and rendered from its final lists.
        pass

    def _finalize(self, buys, sells):
        self.buys = sorted(buys, key=lambda d: d.get('tot', 0), reverse=True)
        self.sells = sorted(sells, key=lambda d: d.get('tot', 0), reverse=True)
        self.set_status(f"SCAN COMPLETE — {len(self.buys)} bullish, {len(self.sells)} bearish")
        self.log(f"Scan complete — {len(self.buys)} bullish, {len(self.sells)} bearish signals found.")

    def _show_fno_message(self, msg, color=None):
        self.fno_message = msg
        self.fno_data = {"status":"message", "message":msg}

    def _update_fno_panel(self, data):
        self.fno_data = data


def _env_fingerprint():
    import sklearn
    return {"python": sys.version.split()[0], "platform": platform.system(),
            "sklearn": sklearn.__version__, "joblib": joblib.__version__,
            "numpy": np.__version__, "river": getattr(__import__('river'), '__version__', 'unknown')}


def _write_env_fingerprint():
    try:
        (SIGNAL_HISTORY_DIR / "env_fingerprint.json").write_text(json.dumps(_env_fingerprint(), indent=2))
    except Exception:
        pass


def _self_heal_original_environment():
    """Saved models are Python pickles, which break across library versions. If the library
    versions CHANGED since the models were saved, clear them so they are retrained cleanly
    instead of crashing. A missing fingerprint means 'nothing saved against an older
    environment', so it is recorded, never treated as a change."""
    env_path = SIGNAL_HISTORY_DIR / "env_fingerprint.json"
    try:
        current = _env_fingerprint()
    except Exception:
        return
    previous = _read_json(env_path, {})
    if not previous:
        _write_env_fingerprint()
        return
    if any(current.get(k) != previous.get(k) for k in current):
        for fs in FEATURE_SETS:
            for side in ("BUY", "SELL"):
                p = _sp(fs, side)
                for f in (p["rf"], p["lr"], p["buffer"], p["spec"]):
                    try:
                        if f.exists(): f.unlink()
                    except Exception:
                        pass
            p = _sp(fs)
            for f in (p["stats"],):
                try:
                    if f.exists(): f.unlink()
                except Exception:
                    pass
        _write_env_fingerprint()



# ══════════════════════════════════════════════════════════════════════════════
#  EXCEL EXPORT — every statistic shown on a tab, as real numbers in a tidy workbook
# ══════════════════════════════════════════════════════════════════════════════
_XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _build_excel(sheets):
    """sheets: list of (sheet name, DataFrame, {column: Excel number format}) → .xlsx bytes."""
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    buf = io.BytesIO()
    used = set()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df, fmts in sheets:
            nm = _re.sub(r"[\[\]\*\?/\\:]", "-", name)[:31]
            while nm in used:
                nm = nm[:28] + "~" + str(len(used))
            used.add(nm)
            df = df.copy()
            df.to_excel(xw, sheet_name=nm, index=False)
            ws = xw.sheets[nm]
            for c in ws[1]:
                c.font = Font(bold=True, color="FFFFFF")
                c.fill = PatternFill("solid", fgColor="1E2D3D")
                c.alignment = Alignment(vertical="center", wrap_text=True)
            ws.freeze_panes = "A2"
            for j, col in enumerate(df.columns, 1):
                vals = [len(str(v)) for v in df[col].head(300).tolist() if v is not None]
                ws.column_dimensions[get_column_letter(j)].width = min(70, max(len(str(col)), max(vals or [0])) + 3)
                fmt = (fmts or {}).get(col)
                if fmt:
                    for r in range(2, ws.max_row + 1):
                        ws.cell(row=r, column=j).number_format = fmt
    return buf.getvalue()


def _excel_button(label, sheets_fn, filename, key):
    try:
        data = _build_excel(sheets_fn())
    except ImportError:
        st.warning("Excel export needs the 'openpyxl' package. Add a line `openpyxl` to your requirements.txt and redeploy.")
        return
    except Exception as exc:
        st.error(f"Could not build the Excel file: {type(exc).__name__}: {exc}")
        return
    st.download_button(label, data, file_name=filename, mime=_XLSX_MIME, key=key)


def _model_block_rows(stats, section, scorer_name, section_label):
    rows = []
    for key, nm in (("knn", "KNN"), ("rf", "Adaptive RF"), ("lr", "Logistic regression")):
        b = (stats.get(section) or {}).get(key) or {}
        tp, fp, tn, fn = (b.get(k, 0) for k in ("tp", "fp", "tn", "fn"))
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        rows.append({"Scorer": scorer_name, "Section": section_label, "Model": nm, "F1": b.get("last_f1"),
                     "Precision": prec, "Recall": rec, "TP": tp, "FP": fp, "TN": tn, "FN": fn, "Samples": tp + fp + tn + fn})
    return rows


def _live_signal_sheets():
    """Real signals the scanner has flagged and how they turned out — exists even before any backtest."""
    recs = _read_json(SIGNAL_LOG_PATH, [])
    if not recs:
        return []
    df = pd.DataFrame(recs)
    for c in ("ticker", "direction", "signal_date", "entry_price", "k", "rf", "lr", "tot", "scorer", "resolved", "outcome",
              "outcome_date", "exit_price", "return_pct", "net_return_pct", "directional_candles", "label_spec"):
        if c not in df.columns:
            df[c] = None
    df["scorer"] = df["scorer"].fillna("legacy (before scorer tagging)")
    df["outcome"] = np.where(df["resolved"].fillna(False).astype(bool), df["outcome"].fillna("resolved"), "pending")
    df["label_spec"] = df["label_spec"].apply(lambda s: f"{s['type']} {s['h']}d" if isinstance(s, dict) else "candle 4d")
    log = df[["ticker", "direction", "signal_date", "entry_price", "k", "rf", "lr", "tot", "scorer", "label_spec", "outcome", "outcome_date",
              "exit_price", "return_pct", "net_return_pct", "directional_candles"]].copy()
    log.columns = ["Ticker", "Direction", "Signal date", "Entry price", "KNN score", "RF score", "LR score", "Composite score",
                   "Scorer", "Target", "Outcome", "Outcome date", "Exit price", "Return % (price)", "Net return % (after costs, direction-adjusted)",
                   "Directional candles"]
    res = df[df["outcome"].isin(["success", "partial", "failure"])]
    summ = []
    for (sc_, dr), g in res.groupby(["scorer", "direction"]):
        n = len(g); s = int((g["outcome"] == "success").sum())
        summ.append({"Scorer": sc_, "Direction": dr, "Resolved signals": n, "Success": s,
                     "Partial": int((g["outcome"] == "partial").sum()), "Failure": int((g["outcome"] == "failure").sum()),
                     "Success rate": s / n if n else None, "Avg return % (price)": float(g["return_pct"].mean()),
                     "Avg net return % (after costs)": float(g["net_return_pct"].mean()) if "net_return_pct" in g and g["net_return_pct"].notna().any() else None})
    out = [("Live signal log", log, {"Composite score": "0.0", "KNN score": "0", "RF score": "0", "LR score": "0",
                                     "Return % (price)": "0.00", "Entry price": "0.00", "Exit price": "0.00",
                                     "Net return % (after costs, direction-adjusted)": "0.00"})]
    if summ:
        out.insert(0, ("Live outcomes", pd.DataFrame(summ), {"Success rate": "0.0%", "Avg return % (price)": "0.00", "Avg net return % (after costs)": "0.00"}))
    return out


def _tab2_sheets(rep, hold):
    """Everything Tab 2 knows: the refined-vs-base backtest (if one has been run), stored model stats for both scorers,
    and the real live-signal record."""
    sheets = []
    scorer_now = FEATURE_SETS[_active_feature_set()]
    if rep is None:
        sheets.append(("Summary", pd.DataFrame([
            ("Backtest", "No AI backtest has been run yet — train the scorer in Tab 1 to add the backtest sheets"),
            ("Scanner gate", "Original 8-condition weekly/monthly Heikin-Ashi gate (unchanged)"), ("Scorer in force", scorer_now)],
            columns=["Item", "Value"]), {}))
    else:
        v = rep["verdict"]
        summ = [("Verdict", v["headline"])] + [("Detail", d) for d in v.get("details", [])] + [
            ("Run at", rep["run_at"]), ("Development period", f"{rep['dev_from']} → {rep['hold_start']}"),
            ("Untouched holdout period", f"{rep['hold_start']} → {rep['data_to']}"), ("Stocks", rep["stocks"]),
            ("Stock-days in the learning panel", rep["rows"]), ("Gate signals BUY", rep["gate_buy"]), ("Gate signals SELL", rep["gate_sell"]),
            ("Round-trip cost assumed (%)", rep["cost_pct"]), ("Scanner gate", "Original 8-condition weekly/monthly Heikin-Ashi gate (unchanged)"),
            ("Scorer in force", scorer_now),
            ("Method", "Settings chosen by walk-forward on development data only; models trained on development data score the newest 20% of dates once.")]
        sheets.append(("Summary", pd.DataFrame(summ, columns=["Item", "Value"]), {}))
        cfg_rows = []
        for side in ("SELL", "BUY"):
            c = rep["config"][side]; sp = _scorer_spec("refined", side) or {}
            cfg_rows.append({"Side": side, "Target": LABEL_TEXT[c["type"]], "Holding days": c["h"],
                             "Learns from": "every stored day + gate flag" if c["universe"] == "all" else "gate days only",
                             "Study t-stat": c["study_t"], "Study uplift (pts)": c["study_uplift"], "Study uplift per day": c.get("study_per_day"),
                             "Features kept": len(c.get("selected", [])), "Kept features": ", ".join(FEATURE_LABELS.get(k, k) for k in c.get("selected", [])),
                             "Validated on holdout": bool(sp.get("validated"))})
        sheets.append(("Chosen settings", pd.DataFrame(cfg_rows), {"Study t-stat": "0.00", "Study uplift (pts)": "0.00", "Study uplift per day": "0.000"}))
        names = [("Unscored gate (all signals)", "unscored"), ("Base scorer · top third", "base_top"), ("Base scorer · middle third", "base_mid"),
                 ("Base scorer · bottom third", "base_bottom"), ("Refined scorer · top third", "ref_top"),
                 ("Refined scorer · middle third", "ref_mid"), ("Refined scorer · bottom third", "ref_bottom")]
        rows = []
        for side in ("SELL", "BUY"):
            h = rep["holdout"].get(side)
            if not h:
                continue
            for lab, k in names:
                x = h["groups"][k]
                rows.append({"Side": side, "Group": lab, "Signals": x["signals"], "Hit the target": x["success"], "Success rate": x["success_rate"],
                             "Avg net return (%)": x["avg_net"], "Median net return (%)": x["median_net"], "Win rate (net > 0)": x["win_net"],
                             "Symbols": x["symbols"]})
            a, b = h["groups"]["ref_top"], h["groups"]["base_top"]
            rows.append({"Side": side, "Group": "Refined − Base (top third)", **{k2: ((a[k1] - b[k1]) if a[k1] is not None and b[k1] is not None else None)
                         for k2, k1 in (("Signals", "signals"), ("Hit the target", "success"), ("Success rate", "success_rate"),
                                        ("Avg net return (%)", "avg_net"), ("Median net return (%)", "median_net"), ("Win rate (net > 0)", "win_net"))}})
        sheets.append(("Holdout statistics", pd.DataFrame(rows), {"Success rate": "0.0%", "Win rate (net > 0)": "0.0%", "Avg net return (%)": "0.00",
                                                                  "Median net return (%)": "0.00"}))
        cr = [{"Side": s, "Scorer": nm, "Rank corr. with net return": rep["holdout"][s]["corr"][k]["rho_net"],
               "Rank corr. with success": rep["holdout"][s]["corr"][k]["rho_success"], "p-value (success)": rep["holdout"][s]["corr"][k]["p_success"]}
              for s in ("SELL", "BUY") if rep["holdout"].get(s) for k, nm in (("base", "Base"), ("ref", "Refined"))]
        if cr:
            sheets.append(("Score vs outcome", pd.DataFrame(cr), {c: "0.000" for c in ("Rank corr. with net return", "Rank corr. with success", "p-value (success)")}))
        wf = [{"Side": s, **w} for s in ("SELL", "BUY") for w in rep["walk_forward"].get(s, [])]
        if wf:
            sheets.append(("Walk-forward folds", pd.DataFrame(wf), {"top_success": "0.0%", "rest_success": "0.0%", "top_net": "0.00", "rest_net": "0.00", "t": "0.00"}))
        sheets.append(("Label & horizon study", pd.DataFrame(rep["study_all"]), {c: "0.00" for c in ("top_net", "rest_net", "uplift", "t")}))
        fw = [{"Side": s, "Feature": FEATURE_LABELS.get(k, k), "Group": FEATURE_GROUP.get(k, ""), "Weight (standardised)": w}
              for s in ("SELL", "BUY") for k, w in sorted((rep["config"][s].get("coefficients") or {}).items(), key=lambda kv: -abs(kv[1]))]
        if fw:
            sheets.append(("Feature weights", pd.DataFrame(fw), {"Weight (standardised)": "0.000"}))
        if len(hold):
            sc_cols = {c: "0.0" for c in hold.columns if c.startswith(("score_", "ref_", "base_"))}
            sc_cols.update({"net": "0.00", "entry": "0.00"})
            sheets.append(("Holdout signals", hold, sc_cols))
    rows = []
    for fs in FEATURE_SETS:
        stt = _read_json(_sp(fs)["stats"], {})
        rows += _model_block_rows(stt, "history", FEATURE_SETS[fs], "Holdout (stored with scorer)")
        rows += _model_block_rows(stt, "live", FEATURE_SETS[fs], "Live real-signal outcomes")
    sheets.append(("Model stats (stored)", pd.DataFrame(rows), {"F1": "0.000", "Precision": "0.000", "Recall": "0.000"}))
    sheets += _live_signal_sheets()
    audit = _read_json(SCORER_AUDIT_PATH, [])
    if audit:
        sheets.append(("Scorer changes", pd.DataFrame(audit), {}))
    return sheets


def _scan_sheets(scanner, result):
    sw = load_score_weights()
    info = (_read_json(_sp(None, "SELL")["spec"], None) or _read_json(_sp(None, "BUY")["spec"], None) or {})
    buys = sorted(result["buys"], key=lambda d: d.get("tot", 0), reverse=True)
    sells = sorted(result["sells"], key=lambda d: d.get("tot", 0), reverse=True)
    def pick_df(rows):
        return pd.DataFrame([{"Rank": i, "Ticker": x["t"], "Score": x.get("tot"), "KNN": x.get("k"), "RF": x.get("rf"), "LR": x.get("lr")}
                             for i, x in enumerate(rows, 1)], columns=["Rank", "Ticker", "Score", "KNN", "RF", "LR"])
    avg = lambda rows: round(float(np.mean([r["tot"] for r in rows])), 2) if rows else None
    stamp = result.get("stamp")
    summary = [("Scan time", datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H:%M:%S") if stamp else ""),
               ("Source", "Session cache" if result.get("cached") else "Fresh scan"),
               ("Gate", "Original 8-condition weekly/monthly Heikin-Ashi gate (unchanged)"),
               ("Scorer in force", FEATURE_SETS[_active_feature_set()]), ("Scorer trained", info.get("trained_at", "not trained")), ("Bullish candidates", len(buys)), ("Bearish candidates", len(sells)),
               ("Average bullish score", avg(buys)), ("Average bearish score", avg(sells)),
               ("Score = KNN × w + RF × w + LR × w", f"weights KNN {sw['k']:.3f} · RF {sw['rf']:.3f} · LR {sw['lr']:.3f}"),
               ("SELL scorer validated on holdout", bool((_scorer_spec(_active_feature_set(), "SELL") or {}).get("validated"))),
               ("BUY scorer validated on holdout", bool((_scorer_spec(_active_feature_set(), "BUY") or {}).get("validated")))]
    stats = scanner._load_model_stats()
    name = FEATURE_SETS[_active_feature_set()]
    mrows = _model_block_rows(stats, "history", name, "History (held-out, stored with scorer)") + \
            _model_block_rows(stats, "live", name, "Live real-signal outcomes")
    weights = pd.DataFrame([{"Model": "KNN", "Weight": sw["k"]}, {"Model": "Adaptive RF", "Weight": sw["rf"]},
                            {"Model": "Logistic regression", "Weight": sw["lr"]}])
    sc_fmt = {"Score": "0.0", "KNN": "0", "RF": "0", "LR": "0"}
    sheets = [("Scan summary", pd.DataFrame(summary, columns=["Item", "Value"]), {}),
              ("Bullish picks", pick_df(buys), sc_fmt), ("Bearish picks", pick_df(sells), sc_fmt),
              ("Model performance", pd.DataFrame(mrows), {"F1": "0.000", "Precision": "0.000", "Recall": "0.000"}),
              ("Score weights", weights, {"Weight": "0.000"})]
    fno = st.session_state.get("tp_fno_data") or {}
    tk = (st.session_state.get("tp_chart_key") or (None, None))[0]
    if fno.get("status") == "ok" and tk:
        label = {"type": "Option type", "strike": "Strike", "delta": "Delta", "premium": "Premium (settlement)", "expiry": "Expiry",
                 "oi": "Open interest", "oi_signal": "OI signal", "pcr": "PCR (near-the-money)", "lot": "Lot size",
                 "cost": "1 lot cost", "as_of": "Bhavcopy as of"}
        sheets.append(("F&O snapshot", pd.DataFrame([("Candidate", tk[1])] + [(label[k], fno.get(k)) for k in label if k in fno],
                                                    columns=["Item", "Value"]), {}))
    if tk:
        d = scanner.ticker_df_cache.get(tk[1])
        if d is not None and len(d):
            cd = d[["Open", "High", "Low", "Close", "Volume"]].copy()
            cd["EMA 50"] = cd["Close"].ewm(span=50).mean(); cd["EMA 100"] = cd["Close"].ewm(span=100).mean()
            cd = cd.tail(90).reset_index()
            cd.iloc[:, 0] = pd.to_datetime(cd.iloc[:, 0]).dt.strftime("%Y-%m-%d")
            cd.columns = ["Date"] + list(cd.columns[1:])
            sheets.append((f"Chart data {tk[1]}"[:31], cd, {c: "0.00" for c in ("Open", "High", "Low", "Close", "EMA 50", "EMA 100")}))
    return sheets


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 (data store + AI training) and TAB 2 (AI scorer vs old scorer, on unseen data)
# ══════════════════════════════════════════════════════════════════════════════
_BACKUP_DIRS = ["historical_5y", "ai_models", "signal_history"]
SCORER_AUDIT_PATH = SIGNAL_HISTORY_DIR / "scorer_audit_log.json"


def _clear_today_scan_cache():
    try:
        for p in CACHE_DIR.glob(f"scan_{date.today().isoformat()}_*.json"):
            p.unlink()
    except Exception:
        pass


def _set_active_scorer(fs, note=""):
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    SCORER_CONFIG_PATH.write_text(json.dumps({"feature_set": fs, "changed_at": now}))
    audit = _read_json(SCORER_AUDIT_PATH, [])
    audit.append({"at": now, "action": f"scorer → {FEATURE_SETS[fs]}", "note": note})
    try:
        SCORER_AUDIT_PATH.write_text(json.dumps(audit, indent=2))
    except Exception:
        pass
    _clear_today_scan_cache()


def _make_backup_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for d in _BACKUP_DIRS:
            for p in Path(d).rglob("*"):
                if p.is_file():
                    z.write(p, p.as_posix())
    return buf.getvalue()


def _restore_backup_zip(data):
    n = 0
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            parts = Path(info.filename).parts
            if info.is_dir() or not parts or parts[0] not in _BACKUP_DIRS or ".." in parts or Path(info.filename).is_absolute():
                continue
            dest = Path(*parts); dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(info)); n += 1
    return n


def _show_initial_scanner_tab():
    st.subheader("Stored five-year history")
    if st.session_state.get("tp_ai_train_requested"):
        st.info("▶ Training started — it is running in **Tab 2 · Backtesting Performance**. "
                "If the page did not switch automatically, click that tab.")
    meta, rows = _historical_cache_summary()
    total = len(TICKER_LIST)
    full    = [r for r in rows if r["state"] == "ok"]
    short   = [r for r in rows if r["state"] == "short"]
    skipped = [r for r in rows if r["state"] == "skipped"]
    pending = [r for r in rows if r["state"] == "pending"]
    usable  = full + short
    newest = max([r["last_date"] for r in usable if r.get("last_date")] or [None]) if usable else None
    since = (meta.get("last_full_refresh") or meta.get("last_download") or "Never")[:16].replace("T", " ")

    idx_ok = INDEX_PATH.exists()
    _chip_strip([("Stored files", f"{len(usable)} / {total}", ACCENT_BUY if len(usable) else None),
                 ("Pending (never tried)", len(pending), GOLD if pending else None),
                 ("Skipped (can't be used)", len(skipped), ACCENT_SEL if skipped else None),
                 ("Nifty 50 index", "stored" if idx_ok else "MISSING", ACCENT_BUY if idx_ok else ACCENT_SEL),
                 ("Stored since", since, None), ("Newest stored candle", newest or "—", None)])
    st.caption("Stored files are reused on every run and are never replaced automatically. Only the buttons below download "
               f"anything: pending symbols (never fetched), skipped ones (retry), or a full fresh refresh. "
               f"Full history = {HIST_MIN_ROWS_FULL}+ candles ({len(full)} stocks); {HIST_MIN_ROWS_USABLE}+ is kept and flagged "
               f"({len(short)} stocks). Files live in historical_5y/.")

    last = st.session_state.get("tp_dl_result")
    if last:
        msg = (f"Last download: {last['downloaded']} full, {last['short']} short-history, skipped {len(last['skipped'])}.")
        (st.success if not last["skipped"] else st.info)(msg)

    progress = st.progress(0.0)
    status = st.empty()

    def run_download(symbols, full_refresh=False):
        def update(frac, symbol):
            progress.progress(frac)
            status.caption(f"Processing {symbol} · {int(frac * 100)}%")
        with st.spinner("Downloading five-year daily OHLCV history…"):
            res = _download_five_year_history(symbols, update, full_refresh=full_refresh)
        st.session_state.tp_dl_result = {"downloaded": len(res["downloaded"]), "short": len(res["short"]), "skipped": res["skipped"]}
        st.rerun()

    b1, b2 = st.columns(2)
    with b1:
        if st.button(f"Download pending symbols ({len(pending)})" + ("" if idx_ok else " + Nifty index"), type="primary",
                     disabled=len(pending) == 0 and idx_ok):
            run_download([r["symbol"] for r in pending])
    with b2:
        if st.button(f"Retry skipped symbols ({len(skipped)})", disabled=len(skipped) == 0,
                     help="Skipped symbols are normally left alone for 24 hours. Use this to force another attempt."):
            run_download([r["symbol"] for r in skipped])

    with st.expander("⟳ Replace the stored data with a fresh 5-year download"):
        st.caption("This re-downloads every stock and replaces the stored files. A file is only overwritten if its new download "
                   "is valid, so a failed refresh never destroys good data. Takes a few minutes.")
        ok = st.checkbox("Yes, replace all stored five-year files with a fresh download", key="refresh_confirm")
        if st.button("Download fresh 5-year data for all symbols", disabled=not ok, key="refresh_all"):
            run_download(list(TICKER_LIST), full_refresh=True)

    if skipped or short:
        with st.expander(f"Symbols excluded or flagged ({len(skipped)} skipped, {len(short)} short-history)"):
            if skipped:
                st.markdown("**Skipped — not used for training**")
                _table(pd.DataFrame([{"Symbol": r["symbol"], "Rows": r["rows"], "Last candle": r["last_date"], "Reason": r["reason"]} for r in skipped]))
            if short:
                st.markdown("**Short history — usable, fewer than 200 candles**")
                _table(pd.DataFrame([{"Symbol": r["symbol"], "Rows": r["rows"], "Last candle": r["last_date"]} for r in short]))

    with st.expander("💾 Back up / restore stored data and AI state"):
        st.caption("On some hosts (for example Streamlit Community Cloud) the app's disk can be reset when the app restarts, sleeps "
                   "or is redeployed — that is the usual reason stored data seems to vanish. Download a backup after a refresh or "
                   "training, and restore it here later (or commit the historical_5y/, ai_models/ and signal_history/ folders to "
                   "your GitHub repo so they ship with the app).")
        if st.button("Prepare backup ZIP", key="prep_backup"):
            st.session_state.tp_backup_bytes = _make_backup_zip()
        if st.session_state.get("tp_backup_bytes"):
            st.download_button("⬇ Download backup ZIP", st.session_state.tp_backup_bytes,
                               file_name=f"tpscanner_backup_{date.today().isoformat()}.zip", mime="application/zip")
        up = st.file_uploader("Restore from a backup ZIP", type="zip", key="restore_zip")
        if up is not None and st.button("Restore this backup", key="do_restore"):
            try:
                n = _restore_backup_zip(up.getvalue())
                st.session_state.pop("tp_backup_bytes", None)
                st.success(f"Restored {n} files.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not restore: {exc}")

    st.markdown("---")
    st.subheader("AI scorer")
    fs = _active_feature_set()
    sp = {s: _scorer_spec(fs, s) for s in ("SELL", "BUY")}
    trained = any(sp.values())
    first = next((v for v in sp.values() if v), None)
    _chip_strip([("Gate", "Original 8-condition (unchanged)", None), ("Scorer in force", FEATURE_SETS[fs], None),
                 ("Trained", first["trained_at"][:16].replace("T", " ") if first else "Not trained", ACCENT_BUY if first else GOLD),
                 ("Validated on unseen data", " · ".join(f"{s} {'✓' if sp[s] and sp[s].get('validated') else '✗'}" for s in ("SELL", "BUY")) if trained else "—", None)])
    st.caption("The gate is never changed. The AI scores the candidates it produces, separately for BUY and SELL. In one run it: learns market-wide "
               "context (Nifty trend and volatility, breadth, sector strength) and 23 smart-money / pre-breakout pattern features alongside the "
               "original 18; tests label types and holding periods on past data only; keeps just the few features that earn their place; "
               "learns from every stored day as well as gate days; and finally scores a held-back newest 20% of dates it never touched, "
               "against the old scorer. Takes a few minutes.")
    c_cost, _ = st.columns([1, 3])
    cost = c_cost.number_input("Round-trip trading cost (%)", min_value=0.0, max_value=2.0, value=float(_cost_pct()), step=0.05, key="cost_in",
                               help="Subtracted from every trade's return when the AI is trained and tested. 0.15% is a rough allowance for brokerage, taxes and slippage on liquid stocks.")
    if abs(cost - _cost_pct()) > 1e-9:
        SETTINGS_PATH.write_text(json.dumps({"cost_pct": float(cost)}))
    if len(usable) < HIST_MIN_USABLE_FOR_GATE:
        st.warning(f"Only {len(usable)} stocks have stored history; at least {HIST_MIN_USABLE_FOR_GATE} are needed before training.")
    elif not idx_ok:
        st.warning("The Nifty 50 index history is missing — press 'Download pending symbols' above first (market context needs it).")
    elif pending:
        st.caption(f"{len(pending)} stocks are still pending and will be left out of training.")
    if st.button("🧠 Train AI scorer on stored 5-year data & backtest →", type="primary", key="train_ai",
                 disabled=len(usable) < HIST_MIN_USABLE_FOR_GATE or not idx_ok):
        st.session_state.tp_ai_train_requested = True
        st.session_state.tp_goto_tab2 = True
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — REFINED vs BASE scorer, judged on the untouched holdout
# ══════════════════════════════════════════════════════════════════════════════
def _scorer_spec(fs, side):
    p = _sp(fs, side)["spec"]
    return _read_json(p, None)


def _scorer_banner():
    fs = _active_feature_set()
    sp = {s: _scorer_spec(fs, s) for s in ("SELL", "BUY")}
    first = next((v for v in sp.values() if v), None)
    if first:
        flags = " · ".join(f"{s}: {'validated ✓' if sp[s] and sp[s].get('validated') else 'not validated ✗'}" for s in ("SELL", "BUY"))
        st.info(f"**Scorer in force: {FEATURE_SETS[fs]}** — trained {first['trained_at'][:16].replace('T', ' ')} · {flags}. "
                "The scanner gate itself is the original 8-condition gate, unchanged.")
    else:
        st.warning(f"**Scorer in force: {FEATURE_SETS[fs]} — NOT TRAINED YET.** Candidates will all score a neutral 50 until it is trained in Tab 1. "
                   "The scanner gate itself is the original 8-condition gate, unchanged.")
    return fs


def _load_ai_report():
    rep = _read_json(AI_REPORT_PATH, None)
    if not rep or "holdout" not in rep or "config" not in rep:
        return None, None
    try:
        hold = pd.read_csv(AI_SIGNALS_PATH)
    except Exception:
        hold = pd.DataFrame()
    return rep, hold


def _run_ai_training_ui():
    progress = st.progress(0.0)
    status = st.empty()
    def cb(frac, msg):
        progress.progress(min(max(frac, 0.0), 1.0))
        status.caption(f"AI training · {msg}")
    try:
        with st.spinner("Building features, running the study, training per-side models and testing on the untouched holdout…"):
            rep = run_ai_training(cb)
        status.success(f"Done — {rep['rows']:,} stock-days, {rep['gate_buy']} BUY / {rep['gate_sell']} SELL gate signals; holdout from {rep['hold_start']}.")
        return True
    except Exception as exc:
        status.error(f"AI training stopped: {type(exc).__name__}: {exc}")
        return False


def _fmt_stat(v, kind, diff=False):
    if v is None:
        return "—"
    if kind == "int":  return f"{v:+d}" if diff else f"{v:d}"
    if kind == "pct":  return f"{v*100:+.1f} pts" if diff else f"{v:.1%}"
    return f"{v:+.2f} pts" if diff else f"{v:+.2f}%"


_SIDE_ROWS = [("Signals", "signals", "int"), ("Hit the target", "success", "int"), ("Success rate", "success_rate", "pct"),
              ("Avg net return (after costs)", "avg_net", "ret"), ("Median net return", "median_net", "ret"),
              ("Win rate (net return > 0)", "win_net", "pct"), ("Symbols with signals", "symbols", "int")]


def _side_stats_table(g):
    rows = []
    for label, key, kind in _SIDE_ROWS:
        a, b, r = g["unscored"].get(key), g["base_top"].get(key), g["ref_top"].get(key)
        d = (r - b) if (r is not None and b is not None) else None
        rows.append({"Metric": label, "Unscored gate (all)": _fmt_stat(a, kind), "Base scorer · top third": _fmt_stat(b, kind),
                     "Refined scorer · top third": _fmt_stat(r, kind), "Refined − Base": _fmt_stat(d, kind, diff=True)})
    return pd.DataFrame(rows)


def _make_pick_chart(sig, title, ylim):
    bg, fg = "#131920", "#d1d4dc"
    fig = Figure(figsize=(7, 4.2), dpi=100, facecolor=bg)
    ax = fig.add_subplot(111, facecolor=bg)
    n = len(sig)
    d = pd.to_datetime(sig["date"]) if n else pd.Series([], dtype="datetime64[ns]")
    for flag, color, marker, label in ((1, "#089981", "o", "Hit target"), (0, "#f23645", "x", "Missed")):
        m = (sig["y"] == flag) if n else []
        cnt = int(m.sum()) if n else 0
        if cnt:
            ax.scatter(d[m], sig.loc[m, "net"], s=14 if marker == "o" else 20, c=color, marker=marker, alpha=0.7, linewidths=0.9, label=f"{label} ({cnt})")
        else:
            ax.scatter([], [], c=color, marker=marker, label=f"{label} (0)")
    ax.axhline(0, color="#787b86", linewidth=0.8)
    ax.set_ylim(*ylim)
    ax.set_title(title, color=fg, fontsize=10, fontweight="bold", loc="left")
    ax.set_ylabel("net return after costs, direction-adjusted (%)", color=fg, fontsize=8)
    ax.tick_params(colors=fg, labelsize=8)
    ax.grid(True, color="#1e2d3d", linewidth=0.5)
    for sp in ax.spines.values():
        sp.set_edgecolor("#1e2d3d")
    leg = ax.legend(loc="lower left", fontsize=8, facecolor=bg, edgecolor="#1e2d3d")
    for t in leg.get_texts():
        t.set_color(fg)
    fig.tight_layout()
    return fig


def _show_ai_tab():
    st.subheader("AI scorer · refined vs base, on an untouched holdout")
    flash = st.session_state.pop("tp_flash", None)
    if flash:
        st.success(flash)
    fs_now = _scorer_banner()
    if st.session_state.pop("tp_ai_train_requested", False):
        _run_ai_training_ui()

    rep, hold = _load_ai_report()
    _excel_button("⬇ Export all statistics to Excel", lambda: _tab2_sheets(rep, hold),
                  f"TPScanner_AI_stats_{date.today().isoformat()}.xlsx", "xl_ai")
    if rep is None:
        st.info("No AI backtest yet. In Tab 1 press **Train AI scorer on stored 5-year data** — it picks settings using past data only, "
                "then scores a held-back newest 20% of dates it never saw and compares the refined scorer with the old base scorer here.")
        return
    v = rep["verdict"]
    st.caption(f"Run {rep['run_at'][:16].replace('T', ' ')} · {rep['stocks']} stocks · {rep['rows']:,} stock-days · gate signals {rep['gate_buy']} BUY / {rep['gate_sell']} SELL · "
               f"development {rep['dev_from']} → {rep['hold_start']} · HOLDOUT {rep['hold_start']} → {rep['data_to']} (never used for any choice) · round-trip cost {rep['cost_pct']:.2f}%")
    banner = {"success": st.success, "error": st.error, "warning": st.warning}.get(v.get("level"), st.info)
    banner(f"**{v['headline']}**")
    for line in v.get("details", []):
        st.write("• " + line)

    st.markdown("#### What the AI chose, per side (using development data only)")
    rows = []
    for side in ("SELL", "BUY"):
        c = rep["config"][side]
        sp = _scorer_spec("refined", side)
        rows.append({"Side": side, "Target (label)": LABEL_TEXT[c["type"]], "Holding days": c["h"],
                     "Learns from": "every stored day + gate flag" if c["universe"] == "all" else "gate days only",
                     "Study t-stat": f"{c['study_t']:.2f}", "Features kept": len(c.get("selected", [])),
                     "Validated on holdout": "✓" if sp and sp.get("validated") else "✗"})
    _table(pd.DataFrame(rows))
    st.caption("The target and holding period were picked by the walk-forward study below, from past data only. Features kept = survivors of L1 selection "
               "out of 56 candidates (base + SMC/pattern + market context).")

    side = st.radio("Side", ["SELL", "BUY"], horizontal=True, key="ai_side")
    h = rep["holdout"].get(side)
    c = rep["config"][side]
    st.markdown(f"#### {side} · holdout results — target: {LABEL_TEXT[c['type']]}, {c['h']} days, after {rep['cost_pct']:.2f}% costs")
    if not h:
        st.info(f"Not enough {side} gate signals in the holdout period to judge.")
    else:
        g = h["groups"]
        _table(_side_stats_table(g))
        rows = []
        for fsn, nm in (("base", "Base scorer"), ("ref", "Refined scorer")):
            for t, tn in (("top", "Top third"), ("mid", "Middle third"), ("bottom", "Bottom third")):
                x = g[f"{fsn}_{t}"]
                rows.append({"Scorer": nm, "Tier": tn, "Signals": x["signals"],
                             "Success rate": f"{x['success_rate']:.1%}" if x["success_rate"] is not None else "—",
                             "Avg net return": f"{x['avg_net']:+.2f}%" if x["avg_net"] is not None else "—"})
        _table(pd.DataFrame(rows))
        st.caption(f"A useful scorer shows success and net return falling from top to bottom. Rank correlation of score with net return: "
                   f"base {h['corr']['base']['rho_net']:+.3f}, refined {h['corr']['ref']['rho_net']:+.3f}. Thirds are formed within this side's holdout signals.")
        sub = hold[hold["side"] == side] if len(hold) else hold
        if len(sub):
            ylim = (float(np.percentile(sub["net"], 1)) - 1, float(np.percentile(sub["net"], 99)) + 1)
            c1, c2 = st.columns(2)
            for col, key, nm in ((c1, "base", "BASE scorer"), (c2, "ref", "REFINED scorer")):
                with col:
                    top = sub[sub[f"tier_{key}"] == "top"]; x = g[f"{key}_top"]
                    st.pyplot(_make_pick_chart(top, f"{side} · {nm} · top-third success {x['success_rate']:.1%} of {x['signals']}", ylim), use_container_width=True)
            st.caption("Green = hit the target · red ✕ = missed. Same vertical scale on both charts; extremes beyond the 1st–99th percentile are clipped from view, not from the statistics.")

    wf = rep["walk_forward"].get(side, [])
    if wf:
        with st.expander(f"Walk-forward on development data — {side} (train on the past, test the next chunk, roll forward)"):
            _table(pd.DataFrame([{"Fold": w["fold"], "Test period": f"{w['from']} → {w['to']}", "Signals": w["signals"],
                                  "Top-third success": f"{w['top_success']:.1%}", "Rest success": f"{w['rest_success']:.1%}",
                                  "Top-third net": f"{w['top_net']:+.2f}%", "Rest net": f"{w['rest_net']:+.2f}%",
                                  "t-stat": f"{w['t']:.2f}" if w["t"] is not None else "—"} for w in wf]))
            st.caption("Each fold's models saw only data from before the test chunk (minus a purge gap so outcome windows can't overlap). "
                       "A real edge shows up in most folds, not just one.")
    coefs = c.get("coefficients") or {}
    if coefs:
        with st.expander(f"Features the AI kept for {side} and how the simple model uses them"):
            rows = [{"Feature": FEATURE_LABELS.get(k, k), "Group": FEATURE_GROUP.get(k, ""), "Weight (standardised)": f"{w:+.3f}",
                     "Effect on score": "raises" if w > 0 else "lowers"} for k, w in sorted(coefs.items(), key=lambda kv: -abs(kv[1]))]
            _table(pd.DataFrame(rows))
            st.caption("Weights are from the regularised logistic regression on standardised inputs, so they are comparable in size. They describe how the "
                       "model uses each feature, not proof that it causes anything.")
    with st.expander("Label & holding-period study (development data, walk-forward)"):
        st_rows = pd.DataFrame(rep["study"])
        if len(st_rows):
            st_rows = st_rows[st_rows["side"] == side].copy()
            st_rows["per_day"] = st_rows["uplift"] / st_rows["h"]
            _table(pd.DataFrame([{"Learns from": "every day" if r["universe"] == "all" else "gate days", "Target": LABEL_TEXT[r["label"]], "Days": int(r["h"]),
                                  "Out-of-fold signals": int(r["n"]), "Top-third net": f"{r['top_net']:+.2f}%", "Rest net": f"{r['rest_net']:+.2f}%",
                                  "Uplift": f"{r['uplift']:+.2f} pts", "Per day held": f"{r['per_day']:+.3f}", "t-stat": f"{r['t']:.2f}"}
                                 for _, r in st_rows.sort_values("t", ascending=False).iterrows()]))
        st.caption("Every combination of training data, target and holding period was scored by how much better the top third of out-of-fold candidates earned than "
                   "the rest, net of costs. The pick must clear t ≥ 2, then has the most uplift per day held. Overlapping windows make long horizons look stronger "
                   "than they are, which is why per-day uplift decides.")

    st.markdown("#### Decision")
    recommend = v.get("action") == "adopt"
    b1, b2 = st.columns(2)
    with b1:
        if st.button("✅ Use the REFINED scorer for the daily scan", type="primary" if recommend else "secondary",
                     disabled=fs_now == "refined", key="adopt_scorer"):
            _set_active_scorer("refined", note=f"backtest {rep['run_at']}: {v['headline']}")
            st.session_state.tp_flash = "The refined scorer is now in force. Today's cached scan was cleared — run a fresh scan in Tab 3."
            st.rerun()
    with b2:
        if st.button("↩ Revert to the BASE scorer (original 18 features)", type="secondary" if recommend else "primary",
                     disabled=fs_now == "base", key="revert_scorer"):
            _set_active_scorer("base", note="manual revert from Tab 2")
            st.session_state.tp_flash = "Reverted to the base scorer. Today's cached scan was cleared — run a fresh scan in Tab 3."
            st.rerun()
    st.caption("Backtest recommends the refined scorer." if recommend else "Backtest does not recommend switching. You can still choose either scorer manually.")
    if st.button("🔁 Re-train and re-test", key="retrain"):
        st.session_state.tp_ai_train_requested = True
        st.rerun()
    with st.expander("Live signals — real outcomes of the scorer in force"):
        scanner = st.session_state.get("tp_scanner")
        if scanner is not None:
            st.markdown(_model_stats_html(scanner._load_model_stats(),
                        [("live", "LIVE SIGNALS (incremental, real-time)", ACCENT_ACT, "not enough real data yet")]), unsafe_allow_html=True)
    audit = _read_json(SCORER_AUDIT_PATH, [])
    if audit:
        with st.expander(f"Scorer change history ({len(audit)})"):
            _table(pd.DataFrame([{"When": a["at"][:19].replace("T", " "), "Change": a["action"], "Note": a.get("note", "")} for a in audit][::-1]))


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4 — BACK-DATE REPLAY: pick a past date, see what the gate flagged and how each moved
# ══════════════════════════════════════════════════════════════════════════════
_OUT_COL = {"success": ACCENT_BUY, "partial": "#f0b90b", "failure": ACCENT_SEL, "pending": TEXT_SEC}
_OUT_TXT = {"success": "SUCCESS", "partial": "PARTIAL", "failure": "FAIL", "pending": "PENDING"}


def _replay_frame(sym):
    cache = st.session_state.setdefault("tp_replay_frames", {})
    if sym not in cache:
        try:
            cache[sym] = _load_hist_frame(sym)
        except Exception:
            cache[sym] = None
    return cache[sym]


def _replay_calendar(symbols):
    idx = None
    for sym in symbols[:8]:
        df = _replay_frame(sym)
        if df is not None:
            idx = df.index if idx is None else idx.union(df.index)
    return list(idx) if idx is not None else []


def _replay_features(sym):
    """(56-feature table, ATR array) for one stored stock, built with the same market context the AI trains on. Cached per session."""
    cache = st.session_state.setdefault("tp_replay_feat", {})
    if "ctx" not in cache:
        idx = _load_index_ohlc()
        frames = {s: _replay_frame(s) for s in TICKER_LIST if (HISTORICAL_DATA_DIR / f"{s}.csv").exists()}
        frames = {s: f for s, f in frames.items() if f is not None and len(f) >= 300}
        cache["ctx"] = _MarketContext(pd.DataFrame({s: f["Close"] for s, f in frames.items()}).sort_index(), idx) if idx is not None and frames else None
    if cache["ctx"] is None:
        return None, None
    if sym not in cache:
        df = _replay_frame(sym)
        if df is None or sym not in cache["ctx"].closes.columns:
            cache[sym] = (None, None)
        else:
            h_, l_, c_ = df["High"].values, df["Low"].values, df["Close"].values
            cp = np.r_[np.nan, c_[:-1]]
            tr = np.maximum.reduce([h_ - l_, np.abs(h_ - cp), np.abs(l_ - cp)]); tr[0] = h_[0] - l_[0]
            cache[sym] = (_feature_frame(df, cache["ctx"].for_symbol(sym, df.index)), pd.Series(tr).rolling(14).mean().values)
    return cache[sym]


def _replay_triggers(trade_day, symbols, scanner, follow):
    """Everything the ORIGINAL gate would have flagged at that day's close (using the same 1-year window the live scan sees),
    scored by the scorer in force, then judged on the scorer's own target and horizon."""
    sw = load_score_weights()
    out = []
    for sym in symbols:
        df = _replay_frame(sym)
        if df is None:
            continue
        pos = int(df.index.searchsorted(trade_day, side="right")) - 1
        if pos < 0 or df.index[pos] != trade_day or pos + 1 < 150:
            continue
        win = df.iloc[max(0, pos - 251):pos + 1]
        try:
            bc, sc_, v = _gate_condition_arrays(win)
        except Exception:
            continue
        if not bool(v[-1]):
            continue
        buy = all(bool(bc[k][-1]) for k in GATE_KEYS); sell = all(bool(sc_[k][-1]) for k in GATE_KEYS)
        if not (buy or sell):
            continue
        is_buy = bool(buy); sgn = 1.0 if is_buy else -1.0
        F, atr = _replay_features(sym)
        feat = None
        if F is not None and pos >= PANEL_WARMUP:
            row = F.iloc[pos].values
            feat = [float(x) for x in row] if np.all(np.isfinite(row)) else None
        k = rf = lr = 50.0
        if feat is not None:
            k, rf, lr = scanner.get_knn(feat, is_buy), scanner.get_pattern_rf(feat, is_buy), scanner.get_pattern_lr(feat, is_buy)
        spec = scanner._spec(is_buy)
        label = ({"type": spec["label"]["type"], "h": int(spec["label"]["h"]), "cost_pct": spec["label"].get("cost_pct", 0.0)}
                 if spec else {"type": "candle", "h": HOLD_TRADING_DAYS, "cost_pct": 0.0})
        hh = label["h"]
        cl0 = float(df["Close"].iloc[pos])
        after = df.iloc[pos + 1:pos + 1 + hh]
        if len(after) >= hh:
            _, net, outcome, cnt = _resolve_label(label, sgn, cl0, after["Open"].values, after["High"].values, after["Low"].values,
                                                  after["Close"].values, atr[pos] if atr is not None else None)
        else:
            net, outcome, cnt = None, "pending", None
        path = df["Close"].iloc[pos:pos + max(follow, hh) + 1].values / cl0 - 1.0
        out.append({"symbol": sym, "side": "BUY" if is_buy else "SELL", "pos": pos, "entry": cl0, "knn": k, "rf": rf, "lr": lr,
                    "score": k * sw["k"] + rf * sw["rf"] + lr * sw["lr"], "outcome": outcome, "candles": cnt, "avail": len(after),
                    "ret": net, "h": hh, "ltype": label["type"], "path": path})
    out.sort(key=lambda d: -d["score"])
    return out


def _make_replay_chart(df, t, follow, title, outcome):
    """Candles from ~45 days before the trigger to `follow` days after, trigger and 4-candle window marked."""
    bg, fg = BG_CHART, TEXT_PRI
    lo = max(0, t["pos"] - 45); hi = min(len(df), t["pos"] + follow + 1)
    d = df.iloc[lo:hi].copy()
    full_close = df["Close"]
    d["E50"] = full_close.ewm(span=50).mean().iloc[lo:hi].values
    d["E100"] = full_close.ewm(span=100).mean().iloc[lo:hi].values
    x = np.arange(len(d)); p = t["pos"] - lo; n = len(d)
    fig = Figure(figsize=(11, 5.2), dpi=100, facecolor=bg)
    ax = fig.add_subplot(111, facecolor=bg); ax2 = ax.twinx()
    if "Volume" in d.columns and d["Volume"].max() > 0:
        for i in range(n):
            r = d.iloc[i]; ax2.bar(x[i], r["Volume"], color=ACCENT_BUY if r["Close"] >= r["Open"] else ACCENT_SEL, alpha=0.22, width=0.7)
        ax2.set_ylim(0, d["Volume"].max() * 5.5)
    ax2.set_yticks([]); ax2.set_xticks([])
    for sp in ax2.spines.values(): sp.set_visible(False)
    oc = _OUT_COL[outcome]
    end = min(p + t['h'], n - 1)
    if end > p:
        ax.axvspan(p + 0.5, end + 0.5, color=oc, alpha=0.13, zorder=0)
        ax.text((p + 0.5 + end + 0.5) / 2, 1.0, f"{t['h']}-day outcome window", transform=ax.get_xaxis_transform(), ha="center", va="top",
                color=oc, fontsize=8, fontweight="bold")
    for i in range(n):
        r = d.iloc[i]; bull = r["Close"] >= r["Open"]
        face = ACCENT_BUY if bull else ACCENT_SEL
        bh = max(abs(r["Open"] - r["Close"]), r["Close"] * 0.001)
        ax.vlines(x[i], r["Low"], r["High"], color=face, linewidth=0.8, zorder=2, alpha=0.9)
        ax.add_patch(Rectangle((x[i] - 0.35, min(r["Open"], r["Close"])), 0.7, bh, facecolor=(bg if bull else face), edgecolor=face, linewidth=0.9, zorder=3))
    ax.plot(x, d["E50"].values, color="#2962ff", linewidth=1.1, alpha=0.9, zorder=4)
    ax.plot(x, d["E100"].values, color="#b39ddb", linewidth=1.1, alpha=0.9, zorder=4)
    entry = t["entry"]; buy = t["side"] == "BUY"
    ax.axvline(p, color="#2962ff", linestyle="--", linewidth=1.1, zorder=1)
    ax.hlines(entry, p, n - 1 + 0.5, colors="#787b86", linestyles=":", linewidth=1.0, zorder=1)
    span = d["High"].max() - d["Low"].min()
    ax.scatter([p], [d["Low"].iloc[p] - span * 0.04 if buy else d["High"].iloc[p] + span * 0.04], marker="^" if buy else "v",
               s=90, color="#2962ff", zorder=6)
    ax.annotate(f"TRIGGER · {t['side']} · entry {entry:,.2f}", xy=(p, entry), xytext=(p - 0.6, d["High"].max() + span * 0.02),
                color="#2962ff", fontsize=8.5, fontweight="bold", ha="right", va="bottom")
    if t["ret"] is not None and p + t["h"] < n:
        j = p + t["h"]; cj = d["Close"].iloc[j]
        ax.scatter([j], [cj], s=46, color=oc, zorder=7, edgecolors="white", linewidths=0.8)
        ax.annotate(f"{t['ret']:+.2f}% net after {t['h']} days\n{_OUT_TXT[outcome]}" + (f" ({t['candles']}/{t['h']})" if t["candles"] is not None else ""), xy=(j, cj), xytext=(8, 14),
                    textcoords="offset points", color=oc, fontsize=8.5, fontweight="bold")
    last = d["Close"].iloc[-1]; chg = (last / entry - 1) * 100 * (1 if buy else -1)
    ax.annotate(f" {last:,.2f} ", xy=(n - 1, last), xytext=(6, 0), textcoords="offset points", color="white", fontsize=8,
                fontweight="bold", va="center", bbox=dict(boxstyle="round,pad=0.2", fc=ACCENT_BUY if last >= entry else ACCENT_SEL, ec="none"))
    ax.set_title(title + f"   ·   latest in window: {chg:+.2f}% from entry", color=fg, fontsize=10, fontweight="bold", loc="left")
    ax.yaxis.tick_right(); ax.tick_params(axis="y", colors=TEXT_SEC, labelsize=8, length=0); ax.tick_params(axis="x", colors=TEXT_SEC, labelsize=8, length=0)
    step = max(1, n // 9)
    ax.set_xticks(x[::step]); ax.set_xticklabels([d.index[j].strftime("%d %b") for j in range(0, n, step)])
    ax.set_xlim(-1, n + 3)
    ax.set_ylim(d["Low"].min() - span * 0.08, d["High"].max() + span * 0.10)
    for sp in ("top", "left"): ax.spines[sp].set_visible(False)
    for sp in ("right", "bottom"): ax.spines[sp].set_edgecolor(BORDER)
    ax.grid(True, color=BORDER, linewidth=0.4, alpha=0.8, zorder=0)
    fig.subplots_adjust(left=0.01, right=0.93, top=0.92, bottom=0.07)
    return fig


def _make_path_chart(trigs, follow, adjusted):
    bg, fg = BG_CHART, TEXT_PRI
    fig = Figure(figsize=(11, 3.9), dpi=100, facecolor=bg)
    ax = fig.add_subplot(111, facecolor=bg)
    hmax = max(t["h"] for t in trigs)
    ax.axvspan(0, hmax, color="#2962ff", alpha=0.08, zorder=0)
    ax.text(hmax / 2, 0.0, "outcome window", transform=ax.get_xaxis_transform(), ha="center", va="bottom", color="#2962ff", fontsize=8)
    counts = {"success": 0, "partial": 0, "failure": 0, "pending": 0}
    mat = []
    for t in trigs:
        y = t["path"] * 100.0 * ((1 if t["side"] == "BUY" else -1) if adjusted else 1)
        ax.plot(np.arange(len(y)), y, color=_OUT_COL[t["outcome"]], linewidth=1.1, alpha=0.75, zorder=3)
        counts[t["outcome"]] += 1
        if len(y) == follow + 1:
            mat.append(y)
    if len(mat) >= 3:
        ax.plot(np.arange(follow + 1), np.median(np.array(mat), axis=0), color="white", linewidth=2.4, zorder=5, label="median")
    ax.axhline(0, color="#787b86", linewidth=0.9)
    handles = [Line2D([0], [0], color=_OUT_COL[k], lw=2, label=f"{_OUT_TXT[k].title()} ({counts[k]})") for k in ("success", "partial", "failure", "pending") if counts[k]]
    if len(mat) >= 3:
        handles.append(Line2D([0], [0], color="white", lw=2.4, label="Median"))
    if handles:
        leg = ax.legend(handles=handles, loc="upper left", fontsize=8, facecolor=bg, edgecolor=BORDER)
        for tx in leg.get_texts(): tx.set_color(fg)
    ax.set_xlabel("trading days after the trigger close", color=fg, fontsize=8)
    ax.set_ylabel("% move since trigger close" + (" (direction-adjusted)" if adjusted else ""), color=fg, fontsize=8)
    ax.tick_params(colors=TEXT_SEC, labelsize=8)
    ax.set_xlim(0, follow)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, color=BORDER, linewidth=0.4, alpha=0.8)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
    fig.tight_layout()
    return fig


def _replay_list_html(trigs):
    out = ['<div class="tp-list" style="max-height:420px"><div class="tp-row tp-h"><span>TICKER</span><span>SIDE</span><span>SCORE</span><span>RESULT</span><span>NET RET</span></div>']
    for t in trigs:
        c = _OUT_COL[t["outcome"]]; sc_ = ACCENT_BUY if t["side"] == "BUY" else ACCENT_SEL
        ret = f"{t['ret']:+.2f}%" if t["ret"] is not None else "—"
        out.append(f'<div class="tp-row"><span>{_esc(t["symbol"])}</span><span style="color:{sc_}">{t["side"]}</span>'
                   f'<span>{t["score"]:.1f}</span><span style="color:{c};font-weight:700">{_OUT_TXT[t["outcome"]]}</span>'
                   f'<span style="color:{c}">{ret}</span></div>')
    out.append("</div>")
    return "".join(out)


def _replay_sheets(trade_day, trigs, follow, adjusted):
    rows = [{"Ticker": t["symbol"], "Side": t["side"], "AI score": t["score"], "KNN": t["knn"], "RF": t["rf"], "LR": t["lr"],
             "Entry (trigger close)": t["entry"], "Target": f"{LABEL_TEXT[t['ltype']]} · {t['h']}d", "Result": _OUT_TXT[t["outcome"]],
             "Directional candles": t["candles"], "Candles available after trigger": t["avail"], "Net return % (after costs, direction-adjusted)": t["ret"]} for t in trigs]
    path = pd.DataFrame({"Trading day after trigger": np.arange(follow + 1)})
    for t in trigs:
        y = t["path"] * 100.0 * ((1 if t["side"] == "BUY" else -1) if adjusted else 1)
        path[f"{t['symbol']} {t['side']}"] = list(y) + [None] * (follow + 1 - len(y))
    info = pd.DataFrame([("Trigger date", trade_day.date().isoformat()), ("Gate", "Original 8-condition gate (unchanged)"),
                         ("Scorer", FEATURE_SETS[_active_feature_set()]), ("Days followed", follow),
                         ("Direction-adjusted path", "yes" if adjusted else "no"),
                         ("Note", "AI scores come from the current model, which was trained on data that includes this date, so they flatter the result.")],
                        columns=["Item", "Value"])
    return [("Replay info", info, {}), ("Triggers", pd.DataFrame(rows), {"AI score": "0.0", "KNN": "0", "RF": "0", "LR": "0",
            "Entry (trigger close)": "0.00", "Net return % (after costs, direction-adjusted)": "0.00"}),
            ("Path data (% since trigger)", path, {c: "0.00" for c in path.columns[1:]})]


def _show_replay_tab():
    st.subheader("Back-date replay · see how each trigger moved")
    symbols = [t for t in TICKER_LIST if (HISTORICAL_DATA_DIR / f"{t}.csv").exists()]
    if len(symbols) < HIST_MIN_USABLE_FOR_GATE:
        st.info("This tab replays the stored five-year history. Download it first in Tab 1.")
        return
    cal = _replay_calendar(symbols)
    if len(cal) < GATE_WARMUP_ROWS + 60:
        st.info("The stored history is too short to replay.")
        return
    min_d, max_d = cal[GATE_WARMUP_ROWS + 40].date(), cal[-1].date()
    c1, c2, c3, c4 = st.columns([1.1, 1.4, 1.3, 1.6])
    pick = c1.date_input("Trigger date", value=cal[-25].date(), min_value=min_d, max_value=max_d, key="rp_date")
    follow = c2.slider("Days to follow after the trigger", 10, 40, 20, key="rp_days")
    side_f = c3.radio("Show", ["All", "Bullish", "Bearish"], horizontal=True, key="rp_side")
    adjusted = c4.checkbox("Direction-adjusted (a fall counts as a gain for SELL)", value=True, key="rp_adj")
    trade_day = [d for d in cal if d.date() <= pick][-1]
    if trade_day.date() != pick:
        st.caption(f"The market had no session on {pick:%d %b %Y} — replaying the previous trading day, {trade_day:%d %b %Y}.")

    scanner = st.session_state.get("tp_scanner")
    spm = [(_sp(None, sd)["spec"].stat().st_mtime if _sp(None, sd)["spec"].exists() else None) for sd in ("BUY", "SELL")]
    key = (trade_day.date().isoformat(), _active_feature_set(), follow, tuple(spm))
    cache = st.session_state.setdefault("tp_replay_cache", {})
    if key not in cache:
        with st.spinner(f"Finding what the gate flagged on {trade_day:%d %b %Y} and tracing each one…"):
            cache.clear()
            cache[key] = _replay_triggers(trade_day, symbols, scanner, follow)
    trigs = [t for t in cache[key] if side_f == "All" or (side_f == "Bullish") == (t["side"] == "BUY")]
    if not trigs:
        st.info(f"The original gate did not flag any {'stock' if side_f == 'All' else side_f.lower() + ' stock'} on {trade_day:%d %b %Y}.")
        return

    cnt = {k: sum(1 for t in trigs if t["outcome"] == k) for k in _OUT_COL}
    done = [t["ret"] for t in trigs if t["ret"] is not None]
    _chip_strip([("Trigger date", f"{trade_day:%d %b %Y}", None), ("Triggers", f"{len(trigs)}", None),
                 ("Success", cnt["success"], ACCENT_BUY), ("Partial", cnt["partial"], "#f0b90b"), ("Fail", cnt["failure"], ACCENT_SEL),
                 ("Pending", cnt["pending"], TEXT_SEC if cnt["pending"] else None),
                 ("Avg net return", f"{np.mean(done):+.2f}%" if done else "—", (ACCENT_BUY if done and np.mean(done) > 0 else ACCENT_SEL) if done else None)])
    st.caption("AI scores come from the current model, which was trained on data that includes this date — they flatter the result "
               "and are shown for illustration, not as evidence. The gate flags are what the scanner would have shown that day. "
               "Each trigger is judged on its own scorer's target and holding period (net of costs).")

    left, right = st.columns([1, 2.4], gap="medium")
    with left:
        st.markdown('<div class="tp-sec"><i style="background:%s"></i><b>TRIGGERS THAT DAY</b><span>%d</span></div>' % (ACCENT_ACT, len(trigs)), unsafe_allow_html=True)
        st.markdown(_replay_list_html(trigs), unsafe_allow_html=True)
        _excel_button("⬇ Export to Excel", lambda: _replay_sheets(trade_day, trigs, follow, adjusted),
                      f"TPScanner_replay_{trade_day:%Y-%m-%d}.xlsx", "xl_replay")
    with right:
        labels = [f"{t['symbol']} · {t['side']} · {t['score']:.0f} · {_OUT_TXT[t['outcome']]}" for t in trigs]
        i = st.selectbox("Trigger to chart", range(len(trigs)), format_func=lambda j: labels[j], key="rp_sel", label_visibility="collapsed")
        t = trigs[i]
        df = _replay_frame(t["symbol"])
        _chart_header(f"{t['symbol']}  ·  {t['side']}  ·  triggered {trade_day:%d %b %Y}  ·  entry ₹{t['entry']:,.2f}")
        later = df["Close"].iloc[t["pos"]:t["pos"] + follow + 1]
        mv = (later.iloc[-1] / t["entry"] - 1) * 100 * (1 if t["side"] == "BUY" else -1)
        _chip_strip([("Result", _OUT_TXT[t["outcome"]], _OUT_COL[t["outcome"]]),
                     ("Target", f"{LABEL_TEXT[t['ltype']]} · {t['h']}d", None),
                     (f"After {t['h']} days (net)", f"{t['ret']:+.2f}%" if t["ret"] is not None else "—", None),
                     (f"After {len(later) - 1} days", f"{mv:+.2f}%", ACCENT_BUY if mv > 0 else ACCENT_SEL),
                     ("AI score", f"{t['score']:.1f}", None), ("KNN · RF · LR", f"{t['knn']:.0f} · {t['rf']:.0f} · {t['lr']:.0f}", None)])
        ttl = f"{t['symbol']} {t['side']} · {_OUT_TXT[t['outcome']]}"
        st.pyplot(_make_replay_chart(df, t, follow, ttl, t["outcome"]), use_container_width=True)
        _chart_header(f"All {len(trigs)} triggers that day · % move since the trigger close")
        st.pyplot(_make_path_chart(trigs, follow, adjusted), use_container_width=True)


def main():
    st.set_page_config(page_title="TP Scanner 6 · NSE Precision AI", page_icon="📈", layout="wide", initial_sidebar_state="collapsed")
    _inject_theme_css()
    _render_header()

    if "tp_scan_results" not in st.session_state: st.session_state.tp_scan_results = None
    if "tp_scan_logs" not in st.session_state: st.session_state.tp_scan_logs = []
    if "tp_scanner" not in st.session_state:
        st.session_state.tp_scanner = StreamlitScanner()
    scanner = st.session_state.tp_scanner

    tab_initial, tab_backtest, tab_daily, tab_replay = st.tabs([
        "1 · Historical Setup & AI Training", "2 · Backtesting Performance", "3 · Daily Candidate Scanner", "4 · Back-date Replay"
    ])

    # Tab 1's buttons ask for Tab 2 to open. Streamlit cannot switch tabs from Python,
    # so a tiny script clicks Tab 2 (silently skipped if the host Streamlit no longer allows it).
    if st.session_state.pop("tp_goto_tab2", False) and components is not None:
        try:
            components.html("""<script>
            (function(){var n=0;var t=setInterval(function(){
              var tabs=window.parent.document.querySelectorAll('button[role="tab"]');
              if(tabs.length>1){tabs[1].click();clearInterval(t);}
              if(++n>40){clearInterval(t);}
            },150);})();
            </script>""", height=0)
        except Exception:
            pass

    with tab_initial:
        _show_initial_scanner_tab()

    with tab_backtest:
        _show_ai_tab()

    with tab_daily:
        with st.sidebar:
            st.markdown("### Daily scanner controls")
            st.caption(f"Universe: {len(TICKER_LIST)} NSE stocks")
            st.caption("Gate: original 8-condition (unchanged)")
            st.caption(f"AI scorer: {FEATURE_SETS[_active_feature_set()]}")
            st.caption("Daily OHLCV · live refresh; historical calibration stored separately")
            st.markdown("**Runtime & data**")
            st.caption("Market data: Yahoo Finance (yfinance)")
            st.caption("F&O: NSE end-of-day bhavcopy, on demand")
            st.caption("AI: KNN + Adaptive RF + Neural Network")
            st.caption("Five-year history: historical_5y/")
            st.caption("Daily scan cache: scan_cache/")

        run = st.button("▶  RUN SCAN", type="primary", use_container_width=False)
        progress_slot = st.empty(); status_slot = st.empty(); log_slot = st.empty()
        if run:
            cached = scanner._load_cache()
            session = scanner._generate_market_session_id()
            if cached and cached.get("session_id") == session:
                scanner.buys = sorted(cached.get("buys", []), key=lambda d: d.get("tot", 0), reverse=True)
                scanner.sells = sorted(cached.get("sells", []), key=lambda d: d.get("tot", 0), reverse=True)
                st.session_state.tp_scan_results = {"buys": scanner.buys, "sells": scanner.sells, "cached": True, "stamp": time.time()}
                status_slot.success(f"Loaded current phase cache · {len(scanner.buys)} bullish / {len(scanner.sells)} bearish")
            else:
                _self_heal_original_environment()
                scanner.progress = _ProgressAdapter(progress_slot.progress(0.0))
                scanner._status_widget = status_slot
                scanner._log_widget = log_slot
                scanner.logs = []
                status_slot.info("Initialising daily scanner…")
                try:
                    scanner.worker()
                    st.session_state.tp_scan_results = {"buys": scanner.buys, "sells": scanner.sells, "cached": False, "stamp": time.time()}
                    progress_slot.progress(1.0)
                    status_slot.success(f"Scan complete · {len(scanner.buys)} bullish / {len(scanner.sells)} bearish")
                except Exception as exc:
                    status_slot.error(f"Scan stopped: {type(exc).__name__}: {exc}")
                    st.exception(exc)
                finally:
                    scanner.progress = None
                    scanner._status_widget = None
                    scanner._log_widget = None
            st.session_state.tp_scan_logs = scanner.logs[-100:]

        result = st.session_state.tp_scan_results
        if result:
            _excel_button("⬇ Export all statistics to Excel", lambda: _scan_sheets(scanner, result),
                          f"TPScanner_scan_{date.today().isoformat()}.xlsx", "xl_scan")
        left, right = st.columns([1, 2.4], gap="medium")
        with left:
            _sp_ = {s_: _scorer_spec(_active_feature_set(), s_) for s_ in ("SELL", "BUY")}
            _ok = {s_: bool(_sp_[s_] and _sp_[s_].get("validated")) for s_ in _sp_}
            if not any(_sp_.values()):
                st.warning(f"AI scorer '{FEATURE_SETS[_active_feature_set()]}' is not trained — every score shows a neutral 50. Train it in Tab 1.")
            if result:
                _chip_strip([("Bullish", len(result["buys"]), ACCENT_BUY), ("Bearish", len(result["sells"]), ACCENT_SEL),
                             ("Source", "Cache" if result.get("cached") else "Fresh scan", None),
                             ("AI validated", " · ".join(f"{k} {'✓' if _ok[k] else '✗'}" for k in ("SELL", "BUY")) if any(_sp_.values()) else "—", None)])
                _render_results_table(result["buys"], True, None if _ok["BUY"] or not any(_sp_.values()) else "AI not validated")
                _render_results_table(result["sells"], False, None if _ok["SELL"] or not any(_sp_.values()) else "AI not validated")
            else:
                st.info("Run the scan to generate candidates.")
            _show_model_stats(scanner)

        with right:
            if result:
                candidates = [("Bullish", x["t"]) for x in result["buys"]] + [("Bearish", x["t"]) for x in result["sells"]]
                if candidates:
                    sel = st.selectbox("Candidate", candidates, key="tp_cand_sel", label_visibility="collapsed",
                                       format_func=lambda x: f"{x[0]} · {x[1]}")
                    chart_key = (sel, result.get("stamp"))
                    if st.session_state.get("tp_chart_key") != chart_key:
                        with st.spinner(f"Loading {sel[1]} chart and NSE F&O snapshot…"):
                            scanner.draw_expert_chart(sel[1], sel[0] == "Bullish")
                        st.session_state.tp_chart_key = chart_key
                        st.session_state.tp_chart_title = scanner.chart_title_var.value
                        st.session_state.tp_chart_fig = scanner.fig
                        st.session_state.tp_fno_data = scanner.fno_data
                        st.session_state.tp_scan_logs = scanner.logs[-100:]
                    _chart_header(st.session_state.get("tp_chart_title", "Select a ticker to view chart"))
                    _show_fno(st.session_state.get("tp_fno_data", {"status": "idle"}))
                    st.pyplot(st.session_state.get("tp_chart_fig", scanner.fig), use_container_width=True)
                else:
                    st.info("The scan found no candidates to chart.")
            else:
                _chart_header("Select a ticker to view chart")
                _show_fno({"status": "idle"})
        with st.expander("Activity log", expanded=False):
            logs = st.session_state.get("tp_scan_logs", [])
            st.code("\n".join(logs[-100:]) if logs else "No activity log available yet.")

    with tab_replay:
        _show_replay_tab()

if __name__ == "__main__":
    main()
