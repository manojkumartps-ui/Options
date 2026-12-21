import threading
import tkinter as tk
from tkinter import ttk, font as tkfont
import pandas as pd
import yfinance as yf
try:
    # Redirect yfinance cache to project folder where write access is confirmed.
    # Prevents "disk I/O error" on new devices where the default user cache
    # path either doesn't exist or lacks write permissions.
    from pathlib import Path as _Path
    _yf_cache = str(_Path(__file__).resolve().parent / "yf_cache")
    _Path(_yf_cache).mkdir(exist_ok=True)
    yf.set_tz_cache_location(_yf_cache)
except Exception:
    pass
import numpy as np
from datetime import date, timedelta, datetime
import time
import warnings
import sys
import os
import requests
import json
import logging
import logging.handlers
from pathlib import Path

from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from river import forest as river_forest   # Adaptive Random Forest — true online learning
import joblib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle
import matplotlib.ticker as mticker
from scipy.stats import norm
from scipy.optimize import brentq
from nse import NSE as NSEBhavClient

warnings.filterwarnings("ignore")

# ── HARDENING LAYER (added) ────────────────────────────────────────────────────
# Everything between here and the palette block is infrastructure only: logging,
# crash-safe file writes, download retry/validation. None of it touches the gate,
# the scoring maths, the models' design or the UI.
logger = logging.getLogger("TPScanner")
logger.setLevel(logging.INFO)
try:
    # Errors that used to vanish into bare `except: pass` now land here, so a
    # silent failure can be diagnosed after the fact instead of guessed at.
    _lh = logging.handlers.RotatingFileHandler(
        str(Path(__file__).resolve().parent / "scanner_errors.log"),
        maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    _lh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(_lh)
except Exception:
    logger.addHandler(logging.NullHandler())

# 'ME' (month-end) only exists in pandas >= 2.2; older pandas raises on it, which
# the per-ticker handler used to swallow -> every ticker silently skipped.
def _month_end_rule():
    try:
        pd.tseries.frequencies.to_offset("ME")
        return "ME"
    except Exception:
        return "M"
MONTH_END_RULE = _month_end_rule()

# If more than this fraction of the universe fails to download/process, the scan
# is NOT cached as "complete" (a throttled Yahoo run must not freeze an empty
# result for the whole session).
MAX_FAIL_FRACTION_TO_CACHE = 0.15

def atomic_write_json(path, obj, **dump_kw):
    """Write-then-rename. A crash/kill mid-write (the app exits via os._exit)
    leaves the old file intact instead of a truncated one."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, **dump_kw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def atomic_joblib_dump(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    joblib.dump(obj, tmp)
    os.replace(tmp, path)

def read_json_or_quarantine(path, default, expect_type=None):
    """Missing file -> default. Corrupt file -> renamed aside (never overwritten)
    and default returned. Transient I/O error -> retried once, then RAISES so the
    caller aborts instead of treating 'could not read' as 'empty' and then saving
    over real history."""
    path = Path(path)
    if not path.exists():
        return default
    last_err = None
    for attempt in range(2):
        try:
            with open(path, "r") as f:
                data = json.load(f)
            if expect_type is not None and not isinstance(data, expect_type):
                raise ValueError(f"expected {expect_type.__name__}, got {type(data).__name__}")
            return data
        except ValueError as e:          # JSONDecodeError is a ValueError
            logger.error("Corrupt JSON %s (%s) — quarantining, starting fresh", path.name, e)
            try:
                os.replace(path, path.with_name(f"{path.name}.corrupt-{int(time.time())}"))
            except Exception:
                logger.exception("Could not quarantine %s", path.name)
            return default
        except OSError as e:
            last_err = e
            time.sleep(0.3)
    raise RuntimeError(f"cannot read {path.name}: {last_err}")

_WARNED_ONCE = set()
def warn_once(key, msg, *args):
    """Hot-path failures (feature extraction, model scoring) happen per ticker/day;
    log the first occurrence of each kind with a traceback, not thousands."""
    if key in _WARNED_ONCE:
        return
    _WARNED_ONCE.add(key)
    logger.warning(msg + "  (first occurrence; further identical failures not repeated)", *args, exc_info=True)

def clean_ohlcv(df):
    """Drops rows a data vendor sometimes returns broken (NaN OHLC — typically the
    still-forming last bar — and duplicated timestamps). On clean data this is a
    no-op, so signals are unchanged; on bad data it stops NaN/duplicate bars from
    silently distorting the weekly/monthly candles the gate reads."""
    cols = ["Open", "High", "Low", "Close"]
    if df is None or not all(c in df.columns for c in cols):
        return None
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.dropna(subset=cols)

def fetch_daily_ohlcv(t_yf, retries=3, **kw):
    """yf.download with retry/backoff. Same parameters as the original calls
    (interval 1d, auto_adjust False, threads False). Returns a cleaned DataFrame
    with flat columns, or None after all retries (caller counts it as a failure
    instead of it vanishing silently)."""
    last_err = "empty response"
    for attempt in range(1, retries + 1):
        try:
            df = yf.download(t_yf, interval="1d", progress=False,
                             auto_adjust=False, threads=False, **kw)
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = clean_ohlcv(df)
                if df is not None and not df.empty:
                    return df
            last_err = "empty/invalid response"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
        if attempt < retries:
            time.sleep(1.5 * attempt)
    logger.warning("fetch failed for %s after %d attempts: %s", t_yf, retries, last_err)
    return None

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
YF_SESSION = requests.Session()

# ── SIGNAL OUTCOME TRACKING (separate from scan_cache; feeds the learning loop below) ──
SIGNAL_HISTORY_DIR = Path("signal_history")
SIGNAL_HISTORY_DIR.mkdir(exist_ok=True)
SIGNAL_LOG_PATH = SIGNAL_HISTORY_DIR / "signal_log.json"
# v8d: a SUCCESS = a clean, straight move. Buy/sell at the NEXT session's OPEN; every one of the next
# HOLD_TRADING_DAYS closes must be beyond the one before it (higher for a buy, lower for a sell — no wobble),
# AND the move from the entry open to the day-3 close must be at least OUTCOME_MIN_THRESHOLD %.
OUTCOME_LOOKBACK_DAYS   = 3   # calendar days before a signal can possibly be gradable
HOLD_TRADING_DAYS       = 3   # exit at the close of this many sessions after the signal day
OUTCOME_MIN_THRESHOLD   = 4.0 # % move in the signal's direction (entry open -> day-3 close) that counts as a success
REQUIRE_STRAIGHT_MOVE   = True # True = also require 3 straight closes in the signal's direction (no red day inside a buy, no green day inside a sell)
# Bump this whenever the MEANING of a label or the model inputs change. It is part of the startup
# fingerprint, so old (incompatible) models are moved to a backup folder instead of silently reused.
SCHEMA_VERSION          = "v9-smc-filterC-4pct-straight3"
# True = the candidate list shows a stock only on the FIRST day it passes Filter C (exactly how the
# filter was tested: 'first day of a stretch'). False = show every stock that passes today.
SHOW_ONLY_FRESH_SIGNALS = True
# Never log the same stock/direction twice within this many sessions (their 3-day outcomes would overlap).
LOG_MIN_GAP_TRADING_DAYS = 3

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
FEATURE_BUFFER_PATH = MODEL_DIR / "feature_buffer.json"   # growing shared (features, label) dataset
RF_MODEL_PATH  = MODEL_DIR / "pattern_rf.joblib"           # Adaptive Random Forest (river)
NN_MODEL_PATH  = MODEL_DIR / "pattern_nn.joblib"
SCALER_PATH    = MODEL_DIR / "feature_scaler.joblib"       # v8: puts all the inputs on the same scale
KNN_NEIGHBORS = 30           # gems are rare (~1 in 8): 10 neighbours often hold none, giving a pile of identical 0 scores
DEFAULT_BASE_RATE = 0.15    # typical share of candidates that are "gems"; used only until real data exists

MIN_SAMPLES_TO_LEARN = 30   # need at least this many resolved outcomes before models are trusted
BUFFER_CAP = 5000           # cap on how many past samples are kept
MODEL_STATS_PATH      = MODEL_DIR / "model_stats.json"     # TP/FP/TN/FN + F1 history per model
LIVE_STATS_ARCHIVE    = SIGNAL_HISTORY_DIR / "live_stats_archive.json"  # survives model resets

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
DEFAULT_SCORE_WEIGHTS = {'k': 0.34, 'rf': 0.33, 'nn': 0.33}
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
            if all(k in w for k in ('k', 'rf', 'nn')) and \
               all(isinstance(w[k], (int, float)) and np.isfinite(w[k]) and w[k] >= 0 for k in ('k', 'rf', 'nn')) and \
               (w['k'] + w['rf'] + w['nn']) > 0:
                return w
    except Exception:
        logger.exception("learned_weights.json unreadable — using defaults")
    return DEFAULT_SCORE_WEIGHTS

def apply_dark_scrollbar(widget, master):
    style = ttk.Style(master)
    style.theme_use('clam')
    style.configure("Dark.Vertical.TScrollbar",
                    gripcount=0, background=BORDER, darkcolor=BG_PANEL,
                    lightcolor=BG_PANEL, troughcolor=BG_PANEL,
                    bordercolor=BG_PANEL, arrowcolor=TEXT_SEC, arrowsize=10)
    sb = ttk.Scrollbar(widget.master, orient="vertical",
                       style="Dark.Vertical.TScrollbar", command=widget.yview)
    widget.config(yscrollcommand=sb.set)
    return sb


# ══════════════════════════════════════════════════════════════════════════════
#  SMART MONEY CONCEPTS (v9) — the AI's ONLY inputs.
#  Everything is computed from the stock's own daily Open/High/Low/Close, using only bars up to "today".
#  Distances are measured in "typical daily ranges" (median high-low of the last 20 days) so a ₹50 stock and
#  a ₹5,000 stock are comparable. A swing point (pivot) needs SMC_K bars on each side, so it is only "known"
#  K bars after it happens — exactly what a trader could have seen at the time (no look-ahead).
# ══════════════════════════════════════════════════════════════════════════════
SMC_BARS      = 160     # daily bars examined
SMC_K_D       = 3       # bars each side for a daily swing high/low
SMC_K_W       = 2       # bars each side for a weekly swing high/low
SMC_AGE_CAP   = 40      # "bars since" is capped here (= long ago / never)
SMC_DIST_CAP  = 15.0    # distance cap in typical daily ranges (= nothing nearby)
FEATURE_NAMES = [
    "trend_daily", "trend_weekly",                              # market structure bias (+1 bullish, -1 bearish, 0 none)
    "age_bos_up", "age_bos_down", "age_choch_bull", "age_choch_bear",   # bars since break of structure / change of character
    "premium_discount", "premium_discount_wk",                  # 0 = deep discount, 1 = deep premium of the current dealing range
    "dist_liquidity_above", "dist_liquidity_below",             # nearest untouched swing high / low (liquidity pools)
    "equal_highs", "equal_lows",                                # size of an equal-highs / equal-lows cluster (stop clusters)
    "sweep_high_age", "sweep_low_age",                          # bars since a wick took out a swing high / low and closed back
    "sweep_then_shift",                                         # +1 low swept then bullish break; -1 high swept then bearish break
    "n_open_bull_fvg", "n_open_bear_fvg",                       # unfilled fair value gaps (imbalances)
    "dist_bull_fvg_below", "dist_bear_fvg_above", "in_bull_fvg", "in_bear_fvg",
    "dist_bull_ob_below", "dist_bear_ob_above", "in_bull_ob", "in_bear_ob",   # order blocks
    "dist_bull_breaker_below", "dist_bear_breaker_above",       # failed order blocks that flipped side
    "displacement", "displacement_age",                         # big one-sided candles (signed strength / bars since)
]
FEATURE_SET_ID = "smc29-v1"
N_CORE_FEATURES = len(FEATURE_NAMES)


def _smc_swings(H, L, k):
    n = len(H)
    is_h = np.zeros(n, bool); is_l = np.zeros(n, bool)
    for p in range(k, n - k):
        if H[p] > H[p - k:p].max() and H[p] >= H[p + 1:p + k + 1].max():
            is_h[p] = True
        if L[p] < L[p - k:p].min() and L[p] <= L[p + 1:p + k + 1].min():
            is_l[p] = True
    return is_h, is_l


def _smc_structure(H, L, C, k):
    """Market structure. Walks forward bar by bar. A close beyond the latest swing point is a break:
    in the direction of the current trend = BOS (break of structure, continuation);
    against it = CHoCH (change of character, first sign of reversal). Each swing point can break only once."""
    n = len(C)
    is_h, is_l = _smc_swings(H, L, k)
    sh = sl = None
    last_sh = last_sl = None
    trend, events = 0, []
    for t in range(n):
        p = t - k
        if p >= k:
            if is_h[p]:
                sh = [p, H[p], False]; last_sh = p
            if is_l[p]:
                sl = [p, L[p], False]; last_sl = p
        if sh is not None and not sh[2] and C[t] > sh[1]:
            events.append((t, "choch_up" if trend == -1 else "bos_up", sh[0])); sh[2] = True; trend = 1
        if sl is not None and not sl[2] and C[t] < sl[1]:
            events.append((t, "choch_dn" if trend == 1 else "bos_dn", sl[0])); sl[2] = True; trend = -1
    return dict(trend=trend, events=events, last_sh=last_sh, last_sl=last_sl, is_h=is_h, is_l=is_l)


def _smc_age(events, kinds, n):
    for t, kind, _ in reversed(events):
        if kind in kinds:
            return min(n - 1 - t, SMC_AGE_CAP)
    return SMC_AGE_CAP


def _smc_pd(H, L, C, st):
    a, b = st["last_sh"], st["last_sl"]
    if a is None or b is None or H[a] <= L[b]:
        return 0.5
    return float(np.clip((C[-1] - L[b]) / (H[a] - L[b]), -0.5, 1.5))


def _smc_liquidity(H, L, C, st, unit, k):
    n, price = len(C), C[-1]
    tol = 0.2 * unit                                   # "equal" / "untouched" allow a small tolerance (equal highs differ by a few paise)
    ph, pl = np.where(st["is_h"])[0], np.where(st["is_l"])[0]
    above, below, hi60, lo60 = [], [], [], []
    for p in ph:                                       # untouched swing highs above price = buy-side liquidity
        if p >= n - 120 and H[p] > price and (p + 1 >= n or H[p + 1:].max() <= H[p] + tol):
            above.append(H[p])
            if p >= n - 60:
                hi60.append(H[p])
    for p in pl:                                       # untouched swing lows below price = sell-side liquidity
        if p >= n - 120 and L[p] < price and (p + 1 >= n or L[p + 1:].min() >= L[p] - tol):
            below.append(L[p])
            if p >= n - 60:
                lo60.append(L[p])
    d_above = min(((a - price) / unit for a in above), default=SMC_DIST_CAP)
    d_below = min(((price - b) / unit for b in below), default=SMC_DIST_CAP)

    def cluster(vals):
        if len(vals) < 2:
            return 0
        return min(max(sum(1 for y in vals if abs(y - x) <= tol) for x in vals), 5)
    # sweeps: a wick beyond the latest KNOWN swing point that closes back inside it
    sw_h = sw_l = None
    for t in range(max(k + 1, n - 20), n):
        cand = ph[ph <= t - k]
        if len(cand):
            p = cand[-1]
            if H[t] > H[p] and C[t] < H[p] and (t - 1 <= p or H[p + 1:t].max() <= H[p]):
                sw_h = t
        cand = pl[pl <= t - k]
        if len(cand):
            p = cand[-1]
            if L[t] < L[p] and C[t] > L[p] and (t - 1 <= p or L[p + 1:t].min() >= L[p]):
                sw_l = t
    age_h = min(n - 1 - sw_h, 20) if sw_h is not None else 20
    age_l = min(n - 1 - sw_l, 20) if sw_l is not None else 20
    shift = 0
    ev = st["events"]
    cands = []
    if sw_l is not None and n - 1 - sw_l <= 10 and any(kd in ("bos_up", "choch_up") and sw_l < t <= sw_l + 5 for t, kd, _ in ev):
        cands.append((sw_l, 1))
    if sw_h is not None and n - 1 - sw_h <= 10 and any(kd in ("bos_dn", "choch_dn") and sw_h < t <= sw_h + 5 for t, kd, _ in ev):
        cands.append((sw_h, -1))
    if cands:
        shift = max(cands)[1]
    return d_above, d_below, cluster(hi60), cluster(lo60), age_h, age_l, shift


def _smc_fvg(H, L, C, unit):
    """Fair value gap = a 3-candle gap: bullish if bar i's low is above bar i-2's high (bearish: mirror).
    Only gaps of at least 0.2 typical ranges count. 'Open' = price has not yet traded back through the whole gap."""
    n, price = len(C), C[-1]
    minsize = 0.2 * unit
    bull, bear = [], []
    for i in range(max(2, n - 60), n):
        if L[i] > H[i - 2] and (L[i] - H[i - 2]) >= minsize:
            zl, zh = H[i - 2], L[i]
            if i + 1 >= n or L[i + 1:].min() > zl:
                bull.append((zl, zh))
        if H[i] < L[i - 2] and (L[i - 2] - H[i]) >= minsize:
            zl, zh = H[i], L[i - 2]
            if i + 1 >= n or H[i + 1:].max() < zh:
                bear.append((zl, zh))
    in_bull = int(any(zl <= price <= zh for zl, zh in bull))
    in_bear = int(any(zl <= price <= zh for zl, zh in bear))
    d_bull = 0.0 if in_bull else min(((price - zh) / unit for zl, zh in bull if zh < price), default=10.0)
    d_bear = 0.0 if in_bear else min(((zl - price) / unit for zl, zh in bear if zl > price), default=10.0)
    return min(len(bull), 5), min(len(bear), 5), min(d_bull, 10.0), min(d_bear, 10.0), in_bull, in_bear


def _smc_ob(H, L, C, st, unit):
    """Order block = the origin of the move that broke structure: for a bullish break, the candle with the lowest
    low between the broken swing high and the break bar (bearish: highest high). It stays valid until a close
    goes through it; then it becomes a 'breaker' on the other side, valid until a close back through the other end."""
    n, price = len(C), C[-1]
    bull_ob, bear_ob, bull_brk, bear_brk = [], [], [], []
    for t, kind, p in st["events"]:
        if t < n - 60 or t - p < 1:
            continue
        if kind in ("bos_up", "choch_up"):
            m = p + int(np.argmin(L[p:t])); zl, zh = L[m], H[m]
            later = C[t + 1:]
            if later.size and later.min() < zl:
                tinv = t + 1 + int(np.argmax(later < zl)); after = C[tinv + 1:]
                if not (after.size and after.max() > zh):
                    bear_brk.append((zl, zh))
            else:
                bull_ob.append((zl, zh))
        else:
            m = p + int(np.argmax(H[p:t])); zl, zh = L[m], H[m]
            later = C[t + 1:]
            if later.size and later.max() > zh:
                tinv = t + 1 + int(np.argmax(later > zh)); after = C[tinv + 1:]
                if not (after.size and after.min() < zl):
                    bull_brk.append((zl, zh))
            else:
                bear_ob.append((zl, zh))
    in_bull = int(any(zl <= price <= zh for zl, zh in bull_ob))
    in_bear = int(any(zl <= price <= zh for zl, zh in bear_ob))
    d_bull = 0.0 if in_bull else min(((price - zh) / unit for zl, zh in bull_ob if zh < price), default=10.0)
    d_bear = 0.0 if in_bear else min(((zl - price) / unit for zl, zh in bear_ob if zl > price), default=10.0)
    d_bbull = min(((price - zh) / unit for zl, zh in bull_brk if zh < price), default=10.0)    # bullish breaker (support)
    d_bbear = min(((zl - price) / unit for zl, zh in bear_brk if zl > price), default=10.0)    # bearish breaker (resistance)
    return min(d_bull, 10.0), min(d_bear, 10.0), in_bull, in_bear, min(d_bbull, 10.0), min(d_bbear, 10.0)


def _smc_displacement(O, H, L, C):
    """Displacement = an impulsive candle: body at least 1.5x the usual body and the close in the outer quarter of its range."""
    n = len(C)
    body = np.abs(C - O)
    avg = float(np.median(body[-40:])) or 1e-9
    last_t, strength = None, 0.0
    for t in range(max(0, n - 20), n):
        rng = H[t] - L[t]
        if rng <= 0 or body[t] < 1.5 * avg:
            continue
        up = C[t] > O[t]
        if (up and (C[t] - L[t]) / rng >= 0.75) or ((not up) and (H[t] - C[t]) / rng >= 0.75):
            last_t, strength = t, min(body[t] / avg, 4.0) * (1.0 if up else -1.0)
    if last_t is None:
        return 0.0, 20
    return (strength if n - 1 - last_t <= 5 else 0.0), min(n - 1 - last_t, 20)


def smc_feature_vector(df):
    """The AI's input for one stock as of its last bar: len(FEATURE_NAMES) numbers, or None if there is too little data."""
    try:
        if df is None or len(df) < 60:
            return None
        d = df.tail(SMC_BARS)
        O, H, L, C = (d[c].to_numpy(float) for c in ("Open", "High", "Low", "Close"))
        if not (np.isfinite(O).all() and np.isfinite(H).all() and np.isfinite(L).all() and np.isfinite(C).all()):
            return None
        n = len(C)
        unit = max(float(np.median(H[-20:] - L[-20:])), 1e-9 * max(float(C[-1]), 1.0))
        st = _smc_structure(H, L, C, SMC_K_D)
        # weekly structure (higher-timeframe bias)
        w = d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
        if len(w) >= 12:
            sw = _smc_structure(w["High"].to_numpy(float), w["Low"].to_numpy(float), w["Close"].to_numpy(float), SMC_K_W)
            trend_w, pd_w = float(sw["trend"]), _smc_pd(w["High"].to_numpy(float), w["Low"].to_numpy(float), w["Close"].to_numpy(float), sw)
        else:
            trend_w, pd_w = 0.0, 0.5
        liq = _smc_liquidity(H, L, C, st, unit, SMC_K_D)
        fvg = _smc_fvg(H, L, C, unit)
        ob = _smc_ob(H, L, C, st, unit)
        disp = _smc_displacement(O, H, L, C)
        ev = st["events"]
        vec = [float(st["trend"]), trend_w,
               float(_smc_age(ev, ("bos_up",), n)), float(_smc_age(ev, ("bos_dn",), n)),
               float(_smc_age(ev, ("choch_up",), n)), float(_smc_age(ev, ("choch_dn",), n)),
               _smc_pd(H, L, C, st), pd_w,
               min(liq[0], SMC_DIST_CAP), min(liq[1], SMC_DIST_CAP), float(liq[2]), float(liq[3]),
               float(liq[4]), float(liq[5]), float(liq[6]),
               float(fvg[0]), float(fvg[1]), fvg[2], fvg[3], float(fvg[4]), float(fvg[5]),
               ob[0], ob[1], float(ob[2]), float(ob[3]), ob[4], ob[5],
               disp[0], float(disp[1])]
        if len(vec) != len(FEATURE_NAMES) or not np.isfinite(vec).all():
            return None
        return [float(x) for x in vec]
    except Exception:
        warn_once('smc', 'SMC feature extraction failed - models get neutral 50 for this stock')
        return None

N_FEATURES = N_CORE_FEATURES      # the AI sees exactly these Smart Money numbers (no other technicals)


class StockAnalyticsGUI:
    # Safe defaults so the scoring/learning methods also work on an object built WITHOUT the window
    # (used by the offline builder and by tests); __init__ sets the real per-instance values.
    _scaler = None
    _scaler_mtime = None
    _base_rate = {}
    _rf_dirty = False
    _nn_dirty = False

    def __init__(self, root):
        self.root = root
        self.root.title("NSE Precision AI  ·  Master Scanner")
        self.root.geometry("1680x960")
        self.root.minsize(1400, 800)
        self.root.configure(bg=BG_DEEP)
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.current_theme = "DARK"

        # ── PERF CACHES (in-memory, per app instance) ───────────────────────
        # 1) Raw OHLCV pulled during a scan is kept here so selecting a
        #    ticker from the list can draw instantly instead of re-downloading.
        self.ticker_df_cache = {}
        # 2) KNN reference set + fitted index — reloaded/refit only when
        #    feature_buffer.json actually changes (mtime check), instead of
        #    on every single get_knn() call.
        self._knn_mtime = None
        self._knn_model = None
        self._knn_X = None
        self._knn_Y = None
        # 3) RF / NN models — reloaded only when their file on disk actually
        #    changes (mtime check), instead of on every call.
        self._rf_mtime = None
        self._rf_model = None
        self._nn_mtime = None
        self._nn_model = None
        # In-memory models with updates not yet written to disk (bulk bootstrap
        # batches its disk writes instead of re-dumping the model per example).
        self._rf_dirty = False
        self._nn_dirty = False
        self._scaler = None
        self._scaler_mtime = None
        self._base_rate = {}

        self._build_fonts()
        self._build_layout()

    def _build_fonts(self):
        self.F_BRAND  = ("Arial", 12, "bold")
        self.F_LABEL  = ("Arial", 9)
        self.F_LABSM  = ("Arial", 8)
        self.F_MONO   = ("Consolas", 10)        
        self.F_MONOHD = ("Consolas", 11, "bold")
        self.F_TITLE  = ("Arial", 11, "bold")
        self.F_TAG    = ("Arial", 8)

    def _build_layout(self):
        self._build_topbar()
        self._build_body()
        self._build_log()

    def _build_topbar(self):
        self.bar = tk.Frame(self.root, bg=BG_HEADER, height=48)
        self.bar.pack(fill="x", side="top")
        self.bar.pack_propagate(False)

        self.brand_lbl = tk.Label(self.bar, text="NSE PRECISION AI", bg=BG_HEADER, fg=TEXT_PRI, font=self.F_BRAND)
        self.brand_lbl.pack(side="left", padx=20)
        self.sub_brand_lbl = tk.Label(self.bar, text="MASTER SCANNER", bg=BG_HEADER, fg=TEXT_SEC, font=self.F_LABEL)
        self.sub_brand_lbl.pack(side="left")

        self.sep = tk.Frame(self.root, bg=BORDER, height=1)
        self.sep.pack(fill="x")

        self.attr_lbl = tk.Label(self.bar, text="Designed & Conceived by TPS", bg=BG_HEADER, fg=TEXT_SEC, font=self.F_LABSM)
        self.attr_lbl.pack(side="right", padx=20)

        self.status_var = tk.StringVar(value="READY")
        self.status_lbl = tk.Label(self.bar, textvariable=self.status_var, bg="#1a2332" if IS_DARK_MODE else "#ccd0d5", fg=TEXT_SEC, font=("Consolas", 9, "bold"), padx=10, pady=4, relief="flat")
        self.status_lbl.pack(side="right", padx=12, pady=8)

        self.run_btn = tk.Button(
            self.bar, text="▶  RUN SCAN", command=self.start_thread,
            bg=ACCENT_ACT, fg="white", font=("Arial", 9, "bold"),
            relief="flat", padx=16, pady=6, cursor="hand2",
            activebackground="#1a56e8", activeforeground="white", bd=0)
        self.run_btn.pack(side="left", padx=20, pady=8)

        self.theme_btn = tk.Button(
            self.bar, text="🌙 DARK MODE" if IS_DARK_MODE else "☀️ LIGHT MODE", command=self.toggle_theme,
            bg=BORDER, fg=TEXT_PRI, font=("Arial", 8, "bold"),
            relief="flat", padx=10, pady=4, cursor="hand2", bd=0)
        self.theme_btn.pack(side="left", padx=10, pady=8)

        prog_frame = tk.Frame(self.bar, bg=BG_HEADER)
        prog_frame.pack(side="left", fill="y", pady=14)

        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TV.Horizontal.TProgressbar", troughcolor=BORDER, background=ACCENT_ACT, darkcolor=ACCENT_ACT, lightcolor=ACCENT_ACT, bordercolor=BORDER, thickness=4)
        self.progress = ttk.Progressbar(prog_frame, length=220, mode="determinate", style="TV.Horizontal.TProgressbar")
        self.progress.pack(side="left", padx=4)

    def toggle_theme(self):
        global BG_DEEP, BG_PANEL, BG_HEADER, BG_LOG, BG_CHART, BORDER, TEXT_PRI, TEXT_SEC, TEXT_HDR
        
        if self.current_theme == "DARK":
            self.current_theme = "LIGHT"
            BG_DEEP    = "#f3f4f6"   
            BG_PANEL   = "#ffffff"   
            BG_HEADER  = "#ffffff"   
            BG_LOG     = "#f9fafb"   
            BG_CHART   = "#ffffff"   
            BORDER     = "#e5e7eb"   
            TEXT_PRI   = "#111827"   
            TEXT_SEC   = "#4b5563"   
            TEXT_HDR   = "#6b7280"   
        else:
            self.current_theme = "DARK"
            BG_DEEP    = "#0d1117"
            BG_PANEL   = "#131920"
            BG_HEADER  = "#0d1117"
            BG_LOG     = "#0a0e13"
            BG_CHART   = "#131920"
            BORDER     = "#1e2d3d"
            TEXT_PRI   = "#d1d4dc"
            TEXT_SEC   = "#787b86"
            TEXT_HDR   = "#5d6673"
            
        self.root.configure(bg=BG_DEEP)
        
        def recolor_tree(widget):
            w_class = widget.winfo_class()
            if w_class in ("Frame", "Panedwindow"):
                w_path = str(widget).lower()
                if "log" in w_path:
                    widget.configure(bg=BG_LOG)
                elif "bar" in w_path or "top" in w_path:
                    widget.configure(bg=BG_HEADER)
                elif "chart" in w_path:
                    widget.configure(bg=BG_CHART)
                elif "list" in w_path or "panel" in w_path:
                    widget.configure(bg=BG_PANEL)
                else:
                    widget.configure(bg=BG_DEEP)
            elif w_class == "Label":
                w_text = widget.cget("text").upper()
                if any(x in w_text for x in ("PRECISION", "SCANNER", "PICKS")):
                    widget.configure(bg=widget.master.cget("bg"), fg=TEXT_PRI)
                else:
                    widget.configure(bg=widget.master.cget("bg"), fg=TEXT_SEC)
            elif w_class == "Listbox":
                widget.configure(bg=BG_PANEL, fg=TEXT_PRI)
            elif w_class == "Text":
                widget.configure(bg=BG_LOG, fg="#0e7490" if self.current_theme == "LIGHT" else "#4ec9b0")
            elif w_class == "Button":
                if "RUN" not in widget.cget("text"):
                    widget.configure(bg=BG_PANEL, fg=TEXT_PRI)
            for child in widget.winfo_children():
                recolor_tree(child)

        recolor_tree(self.root)
        self._render_placeholder()
        self.log(f"Switched UI environment to {self.current_theme} profile context mode.")

    def _refresh_list_themes(self, lb, dataset, top_bg, top_fg):
        lb.configure(bg=BG_PANEL, fg=TEXT_PRI)
        for i, x in enumerate(dataset):
            if i == 0:
                lb.itemconfig(i, {'bg': top_bg, 'fg': top_fg})
            elif i < 3:
                lb.itemconfig(i, {'bg': "#1a1f2e" if IS_DARK_MODE else "#f1f3f4", 'fg': TEXT_PRI})
            else:
                lb.itemconfig(i, {'bg': BG_PANEL, 'fg': TEXT_PRI})

    def _build_body(self):
        body = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg=BORDER, sashwidth=1, sashrelief="flat", bd=0)
        body.pack(expand=True, fill="both")

        # ── LEFT PANEL ─────────────────────────────────────────────────────────
        left = tk.Frame(body, bg=BG_PANEL, width=460)
        body.add(left, minsize=420)

        self.buy_list  = self._build_ticker_list(left, "BULLISH PICKS", ACCENT_BUY)
        self.sell_list = self._build_ticker_list(left, "BEARISH PICKS", ACCENT_SEL)

        self.buy_list.bind("<<ListboxSelect>>",  self.on_select)
        self.sell_list.bind("<<ListboxSelect>>", self.on_select)

        self._build_model_stats_panel(left)

        # ── CHART PANEL ────────────────────────────────────────────────────────
        chart_panel = tk.Frame(body, bg=BG_CHART, bd=0)
        body.add(chart_panel)

        self._build_chart_area(chart_panel)

    def _build_model_stats_panel(self, parent):
        """A fixed-height box with TWO sections, each showing every model's
        real, measured TP/FP/TN/FN and F1:
          - 1-YEAR HISTORY: graded in batches, only when new tickers get
            bootstrapped, against historical examples deliberately held back
            and never trained on.
          - LIVE SIGNALS: graded incrementally, one real resolved signal at
            a time — this is the one that shows whether a model is actually
            improving as real trades play out.
        Both color green on F1 improving, red on F1 declining, grey on the
        first-ever measurement (nothing to compare yet)."""
        box = tk.Frame(parent, bg=BG_PANEL, height=250)
        box.pack(fill="x", side="bottom")
        box.pack_propagate(False)

        sep_top = tk.Frame(parent, bg=BORDER, height=1)
        sep_top.pack(fill="x", side="bottom")

        self.stats_labels = {"history": {}, "live": {}}

        def build_section(section_key, title, accent_color, detail_default):
            sec_hdr = tk.Frame(box, bg=BG_PANEL)
            sec_hdr.pack(fill="x")
            bar = tk.Frame(sec_hdr, bg=accent_color, width=3)
            bar.pack(side="left", fill="y")
            tk.Label(sec_hdr, text=title, bg=BG_PANEL, fg=TEXT_PRI,
                     font=("Arial", 8, "bold"), padx=10, pady=4).pack(side="left")

            rows_frame = tk.Frame(box, bg=BG_PANEL)
            rows_frame.pack(fill="x", padx=14, pady=(0, 4))
            for key, name in [("knn", "KNN"), ("rf", "RF"), ("nn", "NN")]:
                row = tk.Frame(rows_frame, bg=BG_PANEL)
                row.pack(fill="x", pady=0)
                name_lbl = tk.Label(row, text=f"{name:<4}", bg=BG_PANEL, fg=TEXT_SEC, font=("Consolas", 8, "bold"), width=4, anchor="w")
                name_lbl.pack(side="left")
                f1_lbl = tk.Label(row, text="F1: —", bg=BG_PANEL, fg=TEXT_SEC, font=("Consolas", 8, "bold"), width=9, anchor="w")
                f1_lbl.pack(side="left")
                detail_lbl = tk.Label(row, text=detail_default, bg=BG_PANEL, fg=TEXT_HDR, font=("Consolas", 7), anchor="w")
                detail_lbl.pack(side="left", padx=(6, 0))
                self.stats_labels[section_key][key] = {"name": name_lbl, "f1": f1_lbl, "detail": detail_lbl}

        build_section("history", "1-YEAR HISTORY (batch, on bootstrap)", GOLD, "not enough data yet")
        sep_mid = tk.Frame(box, bg=BORDER, height=1)
        sep_mid.pack(fill="x", padx=14, pady=(2, 2))
        build_section("live", "LIVE SIGNALS (incremental, real-time)", ACCENT_ACT, "not enough real data yet")

        self._refresh_stats_panel()

    def _refresh_stats_panel(self):
        """Repaints both sections of the Model Performance box from whatever
        is currently on disk in ai_models/model_stats.json — safe to call
        from any thread via root.after, and safe to call before the panel
        even exists yet."""
        if not hasattr(self, 'stats_labels'):
            return
        stats = self._load_model_stats()

        for section in ("history", "live"):
            section_stats = stats.get(section, {})
            for key in ("knn", "rf", "nn"):
                s = section_stats.get(key)
                widgets = self.stats_labels[section][key]
                if not s or (s["tp"] + s["fp"] + s["tn"] + s["fn"]) == 0:
                    widgets["f1"].config(text="F1: —", fg=TEXT_SEC)
                    widgets["detail"].config(text="not enough data yet" if section == "history" else "not enough real data yet")
                    continue
                f1 = s.get("last_f1", 0.0) or 0.0
                trend = s.get("trend")
                color = TEXT_PRI
                if trend == "up":
                    color = ACCENT_BUY
                elif trend == "down":
                    color = ACCENT_SEL
                widgets["f1"].config(text=f"F1: {f1:.2f}", fg=color)
                widgets["detail"].config(text=f"TP{s['tp']} FP{s['fp']} TN{s['tn']} FN{s['fn']}", fg=TEXT_HDR)

    def _build_ticker_list(self, parent, title, accent_color):
        hdr_frame = tk.Frame(parent, bg=BG_PANEL)
        hdr_frame.pack(fill="x", padx=0, pady=(0, 0))

        accent_bar = tk.Frame(hdr_frame, bg=accent_color, width=3)
        accent_bar.pack(side="left", fill="y")

        tk.Label(hdr_frame, text=title, bg=BG_PANEL, fg=TEXT_PRI, font=("Arial", 9, "bold"), padx=12, pady=8).pack(side="left")

        col_hdr = tk.Frame(parent, bg=BG_DEEP)
        col_hdr.pack(fill="x")
        cols = [("TICKER", 90), ("SCORE", 48), ("KNN", 40), ("RF", 40), ("NN", 40)]
        for c, w in cols:
            tk.Label(col_hdr, text=c, width=w // 7, bg=BG_DEEP, fg=TEXT_HDR, font=("Consolas", 8),
                     anchor="w" if c == "TICKER" else "e").pack(side="left", padx=(6 if c == "TICKER" else 2))

        sep = tk.Frame(parent, bg=BORDER, height=1)
        sep.pack(fill="x")

        lb_frame = tk.Frame(parent, bg=BG_PANEL)
        lb_frame.pack(fill="both", expand=True)

        lb = tk.Listbox(lb_frame, font=("Consolas", 10), bg=BG_PANEL, fg=TEXT_PRI, selectbackground="#1e3a5f",
                        selectforeground=TEXT_PRI, borderwidth=0, highlightthickness=0, relief="flat", activestyle="none")
        lb.pack(side="left", fill="both", expand=True)

        sb = ttk.Scrollbar(lb_frame, orient="vertical", command=lb.yview)
        sb.pack(side="right", fill="y")
        lb.config(yscrollcommand=sb.set)

        sep2 = tk.Frame(parent, bg=BORDER, height=1)
        sep2.pack(fill="x")

        return lb

    def _build_chart_area(self, parent):
        self.chart_hdr = tk.Frame(parent, bg=BG_CHART, height=36)
        self.chart_hdr.pack(fill="x", side="top")
        self.chart_hdr.pack_propagate(False)

        self.chart_title_var = tk.StringVar(value="Select a ticker to view chart")
        self.chart_title_lbl = tk.Label(self.chart_hdr, textvariable=self.chart_title_var, bg=BG_CHART, fg=TEXT_PRI, font=("Arial", 10, "bold"), padx=16)
        self.chart_title_lbl.pack(side="left", pady=6)

        self.chart_badge = tk.Label(self.chart_hdr, text="1D  ·  NSE  ·  EMA 50/100", bg=BG_CHART, fg=TEXT_SEC, font=("Consolas", 8))
        self.chart_badge.pack(side="left")

        self.chart_sep = tk.Frame(parent, bg=BORDER, height=1)
        self.chart_sep.pack(fill="x")

        self._build_fno_panel(parent)

        self.fig = Figure(figsize=(9, 6), dpi=110, facecolor=BG_CHART)
        self.ax  = self.fig.add_subplot(111, facecolor=BG_CHART)
        self.ax2 = self.ax.twinx()   

        self.fig.subplots_adjust(left=0.05, right=0.93, top=0.95, bottom=0.08)
        self._style_axes(self.ax)

        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.get_tk_widget().configure(bg=BG_CHART, highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self._render_placeholder()

    def _build_fno_panel(self, parent):
        """A dedicated strip for the on-demand F&O read, separate from the
        chart title bar — this now carries real information (chosen
        strike, Delta, expiry, 1-lot cost, OI-buildup verdict, PCR), not
        just a one-line status string, so it earns its own row."""
        self.fno_panel = tk.Frame(parent, bg=BG_PANEL, height=54)
        self.fno_panel.pack(fill="x", side="top")
        self.fno_panel.pack_propagate(False)

        # ── "message" state — centered single line, used for the initial
        # prompt, loading spinner text, and unavailable/not-F&O states.
        self.fno_message_var = tk.StringVar(value="Select a candidate to see its option-chain read")
        self.fno_message_lbl = tk.Label(self.fno_panel, textvariable=self.fno_message_var,
                                         bg=BG_PANEL, fg=TEXT_SEC, font=("Arial", 9))

        # ── "chips" state — the real payload, shown once a read succeeds.
        self.fno_chips_frame = tk.Frame(self.fno_panel, bg=BG_PANEL)
        self._fno_chip_labels = {}

        chip_defs = [
            ("contract",  "CONTRACT"),
            ("delta",     "DELTA"),
            ("expiry",    "EXPIRY"),
            ("cost",      "1 LOT COST"),
            ("oi_signal", "OI SIGNAL"),
            ("pcr",       "PCR"),
            ("as_of",     "AS OF (EOD)"),
        ]
        for i, (key, label) in enumerate(chip_defs):
            if i > 0:
                tk.Frame(self.fno_chips_frame, bg=BORDER, width=1).pack(side="left", fill="y", pady=11)
            cell = tk.Frame(self.fno_chips_frame, bg=BG_PANEL)
            cell.pack(side="left", padx=15, pady=7)
            tk.Label(cell, text=label, bg=BG_PANEL, fg=TEXT_HDR, font=("Consolas", 7, "bold")).pack(anchor="w")
            val_lbl = tk.Label(cell, text="—", bg=BG_PANEL, fg=TEXT_PRI, font=("Consolas", 12, "bold"))
            val_lbl.pack(anchor="w")
            self._fno_chip_labels[key] = val_lbl

        self._show_fno_message("Select a candidate to see its option-chain read")

        sep = tk.Frame(parent, bg=BORDER, height=1)
        sep.pack(fill="x")

    def _show_fno_message(self, msg, color=None):
        self.fno_chips_frame.pack_forget()
        self.fno_message_var.set(msg)
        self.fno_message_lbl.configure(fg=color or TEXT_SEC)
        self.fno_message_lbl.pack(fill="both", expand=True)

    def _show_fno_chips(self):
        self.fno_message_lbl.pack_forget()
        self.fno_chips_frame.pack(fill="both", expand=True)

    def _update_fno_panel(self, data):
        """Renders the result of _analyze_fno() into the chip strip, or
        falls back to a plain status message for anything short of a
        clean 'ok'."""
        status = data.get("status")
        if status == "not_fno":
            self._show_fno_message("Not an F&O-eligible stock")
            return
        if status != "ok":
            reason = data.get("reason")
            msg = ("No moderately-ITM strike found in this expiry"
                   if reason == "no_itm_band_match" else
                   "F&O data unavailable right now")
            self._show_fno_message(msg)
            return

        is_ce = data["type"] == "CE"
        headline_color = ACCENT_BUY if is_ce else ACCENT_SEL

        self._fno_chip_labels["contract"].configure(
            text=f"{data['strike']:,.0f} {data['type']}", fg=headline_color)
        self._fno_chip_labels["delta"].configure(
            text=f"{data['delta']:+.2f}", fg=TEXT_PRI)

        exp_date = self._parse_any_date(data["expiry"])
        exp_short = exp_date.strftime("%d %b").upper() if exp_date else str(data["expiry"])
        self._fno_chip_labels["expiry"].configure(text=exp_short, fg=TEXT_PRI)

        if data.get("cost"):
            self._fno_chip_labels["cost"].configure(text=f"₹{data['cost']:,.0f}", fg=TEXT_PRI)
        else:
            self._fno_chip_labels["cost"].configure(text="lot n/a", fg=TEXT_SEC)

        sig = data["oi_signal"]
        sig_color = ACCENT_BUY if sig in ("Long Buildup", "Short Covering") else ACCENT_SEL
        self._fno_chip_labels["oi_signal"].configure(text=sig.upper(), fg=sig_color)

        if data.get("pcr") is not None:
            pcr = data["pcr"]
            tag = "PUT-HEAVY" if pcr > 1.2 else ("CALL-HEAVY" if pcr < 0.8 else "BALANCED")
            tag_color = GOLD if tag != "BALANCED" else TEXT_PRI
            self._fno_chip_labels["pcr"].configure(text=f"{pcr:.2f}  {tag}", fg=tag_color)
        else:
            self._fno_chip_labels["pcr"].configure(text="—", fg=TEXT_SEC)

        as_of = data.get("as_of")
        if as_of:
            try:
                as_of_short = datetime.strptime(as_of, "%Y-%m-%d").strftime("%d %b").upper()
            except Exception:
                as_of_short = as_of
            self._fno_chip_labels["as_of"].configure(text=as_of_short, fg=GOLD)
        else:
            self._fno_chip_labels["as_of"].configure(text="—", fg=TEXT_SEC)

        self._show_fno_chips()

    def _style_axes(self, ax):
        ax.set_facecolor(BG_CHART)
        self.fig.patch.set_facecolor(BG_CHART)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
            spine.set_linewidth(0.5)
        ax.tick_params(colors=TEXT_SEC, labelsize=7, length=3, width=0.5)
        ax.grid(True, color=BORDER, linewidth=0.4, linestyle='-', alpha=0.7)

    def _render_placeholder(self):
        self.ax.clear(); self.ax2.clear()
        self.ax.set_facecolor(BG_CHART)
        self.ax.text(0.5, 0.5, "Select a ticker from the list", transform=self.ax.transAxes, ha='center', va='center', color=TEXT_HDR, fontsize=11, fontfamily='Arial')
        self.ax.set_xticks([]); self.ax.set_yticks([])
        for spine in self.ax.spines.values():
            spine.set_edgecolor(BORDER); spine.set_linewidth(0.5)
        self.canvas.draw()

    def _build_log(self):
        self.log_sep = tk.Frame(self.root, bg=BORDER, height=1)
        self.log_sep.pack(fill="x")

        self.log_frame = tk.Frame(self.root, bg=BG_LOG, height=110)
        self.log_frame.pack(fill="x", side="bottom")
        self.log_frame.pack_propagate(False)

        log_hdr_frame = tk.Frame(self.log_frame, bg=BG_LOG)
        log_hdr_frame.pack(fill="x", padx=14, pady=(6, 0))
        self.log_hdr_lbl = tk.Label(log_hdr_frame, text="ACTIVITY LOG", bg=BG_LOG, fg=TEXT_HDR, font=("Consolas", 7, "bold"))
        self.log_hdr_lbl.pack(side="left")

        self.log_text = tk.Text(self.log_frame, height=4, font=("Consolas", 9), bg=BG_LOG, fg="#4ec9b0" if IS_DARK_MODE else "#005f4e", insertbackground="#4ec9b0", borderwidth=0, highlightthickness=0, relief="flat", padx=14, pady=4)
        self.log_text.pack(fill="both", expand=True)

    def log(self, msg):
        self.root.after(0, lambda: (
            self.log_text.insert(tk.END, f"  {time.strftime('%H:%M:%S')}  {msg}\n"),
            self.log_text.see(tk.END)
        ))

    def set_status(self, text, color=TEXT_SEC):
        self.root.after(0, lambda: (
            self.status_var.set(text),
            self.status_lbl.config(fg=color)
        ))

    def on_closing(self):
        try:
            self._flush_models()
        except Exception:
            logger.exception("flush on close failed")
        self.root.destroy(); os._exit(0)

    # ── SIGNAL OUTCOME TRACKING (additive) ───────────────────────────────────
    # These three methods only read/write signal_history/signal_log.json.
    # They do not touch scan_cache, the scoring functions, the 8-condition
    # buy/sell gate, or any GUI element — they simply keep a record of what
    # was signalled and, later, what actually happened.

    def _load_signal_log(self):
        # Corrupt -> quarantined + [] ; unreadable -> raises (callers abort rather than overwrite history).
        return read_json_or_quarantine(SIGNAL_LOG_PATH, [], expect_type=list)

    def _save_signal_log(self, records):
        try:
            atomic_write_json(SIGNAL_LOG_PATH, records, indent=2)
        except Exception:
            logger.exception("could not save signal_log.json")

    def _log_signal(self, ticker, direction, entry_price, k, rf, nn, tot, features, signal_date=None):
        """Called once per fired signal. Records what was flagged, including the exact feature
        vector used — this is what makes the later feedback loop possible.

        signal_date is the date of the LAST BAR the signal was computed on (so entry_price and
        signal_date always refer to the same candle). Same ticker/direction/date already logged and
        unresolved -> that entry is REPLACED (crash-rescan, later post-close run); a resolved entry
        is never touched. v8: the same stock/direction is not logged again within
        LOG_MIN_GAP_TRADING_DAYS sessions, because the 3-day outcomes would overlap and the same
        move would be counted as several 'independent' lessons."""
        try:
            sig_dt = signal_date or date.today()
            sig_d = sig_dt.isoformat()
            records = self._load_signal_log()
            new_rec = {
                "ticker": ticker,
                "direction": direction,           # "buy" or "sell"
                "signal_date": sig_d,
                "entry_price": float(entry_price),   # close of the signal bar (the trade itself enters at the NEXT open)
                "k": float(k), "rf": float(rf), "nn": float(nn), "tot": float(tot),
                "features": features,             # raw feature vector, needed to feed the models later
                "schema": SCHEMA_VERSION,
                "resolved": False,
                "outcome_date": None,
                "exit_price": None,
                "return_pct": None,
                "correct": None
            }
            for idx, r in enumerate(records):
                if r.get("ticker") == ticker and r.get("direction") == direction:
                    if r.get("signal_date") == sig_d:
                        if r.get("resolved"):
                            return
                        records[idx] = new_rec
                        self._save_signal_log(records)
                        return
                    try:
                        gap = int(np.busday_count(date.fromisoformat(r["signal_date"]), sig_dt))
                    except Exception:
                        continue
                    if 0 < gap < LOG_MIN_GAP_TRADING_DAYS:
                        return                     # too close to an earlier signal on the same stock
            records.append(new_rec)
            self._save_signal_log(records)
        except Exception:
            logger.exception("could not log signal %s %s", ticker, direction)

    def _check_pending_outcomes(self):
        """Grades past signals the way YOUR trade works: enter at the OPEN of the first session after
        the signal day, exit at the CLOSE of the HOLD_TRADING_DAYS-th session after it. A buy succeeds
        if that is up >= OUTCOME_MIN_THRESHOLD %, a sell if it is down >= that. (A dip on the way is
        fine.) Also records the best move and the worst move against you inside the hold. The
        real outcome is then fed to the AI via _append_feedback, labelled 'did the trade work in its
        own direction' (1/0)."""
        try:
            records = self._load_signal_log()
            if not records:
                return
            today = date.today()
            # a bar dated today is still forming unless the market has closed (same 16:00 rule as the cache session)
            last_final = pd.Timestamp(today) if time.localtime().tm_hour >= 16 else pd.Timestamp(today) - pd.Timedelta(days=1)
            updated = False
            for rec in records:
                if rec.get("resolved"):
                    continue
                try:
                    sig_date = date.fromisoformat(rec["signal_date"])
                except Exception:
                    continue
                if (today - sig_date).days < OUTCOME_LOOKBACK_DAYS:
                    continue

                ticker = rec["ticker"]
                t_yf = TICKER_MAP.get(ticker, f"{ticker}.NS")
                try:
                    recent = fetch_daily_ohlcv(t_yf, start=sig_date.isoformat(),
                                               end=(today + timedelta(days=1)).isoformat())
                    if recent is None or recent.empty:
                        continue
                    idx = pd.to_datetime(recent.index)
                    if getattr(idx, "tz", None) is not None:
                        idx = idx.tz_localize(None)
                    recent.index = idx.normalize()
                    sig_ts = pd.Timestamp(sig_date)
                    after = recent[(recent.index > sig_ts) & (recent.index <= last_final)]
                    if len(after) < HOLD_TRADING_DAYS:
                        continue   # the 3rd session has not finished yet
                    hold = after.iloc[:HOLD_TRADING_DAYS]
                    entry_open = float(hold['Open'].iloc[0])        # next session's open = your actual entry
                    exit_price = float(hold['Close'].iloc[-1])      # close of the Nth session
                    is_buy = rec["direction"] == "buy"
                    if not (entry_open > 0):
                        continue
                    closes = [entry_open] + [float(x) for x in hold['Close']]
                    steps = np.diff(closes)                          # entry open -> close1 -> close2 -> close3
                    straight = bool(np.all(steps > 0)) if is_buy else bool(np.all(steps < 0))
                    if is_buy:
                        ret_pct  = (exit_price / entry_open - 1) * 100
                        touch    = (float(hold['High'].max()) / entry_open - 1) * 100
                        dip      = (1 - float(hold['Low'].min()) / entry_open) * 100
                    else:
                        ret_pct  = (1 - exit_price / entry_open) * 100      # profit from the short side
                        touch    = (1 - float(hold['Low'].min()) / entry_open) * 100
                        dip      = (float(hold['High'].max()) / entry_open - 1) * 100
                    # 1e-9 tolerance: a trade landing EXACTLY on the line (e.g. 101.25 -> 97.20 = -4.00%) must count; plain float arithmetic can miss it by 1e-15
                    correct = (ret_pct >= OUTCOME_MIN_THRESHOLD - 1e-9) and (straight or not REQUIRE_STRAIGHT_MOVE)
                except Exception:
                    logger.exception("outcome check failed for %s (%s)", ticker, rec.get("signal_date"))
                    continue

                rec["resolved"] = True
                rec["outcome_date"] = today.isoformat()
                rec["entry_open"] = round(entry_open, 4)
                rec["exit_price"] = exit_price
                rec["return_pct"] = round(ret_pct, 2)        # in the signal's direction, from the entry open
                rec["best_move_pct"] = round(touch, 2)
                rec["worst_dip_pct"] = round(dip, 2)
                rec["correct"] = bool(correct)
                rec["straight"] = bool(straight)
                updated = True
                self.log(f"Signal outcome — {ticker} ({rec['direction'].upper()}): "
                          f"{ret_pct:+.2f}% by day {HOLD_TRADING_DAYS} (worst dip {dip:.1f}%, "
                          f"{'straight' if straight else 'wobbled'}) → {'GEM' if correct else 'no'}")

                if rec.get("features"):
                    self._append_feedback(rec["features"], 1 if correct else 0, is_buy=is_buy)

            if updated:
                self._save_signal_log(records)
        except Exception:
            logger.exception("_check_pending_outcomes aborted")

    # ── AI MODEL PERSISTENCE + LEARNING ──────────────────────────────────────
    def _load_feature_buffer(self):
        return read_json_or_quarantine(FEATURE_BUFFER_PATH, [], expect_type=list)

    def _save_feature_buffer(self, buf):
        try:
            atomic_write_json(FEATURE_BUFFER_PATH, buf)
        except Exception:
            logger.exception("could not save feature_buffer.json")

    def _empty_stat_block(self):
        return {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "last_f1": None, "trend": None}

    def _load_model_stats(self):
        default = {"live": {k: self._empty_stat_block() for k in ("knn", "rf", "nn")},
                   "history": {k: self._empty_stat_block() for k in ("knn", "rf", "nn")}}
        try:
            data = read_json_or_quarantine(MODEL_STATS_PATH, None, expect_type=dict)
            if data is not None and "live" in data and "history" in data:
                return data
        except Exception:
            logger.exception("model_stats.json unreadable")
        # model_stats.json was deleted (model reset) — restore Live stats
        # from the persistent archive so the Live counter never resets
        try:
            if LIVE_STATS_ARCHIVE.exists():
                with open(LIVE_STATS_ARCHIVE, "r") as f:
                    archived_live = json.load(f)
                default["live"] = archived_live
                self.log("Live signal stats restored from archive after model reset.")
        except Exception:
            logger.exception("live_stats_archive.json unreadable")
        return default

    def _save_model_stats(self, stats):
        try:
            atomic_write_json(MODEL_STATS_PATH, stats, indent=2)
            # Also persist the Live section to the archive in signal_history/
            # so it survives model resets (model_stats.json gets deleted,
            # signal_history/ never does)
            atomic_write_json(LIVE_STATS_ARCHIVE, stats.get("live", {}), indent=2)
        except Exception:
            logger.exception("could not save model stats")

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
            for key in ("knn", "rf", "nn"):
                hist = stats["history"].get(key, {})
                live = stats["live"].get(key, {})
                history_f1 = hist.get("last_f1")
                live_f1 = live.get("last_f1")
                live_n = live.get("tp", 0) + live.get("fp", 0) + live.get("tn", 0) + live.get("fn", 0)
                r = self._resultant_f1(history_f1, live_f1, live_n)
                resultants[key] = max(r, WEIGHT_FLOOR)   # floor so no model gets zeroed out

            total = sum(resultants.values())
            if total <= 0 or not np.isfinite(total):
                return
            weights = {
                "k":  resultants["knn"] / total,
                "rf": resultants["rf"]  / total,
                "nn": resultants["nn"]  / total,
            }
            atomic_write_json(LEARNED_WEIGHTS_PATH, weights)
        except Exception:
            logger.exception("_update_learned_weights failed")

    def _evaluate_before_learning(self, features, label_up, buf_before, is_buy=True):
        """LIVE SIGNALS section — updates incrementally, one real resolved signal at a time. BEFORE any
        model touches this new real example, ask each model what it would have predicted and score
        that against what actually happened.

        v8: the label is 'the trade worked in its own direction' (1/0) and every model score is
        'how likely is that', on a scale where 50 = no better than the typical candidate. So
        'predicted >= 50' means 'expects a gem' and the label is used as-is for buys AND sells."""
        try:
            stats = self._load_model_stats()
            actual_hit = bool(label_up)

            knn_ready = len(buf_before) >= MIN_SAMPLES_TO_LEARN
            rf_ready  = RF_MODEL_PATH.exists()
            nn_ready  = NN_MODEL_PATH.exists()

            predictions = {}
            if knn_ready:
                predictions["knn"] = self.get_knn(features, is_buy) >= 50
            if rf_ready:
                predictions["rf"] = self.get_pattern_rf(features, is_buy) >= 50
            if nn_ready:
                predictions["nn"] = self.get_pattern_nn(features, is_buy) >= 50

            for key, predicted_hit in predictions.items():
                s = stats["live"].setdefault(key, self._empty_stat_block())
                self._record_confusion(s, predicted_hit, actual_hit)

            self._save_model_stats(stats)
            self.root.after(0, self._refresh_stats_panel)
        except Exception:
            logger.exception("_evaluate_before_learning failed")

    def _evaluate_history_batch(self, held_out_examples):
        """1-YEAR HISTORY section — graded on examples the models never trained on. Each example
        carries its own is_buy flag and a direction-aware label (1 = the trade worked)."""
        try:
            if not held_out_examples:
                return
            stats = self._load_model_stats()
            buf = self._load_feature_buffer()
            knn_ready = len(buf) >= MIN_SAMPLES_TO_LEARN
            rf_ready  = RF_MODEL_PATH.exists()
            nn_ready  = NN_MODEL_PATH.exists()

            for ex in held_out_examples:
                feat       = ex["features"]
                is_buy     = ex.get("is_buy", True)
                actual_hit = bool(ex["label"])

                if knn_ready:
                    self._record_confusion(stats["history"].setdefault("knn", self._empty_stat_block()),
                                            self.get_knn(feat, is_buy) >= 50, actual_hit)
                if rf_ready:
                    self._record_confusion(stats["history"].setdefault("rf", self._empty_stat_block()),
                                            self.get_pattern_rf(feat, is_buy) >= 50, actual_hit)
                if nn_ready:
                    self._record_confusion(stats["history"].setdefault("nn", self._empty_stat_block()),
                                            self.get_pattern_nn(feat, is_buy) >= 50, actual_hit)

            self._save_model_stats(stats)
            self.root.after(0, self._refresh_stats_panel)
        except Exception:
            logger.exception("_evaluate_history_batch failed")

    def _append_feedback(self, features, label_up, is_buy=True):
        """The core learning hook, called once per resolved real signal. label_up is (name kept for
        compatibility) the v8 label: 1 = the trade worked in its own direction by >= the threshold.
        First grades every model's CURRENT prediction against this real outcome (before it learns
        from it), then grows the shared dataset and updates RF and NN immediately."""
        try:
            if features is None or len(features) != N_FEATURES:
                logger.info("skipped learning from an older signal with %s inputs (models expect %d)", None if features is None else len(features), N_FEATURES)
                return
            buf_before = self._load_feature_buffer()
            self._evaluate_before_learning(features, label_up, buf_before, is_buy=is_buy)

            buf = buf_before + [{"features": features, "label": int(label_up), "is_buy": bool(is_buy)}]
            if len(buf) > BUFFER_CAP:
                buf = buf[-BUFFER_CAP:]
            self._save_feature_buffer(buf)

            self._update_nn_model(features, label_up, buf, is_buy=is_buy)
            self._update_rf_model(features, label_up, is_buy=is_buy)
        except Exception:
            logger.exception("_append_feedback failed")

    def _feat_to_dict(self, feat, is_buy=True):
        """River models take dict-of-features rather than array rows. 'dir' tells the forest
        whether this is a buy (+1) or a sell (-1) candidate; the Smart Money features keep their keys."""
        d = {f"f{i}": float(v) for i, v in enumerate(feat)}
        d["dir"] = 1.0 if is_buy else -1.0
        return d

    # ---- feature scaling (v8) ------------------------------------------------
    # The 18 features live on very different scales (RSI ~ 0-100, returns ~ 0.02). Unscaled, the
    # biggest number drowns out the rest for the KNN and the neural net. One StandardScaler is
    # fitted once, saved next to the models, and reused so training and live scoring agree.
    def _fit_scaler(self, feats):
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(np.array(feats, dtype=float))
        atomic_joblib_dump(sc, SCALER_PATH)
        self._scaler = sc
        self._scaler_mtime = SCALER_PATH.stat().st_mtime
        return sc

    def _get_scaler(self, buf=None):
        try:
            mt = SCALER_PATH.stat().st_mtime if SCALER_PATH.exists() else None
            if mt is not None:
                if self._scaler is None or self._scaler_mtime != mt:
                    self._scaler = joblib.load(SCALER_PATH)
                    self._scaler_mtime = mt
                return self._scaler
            if buf is not None and len(buf) >= MIN_SAMPLES_TO_LEARN:
                return self._fit_scaler([r["features"] for r in buf])
        except Exception:
            warn_once('scaler', 'feature scaler unavailable')
        return None

    def _scale_rows(self, feats, buf=None):
        X = np.array(feats, dtype=float).reshape(len(feats), -1)
        sc = self._get_scaler(buf)
        if sc is None:
            return X
        return np.clip(sc.transform(X), -5.0, 5.0)    # clip: one freak value must not dominate

    def _nn_rows(self, feats, dirs, buf=None):
        Z = self._scale_rows(feats, buf)
        d = np.array([1.0 if x else -1.0 for x in dirs]).reshape(-1, 1)
        return np.hstack([Z, d])

    @staticmethod
    def _to_score(p, neutral):
        """Maps a probability of 'gem' onto 0-100 where 50 = the neutral rate (no better than a typical
        candidate). Smooth and strictly increasing, so the best candidates never tie at a cap."""
        p = min(max(float(p), 0.0), 1.0)
        return 100.0 * p / (p + neutral) if (p + neutral) > 0 else 50.0

    def _flush_models(self):
        """Writes any in-memory model updates to disk (atomically)."""
        try:
            if getattr(self, "_rf_dirty", False) and self._rf_model is not None:
                atomic_joblib_dump(self._rf_model, RF_MODEL_PATH)
                self._rf_mtime = RF_MODEL_PATH.stat().st_mtime
                self._rf_dirty = False
            if getattr(self, "_nn_dirty", False) and self._nn_model is not None:
                atomic_joblib_dump(self._nn_model, NN_MODEL_PATH)
                self._nn_mtime = NN_MODEL_PATH.stat().st_mtime
                self._nn_dirty = False
        except Exception:
            logger.exception("_flush_models failed")

    def _update_rf_model(self, features, label_up, persist=True, is_buy=True):
        """Adaptive Random Forest (river) — true one-sample-at-a-time online learning."""
        try:
            rf = self._get_rf_model()
            if rf is None:
                rf = river_forest.ARFClassifier(n_models=10, seed=42)
            rf.learn_one(self._feat_to_dict(features, is_buy), int(label_up))
            self._rf_model = rf
            if persist:
                atomic_joblib_dump(rf, RF_MODEL_PATH)
                self._rf_mtime = RF_MODEL_PATH.stat().st_mtime
                self._rf_dirty = False
            else:
                self._rf_dirty = True
        except Exception:
            logger.exception("RF update failed")

    def _nn_partial_fit(self, nn, X, y, sw, classes=None):
        kw = {"classes": classes} if classes is not None else {}
        try:
            nn.partial_fit(X, y, sample_weight=sw, **kw)
        except TypeError:
            if not getattr(self, "_warned_nn_sw", False):
                self._warned_nn_sw = True
                logger.warning("This scikit-learn has no sample_weight for MLP.partial_fit — "
                               "NN trains without class balancing.")
            nn.partial_fit(X, y, **kw)

    def _update_nn_model(self, features, label_up, buf, persist=True, is_buy=True):
        """Neural net — one-sample-at-a-time online learning on SCALED inputs plus the trade
        direction, with class-balanced sample weights (gems are the minority; without balancing the
        net would just learn to say 'no' to everything)."""
        try:
            y = np.array([int(label_up)])
            labels = [r["label"] for r in buf]
            n_pos = sum(labels) + 1e-9
            n_neg = len(labels) - sum(labels) + 1e-9
            n_tot = len(labels)
            w = float(n_tot / (2 * n_pos)) if label_up == 1 else float(n_tot / (2 * n_neg))
            sample_weight = np.array([w])

            nn = self._get_nn_model()
            if nn is not None:
                X = self._nn_rows([features], [is_buy], buf)
                nn.warm_start = False   # warm_start=True made every single-sample partial_fit raise (see v7 fix)
                self._nn_partial_fit(nn, X, y, sample_weight)
            else:
                if len(set(labels)) < 2 or len(buf) < MIN_SAMPLES_TO_LEARN:
                    return
                nn = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=1,
                                    warm_start=False, random_state=42)
                Xall = self._nn_rows([r["features"] for r in buf], [r.get("is_buy", True) for r in buf], buf)
                yall = np.array(labels)
                sw = np.array([n_tot/(2*n_pos) if l == 1 else n_tot/(2*n_neg) for l in labels])
                self._nn_partial_fit(nn, Xall, yall, sw, classes=[0, 1])
            self._nn_model = nn
            if persist:
                atomic_joblib_dump(nn, NN_MODEL_PATH)
                self._nn_mtime = NN_MODEL_PATH.stat().st_mtime
                self._nn_dirty = False
            else:
                self._nn_dirty = True
        except Exception:
            logger.exception("NN update failed")

    # ── ML ENGINES ────────────────────────────────────────────────────────────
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

    def _inject(self, x, buy):
        # Aligned with 4 spaces to match internal class layout hierarchy
        row = f"  {x['t']:<10}  {x.get('tot',0):>5.1f}   {x.get('k',0):>4.0f}   {x.get('rf',0):>4.0f}   {x.get('nn',0):>4.0f}"
        (self.buy_list if buy else self.sell_list).insert(tk.END, row)

    def _finalize(self, buys, sells):
        def highlight(lb, data, top_bg, top_fg):
            lb.delete(0, tk.END)
            # Sort and safely insert all verified stocks that were captured
            for i, x in enumerate(sorted(data, key=lambda d: d['tot'], reverse=True)):
                row = f"  {x['t']:<10}  {x.get('tot',0):>5.1f}   {x.get('k',0):>4.0f}   {x.get('rf',0):>4.0f}   {x.get('nn',0):>4.0f}"
                lb.insert(tk.END, row)
                
                # Safe check: keeps the app from crashing if current_theme isn't set up yet
                active_ui = getattr(self, 'current_theme', 'DARK')
                list_bg = "#1a1f2e" if active_ui == "DARK" else "#f0f4f8"
                
                if i == 0:
                    lb.itemconfig(tk.END, {'bg': top_bg, 'fg': top_fg})
                elif i < 3:
                    lb.itemconfig(tk.END, {'bg': list_bg, 'fg': TEXT_PRI})

        # Render both tables cleanly on the main window thread
        highlight(self.buy_list,  buys,  "#0d2116", ACCENT_BUY)
        highlight(self.sell_list, sells, "#200d0d", ACCENT_SEL)

        self.run_btn.config(state="normal", text="▶  RUN SCAN")
        
        active_ui = getattr(self, 'current_theme', 'DARK')
        status_bg = "#0d2116" if active_ui == "DARK" else "#e2f5ec"
        
        self.set_status("✓  SCAN COMPLETE", ACCENT_BUY)
        self.status_lbl.config(bg=status_bg)
        self.log(f"Scan complete — {len(buys)} bullish, {len(sells)} bearish signals found.")

    def extract_feature_vector(self, df):
        """The AI's input for one stock as of its last bar: the Smart Money Concepts numbers (see FEATURE_NAMES).
        Market structure (BOS/CHoCH), liquidity (swing highs/lows, equal highs/lows, sweeps), fair value gaps,
        order blocks and breakers, premium/discount, displacement. Nothing else - no RSI, averages, volume, etc."""
        return smc_feature_vector(df)

    def _load_bootstrapped_set(self):
        try:
            data = read_json_or_quarantine(BOOTSTRAP_TRACKED_PATH, [], expect_type=list)
            return set(data)
        except Exception:
            logger.exception("bootstrapped_tickers.json unreadable")
        return set()

    def _save_bootstrapped_set(self, s):
        try:
            atomic_write_json(BOOTSTRAP_TRACKED_PATH, sorted(s))
        except Exception:
            logger.exception("could not save bootstrapped_tickers.json")

    def _ha_ema5_for_bootstrap(self, resampled_df):
        """Standalone copy of the weekly/monthly Heikin-Ashi EMA calculation
        used by the live gate in worker() — duplicated deliberately (not
        shared) so the bootstrap harvester below can never affect or risk
        the already-verified live gate logic."""
        if len(resampled_df) < 10:
            return None
        try:
            ha = pd.DataFrame(index=resampled_df.index)
            ha['Close'] = (resampled_df['Open'] + resampled_df['High'] + resampled_df['Low'] + resampled_df['Close']) / 4
            ha_open = [(resampled_df['Open'].iloc[0] + resampled_df['Close'].iloc[0]) / 2]
            for i in range(1, len(resampled_df)):
                ha_open.append((ha_open[i - 1] + ha['Close'].iloc[i - 1]) / 2)
            ha['Open'] = ha_open
            ha['Open_EMA5']  = ha['Open'].ewm(span=5, adjust=False).mean()
            ha['Close_EMA5'] = ha['Close'].ewm(span=5, adjust=False).mean()
            return ha
        except Exception:
            return None

    def _check_gate_historical(self, df_slice):
        """Exact same 8-condition buy/sell gate as worker() — re-checked as
        if df_slice's last row were 'today'. Used ONLY to find historical
        days that genuinely would have qualified, so bootstrap training
        examples match the real distribution of days the models are ever
        actually asked to score."""
        try:
            w = df_slice.resample('W-FRI').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}).dropna()
            m = df_slice.resample(MONTH_END_RULE).agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}).dropna()
            if len(w) < 10 or len(m) < 10:
                return False, False
            w_ha = self._ha_ema5_for_bootstrap(w)
            m_ha = self._ha_ema5_for_bootstrap(m)
            if w_ha is None or m_ha is None:
                return False, False

            # ── FILTER C (v8) — replaces the original 8-rule gate ──────────────────────────────
            # Kept: weekly candle colour, weekly+monthly smoothed trend now, price vs both smoothed lines.
            # Changed: "weekly trend was down EXACTLY 3 weeks ago" -> "was down at some point in the last 6
            #          finished weeks" (a turn 2 or 5 weeks ago is the same idea).
            # Dropped: the monthly "was down 3 months ago" rule and the monthly candle-colour rule.
            wo, wc = w_ha['Open_EMA5'], w_ha['Close_EMA5']
            cond_1 = w['Close'].iloc[-1] > w['Open'].iloc[-1]
            cond_3 = wo.iloc[-1] < wc.iloc[-1]
            cond_4 = m_ha['Open_EMA5'].iloc[-1] < m_ha['Close_EMA5'].iloc[-1]
            wk_was_down = any(wo.iloc[-1 - j] > wc.iloc[-1 - j] for j in range(1, 7))
            cond_7 = w['Close'].iloc[-1] > wc.iloc[-1]
            cond_8 = m['Close'].iloc[-1] > m_ha['Close_EMA5'].iloc[-1]
            buy = cond_1 and cond_3 and cond_4 and wk_was_down and cond_7 and cond_8

            s_cond_1 = w['Close'].iloc[-1] < w['Open'].iloc[-1]
            s_cond_3 = wo.iloc[-1] > wc.iloc[-1]
            s_cond_4 = m_ha['Open_EMA5'].iloc[-1] > m_ha['Close_EMA5'].iloc[-1]
            wk_was_up = any(wo.iloc[-1 - j] < wc.iloc[-1 - j] for j in range(1, 7))
            s_cond_7 = w['Close'].iloc[-1] < wc.iloc[-1]
            s_cond_8 = m['Close'].iloc[-1] < m_ha['Close_EMA5'].iloc[-1]
            sell = s_cond_1 and s_cond_3 and s_cond_4 and wk_was_up and s_cond_7 and s_cond_8

            return bool(buy), bool(sell)
        except Exception:
            warn_once('gatehist', 'historical gate check failed during bootstrap')
            return False, False

    def _harvest_bootstrap_examples(self, df, max_samples=BOOTSTRAP_SAMPLES_PER_TICKER):
        """Mines the already-downloaded history for practice examples — but ONLY from days where
        Filter C would genuinely have fired (checked day by day). Each such day is labelled the way
        a real signal is graded: enter at the next open, exit at the day-3 close, label 1 if the trade
        moved >= OUTCOME_MIN_THRESHOLD % in its own direction. Examples of the same stock are kept at
        least LOG_MIN_GAP_TRADING_DAYS sessions apart so one move is not counted several times.
        Split chronologically 80/20 — the later 20% is never trained on."""
        try:
            n = len(df)
            O, C = df['Open'].to_numpy(), df['Close'].to_numpy()
            found, last_i = [], -10 ** 9
            for i in range(90, n - HOLD_TRADING_DAYS - 1):
                if i - last_i < LOG_MIN_GAP_TRADING_DAYS:
                    continue
                slice_df = df.iloc[:i + 1]
                buy, sell = self._check_gate_historical(slice_df)
                if not (buy or sell):
                    continue
                feat = self.extract_feature_vector(slice_df)
                if feat is None:
                    continue
                entry, exit_ = float(O[i + 1]), float(C[i + HOLD_TRADING_DAYS])
                if not (entry > 0):
                    continue
                ret = (exit_ / entry - 1) * 100
                path = [entry] + [float(C[i + j]) for j in range(1, HOLD_TRADING_DAYS + 1)]
                steps = np.diff(path)
                straight = bool(np.all(steps > 0)) if buy else bool(np.all(steps < 0))
                worked = ((ret >= OUTCOME_MIN_THRESHOLD - 1e-9) if buy else (ret <= -OUTCOME_MIN_THRESHOLD + 1e-9)) and (straight or not REQUIRE_STRAIGHT_MOVE)   # 1e-9: exact-boundary trades count
                found.append({"features": feat, "label": int(worked), "is_buy": bool(buy)})
                last_i = i

            if not found:
                return [], []
            if len(found) > max_samples:
                pick = np.linspace(0, len(found) - 1, max_samples).astype(int)
                found = [found[j] for j in pick]

            split_at = max(1, int(len(found) * 0.8))
            return found[:split_at], found[split_at:]   # train, held-out test
        except Exception:
            warn_once('harvest', 'bootstrap harvest failed for a ticker')
            return [], []

    def _bulk_seed_buffer(self, examples):
        """Adds historical hindsight examples into the shared learning buffer and lets the models
        practice on them. Deliberately NOT run through the live grading step (reserved for real
        signals). Models are updated in memory; the disk write is batched (see _flush_models)."""
        try:
            if not examples:
                return
            buf = self._load_feature_buffer()
            buf.extend(examples)
            if len(buf) > BUFFER_CAP:
                buf = buf[-BUFFER_CAP:]
            self._save_feature_buffer(buf)

            labels_so_far = [r["label"] for r in buf]
            if len(set(labels_so_far)) >= 2:
                for ex in examples:
                    ib = ex.get("is_buy", True)
                    self._update_nn_model(ex["features"], ex["label"], buf, persist=False, is_buy=ib)
                    self._update_rf_model(ex["features"], ex["label"], persist=False, is_buy=ib)
        except Exception:
            logger.exception("_bulk_seed_buffer failed")

    def _get_knn_index(self):
        """Per-direction neighbour indexes over the SCALED feature buffer, plus each direction's gem
        rate (base rate). Cached; rebuilt only when feature_buffer.json changes. A buy is only ever
        compared with past buys, a sell with past sells."""
        try:
            mtime = FEATURE_BUFFER_PATH.stat().st_mtime if FEATURE_BUFFER_PATH.exists() else None
        except Exception:
            mtime = None

        if mtime != self._knn_mtime or self._knn_model is None:
            self._knn_mtime = mtime
            self._base_rate = {}
            idx = {}
            buf = self._load_feature_buffer()
            if len(buf) >= MIN_SAMPLES_TO_LEARN:
                Z = self._scale_rows([r["features"] for r in buf], buf)
                Y = np.array([r["label"] for r in buf], dtype=float)
                D = np.array([bool(r.get("is_buy", True)) for r in buf])
                for side in (True, False):
                    m = D == side
                    if m.sum() >= 10:
                        pos = np.where(m)[0]
                        idx[side] = (Y[m], pos, NearestNeighbors(n_neighbors=min(KNN_NEIGHBORS, int(m.sum())), metric='cosine').fit(Z[m]))
                        self._base_rate[side] = float(Y[m].mean())
            self._knn_X = self._knn_Y = None
            self._knn_model = idx if idx else None
        return self._knn_model

    def _neutral_rate(self, is_buy):
        """The gem rate that maps to a score of 50 for this direction."""
        try:
            self._get_knn_index()
            r = self._base_rate.get(bool(is_buy))
            return min(max(r, 0.03), 0.60) if r else DEFAULT_BASE_RATE
        except Exception:
            return DEFAULT_BASE_RATE

    def _nn_neutral(self, is_buy):
        """The NN's own AVERAGE gem-probability over the practice buffer, for this direction. Mapping that to 50
        makes '50 = a typical candidate' true for the NN as it is for KNN and RF. (Before, 0.5 was assumed;
        if the net's outputs sit lower, e.g. ~0.09, every NN score was stuck far below 50 and the History box
        showed the NN as never predicting a gem.) Cached; recomputed only when the NN or buffer changes."""
        try:
            nn = self._get_nn_model()
            if nn is None or getattr(self, "_nn_dirty", False):
                return 0.5 if nn is None else self._nn_neutral_calc(nn, is_buy)
            key = (NN_MODEL_PATH.stat().st_mtime, FEATURE_BUFFER_PATH.stat().st_mtime if FEATURE_BUFFER_PATH.exists() else 0, bool(is_buy))
            cache = self.__dict__.setdefault("_nn_neutral_cache", {})
            if key not in cache:
                cache.clear()
                cache[key] = self._nn_neutral_calc(nn, is_buy)
            return cache[key]
        except Exception:
            warn_once('nnneutral', 'NN neutral calibration failed - using 0.5')
            return 0.5

    def _nn_neutral_calc(self, nn, is_buy):
        buf = self._load_feature_buffer()
        rows = [r for r in buf if bool(r.get("is_buy", True)) == bool(is_buy)]
        if len(rows) < 20:
            return 0.5
        X = self._nn_rows([r["features"] for r in rows], [bool(is_buy)] * len(rows), buf)
        return float(min(max(np.mean(nn.predict_proba(X)[:, 1]), 0.02), 0.90))

    def get_knn(self, feat, is_buy=True):
        """No separate model — the reference set IS the growing pool of past candidates (same direction)
        and their real outcomes. Score = similarity-and-recency-weighted share of look-alike past
        candidates that were gems, mapped so 50 = the usual gem rate."""
        try:
            if feat is None:
                return 50.0
            idx = self._get_knn_index()
            if not idx or bool(is_buy) not in idx:
                return 50.0   # not enough history of this direction yet

            Y, pos, knn = idx[bool(is_buy)]
            z = self._scale_rows([feat])
            dist, nb = knn.kneighbors(z)
            dist = dist.flatten(); nb = nb.flatten()

            sim_weight = 1.0 / (dist + 1e-6)
            gp = pos[nb]
            recency_weight = (gp + 1) / (gp.max() + 1)
            weights = sim_weight * recency_weight
            p = float(np.sum(Y[nb] * weights) / (np.sum(weights) + 1e-9))
            return self._to_score(p, self._neutral_rate(is_buy))
        except Exception:
            warn_once('knn', 'KNN scoring failed — returning neutral 50')
            return 50.0

    def _get_rf_model(self):
        """Cached Adaptive Random Forest (river) model — only calls
        joblib.load() when pattern_rf.joblib's mtime has actually changed
        (i.e. after an online update), instead of on every single
        get_pattern_rf() call during a scan."""
        try:
            if getattr(self, "_rf_dirty", False) and self._rf_model is not None:
                return self._rf_model          # newer than disk; not flushed yet
            if not RF_MODEL_PATH.exists():
                self._rf_mtime = None; self._rf_model = None
                return None
            mtime = RF_MODEL_PATH.stat().st_mtime
            if mtime != self._rf_mtime or self._rf_model is None:
                self._rf_model = joblib.load(RF_MODEL_PATH)
                self._rf_mtime = mtime
            return self._rf_model
        except Exception:
            warn_once('rfload', 'could not load RF model')
            return None

    def get_pattern_rf(self, feat, is_buy):
        """Adaptive Random Forest 'pattern recognition' model — genuinely
        trained online, one resolved outcome at a time (see
        _update_rf_model). Returns neutral (50) until a model exists."""
        try:
            if feat is None:
                return 50.0
            rf = self._get_rf_model()
            if rf is None:
                return 50.0
            proba = rf.predict_proba_one(self._feat_to_dict(feat, is_buy))
            return self._to_score(float(proba.get(1, 0.0)), self._neutral_rate(is_buy))
        except Exception:
            warn_once('rfscore', 'RF scoring failed — returning neutral 50')
            return 50.0

    def _get_nn_model(self):
        """Cached NN model — only calls joblib.load() when pattern_nn.joblib's
        mtime has actually changed (i.e. after a partial_fit update), instead
        of on every single get_pattern_nn() call during a scan."""
        try:
            if getattr(self, "_nn_dirty", False) and self._nn_model is not None:
                return self._nn_model          # newer than disk; not flushed yet
            if not NN_MODEL_PATH.exists():
                self._nn_mtime = None; self._nn_model = None
                return None
            mtime = NN_MODEL_PATH.stat().st_mtime
            if mtime != self._nn_mtime or self._nn_model is None:
                self._nn_model = joblib.load(NN_MODEL_PATH)
                self._nn_mtime = mtime
            return self._nn_model
        except Exception:
            warn_once('nnload', 'could not load NN model')
            return None

    def get_pattern_nn(self, feat, is_buy):
        """Neural network — the one model here with true one-sample-at-a-time
        online learning (partial_fit). Returns neutral (50) until it has seen
        at least one example of each outcome."""
        try:
            if feat is None:
                return 50.0
            nn = self._get_nn_model()
            if nn is None:
                return 50.0
            p = float(nn.predict_proba(self._nn_rows([feat], [is_buy]))[0][1])
            return self._to_score(p, self._nn_neutral(is_buy))
        except Exception:
            warn_once('nnscore', 'NN scoring failed — returning neutral 50')
            return 50.0

    # ── SCAN CONTROLLER ENGINE ────────────────────────────────────────────────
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
        return CACHE_DIR / f"scan_v8_{session_id}.json"

    def _save_cache(self, buys, sells):
        try:
            payload = {
                "session_id": self._generate_market_session_id(),
                "date": date.today().isoformat(),
                "buys": buys,
                "sells": sells
            }
            atomic_write_json(self._get_cache_path(), payload)
        except Exception:
            logger.exception("could not save scan cache")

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
            required_keys = {'t', 'tot', 'k', 'rf', 'nn'}
            for row in (data.get("buys", []) + data.get("sells", [])):
                if not required_keys.issubset(row.keys()):
                    return None
            return data
        except Exception:
            return None

    def start_thread(self):
        self.run_btn.config(state="disabled", text="⏳  SCANNING...")
        cached = self._load_cache()
        current_session = self._generate_market_session_id()

        if cached and cached.get("session_id") == current_session:
            self.buy_list.delete(0, tk.END)
            self.sell_list.delete(0, tk.END)

            for x in cached["buys"]:
                self._inject(x, True)
            for x in cached["sells"]:
                self._inject(x, False)

            self._finalize(cached["buys"], cached["sells"])
            self.set_status("✓ LOADED CURRENT PHASE CACHE", ACCENT_BUY)
            self.log(f"Using cached file matching runtime profile: {current_session}")
            return

        self.buy_list.delete(0, tk.END)
        self.sell_list.delete(0, tk.END)
        self.progress['value'] = 0
        self.set_status("SCANNING", ACCENT_ACT)
        threading.Thread(target=self.worker, daemon=True).start()

    def worker(self):
        """Thin safety wrapper: any unexpected error used to leave the button stuck on
        'SCANNING...' forever with nothing logged. Now it's logged, the button is
        restored, and any unsaved model updates are flushed."""
        try:
            self._worker_impl()
        except Exception as e:
            logger.exception("scan aborted")
            self.log(f"Scan aborted by unexpected error: {type(e).__name__}: {e} (details in scanner_errors.log)")
            try:
                self._flush_models()
            except Exception:
                pass
            self.root.after(0, lambda: self.run_btn.config(state="normal", text="▶  RUN SCAN"))
            self.set_status("✗  SCAN FAILED — see log", ACCENT_SEL)

    def _log_breadth(self, d):
        """Answers 'is it the market, or did the scanner miss them?': how many stocks pass EACH rule today."""
        n = d.get('n', 0)
        if not n:
            return
        g = lambda k: d.get(k, 0)
        self.log(f"Market breadth ({n} stocks) - BUY rules passing: weekly green {g('b1')} | weekly trend up {g('b3')} | "
                 f"monthly trend up {g('b4')} | weekly turn in last 6 wks {g('b5')} | above weekly line {g('b7')} | "
                 f"above monthly line {g('b8')}  ->  all six: {g('ball')}, first day only: {g('bfresh')}")
        self.log(f"Market breadth ({n} stocks) - SELL rules passing: weekly red {g('s1')} | weekly trend down {g('s3')} | "
                 f"monthly trend down {g('s4')} | weekly bounce in last 6 wks {g('s5')} | below weekly line {g('s7')} | "
                 f"below monthly line {g('s8')}  ->  all six: {g('sall')}, first day only: {g('sfresh')}")

    def _worker_impl(self):
        self.log("Master Scanner initialised — executing precision HA-EMA momentum scan…")
        self._check_pending_outcomes()  # resolves any past signals now old enough to score
        self._update_learned_weights()  # blend History+Live F1 into fresh per-model weights
        sw = load_score_weights()  # {'k':.., 'rf':.., 'nn':..} — defaults to equal thirds (0.34/0.33/0.33)
        bootstrapped = self._load_bootstrapped_set()   # tickers already history-seeded, don't redo
        bootstrap_happened = False
        held_out_examples = []   # accumulates each ticker's untrained 20% for the History section
        total = len(TICKER_LIST)
        f_buys, f_sells = [], []
        failed, short_hist, first_err = [], [], None   # surfaced at the end instead of vanishing
        boot_count = 0
        diag = {}   # market-breadth counters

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
            except Exception:
                return None

        for i, t in enumerate(TICKER_LIST):
            try:
                t_yf = TICKER_MAP.get(t, f"{t}.NS")
                df = fetch_daily_ohlcv(t_yf, period="1y")   # retry/backoff + NaN/duplicate-bar cleanup

                time.sleep(0.5)  # 500ms gap between each ticker to protect API limits
                if df is None:
                    failed.append(t)          # download failed after retries — NOT the same as "no signal"
                    continue
                if len(df) < 150:
                    short_hist.append(t)      # genuinely too little history (e.g. recent listing)
                    continue

                # Cache the raw OHLCV we just pulled so selecting this ticker
                # from the buy/sell list later draws instantly instead of
                # re-downloading it from Yahoo.
                self.ticker_df_cache[t] = df.copy()

                # ── HISTORY BOOTSTRAP: mine this ticker's already-downloaded
                # 1-year history for practice examples, once ever per ticker ──
                if t not in bootstrapped:
                    train_ex, test_ex = self._harvest_bootstrap_examples(df)
                    if train_ex:
                        self._bulk_seed_buffer(train_ex)
                        bootstrap_happened = True
                    if test_ex:
                        held_out_examples.extend(test_ex)
                    bootstrapped.add(t)
                    boot_count += 1
                    if boot_count % 25 == 0:
                        self._flush_models()   # periodic checkpoint of the in-memory models

                w = df.resample('W-FRI').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}).dropna()
                m = df.resample(MONTH_END_RULE).agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}).dropna()

                if len(w) < 10 or len(m) < 10:
                    continue

                w_ha = get_ha_ema5(w)
                m_ha = get_ha_ema5(m)

                if w_ha is None or m_ha is None:
                    continue

                # ── FILTER C (v8) — same rules as _check_gate_historical (they are cross-checked in tests) ──
                wo, wc = w_ha['Open_EMA5'], w_ha['Close_EMA5']
                cond_1 = w['Close'].iloc[-1] > w['Open'].iloc[-1]
                cond_3 = wo.iloc[-1] < wc.iloc[-1]
                cond_4 = m_ha['Open_EMA5'].iloc[-1] < m_ha['Close_EMA5'].iloc[-1]
                wk_was_down = any(wo.iloc[-1 - j] > wc.iloc[-1 - j] for j in range(1, 7))
                cond_7 = w['Close'].iloc[-1] > wc.iloc[-1]
                cond_8 = m['Close'].iloc[-1] > m_ha['Close_EMA5'].iloc[-1]
                buy = cond_1 and cond_3 and cond_4 and wk_was_down and cond_7 and cond_8

                s_cond_1 = w['Close'].iloc[-1] < w['Open'].iloc[-1]
                s_cond_3 = wo.iloc[-1] > wc.iloc[-1]
                s_cond_4 = m_ha['Open_EMA5'].iloc[-1] > m_ha['Close_EMA5'].iloc[-1]
                wk_was_up = any(wo.iloc[-1 - j] < wc.iloc[-1 - j] for j in range(1, 7))
                s_cond_7 = w['Close'].iloc[-1] < wc.iloc[-1]
                s_cond_8 = m['Close'].iloc[-1] < m_ha['Close_EMA5'].iloc[-1]
                sell = s_cond_1 and s_cond_3 and s_cond_4 and wk_was_up and s_cond_7 and s_cond_8

                diag['n'] = diag.get('n', 0) + 1
                for _k, _v in (('b1', cond_1), ('b3', cond_3), ('b4', cond_4), ('b5', wk_was_down), ('b7', cond_7), ('b8', cond_8), ('ball', buy),
                               ('s1', s_cond_1), ('s3', s_cond_3), ('s4', s_cond_4), ('s5', wk_was_up), ('s7', s_cond_7), ('s8', s_cond_8), ('sall', sell)):
                    diag[_k] = diag.get(_k, 0) + int(bool(_v))

                # FIRST DAY ONLY: Filter C is a 'state' (a stock can pass for weeks). It was tested, and the AI is
                # trained, on the first day of each stretch, so by default only those are listed and logged.
                if SHOW_ONLY_FRESH_SIGNALS and (buy or sell):
                    prev_buy, prev_sell = self._check_gate_historical(df.iloc[:-1])
                    buy = bool(buy and not prev_buy)
                    sell = bool(sell and not prev_sell)

                diag['bfresh'] = diag.get('bfresh', 0) + int(bool(buy))
                diag['sfresh'] = diag.get('sfresh', 0) + int(bool(sell))

                if buy:
                    feat = self.extract_feature_vector(df)
                    k = self.get_knn(feat, True)
                    rf, nn = self.get_pattern_rf(feat, True), self.get_pattern_nn(feat, True)
                    score = k * sw['k'] + rf * sw['rf'] + nn * sw['nn']
                    row = {'t': t, 'tot': score, 'k': k, 'rf': rf, 'nn': nn}
                    f_buys.append(row)
                    self.root.after(0, lambda val=row: self._inject(val, True))
                    self._log_signal(t, "buy", df['Close'].iloc[-1], k, rf, nn, score, feat,
                                     signal_date=pd.Timestamp(df.index[-1]).date())

                if sell:
                    feat = self.extract_feature_vector(df)
                    k = self.get_knn(feat, False)
                    rf, nn = self.get_pattern_rf(feat, False), self.get_pattern_nn(feat, False)
                    score = k * sw['k'] + rf * sw['rf'] + nn * sw['nn']
                    row = {'t': t, 'tot': score, 'k': k, 'rf': rf, 'nn': nn}
                    f_sells.append(row)
                    self.root.after(0, lambda val=row: self._inject(val, False))
                    self._log_signal(t, "sell", df['Close'].iloc[-1], k, rf, nn, score, feat,
                                     signal_date=pd.Timestamp(df.index[-1]).date())

            except Exception as e:
                failed.append(t)
                if first_err is None:
                    first_err = f"{t}: {type(e).__name__}: {e}"
                logger.exception("processing failed for %s", t)

            self.root.after(0, lambda v=((i + 1) / total) * 100, s=t: (
                self.progress.configure(value=v),
                self.set_status(f"  {s}", TEXT_SEC)
            ))

        self._flush_models()   # make sure every in-memory model update is on disk
        if bootstrap_happened:
            self._save_bootstrapped_set(bootstrapped)
            try:
                n_buf = len(self._load_feature_buffer())
            except Exception:
                n_buf = -1
            self.log(f"History bootstrap complete — models seeded with {n_buf} practice examples from 1-year price history.")
            if held_out_examples:
                self._evaluate_history_batch(held_out_examples)
                self.log(f"1-Year History performance updated on {len(held_out_examples)} held-out (never-trained-on) examples.")
            self.root.after(0, self._refresh_stats_panel)

        self._log_breadth(diag)
        if short_hist:
            self.log(f"{len(short_hist)} ticker(s) skipped — under 150 days of history: {', '.join(short_hist[:10])}"
                      f"{' …' if len(short_hist) > 10 else ''}")
        scan_ok = len(failed) <= MAX_FAIL_FRACTION_TO_CACHE * total
        if failed:
            self.log(f"WARNING: {len(failed)} of {total} ticker(s) FAILED (no data / error): "
                      f"{', '.join(failed[:12])}{' …' if len(failed) > 12 else ''}")
            if first_err:
                self.log(f"First processing error → {first_err}")

        if scan_ok:
            self._save_cache(f_buys, f_sells)
        else:
            self.log("Too many failures — this scan was NOT cached, so RUN SCAN will retry instead of "
                      "reloading an incomplete result.")
        self.root.after(0, lambda: self._finalize(f_buys, f_sells))
        if not scan_ok:
            self.set_status("⚠  PARTIAL SCAN — not cached, run again", ACCENT_SEL)

    # ── DERIVATIVES CHAIN ANALYTICS & INTERACTION ─────────────────────────────
    def on_select(self, e):
        
        sel = e.widget.curselection()
        if not sel: return
        t_str = e.widget.get(sel[0]).strip()
        parts = t_str.split()
        if not parts: return
        ticker = parts[0].strip()
        if not ticker or len(ticker) < 2: return
        
        is_bullish = (e.widget == self.buy_list)
        threading.Thread(target=self.draw_expert_chart, args=(ticker, is_bullish), daemon=True).start()

    # ── F&O ENGINE ────────────────────────────────────────────────────────
    # Everything below is only ever called from draw_expert_chart(), which
    # itself only runs when a person clicks a specific candidate — never
    # during the bulk scan loop. See the constants block up top for the
    # safety rules this all follows (cooldown, same-day cache, fail-soft).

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
            except Exception:
                pass
        try:
            client = NSEBhavClient(download_folder=str(FNO_BHAV_DIR))
            path = client.fnoBhavcopy(datetime.combine(d, datetime.min.time()))
            client.exit()
            df = pd.read_csv(path)
            df.columns = [c.strip() for c in df.columns]
            try:
                df.to_csv(cache_path, index=False)
            except Exception:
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
        if getattr(self, "_fno_bhav_attempted_date", None) == today:
            return None

        self._fno_bhav_attempted_date = today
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
        except Exception:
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
                except Exception:
                    continue
            return None
        try:
            return pd.to_datetime(s).date()
        except Exception:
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
        except Exception:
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
            return {"status": "unavailable"}

        try:
            required = {"TckrSymb", "OptnTp", "XpryDt", "StrkPric", "UndrlygPric",
                        "SttlmPric", "OpnIntrst", "ChngInOpnIntrst", "NewBrdLotQty"}
            if not required.issubset(df.columns):
                self.log(f"F&O bhavcopy: unexpected column layout — missing {required - set(df.columns)}. "
                          f"Got: {list(df.columns)}")
                return {"status": "unavailable"}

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
                df = fetch_daily_ohlcv(t_yf, period="1y")
                if df is None or df.empty: return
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
            except Exception:
                fno_data = {"status": "unavailable"}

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

        self.ax.annotate(f"EMA 50  {e50[-1]:,.1f}", xy=(x[-1], e50[-1]), xytext=(6, 0), textcoords="offset points", color="#2962ff", fontsize=7, va='center', fontfamily='Consolas')
        self.ax.annotate(f"EMA 100  {e100[-1]:,.1f}", xy=(x[-1], e100[-1]), xytext=(6, 0), textcoords="offset points", color="#b39ddb", fontsize=7, va='center', fontfamily='Consolas')

        last_close = d['Close'].iloc[-1]
        bull_last  = d['Close'].iloc[-1] >= d['Open'].iloc[-1]
        label_color = ACCENT_BUY if bull_last else ACCENT_SEL
        self.ax.annotate(f" {last_close:,.2f} ", xy=(x[-1], last_close), xytext=(6, 0), textcoords="offset points", color="white", fontsize=7.5, fontfamily='Consolas', fontweight='bold', va='center', bbox=dict(boxstyle="round,pad=0.2", fc=label_color, ec="none"))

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


# ── ENTRY POINT SYSTEM execution ──────────────────────────────────────────────
if __name__ == "__main__":
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

    # ── SELF-HEALING STARTUP ─────────────────────────────────────────────────
    # Detects environment changes (new device, new Python, new package versions,
    # feature vector size change) and automatically clears incompatible model
    # files so the app always starts clean rather than crashing on a dimension
    # mismatch or joblib version error.

    import hashlib, platform

    ENV_FINGERPRINT_PATH = SIGNAL_HISTORY_DIR / "env_fingerprint.json"
    FEATURE_VEC_LEN = N_FEATURES   # number of Smart Money inputs (see FEATURE_NAMES)

    def _get_env_fingerprint():
        """A fingerprint of the current environment — Python version, key
        package versions, feature vector length, and OS. Any change means
        model files may be incompatible and should be cleared."""
        try:
            import sklearn, joblib as jl, numpy as np_inner
            sklearn_ver = sklearn.__version__
            joblib_ver  = jl.__version__
            numpy_ver   = np_inner.__version__
        except Exception:
            sklearn_ver = joblib_ver = numpy_ver = "unknown"
        try:
            import river
            river_ver = river.__version__
        except Exception:
            river_ver = "unknown"
        return {
            "python":   sys.version.split()[0],
            "platform": platform.system(),
            "sklearn":  sklearn_ver,
            "joblib":   joblib_ver,
            "numpy":    numpy_ver,
            "river":    river_ver,
            "feat_len": FEATURE_VEC_LEN,
            "schema":   SCHEMA_VERSION,
        }

    def _self_heal():
        current = _get_env_fingerprint()
        prev = {}
        try:
            if ENV_FINGERPRINT_PATH.exists():
                with open(ENV_FINGERPRINT_PATH) as f:
                    prev = json.load(f)
        except Exception:
            pass

        changed = {k for k in current if current.get(k) != prev.get(k)}

        if changed:
            print(f"[Startup] Environment change detected: {changed}")
            print("[Startup] Clearing incompatible model files — will rebuild on first scan.")

            # v8: files are MOVED into a timestamped backup folder, never deleted — a package upgrade
            # must not be able to destroy hours of model building.
            import shutil
            bdir = MODEL_DIR / f"_backup_{time.strftime('%Y%m%d_%H%M%S')}"
            to_move = [RF_MODEL_PATH, NN_MODEL_PATH, SCALER_PATH, FEATURE_BUFFER_PATH,
                       MODEL_STATS_PATH, BOOTSTRAP_TRACKED_PATH]
            if "schema" in changed:
                # the MEANING of labels changed, so old live counts and old learned weights would mislead
                to_move += [LIVE_STATS_ARCHIVE, LEARNED_WEIGHTS_PATH]
            for p in to_move:
                try:
                    if p.exists():
                        bdir.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(p), str(bdir / p.name))
                        print(f"  Moved to backup: {p.name}")
                except Exception:
                    pass
            if bdir.exists():
                print(f"  Backup folder: {bdir}")

            # signal_log, live_stats_archive, learned_weights are NEVER deleted
            # — they contain real trade history and accumulated Live performance

            # Write the new fingerprint
            try:
                with open(ENV_FINGERPRINT_PATH, "w") as f:
                    json.dump(current, f, indent=2)
                print("[Startup] Environment fingerprint updated.")
            except Exception:
                pass
        else:
            print("[Startup] Environment unchanged — all model files valid.")

    _self_heal()

    root = tk.Tk()
    app  = StockAnalyticsGUI(root)
    root.mainloop()
