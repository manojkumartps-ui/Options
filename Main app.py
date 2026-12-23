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
from river import forest as river_forest
import joblib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import matplotlib.ticker as mticker
from scipy.stats import norm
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


# ── GATE STATE: BASELINE (original 8 conditions) vs REVISED ────────────────────
# active_gate.json = the gate IN FORCE for the daily scanner. Missing file or
# mode "baseline" => the original 8-condition gate. The baseline is defined in
# code (all eight conditions on) and can never be edited or deleted — adopting
# a revised gate only ever writes active_gate.json, and reverting rewrites it
# back to baseline. Every change is appended to gate_audit_log.json.
GATE_KEYS = ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"]          # the original eight
EXTRA_KEYS = ["smc_struct", "smc_bos", "smc_choch", "smc_fvg", "smc_ob", "smc_sweep", "smc_disc",
              "gen_trend", "gen_rsi", "gen_volx", "gen_mom"]            # features the AI search may add
ALL_KEYS = GATE_KEYS + EXTRA_KEYS
BASELINE_ENABLED = {k: (k in GATE_KEYS) for k in ALL_KEYS}              # baseline = original 8 only
GATE_WARMUP_ROWS = 210                                                  # rows needed before any gate may fire
DRAFT_GATE_PATH = HISTORICAL_DATA_DIR / "revised_gate.json"      # candidate saved in Tab 1
GATE_AUDIT_PATH = HISTORICAL_DATA_DIR / "gate_audit_log.json"
BACKTEST_SIGNALS_PATH = HISTORICAL_DATA_DIR / "backtest_signals.csv"


def _read_json(path, default):
    try:
        if Path(path).exists():
            return json.loads(Path(path).read_text())
    except Exception:
        pass
    return default


def get_active_gate_state():
    d = _read_json(GATE_CONFIG_PATH, {})
    en = d.get("enabled")
    if d.get("mode") == "revised" and isinstance(en, dict) and any(bool(en.get(k, k in GATE_KEYS)) for k in ALL_KEYS):
        return {"mode": "revised",
                "enabled": {k: bool(en.get(k, k in GATE_KEYS)) for k in ALL_KEYS},
                "version": d.get("version", "revised"),
                "adopted_at": d.get("adopted_at")}
    return {"mode": "baseline", "enabled": dict(BASELINE_ENABLED),
            "version": "baseline (original 8-condition gate)", "adopted_at": None}


def get_active_gate_enabled():
    return get_active_gate_state()["enabled"]


def _clear_today_scan_cache():
    """A cached scan was produced under the previous gate — drop it so the
    next daily scan really uses the gate now in force."""
    try:
        for p in CACHE_DIR.glob(f"scan_{date.today().isoformat()}_*.json"):
            p.unlink()
    except Exception:
        pass


def _set_active_gate(mode, enabled=None, version=None, note=""):
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    if mode == "revised":
        payload = {"mode": "revised",
                   "enabled": {k: bool((enabled or {}).get(k, k in GATE_KEYS)) for k in ALL_KEYS},
                   "version": version or "revised", "adopted_at": now}
    else:
        payload = {"mode": "baseline", "enabled": dict(BASELINE_ENABLED),
                   "version": "baseline", "reverted_at": now}
    GATE_CONFIG_PATH.write_text(json.dumps(payload, indent=2))
    audit = _read_json(GATE_AUDIT_PATH, [])
    audit.append({"at": now, "action": "adopt_revised" if mode == "revised" else "revert_to_baseline",
                  "version": payload["version"], "enabled": payload["enabled"], "note": note})
    try:
        GATE_AUDIT_PATH.write_text(json.dumps(audit, indent=2))
    except Exception:
        pass
    _clear_today_scan_cache()


def _load_draft_gate():
    """The revised-gate candidate saved from Tab 1 (never the gate in force)."""
    d = _read_json(DRAFT_GATE_PATH, None)
    if d and isinstance(d.get("enabled"), dict):
        return d
    legacy = _read_json(GATE_CONFIG_PATH, {})      # draft saved by the previous build
    if legacy.get("buy_conditions") and "mode" not in legacy:
        return {"version": legacy.get("version", "draft-1"),
                "enabled": {k: bool(v.get("enabled", True)) for k, v in legacy["buy_conditions"].items()},
                "saved_at": legacy.get("approved_at")}
    return {}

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
FEATURE_BUFFER_PATH = MODEL_DIR / "feature_buffer.json"   # growing shared (features, label) dataset
RF_MODEL_PATH  = MODEL_DIR / "pattern_rf.joblib"           # Adaptive Random Forest (river)
NN_MODEL_PATH  = MODEL_DIR / "pattern_nn.joblib"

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
            if all(k in w for k in ('k', 'rf', 'nn')):
                return w
    except:
        pass
    return DEFAULT_SCORE_WEIGHTS

class StockAnalyticsGUI:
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
            except:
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
        self.root.destroy(); os._exit(0)

    # ── SIGNAL OUTCOME TRACKING (additive) ───────────────────────────────────
    # These three methods only read/write signal_history/signal_log.json.
    # They do not touch scan_cache, the scoring functions, the 8-condition
    # buy/sell gate, or any GUI element — they simply keep a record of what
    # was signalled and, later, what actually happened.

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

    def _log_signal(self, ticker, direction, entry_price, k, rf, nn, tot, features):
        """Called once per fired signal. Records what was flagged today,
        including the exact feature vector used — this is what makes the
        later feedback loop possible."""
        try:
            records = self._load_signal_log()
            records.append({
                "ticker": ticker,
                "direction": direction,           # "buy" or "sell"
                "signal_date": date.today().isoformat(),
                "entry_price": float(entry_price),
                "k": float(k), "rf": float(rf), "nn": float(nn), "tot": float(tot),
                "features": features,             # raw feature vector, needed to feed the models later
                "model_scores": {"knn": float(k), "rf": float(rf), "nn": float(nn)},
                "outcome_rule_version": "four_candle_v1",
                "resolved": False,
                "outcome_date": None,
                "exit_price": None,
                "return_pct": None,
                "correct": None
            })
            self._save_signal_log(records)
        except:
            pass

    def _check_pending_outcomes(self):
        """Resolve signals only after four complete trading-day candles.
        Success = 3-4 candle bodies in the predicted direction; partial = 2;
        failure = 0-1. Partial outcomes are reported but excluded from binary
        F1. Each model is graded against the score it produced at signal time,
        never a prediction recomputed after the outcome is known.
        """
        try:
            records = self._load_signal_log()
            if not records:
                return
            today = date.today()
            updated = False
            stats = self._load_model_stats()
            stats_changed = False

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
                    recent = yf.download(t_yf, period="20d", interval="1d",
                                          progress=False, auto_adjust=False, threads=False)
                    if recent.empty:
                        continue
                    if isinstance(recent.columns, pd.MultiIndex):
                        recent.columns = recent.columns.get_level_values(0)
                    recent.index = pd.to_datetime(recent.index).normalize()
                    after = recent[recent.index > pd.Timestamp(sig_date)]
                    if len(after) < HOLD_TRADING_DAYS:
                        continue
                    four = after.iloc[:HOLD_TRADING_DAYS]
                    entry_price = float(rec["entry_price"])
                    exit_price = float(four["Close"].iloc[-1])
                    is_buy = rec.get("direction") == "buy"
                    if is_buy:
                        directional_candles = int((four["Close"] > four["Open"]).sum())
                    else:
                        directional_candles = int((four["Close"] < four["Open"]).sum())
                except Exception:
                    continue

                ret_pct = ((exit_price / entry_price) - 1.0) * 100.0
                if directional_candles >= 3:
                    outcome = "success"
                elif directional_candles == 2:
                    outcome = "partial"
                else:
                    outcome = "failure"

                rec["resolved"] = True
                rec["outcome_date"] = today.isoformat()
                rec["exit_price"] = exit_price
                rec["return_pct"] = round(ret_pct, 3)
                rec["directional_candles"] = directional_candles
                rec["outcome"] = outcome
                rec["correct"] = outcome == "success"
                rec["outcome_rule_version"] = "four_candle_v1"
                updated = True

                # F1 is calculated only for unambiguous success/failure cases.
                # Each model's stored signal-time score predicts whether the
                # gate direction will receive >=3 directional candle bodies.
                if outcome in ("success", "failure"):
                    actual_success = outcome == "success"
                    model_scores = rec.get("model_scores") or {
                        "knn": rec.get("k"), "rf": rec.get("rf"), "nn": rec.get("nn")}
                    for model_key in ("knn", "rf", "nn"):
                        score = model_scores.get(model_key)
                        if score is None:
                            continue
                        predicted_success = float(score) >= 50.0
                        block = stats["live"].setdefault(model_key, self._empty_stat_block())
                        self._record_confusion(block, predicted_success, actual_success)
                        stats_changed = True

                self.log(f"4-candle outcome — {ticker} ({rec['direction'].upper()}): "
                         f"{directional_candles}/4 directional candles, {ret_pct:+.2f}% → {outcome.upper()}")

                # Keep the directional learning target for the existing models.
                if rec.get("features"):
                    label_up = 1 if exit_price > entry_price else 0
                    self._append_feedback(rec["features"], label_up, is_buy=is_buy)

            if updated:
                self._save_signal_log(records)
            if stats_changed:
                self._save_model_stats(stats)
                self.root.after(0, self._refresh_stats_panel)
        except Exception as exc:
            self.log(f"Outcome processing warning: {type(exc).__name__}: {exc}")

    # ── AI MODEL PERSISTENCE + LEARNING ──────────────────────────────────────
    def _load_feature_buffer(self):
        try:
            if FEATURE_BUFFER_PATH.exists():
                with open(FEATURE_BUFFER_PATH, "r") as f:
                    return json.load(f)
            return []
        except:
            return []

    def _save_feature_buffer(self, buf):
        try:
            with open(FEATURE_BUFFER_PATH, "w") as f:
                json.dump(buf, f)
        except:
            pass

    def _empty_stat_block(self):
        return {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "last_f1": None, "trend": None}

    def _load_model_stats(self):
        default = {"live": {k: self._empty_stat_block() for k in ("knn", "rf", "nn")},
                   "history": {k: self._empty_stat_block() for k in ("knn", "rf", "nn")}}
        try:
            if MODEL_STATS_PATH.exists():
                with open(MODEL_STATS_PATH, "r") as f:
                    data = json.load(f)
                if "live" in data and "history" in data:
                    return data
        except:
            pass
        # model_stats.json was deleted (model reset) — restore Live stats
        # from the persistent archive so the Live counter never resets
        try:
            if LIVE_STATS_ARCHIVE.exists():
                with open(LIVE_STATS_ARCHIVE, "r") as f:
                    archived_live = json.load(f)
                default["live"] = archived_live
                self.log("Live signal stats restored from archive after model reset.")
        except:
            pass
        return default

    def _save_model_stats(self, stats):
        try:
            with open(MODEL_STATS_PATH, "w") as f:
                json.dump(stats, f, indent=2)
            # Also persist the Live section to the archive in signal_history/
            # so it survives model resets (model_stats.json gets deleted,
            # signal_history/ never does)
            with open(LIVE_STATS_ARCHIVE, "w") as f:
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
            if total <= 0:
                return
            weights = {
                "k":  resultants["knn"] / total,
                "rf": resultants["rf"]  / total,
                "nn": resultants["nn"]  / total,
            }
            with open(LEARNED_WEIGHTS_PATH, "w") as f:
                json.dump(weights, f)
        except:
            pass

    def _evaluate_before_learning(self, features, label_up, buf_before, is_buy=True):
        """LIVE SIGNALS section — updates incrementally, one real resolved
        signal at a time. BEFORE any model touches this new real example,
        ask each model what it would have predicted, and score that against
        what actually happened. is_buy is passed through so SELL signals
        are evaluated with the correct direction flip — previously hardcoded
        to True which corrupted the Live confusion matrix for SELL signals."""
        try:
            stats = self._load_model_stats()
            actual_up = bool(label_up)

            knn_ready = len(buf_before) >= MIN_SAMPLES_TO_LEARN
            rf_ready  = RF_MODEL_PATH.exists()
            nn_ready  = NN_MODEL_PATH.exists()

            predictions = {}
            if knn_ready:
                predictions["knn"] = self.get_knn(features) >= 50 if is_buy else self.get_knn(features) < 50
            if rf_ready:
                predictions["rf"] = self.get_pattern_rf(features, is_buy) >= 50
            if nn_ready:
                predictions["nn"] = self.get_pattern_nn(features, is_buy) >= 50

            for key, predicted_up in predictions.items():
                s = stats["live"].setdefault(key, self._empty_stat_block())
                self._record_confusion(s, predicted_up, actual_up)

            self._save_model_stats(stats)
            self.root.after(0, self._refresh_stats_panel)
        except:
            pass

    def _evaluate_history_batch(self, held_out_examples):
        """1-YEAR HISTORY section — updates in a batch, only when new
        tickers get bootstrapped (not per-example). Grades the models
        against the 20% of each ticker's historical examples that were
        deliberately held back and never trained on — a fair test on data
        the models genuinely haven't seen. Uses each example's is_buy flag
        so SELL signals are graded with the correct direction flip."""
        try:
            if not held_out_examples:
                return
            stats = self._load_model_stats()
            buf = self._load_feature_buffer()
            knn_ready = len(buf) >= MIN_SAMPLES_TO_LEARN
            rf_ready  = RF_MODEL_PATH.exists()
            nn_ready  = NN_MODEL_PATH.exists()

            for ex in held_out_examples:
                feat      = ex["features"]
                actual_up = bool(ex["label"])
                is_buy    = ex.get("is_buy", True)   # default True for old examples without flag

                if knn_ready:
                    pred_knn = self.get_knn(feat) >= 50 if is_buy else self.get_knn(feat) < 50
                    self._record_confusion(stats["history"].setdefault("knn", self._empty_stat_block()),
                                            pred_knn, actual_up)
                if rf_ready:
                    self._record_confusion(stats["history"].setdefault("rf", self._empty_stat_block()),
                                            self.get_pattern_rf(feat, is_buy) >= 50, actual_up)
                if nn_ready:
                    self._record_confusion(stats["history"].setdefault("nn", self._empty_stat_block()),
                                            self.get_pattern_nn(feat, is_buy) >= 50, actual_up)

            self._save_model_stats(stats)
            self.root.after(0, self._refresh_stats_panel)
        except:
            pass

    def _append_feedback(self, features, label_up, is_buy=True):
        """The core learning hook. Called once per resolved real signal.
        First honestly grades every model's CURRENT prediction against this
        real outcome (before it learns from it) into the LIVE section, then
        grows the shared dataset and updates both RF and NN immediately."""
        try:
            buf_before = self._load_feature_buffer()
            buf = buf_before + [{"features": features, "label": int(label_up)}]
            if len(buf) > BUFFER_CAP:
                buf = buf[-BUFFER_CAP:]
            self._save_feature_buffer(buf)

            self._update_nn_model(features, label_up, buf)
            self._update_rf_model(features, label_up)
        except:
            pass

    def _feat_to_dict(self, feat):
        """River models take dict-of-features rather than array rows —
        this just gives each position in the feature vector a stable key."""
        return {f"f{i}": float(v) for i, v in enumerate(feat)}

    def _update_rf_model(self, features, label_up):
        """Adaptive Random Forest (river) — true one-sample-at-a-time online
        learning, same cadence as the NN. No batch retrain: every resolved
        signal updates the forest immediately via learn_one(), and ARF's
        internal drift detectors replace individual trees that stop
        matching current market behaviour on their own, without needing a
        retrain schedule to catch up."""
        try:
            rf = self._get_rf_model()
            if rf is None:
                rf = river_forest.ARFClassifier(n_models=10, seed=42)
            rf.learn_one(self._feat_to_dict(features), int(label_up))
            joblib.dump(rf, RF_MODEL_PATH)
            self._rf_model = rf
            self._rf_mtime = RF_MODEL_PATH.stat().st_mtime
        except:
            pass

    def _update_nn_model(self, features, label_up, buf):
        """Neural net — true one-sample-at-a-time online learning with
        class-balanced sample weights so the NN doesn't collapse to always
        predicting the majority class when bootstrap labels are skewed."""
        try:
            X = np.array([features]); y = np.array([int(label_up)])

            # Compute sample weight to counteract class imbalance:
            # if 70% of buffer labels are 1, this sample gets weight
            # inversely proportional to its class frequency
            labels = [r["label"] for r in buf]
            n_pos = sum(labels) + 1e-9
            n_neg = len(labels) - sum(labels) + 1e-9
            n_tot = len(labels)
            w = float(n_tot / (2 * n_pos)) if label_up == 1 else float(n_tot / (2 * n_neg))
            sample_weight = np.array([w])

            if NN_MODEL_PATH.exists():
                nn = joblib.load(NN_MODEL_PATH)
                nn.partial_fit(X, y, sample_weight=sample_weight)
            else:
                if len(set(labels)) < 2:
                    return
                nn = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=1,
                                    warm_start=True, random_state=42)
                Xall = np.array([r["features"] for r in buf])
                yall = np.array(labels)
                # Balanced weights for initial fit too
                n_pos_all = sum(labels) + 1e-9
                n_neg_all = len(labels) - sum(labels) + 1e-9
                sw = np.array([n_tot/(2*n_pos_all) if l==1 else n_tot/(2*n_neg_all) for l in labels])
                nn.partial_fit(Xall, yall, classes=[0, 1], sample_weight=sw)
            joblib.dump(nn, NN_MODEL_PATH)
        except:
            pass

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
        """One shared 17-feature snapshot of a stock's current state, used as
        the common input to all 3 models (KNN, RF, NN).

        Features 1-14: momentum, volume, volatility, trend quality, RSI,
                        candle range, gap — as before.
        Features 15-17 (NEW):
          15. close / ema50  - 1  : price position relative to 50-day EMA
          16. close / ema100 - 1  : price position relative to 100-day EMA
          17. ema50 / ema200 - 1  : MA structure (positive = bullish order,
                                    negative = inverted/bearish)
          18 (was range_pct):  kept as-is
          wait — reordering cleanly below, 17 total:
          15. close / ema50  - 1
          16. close / ema100 - 1
          17. ema50 / ema200 - 1
        Plus close_position_in_range replaces nothing — it's an 18th.
        Actually keeping it clean: 14 original + 3 MA + 1 close_pos = 17 total,
        merging range_pct into close_pos since both describe the signal candle."""
        try:
            c = df['Close']; v = df['Volume'].astype(float)
            h = df['High']; l = df['Low']; o = df['Open']
            if len(c) < 35:
                return None

            ret5  = float(c.iloc[-1] / c.iloc[-6] - 1)  if len(c) >= 6  else 0.0
            ret10 = float(c.iloc[-1] / c.iloc[-11] - 1) if len(c) >= 11 else 0.0
            ret20 = float(c.iloc[-1] / c.iloc[-21] - 1) if len(c) >= 21 else 0.0

            vol_avg5  = v.tail(5).mean();  vol_avg20 = v.tail(20).mean()
            vol_chg5  = float(v.iloc[-1] / (vol_avg5  + 1e-9) - 1)
            vol_chg20 = float(v.iloc[-1] / (vol_avg20 + 1e-9) - 1)

            tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
            atr14 = tr.rolling(14).mean().iloc[-1]
            atr_pct = float(atr14 / (c.iloc[-1] + 1e-9))

            ema20  = c.ewm(span=20).mean()
            ema50  = c.ewm(span=50).mean()
            ema100 = c.ewm(span=100).mean()
            ema200 = c.ewm(span=200).mean()

            ext_ema20_atr = float((c.iloc[-1] - ema20.iloc[-1]) / (atr14 + 1e-9))

            p20 = c.tail(20).values; xarr = np.arange(len(p20))
            slope, intercept = np.polyfit(xarr, p20, 1)
            fitted = slope * xarr + intercept
            ss_res = float(np.sum((p20 - fitted) ** 2))
            ss_tot = float(np.sum((p20 - p20.mean()) ** 2)) + 1e-9
            trend_r2 = max(0.0, 1.0 - ss_res / ss_tot)
            trend_slope_norm = float(slope / (c.iloc[-1] + 1e-9) * 100)

            def efficiency_ratio(prices):
                net = abs(prices[-1] - prices[0])
                path = float(np.sum(np.abs(np.diff(prices)))) + 1e-9
                return net / path
            p30 = c.tail(30).values; p60 = c.tail(60).values
            er_recent = efficiency_ratio(p30)
            er_prior  = efficiency_ratio(p60[:30]) if len(p60) == 60 else er_recent
            eff_delta = float(er_recent - er_prior)

            delta = c.diff()
            gain  = delta.clip(lower=0).rolling(14).mean()
            loss  = (-delta.clip(upper=0)).rolling(14).mean()
            rs    = gain / (loss + 1e-9)
            rsi14 = float(100 - 100 / (1 + rs.iloc[-1])) if not np.isnan(rs.iloc[-1]) else 50.0

            range_pct = float((h.iloc[-1] - l.iloc[-1]) / (c.iloc[-1] + 1e-9))
            gap_pct   = float((o.iloc[-1] - c.iloc[-2]) / (c.iloc[-2] + 1e-9))

            # ── NEW: MA relative position (regime awareness) ──────────────
            # Tells the AI whether price is in a bullish or bearish MA
            # structure — something the weekly/monthly gate knows via HA but
            # the models had no daily equivalent of until now.
            ma_pos_50  = float((c.iloc[-1] / (ema50.iloc[-1]  + 1e-9)) - 1)
            ma_pos_100 = float((c.iloc[-1] / (ema100.iloc[-1] + 1e-9)) - 1)
            ma_struct  = float((ema50.iloc[-1] / (ema200.iloc[-1] + 1e-9)) - 1)

            # ── NEW: Close position within day's range ────────────────────
            # 0 = closed at the low (bearish candle), 1 = closed at the high
            # (strong bullish candle). Captures the exhaustion candle pattern
            # the backtest identified: a buy signal where close is in the
            # lower portion of the range suggests the move has already faded.
            day_range = float(h.iloc[-1] - l.iloc[-1])
            close_pos = float((c.iloc[-1] - l.iloc[-1]) / (day_range + 1e-9))

            feat = [ret5, ret10, ret20, vol_chg5, vol_chg20, atr_pct, ext_ema20_atr,
                    trend_r2, trend_slope_norm, er_recent, eff_delta, rsi14,
                    range_pct, gap_pct,
                    ma_pos_50, ma_pos_100, ma_struct, close_pos]
            if any(np.isnan(x) or np.isinf(x) for x in feat):
                return None
            return feat
        except:
            return None

    # ── HISTORY BOOTSTRAP (uses the 1-year data already downloaded, no extra
    #    network calls) ──────────────────────────────────────────────────────
    def _load_bootstrapped_set(self):
        try:
            if BOOTSTRAP_TRACKED_PATH.exists():
                with open(BOOTSTRAP_TRACKED_PATH, "r") as f:
                    return set(json.load(f))
        except:
            pass
        return set()

    def _save_bootstrapped_set(self, s):
        try:
            with open(BOOTSTRAP_TRACKED_PATH, "w") as f:
                json.dump(sorted(s), f)
        except:
            pass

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
        except:
            return None

    def _check_gate_historical(self, df_slice):
        """Exact same 8-condition buy/sell gate as worker() — re-checked as
        if df_slice's last row were 'today'. Used ONLY to find historical
        days that genuinely would have qualified, so bootstrap training
        examples match the real distribution of days the models are ever
        actually asked to score."""
        try:
            w = df_slice.resample('W-FRI').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}).dropna()
            m = df_slice.resample('ME').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}).dropna()
            if len(w) < 10 or len(m) < 10:
                return False, False
            w_ha = self._ha_ema5_for_bootstrap(w)
            m_ha = self._ha_ema5_for_bootstrap(m)
            if w_ha is None or m_ha is None:
                return False, False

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

            return bool(buy), bool(sell)
        except:
            return False, False

    def _harvest_bootstrap_examples(self, df, max_samples=BOOTSTRAP_SAMPLES_PER_TICKER):
        """Mines the already-downloaded 1-year history for practice examples
        — but ONLY from days where the 8-condition gate would genuinely have
        fired historically (checked day by day, not picked at random), since
        that's the only kind of day the models are ever actually asked to
        score live. Each such day is labeled with what really happened 5
        days later. Split chronologically 80/20 — the earlier 80% train,
        the later 20% are held back and never trained on, so the 1-Year
        History box is graded on genuinely unseen data."""
        try:
            n = len(df)
            candidate_range = range(90, n - 5)  # needs enough lookback for >=10 weekly/monthly bars
            found = []
            for i in candidate_range:
                slice_df = df.iloc[:i + 1]
                buy, sell = self._check_gate_historical(slice_df)
                if not (buy or sell):
                    continue
                feat = self.extract_feature_vector(slice_df)
                if feat is None:
                    continue
                label_up = 1 if df['Close'].iloc[i + 5] > df['Close'].iloc[i] else 0
                found.append({"features": feat, "label": label_up, "is_buy": bool(buy)})

            if not found:
                return [], []
            if len(found) > max_samples:
                pick = np.linspace(0, len(found) - 1, max_samples).astype(int)
                found = [found[j] for j in pick]

            split_at = max(1, int(len(found) * 0.8))
            return found[:split_at], found[split_at:]   # train, held-out test
        except:
            return [], []

    def _bulk_seed_buffer(self, examples):
        """Adds historical hindsight examples into the shared learning
        buffer, and lets the neural net practice on them immediately.
        Deliberately NOT run through the live TP/FP/TN/FN grading step —
        that's reserved for real signals the scanner actually flagged, so
        grading stays honest and uncontaminated by hindsight data."""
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
                    self._update_nn_model(ex["features"], ex["label"], buf)
                    self._update_rf_model(ex["features"], ex["label"])
        except:
            pass

    def _get_knn_index(self):
        """Returns (X, Y, fitted NearestNeighbors) for the current feature
        buffer. Cached across calls — only reloads the JSON off disk and
        re-fits sklearn when feature_buffer.json's mtime has actually
        changed (e.g. after a resolved signal or a bootstrap seed), instead
        of doing both on every single get_knn() call during a scan."""
        try:
            mtime = FEATURE_BUFFER_PATH.stat().st_mtime if FEATURE_BUFFER_PATH.exists() else None
        except:
            mtime = None

        if mtime != self._knn_mtime or self._knn_model is None:
            self._knn_mtime = mtime
            buf = self._load_feature_buffer()
            if len(buf) < MIN_SAMPLES_TO_LEARN:
                self._knn_X = self._knn_Y = self._knn_model = None
            else:
                X = np.array([r["features"] for r in buf]); Y = np.array([r["label"] for r in buf])
                k_n = min(10, len(X))
                self._knn_X, self._knn_Y = X, Y
                self._knn_model = NearestNeighbors(n_neighbors=k_n, metric='cosine').fit(X)

        return self._knn_X, self._knn_Y, self._knn_model

    def get_knn(self, feat):
        """No separate model — the reference set IS the growing pool of real
        past candidates and their real resolved outcomes. Gets more
        representative purely by accumulating actual results over time."""
        try:
            if feat is None:
                return 50.0
            X, Y, knn = self._get_knn_index()
            if knn is None:
                return 50.0   # not enough real history yet to trust a match

            dist, idx = knn.kneighbors(np.array(feat).reshape(1, -1))
            dist = dist.flatten(); idxs = idx.flatten()

            sim_weight = 1.0 / (dist + 1e-6)
            recency_weight = (idxs + 1) / (idxs.max() + 1)
            weights = sim_weight * recency_weight
            outcomes = Y[idxs]
            return float(np.sum(outcomes * weights) / (np.sum(weights) + 1e-9) * 100)
        except:
            return 50.0

    def _get_rf_model(self):
        """Cached Adaptive Random Forest (river) model — only calls
        joblib.load() when pattern_rf.joblib's mtime has actually changed
        (i.e. after an online update), instead of on every single
        get_pattern_rf() call during a scan."""
        try:
            if not RF_MODEL_PATH.exists():
                self._rf_mtime = None; self._rf_model = None
                return None
            mtime = RF_MODEL_PATH.stat().st_mtime
            if mtime != self._rf_mtime or self._rf_model is None:
                self._rf_model = joblib.load(RF_MODEL_PATH)
                self._rf_mtime = mtime
            return self._rf_model
        except:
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
            proba = rf.predict_proba_one(self._feat_to_dict(feat))
            p_up = float(proba.get(1, 0.0)) * 100
            return p_up if is_buy else (100 - p_up)
        except:
            return 50.0

    def _get_nn_model(self):
        """Cached NN model — only calls joblib.load() when pattern_nn.joblib's
        mtime has actually changed (i.e. after a partial_fit update), instead
        of on every single get_pattern_nn() call during a scan."""
        try:
            if not NN_MODEL_PATH.exists():
                self._nn_mtime = None; self._nn_model = None
                return None
            mtime = NN_MODEL_PATH.stat().st_mtime
            if mtime != self._nn_mtime or self._nn_model is None:
                self._nn_model = joblib.load(NN_MODEL_PATH)
                self._nn_mtime = mtime
            return self._nn_model
        except:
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
            p_up = float(nn.predict_proba(np.array(feat).reshape(1, -1))[0][1]) * 100
            return p_up if is_buy else (100 - p_up)
        except:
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
        except:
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
        self.log("Master Scanner initialised — executing precision HA-EMA momentum scan…")
        self._check_pending_outcomes()  # resolves any past signals now old enough to score
        self._update_learned_weights()  # blend History+Live F1 into fresh per-model weights
        sw = load_score_weights()  # {'k':.., 'rf':.., 'nn':..} — defaults to equal thirds (0.34/0.33/0.33)
        gate_state = get_active_gate_state()   # baseline unless a revised gate was explicitly adopted
        gate_enabled = gate_state['enabled']
        gate_use_engine = gate_state['mode'] == 'revised'   # baseline keeps the original hard-coded logic untouched
        self.log(f"Gate in force: {gate_state['version']} — {sum(gate_enabled.values())} conditions active.")
        bootstrapped = self._load_bootstrapped_set()   # tickers already history-seeded, don't redo
        bootstrap_happened = False
        held_out_examples = []   # accumulates each ticker's untrained 20% for the History section
        total = len(TICKER_LIST)
        f_buys, f_sells = [], []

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
                if gate_use_engine:   # a REVISED gate was adopted — evaluate it with the shared feature engine
                    try:
                        buy, sell = _engine_live_signal(df, gate_enabled)
                    except Exception:
                        buy, sell = False, False

                if buy:
                    feat = self.extract_feature_vector(df)
                    k = self.get_knn(feat)
                    rf, nn = self.get_pattern_rf(feat, True), self.get_pattern_nn(feat, True)
                    score = k * sw['k'] + rf * sw['rf'] + nn * sw['nn']
                    row = {'t': t, 'tot': score, 'k': k, 'rf': rf, 'nn': nn}
                    f_buys.append(row)
                    self.root.after(0, lambda val=row: self._inject(val, True))
                    self._log_signal(t, "buy", df['Close'].iloc[-1], k, rf, nn, score, feat)

                if sell:
                    feat = self.extract_feature_vector(df)
                    k = 100 - self.get_knn(feat)
                    rf, nn = self.get_pattern_rf(feat, False), self.get_pattern_nn(feat, False)
                    score = k * sw['k'] + rf * sw['rf'] + nn * sw['nn']
                    row = {'t': t, 'tot': score, 'k': k, 'rf': rf, 'nn': nn}
                    f_sells.append(row)
                    self.root.after(0, lambda val=row: self._inject(val, False))
                    self._log_signal(t, "sell", df['Close'].iloc[-1], k, rf, nn, score, feat)

            except:
                pass

            self.root.after(0, lambda v=((i + 1) / total) * 100, s=t: (
                self.progress.configure(value=v),
                self.set_status(f"  {s}", TEXT_SEC)
            ))

        if bootstrap_happened:
            self._save_bootstrapped_set(bootstrapped)
            buf = self._load_feature_buffer()
            self.log(f"History bootstrap complete — models seeded with {len(buf)} practice examples from 1-year price history.")
            if held_out_examples:
                self._evaluate_history_batch(held_out_examples)
                self.log(f"1-Year History performance updated on {len(held_out_examples)} held-out (never-trained-on) examples.")
            self.root.after(0, self._refresh_stats_panel)

        self._save_cache(f_buys, f_sells)
        self.root.after(0, lambda: self._finalize(f_buys, f_sells))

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


def _self_heal_original_environment():
    """Same environment fingerprint/reset policy as the desktop edition."""
    env_path = SIGNAL_HISTORY_DIR / "env_fingerprint.json"
    feature_vec_len = 18
    try:
        import sklearn
        current = {
            "python":sys.version.split()[0], "platform":platform.system(),
            "sklearn":sklearn.__version__, "joblib":joblib.__version__,
            "numpy":np.__version__, "river":getattr(__import__('river'),'__version__','unknown'),
            "feat_len":feature_vec_len,
        }
    except Exception:
        return
    previous={}
    try:
        if env_path.exists():
            previous=json.loads(env_path.read_text())
    except Exception:
        pass
    changed={k for k in current if current.get(k)!=previous.get(k)}
    if changed:
        # Mirrors the original self-heal list. Real signal history and learned weights survive.
        for p in [RF_MODEL_PATH, NN_MODEL_PATH, FEATURE_BUFFER_PATH, MODEL_STATS_PATH]:
            try:
                if p.exists(): p.unlink()
            except Exception: pass
        try: env_path.write_text(json.dumps(current, indent=2))
        except Exception: pass


def _render_results_table(rows):
    if not rows:
        st.info("No candidates in this section for the current scan.")
        return
    df=pd.DataFrame(rows).rename(columns={"t":"Ticker","tot":"Score","k":"KNN","rf":"RF","nn":"NN"})
    df=df[["Ticker","Score","KNN","RF","NN"]]
    st.dataframe(df.style.format({"Score":"{:.1f}","KNN":"{:.0f}","RF":"{:.0f}","NN":"{:.0f}"}), use_container_width=True, hide_index=True)


def _show_model_stats(scanner):
    stats=scanner._load_model_stats()
    st.subheader("Model performance")
    cols=st.columns(2)
    for col, section, title in zip(cols, ("history","live"), ("Historical validation","Live signals · four-candle matured outcomes")):
        with col:
            st.markdown(f"**{title}**")
            block=stats.get(section,{})
            rows=[]
            for key,label in (("knn","KNN"),("rf","RF"),("nn","NN")):
                x=block.get(key,{})
                n=sum(x.get(k,0) for k in ("tp","fp","tn","fn"))
                rows.append({"Model":label,"F1":x.get("last_f1"),"TP":x.get("tp",0),"FP":x.get("fp",0),"TN":x.get("tn",0),"FN":x.get("fn",0),"Samples":n})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _show_fno(data):
    st.subheader("F&O snapshot · NSE bhavcopy (EOD)")
    if data.get("status")!="ok":
        reason = data.get("reason")
        if data.get("message"):
            msg = data["message"]
        elif data.get("status") == "not_fno":
            msg = "Not an F&O-eligible stock."
        elif reason == "no_itm_band_match":
            msg = "Bhavcopy loaded, but no moderately-ITM strike (|Delta| 0.60–0.80) exists in the nearest monthly expiry for this stock."
        elif reason == "no_bhavcopy":
            msg = ("The NSE F&O bhavcopy could not be downloaded, so no F&O read is possible. "
                   "Open the Activity log below for the exact NSE error. It will be retried automatically in about 10 minutes.")
        elif reason == "layout":
            msg = "The bhavcopy downloaded, but its column layout was not recognised (see Activity log)."
        elif reason == "error":
            msg = "The F&O lookup raised an error (see Activity log)."
        else:
            msg = "F&O data unavailable."
        st.info(msg)
        return
    expiry=data.get("expiry")
    try: expiry=datetime.strptime(str(expiry),"%Y-%m-%d").strftime("%d %b %Y")
    except Exception: pass
    vals=[("Contract",f"{data.get('strike',0):,.0f} {data.get('type','')}"),("Delta",f"{data.get('delta',0):+.2f}"),("Expiry",expiry),("1-lot cost",f"₹{data['cost']:,.0f}" if data.get("cost") else "n/a"),("OI signal",data.get("oi_signal","—")),("PCR",f"{data['pcr']:.2f}" if data.get("pcr") is not None else "—"),("As of",data.get("as_of","EOD"))]
    cols=st.columns(len(vals))
    for c,(label,value) in zip(cols,vals):
        c.metric(label,value)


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
        if last < (date.today() - timedelta(days=HIST_STALE_DAYS)):
            return "stale", rows, last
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


def _download_five_year_history(symbols, progress_callback=None):
    """Download five-year daily OHLCV for the given symbols only.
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
                            if last_date < (date.today() - timedelta(days=HIST_STALE_DAYS)):
                                result = "stale"
                            elif rows >= HIST_MIN_ROWS_FULL:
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
    finally:
        meta["last_download"] = datetime.now().astimezone().isoformat(timespec="seconds")
        meta["period"] = "5y"
        meta["skipped_symbols"] = [s for s, _ in out["skipped"]]
        _save_historical_metadata(meta)
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE ENGINE — original 8 conditions + SMC + trend features (no look-ahead)
# ══════════════════════════════════════════════════════════════════════════════
# Every feature is a True/False flag per day, in a BUY version and a mirrored
# SELL version, using only data available at that day's close. Swing points are
# only "known" SWING_N bars after they form, so nothing peeks into the future.
# The same engine feeds the AI gate search, the backtest and (once a revised
# gate is adopted) the live daily scan, so all three always agree.

SWING_N = 3

FEATURE_CATALOG = [
    # key, group, BUY wording, SELL wording
    ("c1", "Original weekly / monthly Heikin-Ashi gate", "Weekly actual candle: Close > Open", "Weekly actual candle: Close < Open"),
    ("c2", "Original weekly / monthly Heikin-Ashi gate", "Monthly actual candle: Close > Open", "Monthly actual candle: Close < Open"),
    ("c3", "Original weekly / monthly Heikin-Ashi gate", "Weekly HA EMA5: Close > Open", "Weekly HA EMA5: Close < Open"),
    ("c4", "Original weekly / monthly Heikin-Ashi gate", "Monthly HA EMA5: Close > Open", "Monthly HA EMA5: Close < Open"),
    ("c5", "Original weekly / monthly Heikin-Ashi gate", "Four weekly bars earlier: HA EMA5 Open > Close", "Four weekly bars earlier: HA EMA5 Open < Close"),
    ("c6", "Original weekly / monthly Heikin-Ashi gate", "Four monthly bars earlier: HA EMA5 Open > Close", "Four monthly bars earlier: HA EMA5 Open < Close"),
    ("c7", "Original weekly / monthly Heikin-Ashi gate", "Weekly actual Close > weekly HA EMA5 Close", "Weekly actual Close < weekly HA EMA5 Close"),
    ("c8", "Original weekly / monthly Heikin-Ashi gate", "Monthly actual Close > monthly HA EMA5 Close", "Monthly actual Close < monthly HA EMA5 Close"),
    ("smc_struct", "Smart-money concepts (SMC)", "Market structure: higher highs + higher lows", "Market structure: lower highs + lower lows"),
    ("smc_bos", "Smart-money concepts (SMC)", "Break of structure: closed above last swing high (last 10 bars)", "Break of structure: closed below last swing low (last 10 bars)"),
    ("smc_choch", "Smart-money concepts (SMC)", "Change of character: break up while prior structure was bearish (10 bars)", "Change of character: break down while prior structure was bullish (10 bars)"),
    ("smc_fvg", "Smart-money concepts (SMC)", "Unfilled bullish fair-value gap (≤20 bars), price still above it", "Unfilled bearish fair-value gap (≤20 bars), price still below it"),
    ("smc_ob", "Smart-money concepts (SMC)", "Bullish order block (last down candle before a strong up candle) retested and held (≤20 bars)", "Bearish order block (last up candle before a strong down candle) retested and held (≤20 bars)"),
    ("smc_sweep", "Smart-money concepts (SMC)", "Sell-side liquidity sweep reclaimed (last 3 bars)", "Buy-side liquidity sweep rejected (last 3 bars)"),
    ("smc_disc", "Smart-money concepts (SMC)", "Discount zone: close in lower half of 50-day range", "Premium zone: close in upper half of 50-day range"),
    ("gen_trend", "Trend & momentum", "Close > EMA50 > EMA200", "Close < EMA50 < EMA200"),
    ("gen_rsi", "Trend & momentum", "RSI(14) > 50", "RSI(14) < 50"),
    ("gen_volx", "Trend & momentum", "Volume > 1.2× 20-day average on an up candle", "Volume > 1.2× 20-day average on a down candle"),
    ("gen_mom", "Trend & momentum", "20-day return > 0", "20-day return < 0"),
]
FEATURE_SHORT = {"c1": "weekly candle", "c2": "monthly candle", "c3": "weekly HA-EMA5", "c4": "monthly HA-EMA5",
                 "c5": "4-wk-ago HA", "c6": "4-mo-ago HA", "c7": "weekly close vs HA", "c8": "monthly close vs HA",
                 "smc_struct": "SMC structure", "smc_bos": "SMC break of structure", "smc_choch": "SMC change of character",
                 "smc_fvg": "SMC fair-value gap", "smc_ob": "SMC order block", "smc_sweep": "SMC liquidity sweep",
                 "smc_disc": "SMC premium/discount", "gen_trend": "EMA trend", "gen_rsi": "RSI side",
                 "gen_volx": "volume surge", "gen_mom": "20-day momentum"}


def _gate_diff_text(en):
    dropped = [FEATURE_SHORT[k] for k in GATE_KEYS if not en.get(k, True)]
    added = [FEATURE_SHORT[k] for k in EXTRA_KEYS if en.get(k, False)]
    parts = []
    if dropped: parts.append("dropped: " + ", ".join(dropped))
    if added:   parts.append("added: " + ", ".join(added))
    return " · ".join(parts) or "no change vs old gate"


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


def _recent_any(ev, window):
    return pd.Series(ev.astype(float)).rolling(window, min_periods=1).max().values > 0


def _extra_feature_arrays(df):
    """SMC + trend/momentum flags (BUY dict, SELL dict), all look-ahead free."""
    o = df["Open"].values; h = df["High"].values; l = df["Low"].values; c = df["Close"].values
    v = df["Volume"].values if "Volume" in df.columns else np.zeros(len(df))
    N = len(df); n = SWING_N
    S = pd.Series
    hs, ls_ = S(h), S(l)

    # swing pivots, only usable n bars after they form
    ph = (hs == hs.rolling(2 * n + 1, center=True).max()).values
    pl = (ls_ == ls_.rolling(2 * n + 1, center=True).min()).values
    sh_conf = np.full(N, np.nan); sl_conf = np.full(N, np.nan)
    pj = np.where(ph)[0]; pj = pj[pj + n < N]; sh_conf[pj + n] = h[pj]
    qj = np.where(pl)[0]; qj = qj[qj + n < N]; sl_conf[qj + n] = l[qj]
    sh_s, sl_s = S(sh_conf), S(sl_conf)
    last_sh = sh_s.ffill().values; last_sl = sl_s.ffill().values
    prev_sh = sh_s.dropna().shift(1).reindex(sh_s.index).ffill().values
    prev_sl = sl_s.dropna().shift(1).reindex(sl_s.index).ffill().values
    with np.errstate(invalid="ignore"):
        struct_up = (last_sh > prev_sh) & (last_sl > prev_sl)
        struct_dn = (last_sh < prev_sh) & (last_sl < prev_sl)
        c_prev = np.r_[np.nan, c[:-1]]
        lsh_prev = np.r_[np.nan, last_sh[:-1]]; lsl_prev = np.r_[np.nan, last_sl[:-1]]
        bos_up = (c > lsh_prev) & (c_prev <= lsh_prev)
        bos_dn = (c < lsl_prev) & (c_prev >= lsl_prev)
        sd_prev = np.r_[False, struct_dn[:-1]]; su_prev = np.r_[False, struct_up[:-1]]
        choch_up = bos_up & sd_prev
        choch_dn = bos_dn & su_prev

        hh = S(h).rolling(50).max().values; ll = S(l).rolling(50).min().values
        rng = np.where((hh - ll) > 0, hh - ll, np.nan)
        pos = (c - ll) / rng

        pmin = S(l).shift(1).rolling(10).min().values
        pmax = S(h).shift(1).rolling(10).max().values
        sweep_up = (l < pmin) & (c > pmin)
        sweep_dn = (h > pmax) & (c < pmax)

        tr = np.maximum.reduce([h - l, np.abs(h - c_prev), np.abs(l - c_prev)])
        tr[0] = h[0] - l[0]
        atr = S(tr).rolling(14).mean().values

    # fair-value gaps and order blocks (small stateful loops)
    fvg_b = np.zeros(N, bool); fvg_s = np.zeros(N, bool); ob_b = np.zeros(N, bool); ob_s = np.zeros(N, bool)
    gb, gs, obb, obs = [], [], [], []
    for t in range(N):
        if t >= 2:
            if l[t] > h[t - 2]: gb.append((t, h[t - 2]))
            if h[t] < l[t - 2]: gs.append((t, l[t - 2]))
        gb = [g for g in gb if t - g[0] <= 20 and c[t] >= g[1]]
        gs = [g for g in gs if t - g[0] <= 20 and c[t] <= g[1]]
        fvg_b[t] = len(gb) > 0; fvg_s[t] = len(gs) > 0
        if t >= 1 and atr[t - 1] == atr[t - 1]:
            a_ = atr[t - 1]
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
                ob_b[t] = True; break
        for (tf, lo_, hi_) in obs:
            if t > tf and h[max(t - 4, tf + 1):t + 1].max() >= lo_:
                ob_s[t] = True; break

    ema50 = S(c).ewm(span=50, adjust=False).mean().values
    ema200 = S(c).ewm(span=200, adjust=False).mean().values
    dlt = S(c).diff()
    gain = dlt.clip(lower=0).rolling(14).mean(); loss = (-dlt.clip(upper=0)).rolling(14).mean()
    rsi = (100 - 100 / (1 + gain / (loss + 1e-9))).values
    vma = S(v).rolling(20).mean().values
    ret20 = (S(c) / S(c).shift(20) - 1).values
    with np.errstate(invalid="ignore"):
        buy = {"smc_struct": struct_up, "smc_bos": _recent_any(bos_up, 10), "smc_choch": _recent_any(choch_up, 10),
               "smc_fvg": fvg_b, "smc_ob": ob_b, "smc_sweep": _recent_any(sweep_up, 3), "smc_disc": pos < 0.5,
               "gen_trend": (c > ema50) & (ema50 > ema200), "gen_rsi": rsi > 50,
               "gen_volx": (v > 1.2 * vma) & (c > o), "gen_mom": ret20 > 0}
        sell = {"smc_struct": struct_dn, "smc_bos": _recent_any(bos_dn, 10), "smc_choch": _recent_any(choch_dn, 10),
                "smc_fvg": fvg_s, "smc_ob": ob_s, "smc_sweep": _recent_any(sweep_dn, 3), "smc_disc": pos > 0.5,
                "gen_trend": (c < ema50) & (ema50 < ema200), "gen_rsi": rsi < 50,
                "gen_volx": (v > 1.2 * vma) & (c < o), "gen_mom": ret20 < 0}
    buy = {k: np.asarray(x, dtype=bool) for k, x in buy.items()}
    sell = {k: np.asarray(x, dtype=bool) for k, x in sell.items()}
    return buy, sell


def _all_feature_arrays(df):
    """(BUY dict, SELL dict, valid) for ALL features. `valid` = enough weekly /
    monthly bars AND past the warm-up window, identical for every gate."""
    b1, s1, valid = _gate_condition_arrays(df)
    b2, s2 = _extra_feature_arrays(df)
    b1.update(b2); s1.update(s2)
    valid = valid & (np.arange(len(df)) >= GATE_WARMUP_ROWS)
    return b1, s1, valid


def _gate_mask(conds, valid, enabled):
    mask = valid.copy()
    for key in ALL_KEYS:
        if enabled.get(key, key in GATE_KEYS):
            mask &= conds[key]
    return mask


def _engine_live_signal(df, enabled):
    """Today's BUY / SELL verdict for a revised gate, from the shared engine."""
    d = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    d = d.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    d["Volume"] = d["Volume"].fillna(0.0)
    buy_f, sell_f, valid = _all_feature_arrays(d)
    i = len(d) - 1
    if i < 0 or not bool(valid[i]):
        return False, False
    keys = [k for k in ALL_KEYS if enabled.get(k, k in GATE_KEYS)]
    return (all(bool(buy_f[k][i]) for k in keys), all(bool(sell_f[k][i]) for k in keys))


# ══════════════════════════════════════════════════════════════════════════════
#  AI GATE SEARCH — finds which conditions actually correlate with success
# ══════════════════════════════════════════════════════════════════════════════
# 1. Build one panel of every (stock, day, side) with the next-four-candle
#    outcome and all 19 feature flags.
# 2. Split by DATE: first 70% = training period, last 30% = never seen.
# 3. Score ~6,000 candidate gates on the training period only: the 8 original
#    conditions with up to 3 dropped and/or 1 extra added, plus every
#    combination of up to 4 features from the full set of 19.
#    A gate's score is how far its success rate beats what the same side
#    achieves on an ordinary day (z-score vs the unconditional base rate).
# 4. Take the 25 best on training, then check them on the unseen 30%.
#    A gate is only CONFIRMED if it still beats base rate there (p < 0.05/25,
#    one-sided, corrected for checking 25 finalists) with a positive average return. Otherwise it's reported as
#    unconfirmed — with ~6,000 tries, some will look great by luck alone.

def build_search_panel(progress_cb=None):
    _, rows = _historical_cache_summary()
    symbols = [r["symbol"] for r in rows if r["state"] in ("ok", "short")]
    feats = {k: [] for k in ALL_KEYS}
    succ, ret, side, dates, symid = [], [], [], [], []
    used = []
    for n_done, sym in enumerate(symbols, 1):
        try:
            df = _load_hist_frame(sym)
            n = len(df)
            if n < 300:
                continue
            bf, sf, valid = _all_feature_arrays(df)
            op, cl = df["Open"].values, df["Close"].values
            idx = np.where(valid)[0]; idx = idx[idx + HOLD_TRADING_DAYS < n]
            if len(idx) == 0:
                continue
            cs_up = np.concatenate([[0], np.cumsum((cl > op).astype(int))])
            cs_dn = np.concatenate([[0], np.cumsum((cl < op).astype(int))])
            raw = cl[idx + HOLD_TRADING_DAYS] / cl[idx] - 1.0
            cnt_b = cs_up[idx + HOLD_TRADING_DAYS + 1] - cs_up[idx + 1]
            cnt_s = cs_dn[idx + HOLD_TRADING_DAYS + 1] - cs_dn[idx + 1]
            d_ord = df.index.values[idx].astype("datetime64[D]").astype(np.int64)
            for k in ALL_KEYS:
                feats[k].append(np.concatenate([bf[k][idx], sf[k][idx]]))
            succ.append(np.concatenate([cnt_b >= 3, cnt_s >= 3]))
            ret.append(np.concatenate([raw * 100.0, -raw * 100.0]).astype(np.float32))
            side.append(np.concatenate([np.zeros(len(idx), np.int8), np.ones(len(idx), np.int8)]))
            dates.append(np.concatenate([d_ord, d_ord]))
            symid.append(np.full(2 * len(idx), len(used), np.int32))
            used.append(sym)
        except Exception:
            pass
        if progress_cb:
            progress_cb(n_done / max(len(symbols), 1), sym)
    if not used:
        return None
    return {"F": {k: np.concatenate(v) for k, v in feats.items()}, "succ": np.concatenate(succ),
            "ret": np.concatenate(ret), "isbuy": np.concatenate(side) == 0,
            "date": np.concatenate(dates), "symbols": used}


def _edge(nb, sb, ns, ss, pb, ps):
    n = nb + ns
    if n == 0:
        return None
    exp = nb * pb + ns * ps
    var = nb * pb * (1 - pb) + ns * ps * (1 - ps)
    s = sb + ss
    z = (s - exp) / np.sqrt(var) if var > 0 else 0.0
    return {"n": int(n), "rate": s / n, "base": exp / n, "edge": s / n - exp / n, "z": float(z),
            "p": float(1 - norm.cdf(z))}


def run_gate_search(panel, progress_cb=None, train_frac=0.70, min_train=150, min_test=60, top_k=25):
    import itertools
    F, succ, ret, isbuy, dates = panel["F"], panel["succ"], panel["ret"], panel["isbuy"], panel["date"]
    isell = ~isbuy
    udates = np.unique(dates)
    cutoff = int(udates[int(len(udates) * train_frac)])
    train = dates < cutoff; test = ~train
    base = {}
    for nm, per in (("train", train), ("test", test)):
        for sd, sm in (("b", isbuy), ("s", isell)):
            m = per & sm
            base[(nm, sd)] = float(succ[m].mean()) if m.any() else 0.5
    trB, trS = train & isbuy, train & isell
    teB, teS = test & isbuy, test & isell
    trBs, trSs, teBs, teSs = trB & succ, trS & succ, teB & succ, teS & succ

    cands = set()
    for r in range(1, 5):
        for combo in itertools.combinations(ALL_KEYS, r):
            cands.add(frozenset(combo))
    base_set = set(GATE_KEYS)
    for rm in range(0, 4):
        for rem in itertools.combinations(GATE_KEYS, rm):
            s = base_set - set(rem)
            if not s:
                continue
            cands.add(frozenset(s))
            for add in EXTRA_KEYS:
                cands.add(frozenset(s | {add}))
    cands.discard(frozenset(GATE_KEYS))
    cands = list(cands)

    scored = []
    for i, cs in enumerate(cands):
        keys = sorted(cs)
        mask = F[keys[0]].copy()
        for k in keys[1:]:
            mask &= F[k]
        nb = int(np.count_nonzero(mask & trB)); ns = int(np.count_nonzero(mask & trS))
        if nb + ns >= min_train:
            e = _edge(nb, int(np.count_nonzero(mask & trBs)), ns, int(np.count_nonzero(mask & trSs)),
                      base[("train", "b")], base[("train", "s")])
            if e and e["edge"] > 0:
                scored.append((e["z"], keys, e))
        if progress_cb and i % 250 == 0:
            progress_cb(i / len(cands), f"{i}/{len(cands)} gates")
    scored.sort(key=lambda x: -x[0])

    board = []
    for z, keys, etr in scored[:top_k]:
        mask = F[keys[0]].copy()
        for k in keys[1:]:
            mask &= F[k]
        nb = int(np.count_nonzero(mask & teB)); ns = int(np.count_nonzero(mask & teS))
        ete = _edge(nb, int(np.count_nonzero(mask & teBs)), ns, int(np.count_nonzero(mask & teSs)),
                    base[("test", "b")], base[("test", "s")]) if nb + ns else None
        r_tr = float(ret[mask & train].mean()) if (mask & train).any() else None
        r_te = float(ret[mask & test].mean()) if (mask & test).any() else None
        # Bonferroni: 25 finalists are checked, so each must clear 0.05 / 25, not 0.05
        confirmed = bool(ete and ete["n"] >= min_test and ete["edge"] > 0 and ete["p"] < 0.05 / top_k
                         and r_te is not None and r_te > 0)
        board.append({"features": keys, "train": etr, "test": ete, "train_ret": r_tr, "test_ret": r_te,
                      "confirmed": confirmed})

    # single-feature correlation table (answers "what actually correlates?")
    ftab = []
    for k in ALL_KEYS:
        m = F[k]
        etr = _edge(int(np.count_nonzero(m & trB)), int(np.count_nonzero(m & trBs)), int(np.count_nonzero(m & trS)),
                    int(np.count_nonzero(m & trSs)), base[("train", "b")], base[("train", "s")])
        ete = _edge(int(np.count_nonzero(m & teB)), int(np.count_nonzero(m & teBs)), int(np.count_nonzero(m & teS)),
                    int(np.count_nonzero(m & teSs)), base[("test", "b")], base[("test", "s")])
        ftab.append({"feature": k, "train": etr, "test": ete})

    winner = next((b for b in board if b["confirmed"]), None)
    return {"run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "symbols": len(panel["symbols"]), "candidates_examined": len(cands),
            "candidates_passing_min_signals": len(scored),
            "oos_start": (datetime(1970, 1, 1) + timedelta(days=cutoff)).date().isoformat(),
            "train_base_rate": {"BUY": base[("train", "b")], "SELL": base[("train", "s")]},
            "test_base_rate": {"BUY": base[("test", "b")], "SELL": base[("test", "s")]},
            "confirmed": winner is not None, "winner": winner or (board[0] if board else None),
            "leaderboard": board[:10], "features": ftab}


GATE_SEARCH_PATH = HISTORICAL_DATA_DIR / "gate_search_report.json"


def _save_search_report(rep):
    GATE_SEARCH_PATH.write_text(json.dumps(rep, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


# ══════════════════════════════════════════════════════════════════════════════
#  GATE BACKTEST — old (baseline) gate vs revised gate, side by side
# ══════════════════════════════════════════════════════════════════════════════
# Outcome rule is identical to the live tracker: after a signal on day i, look
# at the next four daily candles. BUY: count candles with Close > Open; SELL:
# count candles with Close < Open.
#   >=3 directional candles = SUCCESS · exactly 2 = PARTIAL · 0-1 = FAILURE
# Both gates are run over the same stocks, same days, same rule. When the
# revised gate came from the AI search, the verdict is judged ONLY on the
# period the search never saw (oos_start onward).

def run_gate_backtest(revised_enabled, progress_cb=None):
    _, rows = _historical_cache_summary()
    symbols = [r["symbol"] for r in rows if r["state"] in ("ok", "short")]
    excluded = [r["symbol"] for r in rows if r["state"] not in ("ok", "short")]
    gates = (("old", dict(BASELINE_ENABLED)),
             ("revised", {k: bool(revised_enabled.get(k, k in GATE_KEYS)) for k in ALL_KEYS}))
    recs, tested, failed = [], 0, []
    first_date = last_date = None
    for n_done, sym in enumerate(symbols, 1):
        try:
            df = _load_hist_frame(sym)
            n = len(df)
            if n < 300:
                failed.append(sym); continue
            buy_c, sell_c, valid = _all_feature_arrays(df)
            op, cl = df["Open"].values, df["Close"].values
            cs_up = np.concatenate([[0], np.cumsum((cl > op).astype(int))])
            cs_dn = np.concatenate([[0], np.cumsum((cl < op).astype(int))])
            dates = df.index
            first_date = dates[0] if first_date is None else min(first_date, dates[0])
            last_date = dates[-1] if last_date is None else max(last_date, dates[-1])
            for gname, en in gates:
                for side, conds, cs in (("BUY", buy_c, cs_up), ("SELL", sell_c, cs_dn)):
                    idx = np.where(_gate_mask(conds, valid, en))[0]
                    idx = idx[idx + HOLD_TRADING_DAYS < n]
                    for i in idx:
                        cnt = int(cs[i + HOLD_TRADING_DAYS + 1] - cs[i + 1])
                        raw = cl[i + HOLD_TRADING_DAYS] / cl[i] - 1.0
                        ret = (raw if side == "BUY" else -raw) * 100.0
                        outcome = "success" if cnt >= 3 else ("partial" if cnt == 2 else "failure")
                        recs.append((gname, side, sym, dates[i].date().isoformat(), outcome, cnt, round(float(ret), 4)))
            tested += 1
        except Exception:
            failed.append(sym)
        if progress_cb:
            progress_cb(n_done / max(len(symbols), 1), sym)
    sig = pd.DataFrame(recs, columns=["gate", "side", "symbol", "date", "outcome", "candles", "ret_pct"])
    return {"signals": sig, "symbols_tested": tested, "symbols_failed": failed, "symbols_excluded": excluded,
            "data_from": first_date.date().isoformat() if first_date is not None else None,
            "data_to": last_date.date().isoformat() if last_date is not None else None}


def _gate_stats(s):
    n = int(len(s))
    if n == 0:
        return {"signals": 0, "success": 0, "partial": 0, "failure": 0, "success_rate": None,
                "decisive_win_rate": None, "avg_ret": None, "median_ret": None, "avg_candles": None, "symbols": 0}
    succ = int((s["outcome"] == "success").sum()); part = int((s["outcome"] == "partial").sum())
    fail = int((s["outcome"] == "failure").sum())
    return {"signals": n, "success": succ, "partial": part, "failure": fail,
            "success_rate": succ / n,
            "decisive_win_rate": (succ / (succ + fail)) if (succ + fail) else None,
            "avg_ret": float(s["ret_pct"].mean()), "median_ret": float(s["ret_pct"].median()),
            "avg_candles": float(s["candles"].mean()), "symbols": int(s["symbol"].nunique())}


def _stats_pack(sig):
    return {g: {"all": _gate_stats(sig[sig["gate"] == g]),
                "BUY": _gate_stats(sig[(sig["gate"] == g) & (sig["side"] == "BUY")]),
                "SELL": _gate_stats(sig[(sig["gate"] == g) & (sig["side"] == "SELL")])}
            for g in ("old", "revised")}


def _two_prop_p(s1, n1, s2, n2):
    if n1 == 0 or n2 == 0:
        return 1.0
    p1, p2, pp = s1 / n1, s2 / n2, (s1 + s2) / (n1 + n2)
    se = float(np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2)))
    return 1.0 if se == 0 else float(2 * (1 - norm.cdf(abs((p2 - p1) / se))))


def _gate_verdict(stats, revised_enabled, oos_start=None):
    old, rev = stats["old"]["all"], stats["revised"]["all"]
    scope = (f"Judged only on the unseen period (from {oos_start}) — data the AI search never trained on."
             if oos_start else "Judged on the full five years (the revised gate was hand-picked, so this is in-sample).")
    if all(bool(revised_enabled.get(k, k in GATE_KEYS)) == (k in GATE_KEYS) for k in ALL_KEYS):
        return {"winner": "old", "action": "keep_old", "level": "info",
                "headline": "NO DIFFERENCE — the revised gate is identical to the old gate.",
                "details": ["Change at least one condition (or use the AI discovery button) to create a genuinely different gate."]}
    if old["signals"] < 30 or rev["signals"] < 30:
        return {"winner": "old", "action": "keep_old", "level": "warning",
                "headline": "OLD GATE RETAINED — not enough signals to judge (need ≥ 30 for each gate).",
                "details": [scope, f"Old gate: {old['signals']} signals · Revised gate: {rev['signals']} signals."]}
    d_sr = rev["success_rate"] - old["success_rate"]
    d_ret = rev["avg_ret"] - old["avg_ret"]
    p = _two_prop_p(old["success"], old["signals"], rev["success"], rev["signals"])
    winner = "revised" if d_sr > 0 else "old"
    if p < 0.05: strength = "statistically significant (p < 0.05)"
    elif p < 0.10: strength = "suggestive (p < 0.10)"
    else: strength = f"NOT statistically significant (p = {p:.2f}) — the gap could be noise"
    details = [scope,
               f"Success rate: old {old['success_rate']:.1%} vs revised {rev['success_rate']:.1%} ({d_sr*100:+.1f} pts) — {strength}.",
               f"Average 4-candle return: old {old['avg_ret']:+.2f}% vs revised {rev['avg_ret']:+.2f}% ({d_ret:+.2f} pts).",
               f"Signals: old {old['signals']} vs revised {rev['signals']}. The two gates overlap on many days, so the p-value is indicative, not exact."]
    agree = (d_sr > 0 and d_ret >= 0) or (d_sr < 0 and d_ret <= 0)
    if not agree:
        details.append("Mixed evidence: success rate and average return point in opposite directions.")
    if winner == "revised" and agree and p < 0.10:
        return {"winner": "revised", "action": "adopt", "level": "success", "p_value": p,
                "headline": "REVISED GATE IS BETTER — recommended to adopt.", "details": details}
    if winner == "revised":
        return {"winner": "revised", "action": "keep_old", "level": "warning", "p_value": p,
                "headline": "REVISED GATE SCORES HIGHER, BUT NOT CONCLUSIVELY — baseline (old gate) is the safer choice.",
                "details": details}
    return {"winner": "old", "action": "keep_old", "level": "error", "p_value": p,
            "headline": "OLD GATE IS BETTER — keep (or revert to) the old gate.", "details": details}


def _save_backtest_report(result, revised_gate):
    sig = result["signals"]
    oos = revised_gate.get("oos_start")
    en = {k: bool(revised_gate["enabled"].get(k, k in GATE_KEYS)) for k in ALL_KEYS}
    stats_full = _stats_pack(sig)
    stats_oos = _stats_pack(sig[sig["date"] >= oos]) if oos else None
    basis = stats_oos if stats_oos else stats_full
    report = {"run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
              "revised_gate": {"version": revised_gate.get("version", "draft"), "enabled": en,
                               "origin": revised_gate.get("origin", "manual")},
              "old_gate": {"version": "baseline", "enabled": dict(BASELINE_ENABLED)},
              "symbols_tested": result["symbols_tested"], "symbols_failed": result["symbols_failed"],
              "symbols_excluded": result["symbols_excluded"],
              "data_from": result["data_from"], "data_to": result["data_to"],
              "oos_start": oos, "stats": stats_full, "stats_oos": stats_oos,
              "verdict": _gate_verdict(basis, en, oos)}
    sig.to_csv(BACKTEST_SIGNALS_PATH, index=False)
    BACKTEST_REPORT_PATH.write_text(json.dumps(report, indent=2))
    return report


def _load_backtest_report():
    rep = _read_json(BACKTEST_REPORT_PATH, None)
    if not rep or "stats" not in rep or "verdict" not in rep:
        return None, None
    try:
        sig = pd.read_csv(BACKTEST_SIGNALS_PATH)
    except Exception:
        sig = pd.DataFrame(columns=["gate", "side", "symbol", "date", "outcome", "candles", "ret_pct"])
    return rep, sig


def _make_gate_chart(sig, title, ylim, oos_start=None):
    bg, fg = "#131920", "#d1d4dc"
    fig = Figure(figsize=(7, 4.4), dpi=100, facecolor=bg)
    ax = fig.add_subplot(111, facecolor=bg)
    n = len(sig)
    d = pd.to_datetime(sig["date"]) if n else pd.Series([], dtype="datetime64[ns]")
    for outcome, color, marker, label in (("success", "#089981", "o", "Success"),
                                          ("partial", "#f0b90b", "o", "Partial"),
                                          ("failure", "#f23645", "x", "Fail")):
        m = (sig["outcome"] == outcome) if n else []
        cnt = int(m.sum()) if n else 0
        if cnt:
            ax.scatter(d[m], sig.loc[m, "ret_pct"], s=12 if marker == "o" else 18, c=color,
                       marker=marker, alpha=0.65, linewidths=0.9, label=f"{label} ({cnt})")
        else:
            ax.scatter([], [], c=color, marker=marker, label=f"{label} (0)")
    ax.axhline(0, color="#787b86", linewidth=0.8)
    if oos_start:
        ax.axvline(pd.Timestamp(oos_start), color="#2962ff", linestyle="--", linewidth=1.2)
        ax.text(pd.Timestamp(oos_start), ylim[1], " unseen by AI →", color="#2962ff", fontsize=8, va="top")
    ax.set_ylim(*ylim)
    ax.set_title(title, color=fg, fontsize=10, fontweight="bold", loc="left")
    ax.set_ylabel("4-candle return, direction-adjusted (%)", color=fg, fontsize=8)
    ax.tick_params(colors=fg, labelsize=8)
    ax.grid(True, color="#1e2d3d", linewidth=0.5)
    for sp in ax.spines.values():
        sp.set_edgecolor("#1e2d3d")
    leg = ax.legend(loc="lower left", fontsize=8, facecolor=bg, edgecolor="#1e2d3d")
    for t in leg.get_texts():
        t.set_color(fg)
    fig.tight_layout()
    return fig


_STAT_ROWS = [("Signals", "signals", "int"), ("Successes (≥3 of 4 candles)", "success", "int"),
              ("Partial (2 of 4)", "partial", "int"), ("Failures (0–1 of 4)", "failure", "int"),
              ("Success rate", "success_rate", "pct"), ("Win rate excl. partial", "decisive_win_rate", "pct"),
              ("Avg 4-candle return", "avg_ret", "ret"), ("Median 4-candle return", "median_ret", "ret"),
              ("Avg directional candles (of 4)", "avg_candles", "f2"), ("Symbols with signals", "symbols", "int")]


def _fmt_stat(v, kind, diff=False):
    if v is None:
        return "—"
    if kind == "int":  return f"{v:+d}" if diff else f"{v:d}"
    if kind == "pct":  return f"{v*100:+.1f} pts" if diff else f"{v:.1%}"
    if kind == "ret":  return f"{v:+.2f} pts" if diff else f"{v:+.2f}%"
    return f"{v:+.2f}" if diff else f"{v:.2f}"


def _stats_table(old, rev):
    rows = []
    for label, key, kind in _STAT_ROWS:
        o, r = old.get(key), rev.get(key)
        d = (r - o) if (o is not None and r is not None) else None
        rows.append({"Metric": label, "Old gate (baseline)": _fmt_stat(o, kind),
                     "Revised gate": _fmt_stat(r, kind), "Revised − Old": _fmt_stat(d, kind, diff=True)})
    return pd.DataFrame(rows)


def _run_and_store_backtest(draft):
    progress = st.progress(0.0)
    status = st.empty()
    def cb(frac, sym):
        progress.progress(min(frac, 1.0))
        status.caption(f"Backtesting old vs revised gate · {sym} · {int(frac*100)}%")
    try:
        with st.spinner("Running old gate and revised gate over the five-year history…"):
            result = run_gate_backtest(draft["enabled"], cb)
        if result["symbols_tested"] == 0:
            status.error("No usable symbols could be backtested. Check Tab 1 history.")
            return False
        _save_backtest_report(result, draft)
        status.success(f"Backtest complete — {result['symbols_tested']} symbols, "
                       f"{len(result['signals'])} signals evaluated across both gates.")
        progress.progress(1.0)
        return True
    except Exception as exc:
        status.error(f"Backtest stopped: {type(exc).__name__}: {exc}")
        return False


def _run_auto_search_ui():
    """Runs the AI gate search and stores its winner as the revised-gate draft."""
    progress = st.progress(0.0)
    status = st.empty()
    try:
        status.caption("AI search · step 1 of 3 — building the feature panel from five years of history…")
        panel = build_search_panel(lambda f, s: (progress.progress(min(f, 1.0) * 0.35),
                                                 status.caption(f"AI search · step 1 of 3 — features for {s}")))
        if panel is None:
            status.error("Not enough usable history to search. Complete the Tab 1 download first.")
            return None
        status.caption("AI search · step 2 of 3 — scoring thousands of gate combinations on the training period…")
        rep = run_gate_search(panel, lambda f, s: progress.progress(0.35 + 0.55 * min(f, 1.0)))
        _save_search_report(rep)
        w = rep["winner"]
        if not w:
            status.error("No candidate gate produced enough signals. Nothing to test.")
            return None
        draft = {"version": f"ai-{date.today().isoformat()}",
                 "enabled": {k: (k in w["features"]) for k in ALL_KEYS},
                 "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                 "origin": "auto-search", "oos_start": rep["oos_start"], "search_confirmed": rep["confirmed"],
                 "features": w["features"]}
        DRAFT_GATE_PATH.write_text(json.dumps(draft, indent=2))
        status.caption("AI search · step 3 of 3 — comparing the AI's gate with the old gate…")
        progress.progress(0.92)
        return draft
    except Exception as exc:
        status.error(f"AI search stopped: {type(exc).__name__}: {exc}")
        return None


def _gate_label(keys):
    return " + ".join(FEATURE_SHORT[k] for k in keys)


def _show_search_report():
    rep = _read_json(GATE_SEARCH_PATH, None)
    if not rep:
        return
    st.markdown("#### What the AI search found")
    w = rep.get("winner")
    if rep.get("confirmed") and w:
        te = w["test"]
        st.success(f"**Confirmed on unseen data:** {_gate_label(w['features'])} — success rate {te['rate']:.1%} vs "
                   f"{te['base']:.1%} expected on an ordinary day ({te['edge']*100:+.1f} pts, {te['n']} signals).")
    elif w:
        st.warning("**No gate was confirmed on unseen data.** The best-looking gate on the training period was "
                   f"{_gate_label(w['features'])}, but its edge did not hold up (or was too weak to rule out luck) on the "
                   "later period. It is shown below and tested against the old gate, but treat it as unproven.")
    st.caption(f"{rep['candidates_examined']:,} gates examined across {rep['symbols']} stocks. Trained on data before "
               f"{rep['oos_start']}; the 25 best were then checked on the later, unseen period (with a stricter "
               "significance bar because 25 were checked). Base success rate on an ordinary day — "
               f"BUY {rep['test_base_rate']['BUY']:.1%}, SELL {rep['test_base_rate']['SELL']:.1%}.")
    lb = []
    for i, b in enumerate(rep.get("leaderboard", []), 1):
        tr, te = b["train"], b.get("test")
        lb.append({"#": i, "Gate": _gate_label(b["features"]), "Train signals": tr["n"],
                   "Train success": f"{tr['rate']:.1%}", "Train edge": f"{tr['edge']*100:+.1f} pts",
                   "Unseen signals": te["n"] if te else 0,
                   "Unseen success": f"{te['rate']:.1%}" if te else "—",
                   "Unseen edge": f"{te['edge']*100:+.1f} pts" if te else "—",
                   "Unseen p-value": f"{te['p']:.4f}" if te else "—",
                   "Confirmed": "✅" if b["confirmed"] else "✗"})
    if lb:
        st.dataframe(pd.DataFrame(lb), use_container_width=True, hide_index=True)
    with st.expander("Which individual conditions correlate with success? (edge = success rate minus ordinary-day rate)"):
        rows = []
        for f in rep.get("features", []):
            tr, te = f.get("train"), f.get("test")
            rows.append({"Condition": FEATURE_SHORT[f["feature"]],
                         "Train edge": f"{tr['edge']*100:+.1f} pts" if tr else "—",
                         "Unseen edge": f"{te['edge']*100:+.1f} pts" if te else "—",
                         "Unseen p-value": f"{te['p']:.3f}" if te else "—",
                         "_sort": te["edge"] if te else -9})
        df_f = pd.DataFrame(rows).sort_values("_sort", ascending=False).drop(columns="_sort")
        st.dataframe(df_f, use_container_width=True, hide_index=True)
        st.caption("Positive edge means the condition, on its own, picked days that beat the ordinary-day success rate.")


def _show_live_f1_section():
    scanner = st.session_state.get("tp_scanner")
    if scanner is None:
        return
    stats = scanner._load_model_stats()
    rows = []
    for key, label in (("knn", "KNN"), ("rf", "Adaptive RF"), ("nn", "Neural Network")):
        x = stats.get("live", {}).get(key, {})
        n = sum(int(x.get(k, 0)) for k in ("tp", "fp", "tn", "fn"))
        rows.append({"Model": label, "F1": x.get("last_f1"), "TP": x.get("tp", 0), "FP": x.get("fp", 0),
                     "TN": x.get("tn", 0), "FN": x.get("fn", 0), "Matured samples": n})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("Partial outcomes (exactly 2 of 4 directional candles) are reported separately and excluded from binary F1.")


def _gate_in_force_banner():
    state = get_active_gate_state()
    if state["mode"] == "baseline":
        st.info("**Gate in force: OLD (baseline) — original 8-condition gate.**")
    else:
        st.warning(f"**Gate in force: REVISED “{state['version']}”** — adopted {state.get('adopted_at') or '—'}; "
                   f"{_gate_diff_text(state['enabled'])}. You can revert to the old gate on Tab 2.")
    return state


def _show_backtest_tab():
    st.subheader("Backtest · Revised gate vs Old (baseline) gate")
    flash = st.session_state.pop("tp_gate_flash", None)
    if flash:
        st.success(flash)
    state = _gate_in_force_banner()

    if st.session_state.pop("tp_auto_search_requested", False):
        new_draft = _run_auto_search_ui()
        if new_draft:
            _run_and_store_backtest(new_draft)
        st.session_state.pop("tp_bt_run_requested", None)
    draft = _load_draft_gate()
    if st.session_state.pop("tp_bt_run_requested", False):
        if not draft.get("enabled"):
            st.error("No revised gate has been saved in Tab 1 yet.")
        else:
            _run_and_store_backtest(draft)

    report, sig = _load_backtest_report()
    if report is None:
        st.info("No backtest has been run yet. In Tab 1, press **Auto-discover best gate (AI)** — or pick conditions "
                "yourself and press **Save revised gate & run backtest** — and the old and revised gates are compared here.")
        return

    if draft.get("enabled") and any(bool(draft["enabled"].get(k, k in GATE_KEYS)) != bool(report["revised_gate"]["enabled"].get(k, k in GATE_KEYS)) for k in ALL_KEYS):
        st.warning("The saved revised gate in Tab 1 has changed since this backtest. Re-run to test the latest version.")

    rg = report["revised_gate"]
    rg_en = {k: bool(rg["enabled"].get(k, k in GATE_KEYS)) for k in ALL_KEYS}
    oos = report.get("oos_start")
    st.caption(f"Run {report['run_at'][:19].replace('T', ' ')} · {report['symbols_tested']} symbols · "
               f"data {report['data_from']} → {report['data_to']} · revised gate “{rg['version']}” "
               f"({rg.get('origin', 'manual')}; {_gate_diff_text(rg_en)}) · outcome rule: next four daily candles, "
               "≥3 directional = success, 2 = partial, 0–1 = fail.")

    v = report["verdict"]
    banner = {"success": st.success, "error": st.error, "warning": st.warning}.get(v.get("level"), st.info)
    banner(f"### {v['headline']}")
    for line in v.get("details", []):
        st.write("• " + line)

    if rg.get("origin") == "auto-search":
        _show_search_report()

    basis = report.get("stats_oos") or report["stats"]
    st.markdown("#### Statistics" + (f" — unseen period from {oos}" if oos else " — full five years"))
    old, rev = basis["old"], basis["revised"]
    st.dataframe(_stats_table(old["all"], rev["all"]), use_container_width=True, hide_index=True)
    with st.expander("Split by BUY and SELL signals"):
        for side in ("BUY", "SELL"):
            st.markdown(f"**{side} signals**")
            st.dataframe(_stats_table(old[side], rev[side]), use_container_width=True, hide_index=True)
    if report.get("stats_oos"):
        with st.expander("Full five years (includes the period the AI trained on — flattering, not a fair test)"):
            st.dataframe(_stats_table(report["stats"]["old"]["all"], report["stats"]["revised"]["all"]),
                         use_container_width=True, hide_index=True)

    st.markdown("#### Signal-by-signal outcomes")
    old_sig = sig[sig["gate"] == "old"]; rev_sig = sig[sig["gate"] == "revised"]
    allr = sig["ret_pct"].dropna()
    ylim = (float(np.percentile(allr, 1)) - 1, float(np.percentile(allr, 99)) + 1) if len(allr) else (-10, 10)
    tag = "unseen-period success" if oos else "success"
    c1, c2 = st.columns(2)
    with c1:
        o = old["all"]
        st.pyplot(_make_gate_chart(old_sig, f"OLD gate (baseline) · {tag} {o['success_rate']:.1%} of {o['signals']}"
                                   if o["signals"] else "OLD gate (baseline) · no signals", ylim, oos), use_container_width=True)
    with c2:
        r = rev["all"]
        st.pyplot(_make_gate_chart(rev_sig, f"REVISED gate · {tag} {r['success_rate']:.1%} of {r['signals']}"
                                   if r["signals"] else "REVISED gate · no signals", ylim, oos), use_container_width=True)
    st.caption("Green = success · amber = partial · red ✕ = fail. Both charts share the same vertical scale "
               "(extreme returns beyond the 1st–99th percentile are clipped from view, not from the statistics)."
               + (" The dashed line marks where unseen data begins." if oos else ""))

    st.markdown("#### Decision")
    in_revised = state["mode"] == "revised"
    recommend_adopt = v.get("action") == "adopt"
    b1, b2 = st.columns(2)
    with b1:
        if st.button("✅ Adopt revised gate for the daily scanner", type="primary" if recommend_adopt else "secondary",
                     disabled=in_revised and state["enabled"] == rg_en, key="adopt_gate"):
            _set_active_gate("revised", rg_en, rg["version"], note=f"backtest {report['run_at']}: {v['headline']}")
            st.session_state.tp_gate_flash = f"Revised gate “{rg['version']}” is now in force. Today's cached scan was cleared; run a fresh scan in Tab 3."
            st.rerun()
    with b2:
        if st.button("↩ Revert to old (baseline) gate", type="secondary" if recommend_adopt else "primary",
                     disabled=state["mode"] == "baseline", key="revert_gate"):
            _set_active_gate("baseline", note="manual revert from Tab 2")
            st.session_state.tp_gate_flash = "Reverted to the old (baseline) 8-condition gate. Today's cached scan was cleared; run a fresh scan in Tab 3."
            st.rerun()
    if recommend_adopt:
        st.caption("Backtest recommends adopting the revised gate.")
    else:
        st.caption("Backtest recommends staying on the old gate. You can still adopt the revised gate manually.")
    if st.button("🔁 Re-run backtest on the saved revised gate", key="rerun_bt", disabled=not draft.get("enabled")):
        st.session_state.tp_bt_run_requested = True
        st.rerun()

    with st.expander("Live model F1 — four-candle matured outcomes"):
        _show_live_f1_section()
    audit = _read_json(GATE_AUDIT_PATH, [])
    if audit:
        with st.expander(f"Gate change history ({len(audit)})"):
            st.dataframe(pd.DataFrame([{"When": a["at"][:19].replace("T", " "), "Action": a["action"],
                                        "Version": a["version"], "Note": a.get("note", "")} for a in audit][::-1]),
                         use_container_width=True, hide_index=True)


def _show_gate_tuning(usable_count, excluded_symbols, pending_count):
    st.markdown("---")
    st.subheader("Gate review & tuning")
    _gate_in_force_banner()

    with st.expander("Old (baseline) gate — the eight conditions", expanded=False):
        for i, (key, grp, b, s) in enumerate([f for f in FEATURE_CATALOG if f[0] in GATE_KEYS], 1):
            st.write(f"{i}. BUY: {b}  \n    SELL: {s}")
        st.caption("The baseline is built into the app and can never be edited or deleted. "
                   "A revised gate only replaces it if you press Adopt on Tab 2, and you can revert at any time.")

    if usable_count < HIST_MIN_USABLE_FOR_GATE:
        st.warning(f"Only {usable_count} symbols have usable history; at least {HIST_MIN_USABLE_FOR_GATE} are needed "
                   "before gate tuning unlocks. Use the download button above.")
        return

    st.success(f"Gate tuning unlocked — {usable_count} symbols with usable history"
               + (f"; {len(excluded_symbols)} excluded." if excluded_symbols else "."))
    if pending_count:
        st.caption(f"{pending_count} symbols are still pending and will be left out. "
                   "Finish the download first if you want them included.")

    st.markdown("##### Let the AI find the best gate")
    st.caption("The AI tests about 6,000 gates built from your 8 original conditions plus SMC (structure, break of structure, "
               "change of character, fair-value gaps, order blocks, liquidity sweeps, premium/discount) and trend/momentum "
               "features. It learns on the older 70% of the five years, then checks its best candidates on the newest 30% "
               "that it never saw, and compares the winner with the old gate in Tab 2. Takes under a minute.")
    if st.button("🔍 Auto-discover best gate (AI) & run backtest →", type="primary", key="auto_search_btn"):
        st.session_state.tp_auto_search_requested = True
        st.session_state.tp_goto_tab2 = True
        st.rerun()

    st.markdown("##### Or choose the conditions yourself")
    draft = _load_draft_gate()
    saved_enabled = draft.get("enabled", {})
    st.caption("Tick the conditions the revised gate must satisfy. BUY and SELL use mirrored conditions, so one tick "
               "controls both. The old gate is the original eight.")
    with st.form("gate_form"):
        version = st.text_input("Revised gate name", value=draft.get("version", "revised-1"))
        enabled = {}
        last_group = None
        for key, grp, b, s in FEATURE_CATALOG:
            if grp != last_group:
                st.markdown(f"**{grp}**")
                last_group = grp
            enabled[key] = st.checkbox(f"{b}   |   {s}", value=bool(saved_enabled.get(key, key in GATE_KEYS)), key=f"gate_{key}")
        submitted = st.form_submit_button("Save revised gate & run backtest →")

    if submitted:
        if not any(enabled.values()):
            st.error("At least one condition must stay enabled.")
        else:
            payload = {"version": version.strip() or "revised-1", "enabled": enabled, "origin": "manual",
                       "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                       "usable_symbols": usable_count, "excluded_symbols": sorted(excluded_symbols)}
            try:
                DRAFT_GATE_PATH.write_text(json.dumps(payload, indent=2))
                st.session_state.tp_bt_run_requested = True
                st.session_state.tp_goto_tab2 = True
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save the revised gate: {exc}")

    if draft:
        st.caption(f"Saved revised gate: “{draft.get('version', 'unnamed')}” ({draft.get('origin', 'manual')}) · saved "
                   f"{(draft.get('saved_at') or 'date not recorded')[:19].replace('T', ' ')}")
        if st.button("Discard saved revised gate"):
            try:
                DRAFT_GATE_PATH.unlink()
            except Exception:
                pass
            st.rerun()


def _show_initial_scanner_tab():
    st.subheader("Five-year historical data")
    if st.session_state.get("tp_bt_run_requested") or st.session_state.get("tp_auto_search_requested"):
        st.info("▶ Started — the work is running in **Tab 2 · Backtesting Performance**. "
                "If the page did not switch automatically, click that tab.")
    meta, rows = _historical_cache_summary()
    total = len(TICKER_LIST)
    full    = [r for r in rows if r["state"] == "ok"]
    short   = [r for r in rows if r["state"] == "short"]
    skipped = [r for r in rows if r["state"] == "skipped"]
    pending = [r for r in rows if r["state"] == "pending"]
    usable  = full + short

    a, b, c, d, e = st.columns(5)
    a.metric("Usable files", f"{len(usable)} / {total}")
    b.metric("Pending (never tried)", len(pending))
    c.metric("Skipped (can't be used)", len(skipped))
    d.metric("Last download", (meta.get("last_download") or "Not downloaded")[:19].replace("T", " "))
    e.metric("History period", meta.get("period", "5y"))

    st.caption(f"Full history = {HIST_MIN_ROWS_FULL}+ daily candles ({len(full)} symbols). "
               f"Shorter histories of {HIST_MIN_ROWS_USABLE}+ candles are kept and flagged ({len(short)} symbols). "
               "Symbols that cannot be used are recorded as skipped and are NOT re-downloaded automatically. "
               "Files are stored in historical_5y/.")

    last = st.session_state.get("tp_dl_result")
    if last:
        msg = (f"Last run: downloaded {last['downloaded']} full, {last['short']} short-history, "
               f"skipped {len(last['skipped'])}.")
        (st.success if not last["skipped"] else st.info)(msg)

    progress = st.progress(0.0)
    status = st.empty()

    def run_download(symbols):
        def update(frac, symbol):
            progress.progress(frac)
            status.caption(f"Processing {symbol} · {int(frac * 100)}%")
        with st.spinner("Downloading five-year daily OHLCV history…"):
            res = _download_five_year_history(symbols, update)
        st.session_state.tp_dl_result = {"downloaded": len(res["downloaded"]), "short": len(res["short"]),
                                         "skipped": res["skipped"]}
        st.rerun()

    b1, b2 = st.columns(2)
    with b1:
        if st.button(f"Download pending symbols ({len(pending)})", type="primary", disabled=len(pending) == 0):
            run_download([r["symbol"] for r in pending])
    with b2:
        if st.button(f"Retry skipped symbols ({len(skipped)})", disabled=len(skipped) == 0,
                     help="Skipped symbols are normally left alone for 24 hours. Use this to force another attempt."):
            run_download([r["symbol"] for r in skipped])

    if pending:
        st.info(f"{len(pending)} symbols have not been tried yet. You do not need to wait for them — "
                "gate tuning below is already available.")

    if skipped or short:
        with st.expander(f"Symbols excluded or flagged ({len(skipped)} skipped, {len(short)} short-history)"):
            if skipped:
                st.markdown("**Skipped — excluded from calibration and backtest**")
                st.dataframe(pd.DataFrame([{"Symbol": r["symbol"], "Rows": r["rows"], "Last candle": r["last_date"],
                                            "Reason": r["reason"]} for r in skipped]),
                             use_container_width=True, hide_index=True)
            if short:
                st.markdown("**Short history — usable, but fewer than 200 candles**")
                st.dataframe(pd.DataFrame([{"Symbol": r["symbol"], "Rows": r["rows"], "Last candle": r["last_date"]}
                                           for r in short]),
                             use_container_width=True, hide_index=True)

    if usable:
        dates = [v for v in meta.get("symbols", {}).values() if v.get("first_date") and v.get("last_date")]
        if dates:
            st.caption(f"Cached data coverage: {min(x['first_date'] for x in dates)} to {max(x['last_date'] for x in dates)}")

    _show_gate_tuning(len(usable), [r["symbol"] for r in skipped], len(pending))


def main():
    st.set_page_config(page_title="TP Scanner 6 · NSE Precision AI", page_icon="📈", layout="wide", initial_sidebar_state="expanded")
    st.markdown("""<style>
    .block-container{padding-top:1.5rem;padding-bottom:2rem;max-width:1600px}
    [data-testid="stMetric"]{background:linear-gradient(135deg,#111827,#172235);padding:14px 16px;border:1px solid #29384d;border-radius:12px}
    [data-testid="stMetricLabel"]{color:#9ca3af}
    div[data-testid="stTabs"] button{font-weight:650}
    </style>""", unsafe_allow_html=True)
    st.title("TP Scanner 6")
    st.caption("NSE Precision AI · Five-year historical learning · SMC-aware gate · F1-weighted daily candidates")

    if "tp_scan_results" not in st.session_state: st.session_state.tp_scan_results = None
    if "tp_scan_logs" not in st.session_state: st.session_state.tp_scan_logs = []
    if "tp_scanner" not in st.session_state:
        st.session_state.tp_scanner = StreamlitScanner()
    scanner = st.session_state.tp_scanner

    tab_initial, tab_backtest, tab_daily = st.tabs([
        "1 · Historical Setup & Gate", "2 · Backtesting Performance", "3 · Daily Candidate Scanner"
    ])

    # Tab 1's "Save revised gate & run backtest" button asks for Tab 2 to open.
    # Streamlit cannot switch tabs from Python, so a tiny script clicks Tab 2.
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
        _show_backtest_tab()

    with tab_daily:
        with st.sidebar:
            st.markdown("### Daily scanner controls")
            st.caption(f"Universe: {len(TICKER_LIST)} NSE stocks")
            _gs = get_active_gate_state()
            st.caption(f"Gate in force: {'OLD (baseline)' if _gs['mode']=='baseline' else 'REVISED · '+str(_gs['version'])}")
            st.caption("Daily OHLCV · live refresh; historical calibration stored separately")
            st.markdown("**Runtime & data**")
            st.caption("Market data: Yahoo Finance (yfinance)")
            st.caption("F&O: NSE end-of-day bhavcopy, on demand")
            st.caption("AI: KNN + Adaptive RF + Neural Network")
            st.caption("Five-year history: historical_5y/")
            st.caption("Daily scan cache: scan_cache/")

        run = st.button("▶ RUN DAILY SCAN", type="primary", use_container_width=False)
        progress_slot = st.empty(); status_slot = st.empty(); log_slot = st.empty()
        if run:
            cached = scanner._load_cache()
            session = scanner._generate_market_session_id()
            if cached and cached.get("session_id") == session:
                scanner.buys = sorted(cached.get("buys", []), key=lambda d: d.get("tot", 0), reverse=True)
                scanner.sells = sorted(cached.get("sells", []), key=lambda d: d.get("tot", 0), reverse=True)
                st.session_state.tp_scan_results = {"buys": scanner.buys, "sells": scanner.sells, "cached": True}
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
                    st.session_state.tp_scan_results = {"buys": scanner.buys, "sells": scanner.sells, "cached": False}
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
            buys, sells = result["buys"], result["sells"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Bullish candidates", len(buys))
            c2.metric("Bearish candidates", len(sells))
            c3.metric("Scan source", "Session cache" if result.get("cached") else "Fresh scan")
            side_buy, side_sell, side_chart = st.tabs(["Bullish picks", "Bearish picks", "Chart & F&O"])
            with side_buy:
                _render_results_table(buys)
            with side_sell:
                _render_results_table(sells)
            with side_chart:
                candidates = [("Bullish", x["t"]) for x in buys] + [("Bearish", x["t"]) for x in sells]
                if candidates:
                    selected = st.selectbox("Select a candidate", candidates, format_func=lambda x: f"{x[0]} · {x[1]}")
                    if st.button("Load chart & F&O snapshot", key="load_chart"):
                        with st.spinner(f"Loading {selected[1]} chart and NSE F&O snapshot…"):
                            scanner.draw_expert_chart(selected[1], selected[0] == "Bullish")
                        st.session_state.tp_chart_ticker = selected[1]
                        st.session_state.tp_chart_fig = scanner.fig
                        st.session_state.tp_fno_data = scanner.fno_data
                        st.session_state.tp_scan_logs = scanner.logs[-100:]
                    if st.session_state.get("tp_chart_ticker"):
                        st.markdown(f"**{scanner.chart_title_var.value}**")
                        st.pyplot(st.session_state.get("tp_chart_fig", scanner.fig), use_container_width=True)
                        _show_fno(st.session_state.get("tp_fno_data", {"status": "idle"}))
                else:
                    st.info("Run a daily scan to populate chart candidates.")
        else:
            st.info("Run the daily scan to generate candidates.")
        with st.expander("AI model performance", expanded=False):
            _show_model_stats(scanner)
        with st.expander("Activity log", expanded=False):
            logs = st.session_state.get("tp_scan_logs", [])
            st.code("\n".join(logs[-100:]) if logs else "No activity log available yet.")

if __name__ == "__main__":
    main()
