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
#   "base" — the original 18 price-momentum features
#   "smc"  — those 18 PLUS smart-money-concept and pre-breakout pattern features
# Each has its own folder (models, KNN reference set, feature scaler, stats).
# scorer_config.json says which one the daily scan uses. It is read from disk on
# every call, so a switch takes effect immediately and never goes stale.
FEATURE_SETS = {"smc": "SMC + pattern scorer", "base": "Base momentum scorer"}
SCORER_CONFIG_PATH = MODEL_DIR / "scorer_config.json"


def _active_feature_set():
    fs = _read_json(SCORER_CONFIG_PATH, {}).get("feature_set", "smc")
    return fs if fs in FEATURE_SETS else "smc"


def _sp(fs=None):
    """Paths for one scorer (defaults to the one in force)."""
    fs = fs or _active_feature_set()
    d = MODEL_DIR / fs
    d.mkdir(exist_ok=True)
    return {"fs": fs, "dir": d, "buffer": d / "feature_buffer.json", "rf": d / "pattern_rf.joblib",
            "nn": d / "pattern_nn.joblib", "stats": d / "model_stats.json", "scaler": d / "feature_scaler.json",
            "archive": SIGNAL_HISTORY_DIR / f"live_stats_archive_{fs}.json"}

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
                "scorer": _active_feature_set(),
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
                if outcome in ("success", "failure") and rec.get("scorer") == _active_feature_set():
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

                # Learn from the real outcome (success = 1, partial/failure = 0).
                if rec.get("features") and rec.get("scorer") == _active_feature_set():
                    self._append_feedback(rec["features"], 1 if outcome == "success" else 0, is_buy=is_buy)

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
            if _sp()["buffer"].exists():
                with open(_sp()["buffer"], "r") as f:
                    return json.load(f)
            return []
        except:
            return []

    def _save_feature_buffer(self, buf):
        try:
            with open(_sp()["buffer"], "w") as f:
                json.dump(buf, f)
        except:
            pass

    def _empty_stat_block(self):
        return {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "last_f1": None, "trend": None}

    def _load_model_stats(self):
        default = {"live": {k: self._empty_stat_block() for k in ("knn", "rf", "nn")},
                   "history": {k: self._empty_stat_block() for k in ("knn", "rf", "nn")}}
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

    def _append_feedback(self, features, label, is_buy=True):
        """The learning hook, called once per resolved real signal. The label is 1 when
        the signal was a SUCCESS (3+ of the next 4 candles in its direction), else 0 —
        the same definition the app grades itself on. The shared dataset grows and the
        online NN and ARF are updated immediately."""
        try:
            z = self._model_input(features, is_buy)
            if z is None:
                return                      # feature layout differs from this scorer's — don't mix
            buf = self._load_feature_buffer() + [{"features": features, "side": 1 if is_buy else -1, "label": int(label)}]
            if len(buf) > BUFFER_CAP:
                buf = buf[-BUFFER_CAP:]
            self._save_feature_buffer(buf)
            self._update_nn_model(z, label, buf)
            self._update_rf_model(z, label)
        except:
            pass

    def _feat_to_dict(self, z):
        """River models take dict-of-features rather than array rows."""
        return {f"f{i}": float(v) for i, v in enumerate(z)}

    def _update_rf_model(self, z, label):
        """Adaptive Random Forest (river) — true one-sample-at-a-time online learning;
        its drift detectors replace trees that stop matching current market behaviour."""
        try:
            rf = self._get_rf_model()
            if rf is None:
                rf = river_forest.ARFClassifier(n_models=10, seed=42)
            rf.learn_one(self._feat_to_dict(z), int(label))
            joblib.dump(rf, _sp()["rf"])
            self._rf_model = rf
            self._rf_key = (str(_sp()["rf"]), _sp()["rf"].stat().st_mtime)
        except:
            pass

    def _update_nn_model(self, z, label, buf):
        """Neural net — one-sample-at-a-time online learning (partial_fit)."""
        try:
            path = _sp()["nn"]
            if path.exists():
                nn = joblib.load(path)
                nn.partial_fit(np.array([z]), np.array([int(label)]))
            else:
                labels = [r["label"] for r in buf]
                if len(set(labels)) < 2:
                    return
                Z, y = [], []
                for r in buf:
                    zz = self._model_input(r["features"], r.get("side", 1) == 1)
                    if zz is not None:
                        Z.append(zz); y.append(r["label"])
                if len(set(y)) < 2:
                    return
                nn = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1, warm_start=True, random_state=42)
                nn.partial_fit(np.array(Z), np.array(y), classes=[0, 1])
            joblib.dump(nn, path)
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
        """One feature snapshot of a stock's current state, shared by KNN, RF and NN.
        'base' scorer: 18 price-momentum features. 'smc' scorer: those 18 plus smart-money
        concept features (structure, break of structure, change of character, fair-value gaps,
        order blocks, liquidity sweeps, premium/discount) and pre-breakout pattern features
        (volatility squeeze, narrow range, volume dry-up, base tightness, converging highs and
        lows, distance to resistance / support)."""
        try:
            base = _base_feature_vector(df)
            if base is None:
                return None
            if _active_feature_set() == "base":
                return base
            extra = _extra_feature_row(df)
            return None if extra is None else base + extra
        except:
            return None

    # ── scoring helpers shared by all three models ────────────────────────────
    def _scaler(self):
        """Fixed robust scaler (median / IQR) learned from the 5-year training set, plus the
        training base success rate. Cached by file mtime."""
        try:
            p = _sp()["scaler"]
            if not p.exists():
                return None
            key = (str(p), p.stat().st_mtime)
            if getattr(self, "_scaler_key", None) != key:
                d = json.loads(p.read_text())
                d["center"] = np.array(d["center"], float); d["scale"] = np.array(d["scale"], float)
                self._scaler_data, self._scaler_key = d, key
            return self._scaler_data
        except:
            return None

    def _model_input(self, feat, is_buy):
        """Scaled feature vector + direction flag, or None if this scorer isn't trained or the
        feature layout doesn't match it. Models predict P(success | features, direction)."""
        sc = self._scaler()
        if sc is None or feat is None or len(feat) != len(sc["center"]):
            return None
        x = np.clip((np.array(feat, float) - sc["center"]) / sc["scale"], -5.0, 5.0)
        return np.append(x, 3.0 if is_buy else -3.0)

    def _to_score(self, p):
        """Turns a success probability into a 0–100 score where 50 = an average gate candidate
        (the training base rate is about 31%, so raw probabilities would never reach 50) and
        above 50 = better than average."""
        sc = self._scaler()
        p = min(max(float(p), 0.02), 0.98)
        b = sc.get("base_rate") if sc else None
        if b and 0.0 < b < 1.0:
            odds = (p / (1 - p)) / (b / (1 - b))
            p = odds / (1 + odds)
        return p * 100.0

    def _get_knn_index(self):
        """(Z, Y, fitted NearestNeighbors) over the reference set. Cached by file mtime."""
        try:
            bp = _sp()["buffer"]
            key = (str(bp), bp.stat().st_mtime if bp.exists() else None, getattr(self, "_scaler_key", None))
            sc_key = self._scaler() and getattr(self, "_scaler_key", None)
            key = (str(bp), bp.stat().st_mtime if bp.exists() else None, sc_key)
            if key != getattr(self, "_knn_key", None) or self._knn_model is None:
                self._knn_key = key
                buf = self._load_feature_buffer()
                Z, Y = [], []
                for r in buf:
                    z = self._model_input(r["features"], r.get("side", 1) == 1)
                    if z is not None:
                        Z.append(z); Y.append(r["label"])
                if len(Z) < MIN_SAMPLES_TO_LEARN:
                    self._knn_X = self._knn_Y = self._knn_model = None
                else:
                    Z = np.array(Z); Y = np.array(Y)
                    self._knn_X, self._knn_Y = Z, Y
                    self._knn_model = NearestNeighbors(n_neighbors=min(25, len(Z)), metric="euclidean").fit(Z)
            return self._knn_X, self._knn_Y, self._knn_model
        except:
            return None, None, None

    def get_knn(self, feat, is_buy=True):
        """KNN — no model of its own: the reference set IS the pool of past candidates and what
        really happened to them. Score = similarity-weighted success rate of the nearest ones."""
        try:
            z = self._model_input(feat, is_buy)
            if z is None:
                return 50.0
            X, Y, knn = self._get_knn_index()
            if knn is None:
                return 50.0
            dist, idx = knn.kneighbors(z.reshape(1, -1))
            dist = dist.flatten(); idxs = idx.flatten()
            w = 1.0 / (dist + 1e-6)
            return self._to_score(float(np.sum(Y[idxs] * w) / (np.sum(w) + 1e-9)))
        except:
            return 50.0

    def _get_rf_model(self):
        try:
            p = _sp()["rf"]
            if not p.exists():
                self._rf_key = None; self._rf_model = None
                return None
            key = (str(p), p.stat().st_mtime)
            if key != getattr(self, "_rf_key", None) or self._rf_model is None:
                self._rf_model = joblib.load(p)
                self._rf_key = key
            return self._rf_model
        except:
            return None

    def get_pattern_rf(self, feat, is_buy):
        """Adaptive Random Forest — trained offline on the 5-year history, then online on every
        resolved real signal. Returns neutral (50) until trained."""
        try:
            z = self._model_input(feat, is_buy)
            rf = self._get_rf_model()
            if z is None or rf is None:
                return 50.0
            proba = rf.predict_proba_one(self._feat_to_dict(z))
            return self._to_score(float(proba.get(1, 0.0)))
        except:
            return 50.0

    def _get_nn_model(self):
        try:
            p = _sp()["nn"]
            if not p.exists():
                self._nn_key = None; self._nn_model = None
                return None
            key = (str(p), p.stat().st_mtime)
            if key != getattr(self, "_nn_key", None) or self._nn_model is None:
                self._nn_model = joblib.load(p)
                self._nn_key = key
            return self._nn_model
        except:
            return None

    def get_pattern_nn(self, feat, is_buy):
        try:
            z = self._model_input(feat, is_buy)
            nn = self._get_nn_model()
            if z is None or nn is None:
                return 50.0
            return self._to_score(float(nn.predict_proba(z.reshape(1, -1))[0][1]))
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
        if not _sp()["scaler"].exists():
            self.log(f"AI scorer '{_active_feature_set()}' is not trained yet — scores stay neutral (50). Train it in Tab 1.")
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
                    feat = self.extract_feature_vector(df)
                    k = self.get_knn(feat, True)
                    rf, nn = self.get_pattern_rf(feat, True), self.get_pattern_nn(feat, True)
                    score = k * sw['k'] + rf * sw['rf'] + nn * sw['nn']
                    row = {'t': t, 'tot': score, 'k': k, 'rf': rf, 'nn': nn}
                    f_buys.append(row)
                    self.root.after(0, lambda val=row: self._inject(val, True))
                    self._log_signal(t, "buy", df['Close'].iloc[-1], k, rf, nn, score, feat)

                if sell:
                    feat = self.extract_feature_vector(df)
                    k = self.get_knn(feat, False)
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
            p = _sp(fs)
            for f in (p["rf"], p["nn"], p["buffer"], p["stats"], p["scaler"]):
                try:
                    if f.exists(): f.unlink()
                except Exception:
                    pass
        _write_env_fingerprint()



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


def _render_results_table(rows, buy=True):
    accent = ACCENT_BUY if buy else ACCENT_SEL
    title = "BULLISH PICKS" if buy else "BEARISH PICKS"
    top_bg, top_fg = ("#0d2116", ACCENT_BUY) if buy else ("#200d0d", ACCENT_SEL)
    st.markdown(f'<div class="tp-sec"><i style="background:{accent}"></i><b>{title}</b><span>{len(rows)}</span></div>',
                unsafe_allow_html=True)
    if not rows:
        st.markdown('<div class="tp-list"><div class="tp-empty">No candidates in this section for the current scan.</div></div>',
                    unsafe_allow_html=True)
        return
    out = ['<div class="tp-list"><div class="tp-row tp-h"><span>TICKER</span><span>SCORE</span><span>KNN</span><span>RF</span><span>NN</span></div>']
    for i, x in enumerate(sorted(rows, key=lambda d: d.get("tot", 0), reverse=True)):
        if i == 0:   style = f"background:{top_bg};color:{top_fg}"
        elif i < 3:  style = "background:#1a1f2e"
        else:        style = ""
        out.append(f'<div class="tp-row" style="{style}"><span>{_esc(x["t"])}</span><span>{x.get("tot",0):.1f}</span>'
                   f'<span>{x.get("k",0):.0f}</span><span>{x.get("rf",0):.0f}</span><span>{x.get("nn",0):.0f}</span></div>')
    out.append("</div>")
    st.markdown("".join(out), unsafe_allow_html=True)


def _model_stats_html(stats, sections):
    out = ['<div class="tp-panel">']
    for si, (section, title, accent, default) in enumerate(sections):
        if si:
            out.append('<div class="tp-mdiv"></div>')
        out.append(f'<div class="tp-sec" style="border:none;margin:0"><i style="background:{accent}"></i><b>{title}</b></div>')
        for key, name in (("knn", "KNN"), ("rf", "RF"), ("nn", "NN")):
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


def _base_feature_vector(df):
    """The original 18 price-momentum features (momentum, volume, volatility, trend quality, RSI,
    candle range, gap, MA position, close position in range) for the LAST row of df."""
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


BASE_FEATURE_COUNT = 18

# ══════════════════════════════════════════════════════════════════════════════
#  SMC + PRE-BREAKOUT PATTERN FEATURES (numeric, direction-neutral, no look-ahead)
# ══════════════════════════════════════════════════════════════════════════════
# Swing points are only "known" SWING_N bars after they form, so nothing peeks ahead.
# Features are signed / continuous so the models can learn what matters; the direction
# of the trade is supplied separately as a BUY / SELL flag.
SWING_N = 3

EXTRA_FEATURE_NAMES = [
    "smc_struct", "smc_dist_sh", "smc_dist_sl", "smc_bos", "smc_choch", "smc_fvg_up", "smc_fvg_dn",
    "smc_ob_up", "smc_ob_dn", "smc_sweep", "smc_pd",
    "pat_atr_ratio", "pat_bbw_pct", "pat_nr", "pat_vol_dry", "pat_base_tight", "pat_hi_slope",
    "pat_lo_slope", "pat_converge", "pat_dist_res", "pat_dist_sup", "pat_close_loc5", "pat_close_tight"]

BASE_FEATURE_NAMES = ["return 5d", "return 10d", "return 20d", "volume vs 5d avg", "volume vs 20d avg", "ATR %",
                      "stretch from EMA20 (ATR)", "trend R²", "trend slope", "efficiency ratio", "efficiency change",
                      "RSI 14", "day range %", "gap %", "price vs EMA50", "price vs EMA100", "EMA50 vs EMA200",
                      "close position in range"]
EXTRA_FEATURE_LABELS = {
    "smc_struct": "SMC market structure (+1 HH/HL, −1 LH/LL)", "smc_dist_sh": "distance below last swing high (ATR)",
    "smc_dist_sl": "distance above last swing low (ATR)", "smc_bos": "SMC break of structure (10d)",
    "smc_choch": "SMC change of character (10d)", "smc_fvg_up": "unfilled bullish fair-value gap",
    "smc_fvg_dn": "unfilled bearish fair-value gap", "smc_ob_up": "bullish order block held",
    "smc_ob_dn": "bearish order block held", "smc_sweep": "liquidity sweep (3d)",
    "smc_pd": "premium/discount (position in 50d range)",
    "pat_atr_ratio": "volatility squeeze (ATR14 / ATR50)", "pat_bbw_pct": "Bollinger width percentile (100d)",
    "pat_nr": "narrow-range rank (7d)", "pat_vol_dry": "volume dry-up (10d / 50d avg)",
    "pat_base_tight": "15-day base tightness", "pat_hi_slope": "highs slope (15d)", "pat_lo_slope": "lows slope (15d)",
    "pat_converge": "highs/lows convergence (triangle)", "pat_dist_res": "distance to 20d resistance (ATR)",
    "pat_dist_sup": "distance to 20d support (ATR)", "pat_close_loc5": "avg close location in range (5d)",
    "pat_close_tight": "close clustering (5d)"}
ALL_FEATURE_NAMES = BASE_FEATURE_NAMES + [EXTRA_FEATURE_LABELS[k] for k in EXTRA_FEATURE_NAMES]


def _n_active_features():
    return BASE_FEATURE_COUNT if _active_feature_set() == "base" else BASE_FEATURE_COUNT + len(EXTRA_FEATURE_NAMES)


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


def _extra_feature_row(df):
    """The EXTRA features for the last bar of df, or None if any is unavailable."""
    M = _smc_pattern_matrix(df)
    row = [float(M[k][-1]) for k in EXTRA_FEATURE_NAMES]
    return row if all(np.isfinite(row)) else None


# ══════════════════════════════════════════════════════════════════════════════
#  AI SCORER — TRAINING ON THE STORED 5-YEAR HISTORY + BACKTEST ON UNSEEN DATA
# ══════════════════════════════════════════════════════════════════════════════
# The scanner gate is NOT touched. Every day on which the ORIGINAL 8-condition gate
# fired (BUY or SELL) in the stored five years becomes one training example:
#   features at that close  →  did it succeed? (3+ of the next 4 candles in its direction)
# The oldest 70% of those days train a model; the newest 30% are never seen and are
# used to measure it. Both scorers (base 18 features, and base + SMC/pattern features)
# go through exactly the same procedure, so the comparison is fair. Finally each scorer
# is retrained on ALL the data and saved for the daily scan (the online learning from
# real resolved signals then continues from there).

AI_REPORT_PATH = HISTORICAL_DATA_DIR / "ai_scorer_report.json"
AI_SIGNALS_PATH = HISTORICAL_DATA_DIR / "ai_scorer_test_signals.csv"
AI_MIN_TRAIN, AI_MIN_TEST = 150, 90


def build_ai_panel(progress_cb=None):
    _, rows = _historical_cache_summary()
    symbols = [r["symbol"] for r in rows if r["state"] in ("ok", "short")]
    recs, X = [], []
    for n_done, sym in enumerate(symbols, 1):
        try:
            df = _load_hist_frame(sym)
            n = len(df)
            if n >= 300:
                buy_c, sell_c, valid = _gate_condition_arrays(df)
                valid = valid & (np.arange(n) >= GATE_WARMUP_ROWS)
                mb, ms = valid.copy(), valid.copy()
                for k in GATE_KEYS:
                    mb &= buy_c[k]; ms &= sell_c[k]
                idx = np.where(mb | ms)[0]
                idx = idx[idx + HOLD_TRADING_DAYS < n]
                if len(idx):
                    M = _smc_pattern_matrix(df)
                    op, cl = df["Open"].values, df["Close"].values
                    cs_up = np.concatenate([[0], np.cumsum((cl > op).astype(int))])
                    cs_dn = np.concatenate([[0], np.cumsum((cl < op).astype(int))])
                    for i in idx:
                        ex = [float(M[k][i]) for k in EXTRA_FEATURE_NAMES]
                        if not np.all(np.isfinite(ex)):
                            continue
                        base = _base_feature_vector(df.iloc[max(0, i - 249):i + 1])
                        if base is None:
                            continue
                        feat = base + ex
                        for side, flag, cs, sgn in (("BUY", mb[i], cs_up, 1.0), ("SELL", ms[i], cs_dn, -1.0)):
                            if not flag:
                                continue
                            cnt = int(cs[i + HOLD_TRADING_DAYS + 1] - cs[i + 1])
                            raw = cl[i + HOLD_TRADING_DAYS] / cl[i] - 1.0
                            recs.append((sym, df.index[i].date().isoformat(), side, sgn, cnt, round(float(sgn * raw * 100), 4)))
                            X.append(feat)
        except Exception:
            pass
        if progress_cb:
            progress_cb(n_done / max(len(symbols), 1), sym)
    if not recs:
        return None
    meta = pd.DataFrame(recs, columns=["symbol", "date", "side", "sgn", "candles", "ret_pct"])
    meta["success"] = (meta["candles"] >= 3).astype(int)
    meta["outcome"] = np.where(meta["candles"] >= 3, "success", np.where(meta["candles"] == 2, "partial", "failure"))
    X = np.array(X, dtype=float)
    order = np.argsort(meta["date"].values, kind="stable")
    return {"meta": meta.iloc[order].reset_index(drop=True), "X": X[order], "symbols": len(symbols)}


def _robust_scaler(X):
    center = np.median(X, axis=0)
    q75, q25 = np.percentile(X, [75, 25], axis=0)
    scale = (q75 - q25) / 1.349
    sd = X.std(axis=0)
    scale = np.where(scale > 1e-9, scale, np.where(sd > 1e-9, sd, 1.0))
    return center, scale


def _to_inputs(X, sgn, center, scale):
    return np.hstack([np.clip((X - center) / scale, -5, 5), (3.0 * sgn)[:, None]])


def _odds_to_score(p, base):
    p = np.clip(np.asarray(p, float), 0.02, 0.98)
    if base and 0 < base < 1:
        o = (p / (1 - p)) / (base / (1 - base))
        p = o / (1 + o)
    return p * 100.0


def _fit_scorer_models(X, sgn, y):
    center, scale = _robust_scaler(X)
    Z = _to_inputs(X, sgn, center, scale)
    base = float(np.mean(y))
    m = {"center": center, "scale": scale, "base": base, "Z": Z, "y": np.asarray(y, int), "nn": None, "rf": None}
    if len(set(y)) > 1:
        m["nn"] = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=500, random_state=42).fit(Z, y)
    rf = river_forest.ARFClassifier(n_models=10, seed=42)
    for z, yy in zip(Z, y):
        rf.learn_one({f"f{i}": float(v) for i, v in enumerate(z)}, int(yy))
    m["rf"] = rf
    m["knn"] = NearestNeighbors(n_neighbors=min(25, len(Z)), metric="euclidean").fit(Z)
    return m


def _score_with(models, X, sgn):
    Z = _to_inputs(X, sgn, models["center"], models["scale"])
    base = models["base"]
    dist, idx = models["knn"].kneighbors(Z)
    w = 1.0 / (dist + 1e-6)
    p_knn = (models["y"][idx] * w).sum(axis=1) / (w.sum(axis=1) + 1e-9)
    p_rf = np.array([models["rf"].predict_proba_one({f"f{i}": float(v) for i, v in enumerate(z)}).get(1, 0.0) for z in Z])
    p_nn = models["nn"].predict_proba(Z)[:, 1] if models["nn"] is not None else np.full(len(Z), base)
    return {"knn": _odds_to_score(p_knn, base), "rf": _odds_to_score(p_rf, base), "nn": _odds_to_score(p_nn, base)}


def _f1_block(pred, actual):
    pred = np.asarray(pred, bool); actual = np.asarray(actual, bool)
    tp = int((pred & actual).sum()); fp = int((pred & ~actual).sum())
    tn = int((~pred & ~actual).sum()); fn = int((~pred & actual).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "last_f1": f1, "trend": None}


def _persist_scorer(fs, models, X, sgn, y, oos_scores, y_te):
    """Saves one scorer where the daily scan expects it. Live-signal stats are kept."""
    p = _sp(fs)
    p["scaler"].write_text(json.dumps({
        "center": [float(v) for v in models["center"]], "scale": [float(v) for v in models["scale"]],
        "base_rate": models["base"], "n_samples": int(len(y)), "feature_set": fs, "feat_len": int(X.shape[1]),
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds")}))
    keep = slice(-BUFFER_CAP, None)
    p["buffer"].write_text(json.dumps([{"features": [float(v) for v in x], "side": int(s), "label": int(l)}
                                       for x, s, l in zip(X[keep], sgn[keep], y[keep])]))
    joblib.dump(models["rf"], p["rf"])
    if models["nn"] is not None:
        joblib.dump(models["nn"], p["nn"])
    elif p["nn"].exists():
        p["nn"].unlink()
    stats = _read_json(p["stats"], None)
    blank = lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "last_f1": None, "trend": None}
    if not stats or "live" not in stats:
        stats = {"live": _read_json(p["archive"], {k: blank() for k in ("knn", "rf", "nn")}),
                 "history": {k: blank() for k in ("knn", "rf", "nn")}}
    for k in ("knn", "rf", "nn"):
        stats["history"][k] = _f1_block(oos_scores[k] >= 50.0, y_te == 1)
    p["stats"].write_text(json.dumps(stats, indent=2))


def _one_sided_p(s1, n1, s2, n2):
    """P-value that group 1's success rate is higher than group 2's (independent groups)."""
    if n1 == 0 or n2 == 0:
        return 1.0
    pp = (s1 + s2) / (n1 + n2)
    se = float(np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2)))
    return 1.0 if se == 0 else float(1 - norm.cdf((s1 / n1 - s2 / n2) / se))


def _gate_stats(s):
    n = int(len(s))
    if n == 0:
        return {"signals": 0, "success": 0, "partial": 0, "failure": 0, "success_rate": None,
                "decisive_win_rate": None, "avg_ret": None, "median_ret": None, "avg_candles": None, "symbols": 0}
    succ = int((s["outcome"] == "success").sum()); part = int((s["outcome"] == "partial").sum())
    fail = int((s["outcome"] == "failure").sum())
    return {"signals": n, "success": succ, "partial": part, "failure": fail, "success_rate": succ / n,
            "decisive_win_rate": (succ / (succ + fail)) if (succ + fail) else None,
            "avg_ret": float(s["ret_pct"].mean()), "median_ret": float(s["ret_pct"].median()),
            "avg_candles": float(s["candles"].mean()), "symbols": int(s["symbol"].nunique())}


def _assign_tiers(df, col):
    tier = pd.Series("mid", index=df.index, dtype=object)
    for side in ("BUY", "SELL"):
        ix = df.index[df["side"] == side]
        if len(ix) >= 3:
            r = df.loc[ix, col].rank(method="first")
            tier.loc[ix] = pd.qcut(r, 3, labels=["bottom", "mid", "top"]).astype(str)
    return tier


def _scorer_verdict(groups, corr, oos_start):
    al = groups["unscored"]
    scope = f"All figures are from the unseen period (from {oos_start}), which neither scorer was trained on."
    if al["signals"] < AI_MIN_TEST:
        return {"winner": "none", "action": "keep_old", "level": "warning",
                "headline": "NOT ENOUGH UNSEEN SIGNALS TO JUDGE THE SCORERS.",
                "details": [scope, f"Only {al['signals']} gate signals fall in the unseen period (need ≥ {AI_MIN_TEST})."]}
    res = {}
    for fs in ("base", "smc"):
        top, bot = groups[f"{fs}_top"], groups[f"{fs}_bottom"]
        p = _one_sided_p(top["success"], top["signals"], bot["success"], bot["signals"])
        res[fs] = {"top": top, "bot": bot, "p": p, "lift": top["success_rate"] - al["success_rate"],
                   "ok": top["success_rate"] > al["success_rate"] and p < 0.10}
    d = [scope, f"Unscored gate signals: {al['success_rate']:.1%} success ({al['signals']} signals)."]
    for fs, nm in (("base", "Old scorer (base features)"), ("smc", "New scorer (SMC + pattern)")):
        r = res[fs]
        d.append(f"{nm}: top-third picks {r['top']['success_rate']:.1%} success vs bottom third "
                 f"{r['bot']['success_rate']:.1%} ({r['lift']*100:+.1f} pts vs unscored; top-vs-bottom p = {r['p']:.3f}; "
                 f"rank correlation {corr[fs]['rho']:+.3f}).")
    d.append("Top / middle / bottom thirds are formed separately for BUY and SELL lists, as the scanner ranks them.")
    b, s = res["base"], res["smc"]
    if s["ok"] and (not b["ok"] or s["top"]["success_rate"] > b["top"]["success_rate"]):
        return {"winner": "smc", "action": "adopt", "level": "success",
                "headline": "NEW SCORER (SMC + PATTERN) IS BETTER — recommended to adopt.", "details": d}
    if b["ok"]:
        return {"winner": "base", "action": "keep_old", "level": "error",
                "headline": "OLD SCORER (BASE FEATURES) IS BETTER — keep or revert to it.", "details": d}
    better = "smc" if s["top"]["success_rate"] > b["top"]["success_rate"] else "base"
    d.append(f"Numerically the {'new' if better == 'smc' else 'old'} scorer's top picks did better, but neither separates "
             "winners from losers by a statistically reliable margin.")
    return {"winner": "none", "action": "keep_old", "level": "warning",
            "headline": "NEITHER SCORER SHOWS A RELIABLE EDGE ON UNSEEN DATA — scores do not yet separate winners from losers.",
            "details": d}


def run_ai_training(progress_cb=None):
    """Full pipeline. Returns the report dict (also written to disk)."""
    panel = build_ai_panel(lambda f, s: progress_cb(0.30 * f, f"Building features · {s}") if progress_cb else None)
    if panel is None:
        raise RuntimeError("No gate signals found in the stored history — download the 5-year data first.")
    meta, X = panel["meta"], panel["X"]
    ud = sorted(meta["date"].unique())
    cutoff = ud[int(len(ud) * 0.70)]
    tr = (meta["date"] < cutoff).values; te = ~tr
    if tr.sum() < AI_MIN_TRAIN or te.sum() < AI_MIN_TEST:
        raise RuntimeError(f"Too few gate signals to train and test ({int(tr.sum())} train / {int(te.sum())} unseen). "
                           "More stocks or history are needed.")
    y = meta["success"].values; sgn = meta["sgn"].values
    test = meta[te].copy().reset_index(drop=True)
    model_f1, scores_te, feat_n = {}, {}, {"base": BASE_FEATURE_COUNT, "smc": BASE_FEATURE_COUNT + len(EXTRA_FEATURE_NAMES)}
    steps = [("base", "oos"), ("base", "prod"), ("smc", "oos"), ("smc", "prod")]
    for si, (fs, kind) in enumerate(steps):
        if progress_cb:
            progress_cb(0.30 + 0.70 * si / len(steps), f"Training {FEATURE_SETS[fs]} ({'held-out test' if kind == 'oos' else 'final model on all data'})")
        Xf = X[:, :feat_n[fs]]
        if kind == "oos":
            m = _fit_scorer_models(Xf[tr], sgn[tr], y[tr])
            sc = _score_with(m, Xf[te], sgn[te])
            scores_te[fs] = sc
            model_f1[fs] = {k: _f1_block(sc[k] >= 50.0, y[te] == 1) for k in ("knn", "rf", "nn")}
        else:
            m = _fit_scorer_models(Xf, sgn, y)
            _persist_scorer(fs, m, Xf, sgn, y, scores_te[fs], y[te])
    _write_env_fingerprint()
    for fs in ("base", "smc"):
        test[f"score_{fs}"] = (scores_te[fs]["knn"] + scores_te[fs]["rf"] + scores_te[fs]["nn"]) / 3.0
        for k in ("knn", "rf", "nn"):
            test[f"{fs}_{k}"] = scores_te[fs][k]
        test[f"tier_{fs}"] = _assign_tiers(test, f"score_{fs}")
    groups = {"unscored": _gate_stats(test)}
    corr = {}
    for fs in ("base", "smc"):
        for t in ("top", "mid", "bottom"):
            groups[f"{fs}_{t}"] = _gate_stats(test[test[f"tier_{fs}"] == t])
        rho, p = spearmanr(test[f"score_{fs}"], test["success"])
        rho = 0.0 if not np.isfinite(rho) else float(rho)
        corr[fs] = {"rho": rho, "p_one_sided": float(p / 2 if rho > 0 else 1 - p / 2) if np.isfinite(p) else 1.0}
    fcorr = []
    Xte = X[te]
    for j, nm in enumerate(ALL_FEATURE_NAMES):
        for side in ("BUY", "SELL"):
            mk = (test["side"] == side).values
            if mk.sum() > 30 and np.std(Xte[mk, j]) > 0:
                r, p = spearmanr(Xte[mk, j], test["success"].values[mk])
                if np.isfinite(r):
                    fcorr.append({"feature": nm, "side": side, "rho": float(r), "p": float(p), "group": "SMC / pattern" if j >= BASE_FEATURE_COUNT else "base"})
    fcorr.sort(key=lambda d: -abs(d["rho"]))
    report = {"run_at": datetime.now().astimezone().isoformat(timespec="seconds"), "oos_start": cutoff,
              "data_from": str(meta["date"].min()), "data_to": str(meta["date"].max()), "symbols": panel["symbols"],
              "n_train": int(tr.sum()), "n_test": int(te.sum()), "base_rate_train": float(y[tr].mean()),
              "base_rate_test": float(y[te].mean()), "groups": groups, "correlation": corr, "model_f1": model_f1,
              "feature_corr": fcorr[:12], "verdict": _scorer_verdict(groups, corr, cutoff)}
    test.drop(columns=["sgn"]).to_csv(AI_SIGNALS_PATH, index=False)
    AI_REPORT_PATH.write_text(json.dumps(report, indent=2))
    if progress_cb:
        progress_cb(1.0, "Done")
    return report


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


_GROUP_COLS = [("Signals", "signals"), ("Successes (3+ of 4 candles)", "success"), ("Partial (2 of 4)", "partial"),
               ("Failures (0-1 of 4)", "failure"), ("Success rate", "success_rate"), ("Win rate excl. partial", "decisive_win_rate"),
               ("Avg 4-candle return (%)", "avg_ret"), ("Median 4-candle return (%)", "median_ret"),
               ("Avg directional candles (of 4)", "avg_candles"), ("Symbols with signals", "symbols")]
_GROUP_FMT = {"Success rate": "0.0%", "Win rate excl. partial": "0.0%", "Avg 4-candle return (%)": "0.00",
              "Median 4-candle return (%)": "0.00", "Avg directional candles (of 4)": "0.00"}


def _model_block_rows(stats, section, scorer_name, section_label):
    rows = []
    for key, nm in (("knn", "KNN"), ("rf", "Adaptive RF"), ("nn", "Neural network")):
        b = (stats.get(section) or {}).get(key) or {}
        tp, fp, tn, fn = (b.get(k, 0) for k in ("tp", "fp", "tn", "fn"))
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        rows.append({"Scorer": scorer_name, "Section": section_label, "Model": nm, "F1": b.get("last_f1"),
                     "Precision": prec, "Recall": rec, "TP": tp, "FP": fp, "TN": tn, "FN": fn, "Samples": tp + fp + tn + fn})
    return rows


def _ai_report_sheets(rep, sig):
    g = rep["groups"]
    names = [("Unscored gate (all signals)", "unscored"), ("Old scorer · top third", "base_top"), ("Old scorer · middle third", "base_mid"),
             ("Old scorer · bottom third", "base_bottom"), ("New scorer · top third", "smc_top"),
             ("New scorer · middle third", "smc_mid"), ("New scorer · bottom third", "smc_bottom")]
    rows = [{"Group": lab, **{c: g[k][key] for c, key in _GROUP_COLS}} for lab, k in names]
    diff = {"Group": "New − Old (top third)"}
    for c, key in _GROUP_COLS:
        a, b = g["smc_top"][key], g["base_top"][key]
        diff[c] = (a - b) if (a is not None and b is not None) else None
    rows.append(diff)
    v = rep["verdict"]
    summary = [("Verdict", v["headline"])] + [("Detail", d) for d in v.get("details", [])] + [
        ("Run at", rep["run_at"]), ("Unseen period starts", rep["oos_start"]), ("Gate signals from", rep["data_from"]),
        ("Gate signals to", rep["data_to"]), ("Stocks", rep["symbols"]), ("Training signals", rep["n_train"]),
        ("Unseen test signals", rep["n_test"]), ("Success base rate (training)", round(rep["base_rate_train"], 4)),
        ("Success base rate (unseen)", round(rep["base_rate_test"], 4)),
        ("Success definition", "3+ of the next 4 daily candles close in the signal's direction; 2 = partial; 0-1 = failure"),
        ("Scanner gate", "Original 8-condition weekly/monthly Heikin-Ashi gate (unchanged)"),
        ("Scorer in force", FEATURE_SETS[_active_feature_set()])]
    corr = [{"Scorer": nm, "Spearman rho (score vs success)": rep["correlation"][fs]["rho"],
             "p-value (one-sided, higher score → more success)": rep["correlation"][fs]["p_one_sided"]}
            for fs, nm in (("base", "Old scorer (base features)"), ("smc", "New scorer (SMC + pattern)"))]
    mrows = []
    for fs, nm in (("base", "Old"), ("smc", "New")):
        mrows += _model_block_rows({"unseen": rep["model_f1"][fs]}, "unseen", nm, "Unseen test period (score >= 50 = predicted success)")
    live = _read_json(_sp()["stats"], {})
    scorer_now = FEATURE_SETS[_active_feature_set()]
    mrows += _model_block_rows(live, "history", scorer_now + " (in force)", "History (held-out) stored with the scorer")
    mrows += _model_block_rows(live, "live", scorer_now + " (in force)", "Live real-signal outcomes")
    fmt_m = {"F1": "0.000", "Precision": "0.000", "Recall": "0.000"}
    fc = pd.DataFrame([{"Feature": f["feature"], "Group": f["group"], "Side": f["side"], "Spearman rho": f["rho"], "p-value": f["p"]}
                       for f in rep.get("feature_corr", [])])
    sheets = [("Summary", pd.DataFrame(summary, columns=["Item", "Value"]), {}),
              ("Statistics", pd.DataFrame(rows), _GROUP_FMT),
              ("Score vs outcome", pd.DataFrame(corr), {"Spearman rho (score vs success)": "0.000", "p-value (one-sided, higher score → more success)": "0.0000"}),
              ("Model F1", pd.DataFrame(mrows), fmt_m),
              ("Feature correlation", fc, {"Spearman rho": "0.000", "p-value": "0.000"})]
    if len(sig):
        sc_cols = {c: "0.0" for c in sig.columns if c.startswith(("score_", "base_", "smc_"))}
        sc_cols["ret_pct"] = "0.00"
        sheets.append(("Unseen test signals", sig, sc_cols))
    audit = _read_json(SCORER_AUDIT_PATH, [])
    if audit:
        sheets.append(("Scorer changes", pd.DataFrame(audit), {}))
    return sheets


def _live_signal_sheets():
    """Real signals the scanner has flagged and how they turned out — exists even before any backtest."""
    recs = _read_json(SIGNAL_LOG_PATH, [])
    if not recs:
        return []
    df = pd.DataFrame(recs)
    for c in ("ticker", "direction", "signal_date", "entry_price", "k", "rf", "nn", "tot", "scorer", "resolved", "outcome",
              "outcome_date", "exit_price", "return_pct", "directional_candles"):
        if c not in df.columns:
            df[c] = None
    df["scorer"] = df["scorer"].fillna("legacy (before scorer tagging)")
    df["outcome"] = np.where(df["resolved"].fillna(False).astype(bool), df["outcome"].fillna("resolved"), "pending")
    log = df[["ticker", "direction", "signal_date", "entry_price", "k", "rf", "nn", "tot", "scorer", "outcome", "outcome_date",
              "exit_price", "return_pct", "directional_candles"]].copy()
    log.columns = ["Ticker", "Direction", "Signal date", "Entry price", "KNN score", "RF score", "NN score", "Composite score",
                   "Scorer", "Outcome", "Outcome date", "Exit price", "Return % (price)", "Directional candles (of 4)"]
    res = df[df["outcome"].isin(["success", "partial", "failure"])]
    summ = []
    for (sc_, dr), g in res.groupby(["scorer", "direction"]):
        n = len(g); s = int((g["outcome"] == "success").sum())
        summ.append({"Scorer": sc_, "Direction": dr, "Resolved signals": n, "Success": s,
                     "Partial": int((g["outcome"] == "partial").sum()), "Failure": int((g["outcome"] == "failure").sum()),
                     "Success rate": s / n if n else None, "Avg return % (price)": float(g["return_pct"].mean())})
    out = [("Live signal log", log, {"Composite score": "0.0", "KNN score": "0", "RF score": "0", "NN score": "0",
                                     "Return % (price)": "0.00", "Entry price": "0.00", "Exit price": "0.00"})]
    if summ:
        out.insert(0, ("Live outcomes", pd.DataFrame(summ), {"Success rate": "0.0%", "Avg return % (price)": "0.00"}))
    return out


def _tab2_sheets(rep, sig):
    """Everything Tab 2 knows: the backtest (if one has been run), stored model stats for both
    scorers, and the real live-signal record."""
    if rep is not None:
        sheets = _ai_report_sheets(rep, sig)
    else:
        info = _read_json(_sp()["scaler"], None) or {}
        sheets = [("Summary", pd.DataFrame([
            ("Backtest", "No AI backtest has been run yet — train the scorer in Tab 1 to add the backtest sheets"),
            ("Scanner gate", "Original 8-condition weekly/monthly Heikin-Ashi gate (unchanged)"),
            ("Scorer in force", FEATURE_SETS[_active_feature_set()]),
            ("Scorer trained", info.get("trained_at", "not trained")), ("Training signals", info.get("n_samples", ""))],
            columns=["Item", "Value"]), {})]
    rows = []
    for fs in FEATURE_SETS:
        stt = _read_json(_sp(fs)["stats"], {})
        rows += _model_block_rows(stt, "history", FEATURE_SETS[fs], "History (held-out, stored with scorer)")
        rows += _model_block_rows(stt, "live", FEATURE_SETS[fs], "Live real-signal outcomes")
    sheets.append(("Model stats (stored)", pd.DataFrame(rows), {"F1": "0.000", "Precision": "0.000", "Recall": "0.000"}))
    sheets += _live_signal_sheets()
    return sheets


def _scan_sheets(scanner, result):
    sw = load_score_weights()
    info = _read_json(_sp()["scaler"], None) or {}
    buys = sorted(result["buys"], key=lambda d: d.get("tot", 0), reverse=True)
    sells = sorted(result["sells"], key=lambda d: d.get("tot", 0), reverse=True)
    def pick_df(rows):
        return pd.DataFrame([{"Rank": i, "Ticker": x["t"], "Score": x.get("tot"), "KNN": x.get("k"), "RF": x.get("rf"), "NN": x.get("nn")}
                             for i, x in enumerate(rows, 1)], columns=["Rank", "Ticker", "Score", "KNN", "RF", "NN"])
    avg = lambda rows: round(float(np.mean([r["tot"] for r in rows])), 2) if rows else None
    stamp = result.get("stamp")
    summary = [("Scan time", datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H:%M:%S") if stamp else ""),
               ("Source", "Session cache" if result.get("cached") else "Fresh scan"),
               ("Gate", "Original 8-condition weekly/monthly Heikin-Ashi gate (unchanged)"),
               ("Scorer in force", FEATURE_SETS[_active_feature_set()]), ("Scorer trained", info.get("trained_at", "not trained")),
               ("Training signals", info.get("n_samples", "")), ("Bullish candidates", len(buys)), ("Bearish candidates", len(sells)),
               ("Average bullish score", avg(buys)), ("Average bearish score", avg(sells)),
               ("Score = KNN × w + RF × w + NN × w", f"weights KNN {sw['k']:.3f} · RF {sw['rf']:.3f} · NN {sw['nn']:.3f}")]
    stats = scanner._load_model_stats()
    name = FEATURE_SETS[_active_feature_set()]
    mrows = _model_block_rows(stats, "history", name, "History (held-out, stored with scorer)") + \
            _model_block_rows(stats, "live", name, "Live real-signal outcomes")
    weights = pd.DataFrame([{"Model": "KNN", "Weight": sw["k"]}, {"Model": "Adaptive RF", "Weight": sw["rf"]},
                            {"Model": "Neural network", "Weight": sw["nn"]}])
    sc_fmt = {"Score": "0.0", "KNN": "0", "RF": "0", "NN": "0"}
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


def _make_pick_chart(sig, title, ylim, oos_start=None):
    bg, fg = "#131920", "#d1d4dc"
    fig = Figure(figsize=(7, 4.2), dpi=100, facecolor=bg)
    ax = fig.add_subplot(111, facecolor=bg)
    n = len(sig)
    d = pd.to_datetime(sig["date"]) if n else pd.Series([], dtype="datetime64[ns]")
    for outcome, color, marker, label in (("success", "#089981", "o", "Success"), ("partial", "#f0b90b", "o", "Partial"),
                                          ("failure", "#f23645", "x", "Fail")):
        m = (sig["outcome"] == outcome) if n else []
        cnt = int(m.sum()) if n else 0
        if cnt:
            ax.scatter(d[m], sig.loc[m, "ret_pct"], s=14 if marker == "o" else 20, c=color, marker=marker, alpha=0.7,
                       linewidths=0.9, label=f"{label} ({cnt})")
        else:
            ax.scatter([], [], c=color, marker=marker, label=f"{label} (0)")
    ax.axhline(0, color="#787b86", linewidth=0.8)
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


def _stats_table3(al, old, new):
    rows = []
    for label, key, kind in _STAT_ROWS:
        a, o, n_ = al.get(key), old.get(key), new.get(key)
        d = (n_ - o) if (o is not None and n_ is not None) else None
        rows.append({"Metric": label, "Unscored gate (all)": _fmt_stat(a, kind), "Old scorer · top third": _fmt_stat(o, kind),
                     "New scorer · top third": _fmt_stat(n_, kind), "New − Old": _fmt_stat(d, kind, diff=True)})
    return pd.DataFrame(rows)


def _scorer_trained_info(fs=None):
    d = _read_json(_sp(fs)["scaler"], None)
    return d


def _scorer_banner():
    fs = _active_feature_set()
    info = _scorer_trained_info(fs)
    if info:
        st.info(f"**Scorer in force: {FEATURE_SETS[fs]}** — trained {info['trained_at'][:16].replace('T', ' ')} on "
                f"{info['n_samples']} historical gate signals. The scanner gate itself is the original 8-condition gate, unchanged.")
    else:
        st.warning(f"**Scorer in force: {FEATURE_SETS[fs]} — NOT TRAINED YET.** Candidates will all score a neutral 50 until "
                   "it is trained in Tab 1. The scanner gate itself is the original 8-condition gate, unchanged.")
    return fs


def _load_ai_report():
    rep = _read_json(AI_REPORT_PATH, None)
    if not rep or "groups" not in rep or "verdict" not in rep:
        return None, None
    try:
        sig = pd.read_csv(AI_SIGNALS_PATH)
    except Exception:
        sig = pd.DataFrame()
    return rep, sig


def _run_ai_training_ui():
    progress = st.progress(0.0)
    status = st.empty()
    def cb(frac, msg):
        progress.progress(min(max(frac, 0.0), 1.0))
        status.caption(f"AI training · {msg}")
    try:
        with st.spinner("Training both scorers on the stored 5-year history and testing them on unseen data…"):
            rep = run_ai_training(cb)
        status.success(f"Done — {rep['n_train']} training signals, {rep['n_test']} unseen test signals.")
        return True
    except Exception as exc:
        status.error(f"AI training stopped: {type(exc).__name__}: {exc}")
        return False


def _show_ai_tab():
    st.subheader("AI scorer · backtest on unseen data")
    flash = st.session_state.pop("tp_flash", None)
    if flash:
        st.success(flash)
    fs_now = _scorer_banner()

    if st.session_state.pop("tp_ai_train_requested", False):
        _run_ai_training_ui()

    rep, sig = _load_ai_report()
    _excel_button("⬇ Export all statistics to Excel", lambda: _tab2_sheets(rep, sig),
                  f"TPScanner_AI_stats_{date.today().isoformat()}.xlsx", "xl_ai")
    if rep is None:
        st.info("No AI backtest yet. In Tab 1 press **Train AI scorer on stored 5-year data** — it trains the old and the new "
                "scorer, tests both on data they never saw, and shows the comparison here.")
        return
    g, v = rep["groups"], rep["verdict"]
    oos = rep["oos_start"]
    st.caption(f"Run {rep['run_at'][:16].replace('T', ' ')} · {rep['symbols']} stocks · gate signals {rep['data_from']} → {rep['data_to']} · "
               f"trained on {rep['n_train']} signals before {oos}, tested on {rep['n_test']} unseen signals after · "
               "success = 3+ of the next 4 candles in the signal's direction.")
    banner = {"success": st.success, "error": st.error, "warning": st.warning}.get(v.get("level"), st.info)
    banner(f"**{v['headline']}**")
    for line in v.get("details", []):
        st.write("• " + line)

    st.markdown("#### Statistics — unseen period")
    _table(_stats_table3(g["unscored"], g["base_top"], g["smc_top"]))

    st.markdown("#### Does a higher score mean a better outcome?")
    rows = []
    for fs, nm in (("base", "Old scorer"), ("smc", "New scorer")):
        for t, tn in (("top", "Top third"), ("mid", "Middle third"), ("bottom", "Bottom third")):
            x = g[f"{fs}_{t}"]
            rows.append({"Scorer": nm, "Tier": tn, "Signals": x["signals"],
                         "Success rate": f"{x['success_rate']:.1%}" if x["success_rate"] is not None else "—",
                         "Avg return": f"{x['avg_ret']:+.2f}%" if x["avg_ret"] is not None else "—"})
    _table(pd.DataFrame(rows))
    st.caption("A useful scorer shows success falling from top to bottom. Rank correlation between score and success: "
               f"old {rep['correlation']['base']['rho']:+.3f}, new {rep['correlation']['smc']['rho']:+.3f} (0 = no relationship).")

    st.markdown("#### Top-third picks, signal by signal")
    allr = sig["ret_pct"].dropna() if len(sig) else pd.Series(dtype=float)
    ylim = (float(np.percentile(allr, 1)) - 1, float(np.percentile(allr, 99)) + 1) if len(allr) else (-10, 10)
    c1, c2 = st.columns(2)
    for col, fs, nm in ((c1, "base", "OLD scorer (base features)"), (c2, "smc", "NEW scorer (SMC + pattern)")):
        with col:
            sub = sig[sig[f"tier_{fs}"] == "top"] if len(sig) else sig
            x = g[f"{fs}_top"]
            title = f"{nm} · top-third success {x['success_rate']:.1%} of {x['signals']}" if x["signals"] else f"{nm} · no picks"
            st.pyplot(_make_pick_chart(sub, title, ylim, oos), use_container_width=True)
    st.caption("Green = success · amber = partial · red ✕ = fail. Same vertical scale on both charts; returns beyond the 1st–99th "
               "percentile are clipped from view, not from the statistics.")

    with st.expander("Model-by-model results on the unseen period (score ≥ 50 = predicted success)"):
        rows = []
        for fs, nm in (("base", "Old"), ("smc", "New")):
            for k, kn in (("knn", "KNN"), ("rf", "Adaptive RF"), ("nn", "Neural net")):
                b = rep["model_f1"][fs][k]
                rows.append({"Scorer": nm, "Model": kn, "F1": f"{b['last_f1']:.3f}", "TP": b["tp"], "FP": b["fp"], "TN": b["tn"], "FN": b["fn"]})
        _table(pd.DataFrame(rows))
    with st.expander("Which features correlate with success on unseen data? (indicative — many features were checked)"):
        rows = [{"Feature": f["feature"], "Group": f["group"], "Side": f["side"], "Correlation": f"{f['rho']:+.3f}",
                 "p-value": f"{f['p']:.3f}"} for f in rep.get("feature_corr", [])]
        _table(pd.DataFrame(rows))
        st.caption("Correlation is Spearman rank correlation between the feature value and success, computed separately for BUY and SELL.")

    st.markdown("#### Decision")
    recommend_new = v.get("action") == "adopt"
    b1, b2 = st.columns(2)
    with b1:
        if st.button("✅ Use the NEW scorer (SMC + pattern) for the daily scan", type="primary" if recommend_new else "secondary",
                     disabled=fs_now == "smc", key="adopt_scorer"):
            _set_active_scorer("smc", note=f"backtest {rep['run_at']}: {v['headline']}")
            st.session_state.tp_flash = "The new SMC + pattern scorer is now in force. Today's cached scan was cleared — run a fresh scan in Tab 3."
            st.rerun()
    with b2:
        if st.button("↩ Revert to the OLD scorer (base features)", type="secondary" if recommend_new else "primary",
                     disabled=fs_now == "base", key="revert_scorer"):
            _set_active_scorer("base", note="manual revert from Tab 2")
            st.session_state.tp_flash = "Reverted to the old base-feature scorer. Today's cached scan was cleared — run a fresh scan in Tab 3."
            st.rerun()
    st.caption("Backtest recommends the new scorer." if recommend_new else "Backtest does not recommend switching. You can still choose either scorer manually.")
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

    _chip_strip([("Stored files", f"{len(usable)} / {total}", ACCENT_BUY if len(usable) else None),
                 ("Pending (never tried)", len(pending), GOLD if pending else None),
                 ("Skipped (can't be used)", len(skipped), ACCENT_SEL if skipped else None),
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
        if st.button(f"Download pending symbols ({len(pending)})", type="primary", disabled=len(pending) == 0):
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
    info = _scorer_trained_info(fs)
    _chip_strip([("Gate", "Original 8-condition (unchanged)", None), ("Scorer in force", FEATURE_SETS[fs], None),
                 ("Trained", info["trained_at"][:16].replace("T", " ") if info else "Not trained", ACCENT_BUY if info else GOLD),
                 ("Training signals", info["n_samples"] if info else "—", None)])
    st.caption("The gate is never changed. Every day the original gate fired in the stored five years becomes a training example "
               "(features at that close → did it succeed?). The AI learns which smart-money-concept and pre-breakout pattern "
               "features separate winners from losers, is tested on the newest 30% of signals it never saw, and is compared with "
               "the old base-feature scorer in Tab 2. Takes a few minutes.")
    if len(usable) < HIST_MIN_USABLE_FOR_GATE:
        st.warning(f"Only {len(usable)} stocks have stored history; at least {HIST_MIN_USABLE_FOR_GATE} are needed before training.")
    elif pending:
        st.caption(f"{len(pending)} stocks are still pending and will be left out of training.")
    if st.button("🧠 Train AI scorer on stored 5-year data & backtest →", type="primary", key="train_ai",
                 disabled=len(usable) < HIST_MIN_USABLE_FOR_GATE):
        st.session_state.tp_ai_train_requested = True
        st.session_state.tp_goto_tab2 = True
        st.rerun()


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


def _replay_triggers(trade_day, symbols, scanner, follow):
    """Everything the ORIGINAL gate would have flagged at that day's close (using the same 1-year
    window the live scan sees), scored by the scorer in force, with what happened next."""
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
        is_buy = bool(buy)
        feat = scanner.extract_feature_vector(win)
        k, rf, nn = scanner.get_knn(feat, is_buy), scanner.get_pattern_rf(feat, is_buy), scanner.get_pattern_nn(feat, is_buy)
        cl0 = float(df["Close"].iloc[pos]); sign = 1.0 if is_buy else -1.0
        after = df.iloc[pos + 1:pos + 1 + HOLD_TRADING_DAYS]
        cnt = int((after["Close"] > after["Open"]).sum() if is_buy else (after["Close"] < after["Open"]).sum())
        if len(after) >= HOLD_TRADING_DAYS:
            outcome = "success" if cnt >= 3 else ("partial" if cnt == 2 else "failure")
            ret4 = sign * (float(after["Close"].iloc[-1]) / cl0 - 1.0) * 100.0
        else:
            outcome, ret4 = "pending", None
        path = df["Close"].iloc[pos:pos + follow + 1].values / cl0 - 1.0
        out.append({"symbol": sym, "side": "BUY" if is_buy else "SELL", "pos": pos, "entry": cl0, "knn": k, "rf": rf, "nn": nn,
                    "score": k * sw["k"] + rf * sw["rf"] + nn * sw["nn"], "outcome": outcome, "candles": cnt,
                    "avail": len(after), "ret4": ret4, "path": path})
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
    end = min(p + HOLD_TRADING_DAYS, n - 1)
    if end > p:
        ax.axvspan(p + 0.5, end + 0.5, color=oc, alpha=0.13, zorder=0)
        ax.text((p + 0.5 + end + 0.5) / 2, 1.0, "4-candle outcome window", transform=ax.get_xaxis_transform(), ha="center", va="top",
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
    if t["ret4"] is not None and p + HOLD_TRADING_DAYS < n:
        j = p + HOLD_TRADING_DAYS; cj = d["Close"].iloc[j]
        ax.scatter([j], [cj], s=46, color=oc, zorder=7, edgecolors="white", linewidths=0.8)
        ax.annotate(f"{t['ret4']:+.2f}% after 4 candles\n{_OUT_TXT[outcome]} ({t['candles']}/4)", xy=(j, cj), xytext=(8, 14),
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
    ax.axvspan(0, HOLD_TRADING_DAYS, color="#2962ff", alpha=0.08, zorder=0)
    ax.text(HOLD_TRADING_DAYS / 2, 0.0, "4-candle window", transform=ax.get_xaxis_transform(), ha="center", va="bottom", color="#2962ff", fontsize=8)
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
    out = ['<div class="tp-list" style="max-height:420px"><div class="tp-row tp-h"><span>TICKER</span><span>SIDE</span><span>SCORE</span><span>RESULT</span><span>4C RET</span></div>']
    for t in trigs:
        c = _OUT_COL[t["outcome"]]; sc_ = ACCENT_BUY if t["side"] == "BUY" else ACCENT_SEL
        ret = f"{t['ret4']:+.2f}%" if t["ret4"] is not None else "—"
        out.append(f'<div class="tp-row"><span>{_esc(t["symbol"])}</span><span style="color:{sc_}">{t["side"]}</span>'
                   f'<span>{t["score"]:.1f}</span><span style="color:{c};font-weight:700">{_OUT_TXT[t["outcome"]]}</span>'
                   f'<span style="color:{c}">{ret}</span></div>')
    out.append("</div>")
    return "".join(out)


def _replay_sheets(trade_day, trigs, follow, adjusted):
    rows = [{"Ticker": t["symbol"], "Side": t["side"], "AI score": t["score"], "KNN": t["knn"], "RF": t["rf"], "NN": t["nn"],
             "Entry (trigger close)": t["entry"], "Result": _OUT_TXT[t["outcome"]], "Directional candles (of 4)": t["candles"],
             "Candles available after trigger": t["avail"], "4-candle return % (direction-adjusted)": t["ret4"]} for t in trigs]
    path = pd.DataFrame({"Trading day after trigger": np.arange(follow + 1)})
    for t in trigs:
        y = t["path"] * 100.0 * ((1 if t["side"] == "BUY" else -1) if adjusted else 1)
        path[f"{t['symbol']} {t['side']}"] = list(y) + [None] * (follow + 1 - len(y))
    info = pd.DataFrame([("Trigger date", trade_day.date().isoformat()), ("Gate", "Original 8-condition gate (unchanged)"),
                         ("Scorer", FEATURE_SETS[_active_feature_set()]), ("Days followed", follow),
                         ("Direction-adjusted path", "yes" if adjusted else "no"),
                         ("Note", "AI scores come from the current model, which was trained on data that includes this date, so they flatter the result.")],
                        columns=["Item", "Value"])
    return [("Replay info", info, {}), ("Triggers", pd.DataFrame(rows), {"AI score": "0.0", "KNN": "0", "RF": "0", "NN": "0",
            "Entry (trigger close)": "0.00", "4-candle return % (direction-adjusted)": "0.00"}),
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
    follow = c2.slider("Days to follow after the trigger", 5, 40, 20, key="rp_days")
    side_f = c3.radio("Show", ["All", "Bullish", "Bearish"], horizontal=True, key="rp_side")
    adjusted = c4.checkbox("Direction-adjusted (a fall counts as a gain for SELL)", value=True, key="rp_adj")
    trade_day = [d for d in cal if d.date() <= pick][-1]
    if trade_day.date() != pick:
        st.caption(f"The market had no session on {pick:%d %b %Y} — replaying the previous trading day, {trade_day:%d %b %Y}.")

    scanner = st.session_state.get("tp_scanner")
    key = (trade_day.date().isoformat(), _active_feature_set(), follow,
           (_sp()["scaler"].stat().st_mtime if _sp()["scaler"].exists() else None))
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
    done = [t["ret4"] for t in trigs if t["ret4"] is not None]
    _chip_strip([("Trigger date", f"{trade_day:%d %b %Y}", None), ("Triggers", f"{len(trigs)}", None),
                 ("Success", cnt["success"], ACCENT_BUY), ("Partial", cnt["partial"], "#f0b90b"), ("Fail", cnt["failure"], ACCENT_SEL),
                 ("Pending", cnt["pending"], TEXT_SEC if cnt["pending"] else None),
                 ("Avg 4-candle return", f"{np.mean(done):+.2f}%" if done else "—", (ACCENT_BUY if done and np.mean(done) > 0 else ACCENT_SEL) if done else None)])
    st.caption("AI scores come from the current model, which was trained on data that includes this date — they flatter the result "
               "and are shown for illustration, not as evidence. The gate flags are what the scanner would have shown that day.")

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
                     ("Directional candles", f"{t['candles']} / {min(t['avail'], HOLD_TRADING_DAYS)}" if t["avail"] else "—", None),
                     ("After 4 candles", f"{t['ret4']:+.2f}%" if t["ret4"] is not None else "—", None),
                     (f"After {len(later) - 1} days", f"{mv:+.2f}%", ACCENT_BUY if mv > 0 else ACCENT_SEL),
                     ("AI score", f"{t['score']:.1f}", None), ("KNN · RF · NN", f"{t['knn']:.0f} · {t['rf']:.0f} · {t['nn']:.0f}", None)])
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
            if not _sp()["scaler"].exists():
                st.warning(f"AI scorer '{FEATURE_SETS[_active_feature_set()]}' is not trained — every score shows a neutral 50. Train it in Tab 1.")
            if result:
                _chip_strip([("Bullish", len(result["buys"]), ACCENT_BUY), ("Bearish", len(result["sells"]), ACCENT_SEL),
                             ("Source", "Cache" if result.get("cached") else "Fresh scan", None)])
                _render_results_table(result["buys"], True)
                _render_results_table(result["sells"], False)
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
