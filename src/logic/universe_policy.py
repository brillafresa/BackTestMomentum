# -*- coding: utf-8 -*-
"""Leveraged / inverse ETF exclusion policy — pure logic, no I/O (v5.2.0).

Universe policy: US / KR / HK universes exclude leveraged and inverse
(including long/short pair) ETFs. Manual watchlist additions are *not* filtered
(that stays an entry-point decision, see ``app.py``).

Evidence tiers (strongest first; first hit wins):

1. **KRX tracking label** (``추적배수``): anything other than ``일반`` is a
   leveraged / inverse product (``2X 레버리지``, ``1X 인버스``, ...).
2. **HKEX stock code allocation**: ``7200-7399``, ``7500-7599``, ``7700-7799``
   and ``87200-87399`` are reserved for leveraged & inverse products.
3. **Curated / snapshot denylist** for US tickers (exact match, no suffix).
   Includes historically delisted L&I tickers so backtests over past years can
   reuse this module unchanged.
4. **Korean name keywords** (``레버리지`` / ``인버스`` / ``곱버스`` / ``숏`` /
   ``N배``). ``숏`` also catches long/short pair ETFs that KRX labels ``일반``.
5. **Fund-context name rules** (only when ``is_fund is not False``): issuer
   naming conventions (ProShares Ultra/Short, Direxion Daily), strong keywords
   (``Inverse``, ``UltraShort``, ``Leveraged`` but not ``Leveraged Loan``) and
   an ASCII-bounded multiplier regex (``2X``, ``-1x``, ``1.5X``).

Deliberately **not** used (false-positive sources of the pre-v5.2 heuristic):
substring matches for ``PRO`` / ``INV`` / ``LEV``, stand-alone ``SHORT`` /
``BEAR`` / ``BULL`` (``Short-Term Bond`` ETFs are 1x), and multiplier patterns
on tickers (``0112X0.KS`` is not 2X).
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

KRX_TRACKING_PLAIN = "일반"

# (low, high) inclusive HKEX code ranges reserved for L&I products
# (HKEX Stock Code Allocation Plan, 2026-03-12).
HK_LEVERAGED_INVERSE_CODE_RANGES: Tuple[Tuple[int, int], ...] = (
    (7200, 7399),
    (7500, 7599),
    (7700, 7799),
    (87200, 87399),
)

_SUFFIX_RE = re.compile(r"^(?P<base>.+)\.(?P<suffix>KS|KQ|HK)$", re.IGNORECASE)

# Current and historically delisted US leveraged / inverse ETFs / ETNs.
# Exact-match only, applied to symbols without an exchange suffix.
# Plain 1x long volatility products (VXX, VIXY) are intentionally absent.
CURATED_US_LEVERAGED_INVERSE: frozenset = frozenset(
    {
        # --- legacy list (pre-v5.2) ---
        "LLYX", "SMST", "GGLL", "GOOX",
        "TQQQ", "SQQQ", "SOXL", "SOXS",
        "UPRO", "SPXU", "UDOW", "SDOW",
        # --- broad equity index ---
        "QLD", "QID", "SSO", "SDS", "SH", "PSQ", "DOG", "DXD", "DDM", "RWM",
        "SPXL", "SPXS", "UMDD", "MIDU", "SMDD", "URTY", "SRTY", "TNA", "TZA",
        "UWM", "TWM", "MYY", "MZZ", "SAA", "SDD", "ROM", "REW", "USD", "SSG",
        "DIG", "DUG", "UYG", "SKF", "UCC", "SCC", "UGE", "SZK", "URE", "SRS",
        "SPUU", "SPDN",
        # --- sector / thematic ---
        "TECL", "TECS", "FAS", "FAZ", "ERX", "ERY", "LABU", "LABD", "NAIL",
        "CURE", "DFEN", "WEBL", "WEBS", "DPST", "DRIP", "GUSH", "DRN", "DRV",
        "RETL", "UTSL", "PILL", "BNKU", "BNKD", "HIBL", "HIBS", "FNGU", "FNGD",
        "FNGO", "FNGG", "BULZ", "BERZ", "TPOR", "DUSL",
        # --- international / country ---
        "YINN", "YANG", "EDC", "EDZ", "EURL", "KORU", "INDL", "MEXX", "BRZU",
        "EET", "EEV", "FXP", "XPP", "CHAU", "CWEB",
        # --- commodities ---
        "BOIL", "KOLD", "UCO", "SCO", "UGAZ", "DGAZ", "GASL", "GASX",
        "AGQ", "ZSL", "UGL", "GLL", "NUGT", "DUST", "JNUG", "JDST",
        "GDXU", "GDXD", "OILU", "OILD", "DWTI", "UWTI",
        # --- rates ---
        "TMF", "TMV", "TBT", "TBF", "TTT", "UBT", "TYD", "TYO", "PST",
        "TBX", "UST", "UJB", "SJB",
        # --- volatility (leveraged or inverse) ---
        "UVXY", "SVXY", "UVIX", "SVIX", "TVIX", "XIV", "ZIV",
        # --- single stock / crypto leveraged & inverse ---
        "TSLL", "TSLS", "TSLQ", "NVDL", "NVDD", "NVDX", "CONL", "CONI",
        "MSTU", "MSTX", "MSTZ", "BITX", "BITI", "SBIT", "ETHU", "ETHD",
        "AMZU", "AAPU", "AAPD", "MSFU", "MSFD", "METU", "AMDL", "AMDD",
        "TSDD",
    }
)

_HANGUL_KEYWORDS = ("레버리지", "인버스", "곱버스", "숏")
_HANGUL_MULTIPLE_RE = re.compile(r"(?<![0-9.])(?:[2-9]|\d\.\d+)배")

# ASCII-bounded multiplier: 2X / 3x / -1x / 1.5X / 0.5X. "1X" alone is plain.
_MULTIPLIER_RE = re.compile(
    r"(?<![0-9A-Za-z.])(?:-\d+(?:\.\d+)?|[01]\.\d+|[2-9](?:\.\d+)?)\s?X(?![0-9A-Za-z])",
    re.IGNORECASE,
)
_ONE_X_INVERSE_RES = (
    re.compile(r"\b(?:BEAR|SHORT|INVERSE)\s+1X\b", re.IGNORECASE),
    re.compile(r"\b1X\s+(?:BEAR|SHORT|INVERSE)\b", re.IGNORECASE),
)

_STRONG_KEYWORD_RES = (
    re.compile(r"\bINVERSE\b", re.IGNORECASE),
    re.compile(r"\bULTRASHORT\b", re.IGNORECASE),
    re.compile(r"\bULTRAPRO\b", re.IGNORECASE),
    re.compile(r"\bLEVERAGED\b(?!\s+LOANS?\b)", re.IGNORECASE),
    re.compile(r"\bLEVERAGE\s+SHARES\b", re.IGNORECASE),
)

# Issuer naming conventions (anchored; avoids 1x products of the same issuers).
_ISSUER_RES = (
    re.compile(
        r"^\s*PROSHARES\s+(?:ULTRAPRO|ULTRASHORT|ULTRA|SHORT)(?![\w-])",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*DIREXION\s+DAILY\b", re.IGNORECASE),
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def split_ticker(ticker: Any) -> Tuple[str, str]:
    """Split ``005930.KS`` into ``("005930", "KS")``; no known suffix → ``(sym, "")``."""
    s = str(ticker).strip().upper()
    m = _SUFFIX_RE.match(s)
    if m:
        return m.group("base"), m.group("suffix").upper()
    return s, ""


def tracking_label_is_leveraged_or_inverse(label: Any) -> Optional[bool]:
    """Classify a KRX ``추적배수`` label.

    Returns ``None`` when unknown (missing / blank), ``False`` for ``일반``
    (also ``일반 (1)``), ``True`` for any other label (``2X 레버리지`` ...).
    """
    if label is None:
        return None
    try:
        if pd.isna(label):
            return None
    except (TypeError, ValueError):
        pass
    s = str(label).strip()
    if not s or s.lower() == "nan":
        return None
    if s.startswith(KRX_TRACKING_PLAIN):
        return False
    return True


def hk_code_is_leveraged_or_inverse(base: str) -> bool:
    """True when an HK numeric code lies in an HKEX L&I reserved range."""
    if not re.fullmatch(r"\d{4,5}", base):
        return False
    code = int(base)
    return any(lo <= code <= hi for lo, hi in HK_LEVERAGED_INVERSE_CODE_RANGES)


def _name_matches_hangul(name: str) -> bool:
    if any(k in name for k in _HANGUL_KEYWORDS):
        return True
    return bool(_HANGUL_MULTIPLE_RE.search(name))


def _name_matches_fund_rules(name: str) -> bool:
    if not name:
        return False
    if any(rx.search(name) for rx in _ISSUER_RES):
        return True
    if any(rx.search(name) for rx in _STRONG_KEYWORD_RES):
        return True
    if any(rx.search(name) for rx in _ONE_X_INVERSE_RES):
        return True
    return bool(_MULTIPLIER_RE.search(name))


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def is_leveraged_or_inverse_etf(
    ticker: Any,
    name: Any = "",
    *,
    is_fund: Optional[bool] = None,
    tracking_label: Any = None,
    denylist: Iterable[str] = (),
) -> bool:
    """Return True when the instrument is a leveraged / inverse (incl. long-short) ETF.

    Args:
        ticker: Symbol, optionally with ``.KS`` / ``.KQ`` / ``.HK`` suffix.
        name: Display / company name (optional).
        is_fund: ``False`` when the instrument is known to be an ordinary stock
            (e.g. Finviz Industry != ``Exchange Traded Fund``): fund-context
            English name rules are skipped. ``None`` = unknown (rules apply).
        tracking_label: KRX ``추적배수`` label when known.
        denylist: Extra exact-match US tickers (e.g. Morningstar snapshot).
    """
    base, suffix = split_ticker(ticker)
    name_s = "" if name is None else str(name).strip()
    if name_s.lower() == "nan":
        name_s = ""

    # 1. KRX tracking label.
    if tracking_label_is_leveraged_or_inverse(tracking_label) is True:
        return True

    # 2. HKEX reserved code ranges.
    if suffix == "HK" and hk_code_is_leveraged_or_inverse(base):
        return True

    # 3. Curated / snapshot denylist (US symbols only; exact match).
    if not suffix:
        if base in CURATED_US_LEVERAGED_INVERSE:
            return True
        for sym in denylist:
            if base == str(sym).strip().upper():
                return True

    # 4. Korean name keywords (any context).
    if name_s and _name_matches_hangul(name_s):
        return True

    # 5. Fund-context English name rules.
    if is_fund is not False and _name_matches_fund_rules(name_s):
        return True

    return False


def filter_leveraged_or_inverse(
    df: pd.DataFrame,
    *,
    symbol_col: str = "Symbol",
    name_col: Optional[str] = "Name",
    fund_col: Optional[str] = None,
    tracking_label_col: Optional[str] = None,
    tracking_labels: Optional[Dict[str, str]] = None,
    denylist: Iterable[str] = (),
) -> Tuple[pd.DataFrame, List[str]]:
    """Drop leveraged / inverse rows from a universe frame.

    Args:
        df: Universe frame with a symbol column.
        symbol_col: Symbol column name.
        name_col: Name column (ignored when absent).
        fund_col: Optional column; the value ``Exchange Traded Fund`` (or a
            boolean True) marks a fund, anything else an ordinary stock.
        tracking_label_col: Optional per-row KRX label column.
        tracking_labels: Optional ``{symbol: label}`` lookup (KRX snapshot).
        denylist: Extra exact-match US tickers.

    Returns:
        ``(kept_frame, excluded_symbols)``; ``kept_frame`` keeps the input order
        and index labels.
    """
    if df is None or df.empty or symbol_col not in df.columns:
        return df, []

    deny = frozenset(str(s).strip().upper() for s in denylist)
    labels = tracking_labels or {}
    has_name = bool(name_col) and name_col in df.columns
    has_fund = bool(fund_col) and fund_col in df.columns
    has_label = bool(tracking_label_col) and tracking_label_col in df.columns

    keep_mask: List[bool] = []
    excluded: List[str] = []
    for _, row in df.iterrows():
        sym = str(row[symbol_col]).strip()
        name = row[name_col] if has_name else ""
        is_fund: Optional[bool] = None
        if has_fund:
            fv = row[fund_col]
            if isinstance(fv, bool):
                is_fund = fv
            else:
                is_fund = str(fv).strip().lower() == "exchange traded fund"
        label = row[tracking_label_col] if has_label else labels.get(sym)
        flagged = is_leveraged_or_inverse_etf(
            sym,
            name,
            is_fund=is_fund,
            tracking_label=label,
            denylist=deny,
        )
        keep_mask.append(not flagged)
        if flagged:
            excluded.append(sym)
    kept = df.loc[pd.Series(keep_mask, index=df.index)]
    return kept, excluded
