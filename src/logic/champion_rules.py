"""Champion rule set (promoted from research ``W45D_P4_TrailMid``).

Seven rules are layered on top of the v1.25.0 ``StrategyEngine`` contract:

(a) HK exclusion (``exclude_markets``)
(b) no rebuy after a trailing-stop sell (``no_rebuy_after_trailing``)
(c) trailing geometry +10% activation / -7% trigger / 40% sell fraction
(d) breadth_trend regime brake (causal MA 5 vs MA 60 + calibrated floor)
(e) per-market KRW index gate (VOO KRW, KOSPI proxy 102110.KS; SMA 50/100)
(f) dynamic ACCUM budget (P4: 0.40% / 0.27% of equity, floored at 900k / 600k)
(g) per-position KRW cost cap (max(9M, 4.5% of equity))

Presets:

- ``v2.1.0`` (default): T2 trailing rearm on the champion rules.
- ``v2.0.0``: frozen B0 multi-fire champion (``ChampionStrategyEngine``).
- ``legacy_v125``: plain ``StrategyEngine`` (bit-exact v1.25.0 behavior).

This module is pure configuration. It never touches data or FX.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

PRESET_V210 = "v2.1.0"
PRESET_V200 = "v2.0.0"
PRESET_LEGACY_V125 = "legacy_v125"
DEFAULT_STRATEGY_PRESET = PRESET_V210
STRATEGY_PRESETS: Tuple[str, ...] = (PRESET_V210, PRESET_V200, PRESET_LEGACY_V125)


@dataclass(frozen=True)
class ChampionRules:
    # (a) HK exclusion from buys and breadth denominator
    exclude_markets: Tuple[str, ...] = (".HK",)
    # (b) post-trailing rebuy block
    no_rebuy_after_trailing: bool = True
    # (g) per-position cost cap: max(floor, equity * pct)
    max_position_cost_krw: Optional[float] = 9_000_000.0
    dynamic_cap_equity_pct: Optional[float] = 0.045
    # (d) breadth regime brake; "breadth_trend" (champion) or "none" (LOO audit)
    regime_brake_mode: str = "breadth_trend"
    breadth_ma_short: int = 5
    breadth_ma_long: int = 60
    min_breadth_ratio_floor: float = 0.030
    min_breadth_count: int = 15
    # (e) per-market index gate
    market_index_gate: bool = True
    index_gate_smas: Tuple[int, int] = (50, 100)
    # (f) dynamic budget as equity fraction: (high tier, mid tier)
    dynamic_budget_equity_pct: Optional[Tuple[float, float]] = (0.0040, 0.0027)
    # (c) trailing geometry (activation vs avg, trigger vs HWM, sell fraction)
    trail_activation_pct: float = 0.10
    trail_drop_pct: float = 0.07
    trail_sell_fraction: float = 0.40


def resolve_strategy_preset(preset: Optional[str]) -> str:
    """Canonical preset name. ``None`` (unspecified) resolves to the v2.1.0 default."""
    name = DEFAULT_STRATEGY_PRESET if preset is None else str(preset).strip()
    if name not in STRATEGY_PRESETS:
        raise ValueError(
            f"strategy_preset must be one of {STRATEGY_PRESETS}, got {preset!r}"
        )
    return name


def champion_rules_for(preset: Optional[str]) -> Optional[ChampionRules]:
    """Resolve a preset name to rules. ``None`` return means the legacy v1.25.0 engine."""
    if resolve_strategy_preset(preset) == PRESET_LEGACY_V125:
        return None
    return ChampionRules()
