# COMPAT (template)

Assumptions shared with BackTestMomentum FMS:

- Price basis: Adj Close when present, else Close
- FX: USDKRW / JPYKRW / HKDKRW, ffill only
- Calendar: native as-of harmonize (no trailing invent)
- Tradeability: TR/prev_close >30% (63d); downside `(low/SMA5(close)_t)-1 < -7%` ≥4/20d → FMS = -999 (Momentum v5.0.12)
- Absolute alive_pullback score (not watchlist-relative Z)

If Momentum differs on any bullet, **do not** compare absolute FMS levels — validate with goldens and rank correlation on a shared panel.
