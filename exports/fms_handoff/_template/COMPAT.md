# COMPAT (template)

Assumptions shared with BackTestMomentum FMS:

- Price basis: Adj Close when present, else Close
- FX: USDKRW / JPYKRW / HKDKRW, ffill only
- Calendar: native as-of harmonize (no trailing invent)
- Tradeability: same TR / downside disqualification → FMS = -999
- Absolute alive_pullback score (not watchlist-relative Z)

If Momentum differs on any bullet, **do not** compare absolute FMS levels — validate with goldens and rank correlation on a shared panel.
