# COMPAT (template)

Assumptions shared with BackTestMomentum FMS:

- Price basis: Adj Close when present, else Close
- FX: USDKRW / JPYKRW / HKDKRW, ffill only
- Calendar: native as-of harmonize (no trailing invent)
- Tradeability: TR/prev_close >30% (63d); downside `(low/MED3(close)_t)-1 < -7%` ≥4/20d → `Tradeable=False` + `Filter_Status` (Momentum v5.1.0; FMS not overwritten)
- Absolute alive_pullback score (pure float; not watchlist-relative Z)
- Action cuts (BackTest v1.20.0 stable baseline): FMS ≥7.5 → 300k; ≥4.5 → 200k; &lt;1.5 → exit; else hold (Tradeable=False → hold). Production entry gate = `gate_none` (lab may inject `gate_vol_cap`). These cuts are BackTest-owned; Momentum v5.3.0 no longer defines action cuts.

If Momentum differs on any bullet, **do not** compare absolute FMS levels — validate with goldens and rank correlation on a shared panel.
