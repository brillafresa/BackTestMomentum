# 금융 모멘텀 전략 (일일 적립식 모델) — N2 / v1.22.0

이 문서는 **프로덕션 기본 전략(N2)** 의 규칙과 상태전이를 기술합니다. Momentum 앱·엑셀 매크로 이식의 Single Source of Truth입니다. 앱 버전은 `src/metadata.py` (`APP_VERSION`)를 따릅니다.

## 0. 개요 및 v1.20.0 → N2 변경

FMS 수식은 **`alive_pullback_v5` 유지**. Step 3B–5 검증에서 엔진 규칙만 바꾼 **N2**(`900k/600k`, 슬롯 25, 종가 −12%→익일 시가 하드스탑)를 프로덕션 기본으로 승격했습니다.

| 항목 | v1.20.0 | N2 (v1.22.0 기본) | 채택 근거 (요약) |
|---|---|---|---|
| 일일 적립 | 30만 / 20만 | **90만 / 60만** | 초기자본 3억 기준 0.3% / 0.2%; Full·OOS에서 자본 효율↑ |
| ACCUM 슬롯 | 100 | **25** | 포화 시 강제순환으로 상위 FMS 집중 |
| 하드스탑 −12% | 장중 Low 즉시 | **종가 확정 → 익일 시가** | 실전 체결 모델; Step 4.5 N2 Calmar 우위 |
| 트레일 ±7% | 장중 Low 50% | **동일** | N2에서 변경하지 않음 |
| 장중 HS 가드 −20% | 없음 | **없음** (opt-in만) | Step 5는 Full Calmar를 낮춤 → 미적용 |
| FMS | `alive_pullback_v5` | **동일** | 수식 교체 없이 엔진만 개선 |

Opt-in 파라미터(`accum_*`, `max_positions`, `hard_stop_mode`, `force_liq_on_cap`, `intraday_hard_stop_guard_pct`, `trailing_stop_mode` 등)는 랩·회귀용으로 유지됩니다.

---

## 1. 투자 유니버스 (동적 생성)

### 마스터 리스트 vs 매일 유니버스

백테스트는 Momentum 라이브 앱처럼 “당일 Finviz 결과 CSV 하나”만 쓰지 않습니다. **넓은 마스터 풀**을 두고, **시뮬레이션 해당 일자까지의 OHLCV만**으로 스크리닝을 다시 돌려 그날의 거래 후보를 만듭니다(미래 데이터 미사용).

*   **`universe/screened_universe.csv` (미국 마스터)**: NASDAQ Trader 공개 파일에서 만든 미국 상장 후보 풀. 갱신: `build_universe.bat` 또는 `python -m src.data.us_listed_universe`.
*   **`universe/korean_universe.csv`** / **`universe/hongkong_universe.csv`**: 마스터에 합쳐집니다.
*   **매일의 거래 후보**: `UniverseSimulator` (`src/logic/universe.py`).

### 스크리닝 기준 (미국 등)

*   **가격**: 종가 ≥ $10 · **거래량**: 63일 평균 ≥ 300,000주 · **SMA50/200**: 종가 ≥ · **분기/반기 수익**: > 0% · **레버리지·인버스 ETF 제외** (Momentum `universe_policy` 미러) · **미국 이력**: SMA200용 봉 충분.

> **한국(`.KS`/`.KQ`) · 홍콩(`.HK`) · 일본(`.T`)**: 미국식 수치 필터 바이패스; 레버리지 제외·데이터 존재만. FMS/사이징은 FX 환산.

### 다국가 휴장일 / native as-of

`harmonize_calendar`는 coverage 미적용(v1.13.16). 백테스트 시작 ≥ `MIN_BACKTEST_START`.

---

## 2. 순위 산정: FMS (`alive_pullback_v5`)

스크리닝 통과 종목은 Momentum **`alive_pullback`** 절대 점수로 순위가 매겨집니다. SSOT: `src/logic/fms_features.py`. 진입: `FMSCalculator.calculate_fms`.

*   US/JP/HK는 원화 환산 가격으로 피처 계산; 현금·적립·청산 임계·equity는 KRW.
*   **Tradeable / Filter_Status**: FMS는 −999로 덮지 않음. 신규 편입 = Top20 **AND** `Tradeable`.
*   절대 컷: 적립 **7.5 / 4.5**, 편출 **1.5** (BackTest 소유).

---

## 3. 상태전이도 (코드 `get_orders` 순서)

Day-T 평가 순서: **① 하드스탑 → ② 트레일링 → ③ Rescue → ④ 추세편출·§3.B 적립 → ⑤ Top-20 신규 → ⑥ force_liquidity(+슬롯 재충전) → ⑦ LIQ 분할매도 → ⑧ BUY 발행**.

```mermaid
stateDiagram-v2
    [*] --> OUT

    state "OUT 미보유" as OUT
    state "ACCUM 적립\nFMS≥7.5→90만 / ≥4.5→60만" as ACCUM_BUY
    state "ACCUM 관망\n1.5≤FMS<4.5 또는 !Tradeable\ntv=0 · 슬롯 점유" as ACCUM_HOLD
    state "LIQ trend_exit\nFMS<1.5 · Rescue 가능" as LIQ_TREND
    state "LIQ force_liquidity\n슬롯≥25 또는 현금부족\nRescue 불가" as LIQ_FORCE

    OUT --> ACCUM_BUY: Top20+Tradeable+tv>0+빈슬롯
    ACCUM_BUY --> ACCUM_HOLD: 밴드하락 / !Tradeable
    ACCUM_HOLD --> ACCUM_BUY: FMS≥4.5+Tradeable
    ACCUM_BUY --> LIQ_TREND: FMS < 1.5
    ACCUM_HOLD --> LIQ_TREND: FMS < 1.5
    ACCUM_BUY --> LIQ_FORCE: force_liq Group1/2
    ACCUM_HOLD --> LIQ_FORCE: force_liq Group1/2
    LIQ_TREND --> ACCUM_HOLD: Rescue FMS≥1.5
    LIQ_TREND --> ACCUM_BUY: Rescue 후 FMS≥4.5+Tradeable
    LIQ_TREND --> OUT: 분할/전량 청산
    LIQ_FORCE --> OUT: 분할/전량 청산 (재편입은 OUT→신규만)

    ACCUM_BUY --> OUT: HS Close-12pct next Open
    ACCUM_HOLD --> OUT: HS Close-12pct next Open
    LIQ_TREND --> OUT: HS Close-12pct next Open
    LIQ_FORCE --> OUT: HS Close-12pct next Open

    ACCUM_BUY --> ACCUM_BUY: Trail +7/-7 50pct
    ACCUM_HOLD --> ACCUM_HOLD: Trail +7/-7 50pct
    LIQ_TREND --> LIQ_TREND: Trail +7/-7 50pct
    LIQ_FORCE --> LIQ_FORCE: Trail +7/-7 50pct
```

**전 상태 공통 이벤트**

1. **트레일링 (±7%, 장중)**: 전일 MED3 ≥ 평단×1.07 이면 감시; Low ≤ HWM×0.93 이면 **당일 즉시 50%** 매도 후 HWM을 당일 기준 MED3로 리셋. 상태(ACCUM/LIQ)는 유지(1주 전량이면 OUT).
2. **하드스탑 (최우선, 종가 −12%)**: Close ≤ 평단×0.88 → 당일 추가 매수 차단, **다음 영업일 시가 전량 청산** → OUT. (`LIQUIDATING` 중에도 동일 적용.)

---

## 4. 매매 규칙 요약

### A. 슬롯 · 자금

| 개념 | 규칙 |
|---|---|
| **ACCUM 슬롯** | 최대 **25**. `ACCUMULATING`만 점유. `LIQUIDATING`·당일 전량 청산(하드/풀트레일)은 슬롯에서 제외 → 같은 날 신규 편입 가능. |
| **전체 보유 수** | ACCUM + LIQ 합. 슬롯 한도와 다름. |
| **force_liq_on_cap** | 기본 **True**: 슬롯 포화 **또는** 현금 부족 시 Priority-3. |

### B. 매수 (신규 · 적립)

*   **신규**: 미보유 · Top20(결합 FMS) · `Tradeable` · tv>0(FMS≥4.5) · 빈 ACCUM 슬롯.
*   **일일 적립** (`Tradeable` 필요):
    *   FMS ≥ 7.5 → **900,000 KRW**
    *   4.5 ≤ FMS < 7.5 → **600,000 KRW**
    *   1.5 ≤ FMS < 4.5 또는 !Tradeable → **0** (관망, 슬롯 유지)
*   +90k 1주 가격 캡: 고티어 99만 / 중티어 69만 초과 시 당일 매수 포기(편출 아님).
*   예수금 부족 시 FMS 높은 순 체결.

### C. 매도 · 위험

**우선순위 1 — 하드스탑**

*   조건: **종가** ≤ 평단 × 0.88.
*   행동: 당일 ACCUM 차단; `execution_price=None` → **익일 시가** 전량 매도.
*   (랩) `intraday_low` / `daily_close` / 장중 가드는 opt-in.

**우선순위 1b — 트레일링**

*   발동: 전일 3일 종가 중앙값 ≥ 평단 × 1.07.
*   트리거: 장중 Low ≤ HWM × 0.93 → 50% 즉시 매도 · HWM 리셋.

**우선순위 2 — 추세 편출 (`trend_exit`)**

*   FMS < 1.5 → `LIQUIDATING`.
*   **Rescue**: `trend_exit`만, 당일 신규 전환 제외, FMS ≥ 1.5 → ACCUM 복구 후 §3.B 컷 적용.

**우선순위 3 — 강제 순환 (`force_liquidity`)**

*   현금 부족 **또는** ACCUM 슬롯 ≥ 25 (`force_liq_on_cap`).
*   Group1(종가 < EMA mid) → Group2(FMS 하위 50%·소액 우선), 하루 최대 10종.
*   **Rescue 불가** (슬롯/현금 핑퐁 방지). 전량 0주 후 삭제 → 재진입은 **미보유 Top20 경로만**.

### D. 분할매도 (`LIQUIDATING`)

*   소형(개시 평가 ≤ 1M): 매일 **200,000 KRW** · 익일 시가.
*   대형: 개시 수량의 **1/20**/일.
*   HS/트레일은 편출 중에도 동일 작동.

---

## 5. 시뮬레이션 프로토콜

*   **시드** (백테스트 전용): 첫 결정일 VOO/QQQ/IAU/102110.KS 각 1,000만 KRW.
*   **결정**: Day T as-of. **체결**: 일반·익일 시가; 장중 트레일/즉시 하드(랩)는 당일 세션 봉이 있을 때만.
*   **장부**: Day T equity는 T+1 시가 체결 전 기록. 같은 날 SELL→BUY 순서.
*   **슬리피지/수수료**: 미반영.

---

## 6. 구현 참조

*   엔진: `src/logic/strategy.py` (`StrategyEngine`), `src/engine/backtester.py`
*   대시보드 실행: `python -m src.main` (전략 인자 없음 → 프로덕션 N2 기본)
*   하니스: `tests/test_n2_production_defaults.py`, v1.20 골든은 `tests/harness/legacy_v120.py` 명시 kwargs
