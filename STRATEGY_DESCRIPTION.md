# 금융 모멘텀 전략 명세서 (일일 적립식 모델) — v2.1.0

이 문서는 **BackTestMomentum 프로덕션 확정 전략 (`W45D_P4_TrailMid` 챔피언 + T2 트레일 재무장 · 2축 상태 모델 · v2.1.0)** 의 공식 규칙서(Single Source of Truth)입니다.  
코드를 열지 않고 이 문서만 읽어도 전체 전략의 구조·상태전이·수치 규칙을 이해할 수 있도록 실제 구현(`src/logic/strategy.py`, `src/logic/champion_engine.py`, `src/logic/trailing_rearm.py`, `src/logic/champion_rules.py`, `src/logic/universe.py`, `src/engine/backtester.py`)과 일치하게 작성되었습니다.

`v2.0.0` 프리셋은 최초 발화 이후에도 다음 날 `+10%`만으로 다시 무장하는 **B0 다중 발화** 챔피언을 비트 단위로 동결합니다. `legacy_v125` 프리셋(`--strategy-preset legacy_v125`)은 v1.25.0 규칙(§6)을 비트 단위로 재현하며, 해당 규칙은 본 문서의 **부록 A** 에 보존합니다.

---

## 1. 전략 개요 및 2축 상태 모델 (`SlotStatus` × `ActionStatus`)

### 1.1 전략 핵심 철학
- **신호 (FMS)**: 미국·한국·홍콩(·일본) 멀티마켓 유니버스에서 1차 사전필터를 통과한 종목에 대해 Momentum v5 **`alive_pullback_v5`** 절대 점수(FMS)와 거래 가능 여부(`Tradeable`)를 매일 산출합니다.
- **자금 배분 (v2.0.0)**: 상위 25개 슬롯(`IN`)을 유지하면서 **자산(equity)에 비례한 동적 예산**으로 매일 적립합니다. 고티어는 `max(90만, 자산×0.40%)`, 중티어는 `max(60만, 자산×0.27%)` 입니다. 종목당 원화 원가는 `max(900만, 자산×4.5%)` 로 제한합니다.
- **시장 레짐 방어 (v2.0.0)**: 시장 폭(breadth) 브레이크와 시장별 원화 지수 게이트(VOO·KOSPI 프록시)가 신규 편입과 적립을 조절합니다.
- **단순·명확한 퇴출과 재편입**: 모든 정원 외 종목(`WATCH`, `SELL_TREND`, `SELL_FORCE`)은 **단일 `IN` 편입 게이트**(Top-20 + FMS ≥ 4.5 + Tradeable + 단가상한 + 빈 슬롯 + 레짐 게이트 NORMAL)로만 진입·재편입(`readmit`)합니다. 1.5 자동 복귀(Rescue) 구조는 없습니다.

### 1.2 2축 분리 상태 모델 (`SlotStatus` × `ActionStatus`)
모든 종목의 상태는 **1축: 정원 소속(`slot`)** 과 **2축: 당일 매매 행동(`action`)** 의 두 직교 축으로 정의됩니다.

| 1축: 정원 소속 (`SlotStatus`) | 2축: 매매 행동 (`ActionStatus`) | 레거시 `PositionStatus` 매핑 | 실제 동작 및 조건 |
| :--- | :--- | :--- | :--- |
| **`IN`** (25슬롯 정원 내 · 슬롯 1 점유) | **`BUY`** (적립 매수) | `ACCUMULATING` (`in_action=BUY`) | `FMS >= 4.5` **AND** `Tradeable=True` **AND** 레짐 게이트 `NORMAL` **AND** 예산 > 0 **AND** 1주 단가상한 통과 → 동적 예산만큼 익일 시가 적립 |
| **`IN`** (25슬롯 정원 내 · 슬롯 1 점유) | **`HOLD`** (적립 보류) | `ACCUMULATING` (`in_action=HOLD`) | `1.5 <= FMS < 4.5` **OR** `Tradeable=False` **OR** 단가상한 초과 **OR** 당일 트레일링 매도 발생 **OR** 레짐 `BRAKE_ZERO` **OR** 종목당 원가 상한 소진 **OR** `FMS` 결측 → 슬롯·잔고 유지, 매수 0원 |
| **`OUT`** (정원 외 · 슬롯 0) | **`SELL_TREND`** (추세편출) | `LIQUIDATING` (`reason=trend_exit`) | `FMS < 1.5` 이탈 → 분할매도 진행 중 (`1.5` 자동 복귀 없음) |
| **`OUT`** (정원 외 · 슬롯 0) | **`SELL_FORCE`** (강제순환) | `LIQUIDATING` (`reason=force_liquidity`) | 현금 부족 또는 `IN >= 25` 포화 시 Group 1/2 선정 → 분할매도 진행 중 (당일 `entry2` 재편입 금지) |
| **`OUT`** (정원 외 · 슬롯 0) | **`WATCH`** (미보유/관찰) | 미보유 (`None` 또는 0주) | 잔고 0주 (초기 미보유, 분할매도 완료, 하드스탑 `-12%` 전량 청산, 1주 트레일링 청산) |

> **직관적 요약**
> - **`IN` 정원(최대 25개)** 은 "계속 보유할 자격이 있는 핵심 종목"만 차지합니다. `BUY`와 `HOLD`는 같은 `IN` 정원 안에서 당일 추가 매수 여부만 다릅니다.
> - **`OUT` 축(슬롯 0)** 은 "정원 밖" 종목입니다. 분할매도 중인 `SELL_TREND`/`SELL_FORCE`와 잔고 0주인 `WATCH`가 모두 `OUT` 축에 속하며, **`IN`으로 들어오는 문은 단 하나(통합 편입·`readmit` 게이트)** 뿐입니다.
> - 전체 보유 종목 수(`len(positions)`)는 `IN + SELL_TREND + SELL_FORCE`이므로 일시적으로 25개를 넘을 수 있으나, **`IN` 슬롯 수만 항상 25 이하**로 관리됩니다.
> - **하드스탑 1박 과도기**: Day T 종가 확정(`Close <= 평단 × 0.88`) 시 해당 `IN` 슬롯은 **당일 즉시 반환**되어 같은 날 신규 편입 계산에서 빈 슬롯으로 쓰이지만, 실제 `OUT / WATCH` 전환(포지션 삭제)은 **Day T+1 시가 체결 시점**에 일어납니다. 체결 전까지 잔고는 `positions`에 남아 있습니다.

### 1.3 v1.25.0 → v2.0.0 변경 요약

| 항목 | v1.25.0 (`legacy_v125`, 부록 A) | v2.0.0 프로덕션 (`W45D_P4_TrailMid`) |
| :--- | :--- | :--- |
| 일일 적립 예산 | 고정 90만 / 60만 원 | **동적**: 고티어 `max(90만, 자산×0.40%)`, 중티어 `max(60만, 자산×0.27%)` |
| 종목당 원가 상한 | 없음 | **`max(900만, 자산×4.5%)`** (보유 원가 기준, 잔여 여유분만큼만 적립) |
| 트레일링 무장 | 평단 `+7%` | **평단 `+10%`** |
| 트레일링 트리거 | HWM `-7%` | HWM `-7%` (동일) |
| 트레일링 매도량 | 50% (`int(shares × 0.5)`, 최소 1주) | **40%** (`ceil(shares × 0.40)`, 최소 1주) |
| 트레일링 후 재매수 | 허용 | **금지** (보유 종료 시까지) |
| 홍콩(`.HK`) | 유니버스 포함 | **신규 매수·브레드스 분모 제외** |
| 시장 폭 브레이크 | 없음 | **`breadth_trend`**: MA5 < MA60 & 최소 비율 3% / 최소 15종목 |
| 시장별 지수 게이트 | 없음 | **VOO(원화) · 102110.KS SMA 50/100 3단계** (브레드스와 `max` 결합) |
| 하드스탑 (`-12%`) | 종가 확정 → 익일 시가 전량 | 동일 |
| `IN` 최대 슬롯 | 25 | 25 |
| `OUT` / Rescue 규칙 | `FMS ≥ 1.5` 자동 구조 폐지 · 통합 `readmit` | 동일 |
| 상태 표현 | 2축 분리 모델 + 하위 호환 | 동일 |

### 1.4 v2.0.0 → v2.1.0 변경 요약

| 항목 | v2.0.0 (`W45D_P4_TrailMid` B0, 동결) | v2.1.0 프로덕션 (T2 재무장) |
| :--- | :--- | :--- |
| 최초 트레일 발화 | `+10%` 무장, `Low <= HWM×0.93`, `ceil(40%)`, 재매수 금지 | 동일 |
| 부분 체결 후 재무장 | 다음 거래일 `직전 3일 중앙값 >= 평단×1.10`이면 즉시 재무장 | **`직전 3일 중앙값 > prev_hwm` AND `>= 평단×1.10`**. 중앙값이 `prev_hwm`과 같으면 재무장하지 않음 |
| `prev_hwm` | 없음 | 발화 당일 트리거에 쓴 HWM. 재발화 시 그날 HWM으로 교체. 전량 청산 시 삭제 |
| 비무장 중 HWM | 직전 3일 중앙값으로 추적 | 동일 (리셋 후 MED3 추적 유지) |
| 트레일 후 추가 매수 | 전량 청산 전까지 금지 | 동일 |

---

## 2. 상태전이도 (State Transition Diagram)

아래 다이어그램은 모든 상태와 전이 조건을 나타냅니다. 레짐 게이트가 `NORMAL`이 아니면 `WATCH`·`SELL_*` → `IN` 전이가 차단됩니다.

```mermaid
stateDiagram-v2
    [*] --> WATCH

    state "IN 축 (25슬롯 정원 소속)" as IN_AXIS {
        state "IN / BUY (적립 매수)\nFMS>=7.5: max(90만, 자산0.40pct)\nFMS>=4.5: max(60만, 자산0.27pct)" as IN_BUY
        state "IN / HOLD (적립 보류)\n1.5<=FMS<4.5 또는 !Tradeable\n또는 단가상한초과 / 레짐 BRAKE_ZERO\n또는 원가상한소진 / 트레일 당일" as IN_HOLD

        IN_BUY --> IN_HOLD: "FMS<4.5 / !Tradeable / 단가상한초과 / 레짐 ZERO"
        IN_HOLD --> IN_BUY: "FMS>=4.5 & Tradeable & 단가상한통과 & 레짐 NORMAL"
        IN_BUY --> IN_HOLD: "장중 트레일링 40pct 매도 + HWM 리셋 (잔여>0, 당일 매수차단)"
        IN_HOLD --> IN_HOLD: "장중 트레일링 40pct 매도 + HWM 리셋 (잔여>0)"
    }

    state "OUT 축 (슬롯 0 - 1.5 자동구조 없음)" as OUT_AXIS {
        state "OUT / WATCH (미보유 - 0주)" as WATCH
        state "OUT / SELL_TREND (추세편출)\nFMS<1.5 이탈 - 분할매도 중" as SELL_TREND
        state "OUT / SELL_FORCE (강제순환)\nGroup 1/2 선정 - 분할매도 중" as SELL_FORCE

        SELL_TREND --> SELL_TREND: "일일 분할매도 / 장중 트레일링 40pct (잔여>0)"
        SELL_FORCE --> SELL_FORCE: "일일 분할매도 / 장중 트레일링 40pct (잔여>0)"
        SELL_TREND --> WATCH: "분할매도 완료 / 하드스탑 -12pct / 1주 트레일 청산"
        SELL_FORCE --> WATCH: "분할매도 완료 / 하드스탑 -12pct / 1주 트레일 청산"
    }

    WATCH --> IN_BUY: "신규편입 (Top20 & FMS>=4.5 & Tradeable & 단가상한 & 빈슬롯 & 레짐 NORMAL)"
    SELL_TREND --> IN_BUY: "readmit (동일 통합 게이트 - 대기 분할매도 취소)"
    SELL_FORCE --> IN_BUY: "익일+ readmit (동일 통합 게이트 - 당일 entry2 금지)"

    IN_BUY --> SELL_TREND: "추세이탈 (FMS < 1.5)"
    IN_HOLD --> SELL_TREND: "추세이탈 (FMS < 1.5)"
    IN_BUY --> SELL_FORCE: "강제순환 (현금부족 또는 IN>=25, Group 1/2)"
    IN_HOLD --> SELL_FORCE: "강제순환 (현금부족 또는 IN>=25, Group 1/2)"

    IN_BUY --> WATCH: "하드스탑 Close<=평단x0.88 (익일시가 전량, 당일 슬롯반환) / 1주 트레일 청산"
    IN_HOLD --> WATCH: "하드스탑 Close<=평단x0.88 (익일시가 전량, 당일 슬롯반환) / 1주 트레일 청산"
```

---

## 3. 일일 의사결정 및 체결 파이프라인 (Day T 실행 순서)

매 영업일(Day T) `Backtester.run()`과 `ChampionStrategyEngine.get_orders()`는 아래 순서로 실행됩니다(미래 데이터 참조 금지).

### 개장 시점 (Step 0): 전일 대기 주문(Next-Open) 체결
1. 전일(T-1) 종가 기준 발행된 대기 주문(`_pending_orders`) 중 **Day T에 해당 종목의 실제 거래 봉(`has_bar_on`)이 존재하는 주문만** Day T **시가(Open)** 로 체결합니다. (휴장 종목 주문은 대기열에 유지.)
2. 체결 우선순위: **모든 `SELL` 먼저 체결하여 현금 확보 → 이후 `BUY`를 FMS 내림차순으로 체결**합니다. 현금이 부족한 `BUY` 주문은 건너뜁니다.
3. 전량 매도(`shares == 0`)된 종목은 `positions`에서 즉시 삭제되어 `OUT / WATCH`가 됩니다(0주 유령 포지션 불가).

### 장 마감 평가 전처리 (Day T 컨텍스트)
- **시장 폭 브레이크 (`breadth_trend`)**: 당일 유효 FMS 종목 중 **HK 제외** 집합에서 `FMS >= 4.5 AND Tradeable` 비율을 계산해 일일 이력에 추가합니다. `MA5(폭) < MA60(폭)` 이면 `cooling`, 폭 비율 `< 3%` 또는 종목 수 `< 15`이면 `below_floor` 입니다. `cooling AND below_floor` → `BRAKE_ZERO`, 한쪽만 → `BRAKE_HALF`, 둘 다 아니면 `NORMAL`. 이력이 `MA5` 길이 미만이면 `cooling`은 거짓입니다.
- **시장별 지수 게이트 (`market_index_gate`)**: `USA` = VOO 원화 환산 종가, `KOR` = 102110.KS 종가 (as-of). 종가 `< SMA50` 이면 `BRAKE_HALF`, 추가로 `< SMA100`이면 `BRAKE_ZERO` (데이터 부족 시 `NORMAL`).
- **유효 게이트 (`effective gate`)**: 종목별 게이트 = `max(시장 폭 상태, 해당 시장 지수 상태)` (`NORMAL < BRAKE_HALF < BRAKE_ZERO`).
- **자산 평가 (`equity`)**: `현금 + Σ(보유 수량 × 당일 종가 × 원화 환율)`. 동적 예산과 원가 상한의 기준이 됩니다.

### 장 마감 평가 (Steps 1~5)
모든 보유 `IN` 종목의 당일 `in_action`을 `HOLD`로 초기화한 뒤 아래 5단계를 순차 실행합니다.

| 단계 | 처리 내용 | 상태·슬롯 변화 |
| :---: | :--- | :--- |
| **Step 1** | **장중·종가 리스크 스탑 (보유 전 종목, 당일 거래 봉 존재 시)**<br>① **하드스탑**: `Close <= 평단 × 0.88` → 익일 시가 전량 매도 예약(`execution_price=None`), 당일 매수 차단.<br>② **트레일링 스탑**: 직전일 3일 종가 중앙값 `>= 평단 × 1.10` 무장 상태에서 `Low <= HWM × 0.93` → **당일 장중 즉시 40% 반매도**(최소 1주) + HWM을 체결 기준 직전일 3일 중앙값으로 리셋, 당일 매수 차단, **재매수 잠금 등록**. | 하드스탑 또는 1주 트레일링 전량 청산 시 **당일 `IN` 슬롯 즉시 반환** (`positions_to_close_intraday` 등록). 잔여 수량 트레일링은 `slot` 유지(`IN/HOLD` 또는 `OUT/SELL_*`). |
| **Step 2** | **추세이탈 & 기존 `IN` 적립 평가**<br>① `IN` 종목 중 유한 `FMS < 1.5` → `OUT / SELL_TREND` 전환(분할매도 시작 평가액·수량 고정).<br>② 남은 `IN` 종목의 동적 예산 산정 (§4.3) + 레짐·원가상한 + 1주 단가상한 검사 → 통과 시 `IN / BUY` (`potential_buys` 편입), 미통과 시 `IN / HOLD`. | 추세이탈 종목은 즉시 슬롯 반환(`OUT / SELL_TREND`). |
| **Step 3** | **`entry1` 신규 편입 & 재편입 (`readmit`)**<br>빈 `IN` 슬롯(`25 - 현재 IN 수`)만큼 유니버스를 FMS 내림차순 스캔.<br>후보가 `WATCH`(미보유) 또는 `SELL_TREND`/`SELL_FORCE`(보유 중)이며 **통합 게이트**(§4.4) 통과 시 편입. | `WATCH → IN / BUY` (`new_buys`),<br>`SELL_* → IN / BUY` (`readmit`, 분할매도 상태 초기화 + `potential_buys` 편입). |
| **Step 4** | **강제순환 (`force_liquidity`) & `entry2` 슬롯 리필**<br>예상 현금(`현금 + 장중 매도대금 + 기존 OUT 일일 매도 예상액`) < 필요 매수금(`is_short_cash`), **또는** `IN >= 25` (`force_liq_on_cap=True`)이면 발동.<br>① **Group 1** → **Group 2** 순으로 일 최대 10종을 `OUT / SELL_FORCE`로 전환.<br>② 확보된 빈 슬롯에 대해 `entry2` 신규/`readmit` 재실행 (**당일 추방 종목 `displaced_today`는 제외**). | 선정 종목은 `IN → OUT / SELL_FORCE` 전환 및 `potential_buys`에서 제거. `entry2`로 즉시 더 강한 종목으로 교체. |
| **Step 5** | **최종 주문 발행 & 대기열 정합화**<br>① `OUT / SELL_*` 종목(당일 거래 봉 존재 시)의 익일 시가 분할매도 주문 발행 + `liquidation_days_passed += 1`.<br>② `potential_buys + new_buys`의 익일 시가 `BUY` 주문을 **FMS 내림차순**으로 발행.<br>③ 장중 트레일링 주문은 당일 즉시 체결, 나머지는 익일 시가 대기열에 등록. `_reconcile_pending_with_positions()`로 **`readmit`된 종목의 기존 대기 분할매도 주문 및 `SELL_*` 전환 종목의 기존 대기 매수 주문을 즉시 취소**. | Day T 장부(`history`, `holdings`, `status_events`)는 **T+1 시가 체결 전 기준**으로 기록. |

---

## 4. 세부 수치 규칙 명세

### 4.1 1차 투자 유니버스 사전필터 (`UniverseSimulator`, `src/logic/universe.py`)

백테스트는 매일 해당 날짜(Day T)까지의 과거 데이터만 사용해 거래 가능 후보를 동적 재구성합니다.

| 시장 구분 | 적용 규칙 | 비고 |
| :--- | :--- | :--- |
| **미국 (US)** | 아래 **6개 수치 조건 모두 통과** + 최소 이력 **200거래일**(`current_idx >= 200`)<br>1. `Close >= $10.0`<br>2. 63거래일 평균 거래량 `>= 300,000주`<br>3. 분기 수익률 `Perf_Q = Close_t / Close_{t-63} - 1 > 0%`<br>4. 반기 수익률 `Perf_H = Close_t / Close_{t-126} - 1 > 0%`<br>5. `Close >= SMA50` (50거래일 단순이동평균)<br>6. `Close >= SMA200` (200거래일 단순이동평균) | 등호 포함(`>=`) 주의: 가격·거래량·SMA50/200은 이상, `Perf_Q`/`Perf_H`는 엄격 초과(`>`). |
| **한국·홍콩·일본**<br>(`.KS`, `.KQ`, `.HK`, `.T`) | 미국식 6개 수치 필터 **전면 바이패스**.<br>최소 이력 **63거래일**(`current_idx + 1 >= 63`, FMS 최소 구간) 충족 시 통과. | Momentum FREE 실전 유니버스 구성과 동일. **단, 홍콩(`.HK`)은 v2.0.0에서 매수·브레드스 대상에서 제외(§4.7).** |
| **전 시장 공통 제외** | **레버리지·인버스 ETF 제외** (`src/logic/universe_policy.py` — Momentum `core/universe_policy.py` 바이트 미러).<br>마지막 거래일로부터 5캘린더일 초과 공백 종목 제외. | US denylist + KRX 추적배수 CSV 기준. |

### 4.2 순위(FMS) 및 거래 가능성(`Tradeable`) (`src/logic/fms_features.py`)
- **FMS 수식**: Momentum **`alive_pullback_v5`** 순수 실수 점수(`-999` 덮어쓰기 없음). 모든 외화 종목은 `fx_loader` 환율(USDKRW / JPYKRW / HKDKRW)로 원화 환산 후 피처를 계산합니다.
- **`Tradeable` / `Filter_Status`** (`tr_v4_tradeable_tr30_med3_dd07x4`): 아래 두 위험 조건 중 하나라도 해당하면 `Tradeable = False`로 분류됩니다.
  1. 최근 63거래일 내 일일 변동폭 `TR / prev_close > 30%` 발생.
  2. 최근 20거래일 중 3일 종가 중앙값 대비 장중 저가 급락 `(Low_t / MED3(Close)_t) - 1 < -7%`가 **4회 이상** 발생.
- **`Tradeable = False`의 효과**: 신규 편입·`readmit` 및 기존 `IN` 종목의 당일 적립 매수(`BUY`)가 차단(`IN / HOLD`)됩니다. 단, 추세이탈(`FMS < 1.5`) 판정 자체는 순수 FMS만 보며 `Tradeable`을 무시합니다.

### 4.3 적립 매수 — 동적 예산 · 원가 상한 · 1주 단가상한

**(가) 동적 예산 (`ChampionRules.dynamic_budget_equity_pct = (0.0040, 0.0027)`)**

| 조건 | 기본 예산 (`base`) | 레짐 게이트 반영 후 (`target_value`) |
| :--- | :--- | :--- |
| `FMS >= 7.5` **AND** `Tradeable=True` | `max(900,000, 자산 × 0.40%)` | 게이트 `NORMAL` → `base` / `BRAKE_HALF` → `base × 0.5` / `BRAKE_ZERO` → **0** |
| `4.5 <= FMS < 7.5` **AND** `Tradeable=True` | `max(600,000, 자산 × 0.27%)` | 동일 |
| `1.5 <= FMS < 4.5` **OR** `Tradeable=False` | **0** | 해당 없음 (`IN / HOLD`) |
| `FMS < 1.5` (유한값) | **0** | 해당 없음 (`OUT / SELL_TREND`) |

- 자산 3억 원 기준 고티어 `max(900,000, 1,200,000) = 1,200,000`, 중티어 `max(600,000, 810,000) = 810,000` 입니다.
- 자산이 약 2.25억 원(고티어) / 약 2.22억 원(중티어) 이하이면 각각 최저액인 90만 원 / 60만 원으로 수렴합니다.
- **HK 종목**(`.HK`)은 예산이 0입니다.
- **트레일링 후 재매수 잠금**: 해당 종목이 트레일링 매도를 한 적이 있으면 보유가 끝날 때까지 예산 0입니다(`no_rebuy_after_trailing`).

**(나) 종목당 원가 상한 (`max_position_cost_krw = 9,000,000`, `dynamic_cap_equity_pct = 0.045`)**
- 상한 `cap = max(900만, 자산 × 4.5%)` 입니다. 자산 3억 원 기준 `cap = 1,350만`입니다.
- **보유 종목**에 한해 `remaining = cap - 보유 원가(KRW)` 를 계산합니다.
  - `remaining <= 0` → 예산 0 (`IN / HOLD`).
  - `remaining < 기본 예산` 이고 `1주 원화가 > remaining` → 예산 0.
  - 그 밖의 `remaining < 기본 예산` → 예산을 `remaining`으로 **축소**하여 적립.
- **신규 편입 종목**(미보유)에는 원가 상한을 적용하지 않습니다.

**(다) 1주 단가상한 (`+9만 원` 예외)**
- 원칙: `Day T 종가(원화) <= target_value + 90,000 KRW`. 이 검사는 **축소 전 원래 예산 기준**으로 수행합니다(`_ctx_unclamped_tv`).

| 조건 (자산 3억 원 기준) | 1주 단가상한 (`예산 + 9만`) | 결과 상태 |
| :--- | :---: | :---: |
| 고티어 예산 1,200,000 KRW | 1,290,000 KRW | 1주 원화가 이하 → `IN / BUY`, 초과 → `IN / HOLD` |
| 중티어 예산 810,000 KRW | 900,000 KRW | 1주 원화가 이하 → `IN / BUY`, 초과 → `IN / HOLD` |

- **체결 수량 계산 (백테스터)**: `qty = int(예산 / 1주 원화가)`. `qty = 0`인 `BUY`는 `1주 원화가 <= 예산 + 9만`일 때만 1주로 매수하고, 그 밖에는 건너뜁니다. 예산 0 이하 주문은 항상 무시합니다.
- `target_value = 0`인 `HOLD` 종목에는 예외가 적용되지 않으며 매수 주문을 발행하지 않습니다.

### 4.4 통합 편입 · 재편입 (`readmit`) 게이트

`OUT` 축의 `WATCH`(미보유), `SELL_TREND`, `SELL_FORCE`(전일 이전 추방)는 모두 아래 **6개 조건을 동시에 통과**해야 `IN / BUY`로 진입합니다.

1. **빈 `IN` 슬롯 존재**: `현재 IN 수 < 25` (당일 하드스탑·1주 트레일링 청산 종목은 슬롯에서 즉시 제외).
2. **결합 풀 Top-20 순위**: `(현재 IN 보유 종목 ∪ 당일 이미 승인된 신규/`readmit` 종목 ∪ 후보 1종목)` 내부에서 후보의 FMS 순위가 **20위 이내** (`NEW_ENTRY_RANK_LIMIT = 20`).
3. **`Tradeable = True`**, **`FMS >= 4.5`**, 그리고 **예산 > 0** (`target_value > 0`).
4. **레짐 게이트 `NORMAL`**: 종목별 `effective gate`(§3) 가 `NORMAL`이어야 합니다. `BRAKE_HALF`·`BRAKE_ZERO` 모두 신규 편입과 `readmit`을 차단합니다.
5. **원가 상한 및 1주 단가상한 통과** (§4.3).
6. **당일 추방 금지**: 당일 Step 4 `force_liquidity`로 `SELL_FORCE` 전환된 종목(`displaced_today`)은 같은 날 `entry2` 재편입이 차단됩니다. 익일부터는 동일한 통합 게이트로 `readmit` 가능합니다.
7. **HK 제외**: `.HK` 종목은 신규 편입과 `readmit` 모두 차단됩니다.

- **`readmit` 실행 시 효과**: `OUT / SELL_*` 종목이 위 게이트를 통과하면 즉시 `IN / BUY`로 복귀(`liquidation_*` 초기화), 당일 분할매도를 중단하고 전일 대기 중이던 익일 시가 분할매도 주문도 자동 취소하며, 당일 `potential_buys`에 편입되어 익일 시가 적립 매수를 실행합니다.

### 4.5 리스크 스탑 (하드스탑 & 트레일링 스탑)

| 구분 | 발동 조건 | 체결 시점 및 가격 | 매도 수량 | 상태·슬롯 영향 |
| :--- | :--- | :--- | :--- | :--- |
| **하드스탑 (최우선)** | `Day T 종가(Close) <= 평단 × 0.88` (`-12%`) | **익일(T+1) 시가(Open)** | 보유 **전량 (100%)** | 당일 매수 차단 + **당일 `IN` 슬롯 즉시 반환** → 익일 체결 후 `OUT / WATCH`. (`OUT / SELL_*` 중에도 동일 적용) |
| **트레일링 스탑** | ① **최초 무장**: `직전일 3일 종가 중앙값 >= 평단 × 1.10` (`+10%`, 최초 매수일 이후 종가만 사용)<br>② **재무장 (v2.1.0 T2, 부분 체결 이후)**: `직전일 3일 종가 중앙값 > prev_hwm` **그리고** `>= 평단 × 1.10`. 중앙값이 `prev_hwm`과 **같으면 재무장하지 않음**<br>③ **발동**: 무장 상태에서 `Day T 장중 저가(Low) <= HWM × 0.93` (`-7%`) | **당일(T) 장중 즉시**<br>체결가: `min(Day T 시가, HWM × 0.93)` | **40% 반매도**<br>`min(shares, max(1, ceil(shares × 0.40)))` | 당일 매수 차단 + **재매수 잠금(`no_rebuy_after_trailing`)** + 체결 후 **그날 트리거 HWM을 `prev_hwm`에 저장**하고 **HWM을 당일 기준 직전 3일 중앙값으로 리셋**.<br>- 잔여 > 0: 기존 `slot` 유지. 비무장 동안에도 HWM은 MED3로 계속 추적. 전량 청산 전까지 추가 매수 금지.<br>- 1주 전량 청산: `OUT / WATCH` + **당일 슬롯 즉시 반환** + `prev_hwm`·트레일 상태 삭제. |

- **HWM 갱신**: 트레일링 미발동(또는 잔여 수량 보유) 상태에서 `직전일 3일 종가 중앙값 > highest_3d_median`이면 HWM을 상향 갱신합니다. T2 비무장 구간에서도 동일합니다.
- **당일 재발화 없음**: 트레일 결정은 `get_orders`에서 한 번만 하고, 체결·HWM 리셋·`prev_hwm` 기록은 그 결정 이후에 수행합니다. 같은 날 다시 발화하지 않습니다.
- **수치 예시 (트레일링)**: 평단 $100, 보유 10주. 직전 3일 종가 `[118, 120, 122]` → 중앙값 $120 (`>= $110` 무장, HWM = $120). 익일 트리거가 `$120 × 0.93 = $111.60`. 당일 장중 저가가 `$110`(시가 `$115`)을 찍으면 즉시 `4주`(`ceil(10 × 0.40)`)를 `$111.60`에 매도하고, 잔여 6주는 `IN / HOLD` 유지 + `prev_hwm = 120` + HWM 리셋 + 재매수 잠금. 이후 중앙값이 `$120`이면 재무장하지 않고, `$120`을 넘기면서 `$110` 이상일 때만 다시 무장합니다.
- **`v2.0.0` 동결**: `--strategy-preset v2.0.0`은 부분 체결 다음 날 `+10%`만으로 재무장하는 B0 다중 발화입니다.

### 4.6 강제순환 (`force_liquidity`) — Group 1 / Group 2

- **발동 조건**: Step 3 종료 시점에 **`예상 현금 < 필요 매수금 (is_short_cash)`** 또는 **`IN 슬롯 수 >= 25 (is_full & force_liq_on_cap=True)`**.
- **대상 풀**: 당일 스탑·매수차단 대상이 아닌 **전체 `IN` 종목** (`BUY`와 `HOLD` 모두 포함).
- **선정 우선순위 및 종료 조건** (`is_short_cash`와 `is_full`이 모두 해소되거나, 당일 **Group 1 + Group 2 합산 10종목** 도달 시 중단):
  1. **Group 1 (중심선 이탈)**: `EMA50`·`EMA20`이 모두 유효하고 `Day T 종가 < (EMA50 + EMA20) / 2`인 종목을 **최근 1개월 수익률 `r1m = Close_t / Close_{t-21} - 1` 오름차순(약세 우선)** 으로 선정. *(단, `Tradeable=False`이면서 `Close > midpoint`인 종목은 Group 1에서 제외.)*
  2. **Group 2 (FMS 하위 50% · 소액 우선)**: Group 1 이후에도 여전히 `is_short_cash` 또는 `is_full`이고 누적 선정 `< 10`이면, 남은 `IN` 종목의 유한 FMS 중앙값을 계산해 **`FMS < IN 중앙값`** 인 종목을 **당일 원화 평가액 오름차순**(동률 시 티커 알파벳순)으로 선정.
- **결과**: 선정 종목은 `OUT / SELL_FORCE`로 전환되고 `potential_buys`에서 제외되며, 당일 예상 분할매도 대금이 `current_projected_cash`에 가산됩니다. 당일 선정 종목은 `displaced_today`에 기록되어 같은 날 `entry2` 재편입이 차단됩니다.
- **레짐 게이트와의 관계**: 레짐 게이트는 강제순환 **대상 선정을 바꾸지 않습니다**. 신규 편입·재편입 차단과 적립 예산 축소만 담당합니다.

### 4.7 분할매도 (`OUT / SELL_TREND`, `OUT / SELL_FORCE`)

분할매도 방식은 **`IN → OUT` 전환 시점의 원화 평가액(`liquidation_start_total_val`)과 시작 수량(`liquidation_start_shares`)으로 최초 1회 고정**되며, 이후 시세가 변해도 소형/대형 모드가 바뀌지 않습니다.

| 규모 구분 (전환 시점 평가액) | 일일 매도 규모 (익일 시가) | 잔량·예외 규칙 |
| :--- | :--- | :--- |
| **소형 (`<= 1,000,000 KRW`)** | 매일 **200,000 KRW** 상당 | - 당일 잔여 평가액 `< 200,000 KRW`이면 전량 매도.<br>- 익일 시가 기준 1주 가격이 `>= 200,000 KRW`여도 **최소 1주** 매도하여 청산 진행 보장. |
| **대형 (`> 1,000,000 KRW`)** | 매일 **`ceil(시작 수량 / 20)`주** (최소 1주) | - 최대 20거래일 균등 분할. 20일차(`liquidation_days_passed + 1 >= 20`)에는 잔량 전량 매도. |

- **휴장일 처리**: 해당 종목의 거래 봉이 없는 날(휴장일)에는 분할매도 주문을 발행하지 않으며 `liquidation_days_passed`도 증가시키지 않습니다.

---

## 5. 시뮬레이션 프로토콜 및 코드 참조

### 5.1 백테스트 실행 규약
- **초기 시드 (백테스트 전용)**: 초기 스냅샷(`initial_snapshot_path`)이 지정되지 않은 기본 시뮬레이션에서는 첫 결정일에 `VOO`, `QQQ`, `IAU`, `102110.KS` 각 1,000만 원씩 초기 매수 주문을 주입합니다. (연구 러너는 `seed_symbols=[]` 로 고정합니다.)
- **지수 게이트 입력**: `VOO`(`Adj Close` × 원/달러 환율, as-of ffill)와 `102110.KS`(`Adj Close`)를 저장소에서 읽어 `Backtester.run()` 시작 시 주입합니다. 입력이 없으면 지수 게이트는 `NORMAL`로 동작하며 경고를 기록합니다.
- **다국가 휴장일 / `as-of` 규칙**: `harmonize_calendar`는 종목별 고유 거래일 기준 `as-of` 정렬을 사용합니다(coverage 탈락 없음). 의사결정은 `as-of` 데이터로 수행하되, 실제 체결은 해당 종목의 당일 거래 봉이 존재할 때만 실행됩니다.
- **원가 계산**: 매수 로트(`BuyLot`)는 상장 통화 가격으로 **FIFO(선입선출)** 관리하며, 하드스탑·트레일링 스탑 비교도 상장 통화 OHLC 기준으로 수행합니다. 현금·매수예산·분할매도 임계·자산 평가·원가 상한은 모두 KRW 환산 기준입니다.
- **슬리피지 / 수수료**: 백테스트 엔진에는 미반영. 민감도 분석(0.10% / 0.20% / 0.30% 편도)은 연구 리포트에서 별도 수행합니다.
- **데이터 무결성 (`src/data/ensure_history.py`)**: 증분 업데이트(Case B) 시 직전 14일 오버랩 구간의 `Close`/`Adj Close` 오차(`> 0.5%`) 또는 경계 점프(`> 50%`) 감지 시 자동으로 전체 이력을 재수집(`full_fallback`)하여 액면분할·역분할 접합부 오염을 차단합니다.
- **실전(`MomentumRadar`) 주문 매핑 요약**:
  - **익일 시가 체결 주문** (`execution_price=None`: 적립 매수, 분할매도, 종가 확정 하드스탑) → 실전에서는 장 마감 평가 후 **익일 개장 전 시가(MOO / 장전 동시호가) 주문**으로 대응합니다.
  - **장중 트레일링 40% 매도** (`execution_price = min(Open, HWM × 0.93)`) → 실전에서는 무장 완료 종목(`직전일 3일 종가 중앙값 >= 평단 × 1.10`)에 대해 **장 시작 전 `HWM × 0.93` 조건부 역지정가(Stop-Market) 40% 매도 주문**을 걸어 두는 운용 방식에 대응합니다(시가 갭하락 시 시가 체결).

### 5.2 구현 및 검증 하니스 매핑

| 구성 요소 | 파일 경로 | 비고 |
| :--- | :--- | :--- |
| 2축 상태 모델·기본 엔진 (`legacy_v125`) | `src/logic/strategy.py` | `SlotStatus`, `ActionStatus`, `Position`, `position_state`, `StrategyEngine` (v1.25.0 동작 고정) |
| 챔피언 규칙 정의 | `src/logic/champion_rules.py` | `ChampionRules`, 프리셋 해석 `resolve_strategy_preset` / `champion_rules_for` |
| 챔피언 엔진 (v2.0.0 B0 동결) | `src/logic/champion_engine.py` | `ChampionStrategyEngine`, `build_strategy_engine`, `build_gate_index_series` |
| T2 재무장 엔진 (v2.1.0) | `src/logic/trailing_rearm.py` | `TrailingRearmStrategyEngine`. `Backtester`는 트레일 체결 후 `on_trailing_fill`을 호출 |
| 이벤트 루프·체결·장부 | `src/engine/backtester.py` | `Backtester` (`strategy_preset` 주입, `holdings`·`status_events`에 `slot`/`action` + 레거시 `status` 병행 기록) |
| 1차 유니버스 스크리너 | `src/logic/universe.py` | `UniverseSimulator`, L&I 정책 미러 (`src/logic/universe_policy.py`) |
| FMS & Tradeable SSOT | `src/logic/fms_features.py`, `src/logic/tradeable.py` | Momentum v5 엄격 동기화 (`scripts/check_momentum_sync.py --strict-fms`) |
| 챔피언 규칙 하니스 | `tests/test_v2_champion_rules.py` | (a)–(g) 규칙별 합성 픽스처 검증, 프리셋·CLI 계약 |
| T2 재무장 하니스 | `tests/test_t2_trailing_rearm.py` | 최초 발화=B0, `prev_hwm`, 재무장, 비무장 HWM, 추가매수 금지, 전량청산, 당일 재발화 없음, 백테스터 체결 훅 |
| 비트 패리티 게이트 | `scripts/verify_v2_parity.py` | `v2.1.0` ↔ Stage 1 `T2__FIFO`, `v2.0.0` ↔ W45D 산출물, `legacy_v125` ↔ v1.25.0 최종게이트 산출물 (정확 일치) |
| 2축 모델·동등성 하니스 | `tests/test_two_axis_state_model.py` | 5개 상태 전수 검증 + `legacy_v125` 비트 동등성 회귀 |
| 규칙·문서 하니스 | `tests/test_out_unified_replacement.py`, `tests/test_strategy_doc_parity.py`, `tests/test_n2_production_defaults.py` | 격리 Mock 검증 |
| 레거시 v1.20 골든 호환 | `tests/harness/legacy_v120.py`, `tests/test_backtester_ledger.py` | 명시적 kwargs로만 v1.20 골든 재현 |

---

## 6. 프리셋 계약

| 프리셋 | 엔진 | 용도 |
| :--- | :--- | :--- |
| `v2.1.0` (기본) | `TrailingRearmStrategyEngine` + `ChampionRules()` | 프로덕션 기본값. T2 재무장. `run_simulation.bat`, 대시보드, 몬테카를로 모두 적용 |
| `v2.0.0` | `ChampionStrategyEngine` + `ChampionRules()` | 동결 B0 다중 발화 챔피언 (`--strategy-preset v2.0.0`) |
| `legacy_v125` | `StrategyEngine` (변경 없음) | v1.25.0 규칙 재현. 최종 게이트 · 연구 재현용 (`--strategy-preset legacy_v125`) |

- 챔피언 엔진은 `trailing_stop_mode='intraday_low'`, `unify_out_no_rescue=True`, `intraday_hard_stop_guard_pct=None` 계약에서만 구성됩니다. 이 외의 조합은 생성 시 `ValueError`로 거부합니다.
- 연구용 노브(선적립, KRW 기준 스탑, FX 미국 슬롯 캡, 확인일 히스테리시스, 교체 버퍼, 최소 보유일, ATR 스탑, FMS 변동성 랭크·댐핑, 2일 주기 리밸런싱, 과열·변동성 진입 가드)는 v2.0.0/v2.1.0에 **포함되지 않습니다**. 연구 코드는 `research/phase2_tuning/`에 보관됩니다. T1/T3/T4/T5와 AVG_COST는 `research/trailing_rearm/`에만 남습니다.

---

## 부록 A. v1.25.0 확정 규칙 (`legacy_v125`, 참고용)

| 항목 | v1.25.0 프로덕션 확정 (`Prod_v124`) |
| :--- | :--- |
| 일일 적립 예산 | **90만 / 60만 원** 고정 (초기자본 3억 기준 0.3% / 0.2%) |
| `IN` 최대 슬롯 | **25** (`force_liq_on_cap=True`) |
| 하드스탑 (`-12%`) | **종가 확정 → 익일 시가 전량 체결** (`daily_close_next_open`) |
| 트레일링 스탑 | 무장 **`+7%`**, 트리거 `HWM × 0.93`, 장중 저가 **50% 반매도** (`intraday_low`) |
| 재매수 | 트레일링 이후 재매수 **허용** |
| 홍콩 | 유니버스 포함, 매수 대상 |
| 레짐 게이트 | 없음 |
| 원가 상한 | 없음 |
| `OUT` / Rescue 규칙 | `FMS >= 1.5` 자동 구조 **폐지** · 통합 `readmit` (`unify_out_no_rescue=True`) |
| US 1차 사전필터 | 6개 조건 (§4.1) |
| 상태 표현 | 2축 분리 모델 (`SlotStatus` × `ActionStatus`) + 하위 호환 |

> 부록 A의 1차 규칙은 `legacy_v125` 프리셋에서만 적용되며, 본문(§1~§5)의 규칙과 충돌할 때 본문이 v2.1.0 기준입니다.
