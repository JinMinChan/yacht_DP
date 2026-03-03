# Yacht DP Bot (Exact)

이 저장소는 Bloob Yacht용 **정확 DP(Exact Dynamic Programming)** 자동 플레이 봇입니다.  
근사/강화학습/몬테카를로 없이, Bellman 최적성 의미를 유지하는 정책만 사용합니다.

## 개요

- 목표: 실제 웹 게임에서 턴을 자동으로 플레이
- 정책: `ArrayLazyYachtPolicy` (exact lazy DP)
- 핵심 조건:
  - exact Bellman 업데이트 유지
  - float64 기반 수치 계산
  - 캐시를 통한 반복 실행 지연 완화

## 디렉토리/파일 설명

- `auto_player.py`
  - 메인 런타임 엔진
  - 브라우저 제어, 실시간 상태 추적, 액션 실행, 종료/재시도 루프
  - 현재 `--policy exact`만 허용

- `auto_player_exact_dp.py`
  - 수동 시작용 래퍼
  - 사용자가 방/매치를 시작하면 봇이 게임 플레이만 수행
  - 내부적으로 `auto_player.py`를 exact 설정으로 호출

- `prime_exact_cache_full13.py`
  - full13 시작 상태 캐시 프라이밍 스크립트
  - 실전 첫 턴 지연을 줄이기 위한 오프라인 워밍용

- `core/array_dp_policy.py`
  - array 기반 exact DP 구현체
  - lazy 미래가치 캐시, persistent cache load/save, numba 경로 포함

- `core/live_tracker.py`
  - WebSocket/DOM 이벤트 기반 실시간 게임 상태 추적

- `core/auto_runtime_helpers.py`
  - UI 클릭/WS 전송/자동 시작/나가기/디버그 캡처 유틸

- `core/dp_optimal_policy.py`
  - 카테고리 점수 계산, 조합 열거, 전이 규칙 등 DP 기초 함수

- `core/yacht_core.py`
  - 공통 규칙/합계 계산 유틸

- `artifacts/lazy_cache_full13_seeded.npz`
  - 현재 사용 중인 persistent 캐시

- `config/requirements.txt`, `config/environment.yml`
  - 의존성/환경 정의

## 설치

### pip

```bash
pip install -r config/requirements.txt
python -m playwright install chromium
```

### conda

```bash
conda env create -f config/environment.yml
conda activate yacht
python -m playwright install chromium
```

참고:
- 환경 이름이 로컬에서 `yatch`로 만들어져 있다면 해당 이름을 사용하세요.

## 실행 방법

### 1) 캐시 프라이밍 (권장 1회)

```bash
conda run -n yatch python -u prime_exact_cache_full13.py \
  --cache-path artifacts/lazy_cache_full13_seeded.npz
```

옵션:
- `--timeout-seconds`: 전체 제한 시간(0이면 무제한)
- `--step-seconds`: 한 번의 warm 호출에 부여할 deadline slice
- `--autosave-interval`: 주기 저장 간격
- `--force-rebuild`: 기존 캐시 무시하고 처음부터 빌드

### 2) 플레이어가 직접 시작하고 봇이 플레이만 하게 하기 (권장)

```bash
conda run -n yatch python auto_player_exact_dp.py --channel chrome
```

동작:
- 수동 시작 모드 (`auto_start=False`)
- exact 정책 고정
- 캐시 `artifacts/lazy_cache_full13_seeded.npz` 사용

### 3) 봇이 자동으로 진입/시작까지 시도하게 하기

```bash
conda run -n yatch python auto_player.py \
  --policy exact \
  --auto-start \
  --channel chrome
```

### 4) 스텝 캡처 디버깅

```bash
conda run -n yatch python auto_player.py \
  --policy exact \
  --channel chrome \
  --debug-shot-on-fail \
  --debug-shot-interval 0.25 \
  --debug-shot-periodic-max-per-episode 2000 \
  --debug-shot-dir artifacts/debug_shots/step_debug \
  --debug-stop-after-smooth 1
```

## 기본 DP 구현의 문제점

일반적인 순수 Python 기반 full DP 구현은 정확하지만 아래 문제가 큽니다.

- 상태 수 폭증:
  - `(mask, upper, counts, rerolls_left)` 조합이 매우 큼
  - full13에서 시작하면 첫 결정의 의존 상태가 광범위

- 전이 계산 중복:
  - 같은 keep 패턴과 재굴림 분포를 상태마다 반복 계산

- 자료구조 오버헤드:
  - tuple/dict key 중심 캐시는 해시/객체 할당 비용이 큼
  - 메모리 locality가 나빠서 대량 반복 시 느림

- 글로벌 roll_cache 비대화:
  - 모든 분기 결과를 전역적으로 붙잡으면 메모리 사용량 급증

- 실시간 플레이와의 충돌:
  - 첫 exact 결정을 실시간 턴 제한 안에 끝내지 못하는 경우가 발생

## 이 코드가 다른 점 (정확도 유지)

이 프로젝트는 아래 구조로 **정확도는 유지하고 실행 모델을 바꿨습니다.**

- array 인덱싱 기반 상태 표현
  - tuple/dict 중심 접근을 줄이고 ndarray 접근으로 치환

- local 3-layer reroll backup
  - `V0 -> V1 -> V2` 로컬 버퍼에서 reroll 백업
  - Bellman 의미는 동일, 계산 locality 개선

- keep 전이 재사용(CSR 스타일)
  - count->keep, keep->outcome 분포를 사전 테이블화
  - 매 상태마다 keep/outcome를 재열거하지 않음

- lazy 미래가치 캐시
  - `F(mask, upper)`를 요청 시 계산하고 보관
  - 전체 테이블 선계산 강제를 피하고 실전 사용 상태 위주로 성장

- persistent cache
  - 실행 종료 시 `.npz` 저장, 시작 시 로드
  - 동일 환경에서 재실행 시 지연 감소

- numba 선택 경로
  - 내부 reroll 백업 루프를 numba로 가속 가능
  - 미사용/미설치 시 Python fallback 유지

## 정확성(Optimality) 관점

이 저장소의 목표는 속도 최적화가 아니라 다음 조건을 지키는 것입니다.

- Bellman 최적 정책 의미 유지
- 근사/샘플링 기반 정책 미사용
- 카테고리 선택은 열린 칸 집합과 현재 상태 기준으로 exact 기대값 최대화

## 운영 팁

- 캐시가 건강하지 않으면(처음 실행/손상) 첫 턴이 느릴 수 있습니다.
- 캐시 프라이밍 후 실행하면 지연이 크게 줄어듭니다.
- GUI 환경이 없으면 `xvfb-run`을 사용해야 headed 모드가 동작합니다.

예시:

```bash
xvfb-run -a conda run -n yatch python auto_player_exact_dp.py --channel chrome
```

## 현재 저장소 정책

- RL/하이브리드/실험 로그/대량 캡처 산출물은 제거했습니다.
- 공개 저장소에는 실행에 필요한 최소 코드 + 사용 캐시만 유지합니다.
