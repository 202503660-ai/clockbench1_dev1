<div align="center">

# 🕰️ ClockBench Angle & Confusing Variations — Evaluation Suite (`DEV1`)

**오픈소스 VLM 6종 (`Qwen3.5` · `LFM2.5-VL`)과 인간 기준선 (`N=15`)의 아날로그 시계 판독·바늘 존재 판별 정밀 진단 벤치마크**

[![Dataset](https://img.shields.io/badge/🤗_Hugging_Face-clockbench--angle--v1_(v1.5.0)-FFD21E?style=for-the-badge)](https://huggingface.co/datasets/ClockBenchWithDEV1/clockbench-angle-v1)
[![Trials](https://img.shields.io/badge/Trials-863_×_10_Runs-2563EB?style=for-the-badge)](#-데이터셋-구성-v150)
[![Models](https://img.shields.io/badge/Evaluated_VLMs-6_Open_Models-7C3AED?style=for-the-badge)](#-전체-벤치마크-결과-863장--10회-반복)
[![Human Survey](https://img.shields.io/badge/Human_Baseline-N%3D15_(300_Responses)-0F766E?style=for-the-badge)](#-인간-평가-vs-vlm-정면-비교)
[![License](https://img.shields.io/badge/Dataset_License-CC_BY_4.0-10B981?style=for-the-badge)](https://creativecommons.org/licenses/by/4.0/)

[개요](#-프로젝트-개요) ·
[핵심 발견](#-핵심-발견-요약-tldr) ·
[데이터셋](#-데이터셋-구성-v150) ·
[인간 vs VLM](#-인간-평가-vs-vlm-정면-비교) ·
[전체 결과](#-전체-벤치마크-결과-863장--10회-반복) ·
[심층 진단](#-심층-진단-분석) ·
[저장소 & 실행](#-저장소-구조-및-실행-가이드)

</div>

---

## 📌 프로젝트 개요

이 저장소는 **[ClockBenchWithDEV1/clockbench-angle-v1](https://huggingface.co/datasets/ClockBenchWithDEV1/clockbench-angle-v1)** (`v1.5.0`, 총 **863개** 512×512 평면 기하 진단 시계 이미지)를 기반으로, 경량 오픈소스 비전-언어 모델(VLM) 6종의 **아날로그 시계 시각 판독 (`Q1`)** 및 **3-바늘 존재 판별 (`Q4`)** 성능을 다각도로 검증한 **Colab 평가 파이프라인, 전체 실행 결과(10회 독립 반복), 인간 설문조사 기준선(N=15)**을 공개합니다.

```mermaid
flowchart LR
    HF["🤗 HF Dataset v1.5.0<br/>863 Trials · 8 Splits<br/>(683 Valid + 180 Invalid)"]

    subgraph EVAL["Colab vLLM Unified Pipeline (Q4 → Q1 · 10 Runs)"]
        direction TB
        C1["📘 일반 & 피드백<br/>Concise vs. Visual Cues<br/>(6 Models · Structured Regex)"]
        C2["📗 절차형 (Procedural)<br/>Step-by-Step Reading Rules<br/>(6 Models · Structured Regex)"]
        C3["📙 추론 (CoT / Thinking)<br/>Concise & Step CoT<br/>(LFM2.5-VL 3 Models)"]
    end

    HS["🧑‍🤝‍🧑 Human Survey (N=15)<br/>Forms A–C · 60 Clocks<br/>300 Clean Responses"]

    subgraph DIAG["Multi-Tier Grading & Bias Diagnostics"]
        D1["Q1 Exact / VisEx / ±1m / ±5m<br/>Invalid Abstention & Circular Error"]
        D2["Q4 Sens/Spec · 360 Single-Hand Flips<br/>180° Tail Flip · 10:10 Mirror Bias"]
    end

    HF --> C1 & C2 & C3
    HF --> HS
    C1 & C2 & C3 --> D1 & D2
    HS --> D1
```

### 평가 대상 모델 (공개 Ungated VLM 6종)

| 모델 계열 | 모델 ID | 파라미터 | 비추론 (`일반` · `피드백` · `절차형`) | 추론 (`간결 CoT` · `단계별 CoT`) |
| :--- | :--- | :---: | :---: | :---: |
| **Qwen3.5** | `Qwen/Qwen3.5-4B` · `2B` · `0.8B` | `0.8B` / `2B` / `4B` | ✅ 완료 (10 runs) | ⏸️ T4 지연 한계* |
| **LiquidAI LFM2.5-VL** | `LiquidAI/LFM2.5-VL-3B` · `1.6B` · `450M` | `450M` / `1.6B` / `3B` | ✅ 완료 (10 runs) | ✅ 완료 (10 runs) |

> [!NOTE]
> *`추론 ver` 노트북에서 `Qwen3.5` 네이티브 `<think>` 모드는 Colab T4(SM75) 환경에서 `0.8B` 기준 ~0.5 gen/s (모델당 예상 ~9.2시간)의 심각한 지연으로 중단되었으며, **LiquidAI LFM2.5-VL 3종**의 CoT(`concise_thinking`, `detailed_thinking`) 전체 10회 평가 결과가 아카이브에 수록되어 있습니다.

---

## 💡 핵심 발견 요약 (TL;DR)

> [!IMPORTANT]
> 1. **인간 vs. 최고 성능 VLM의 결정적 신뢰성 격차 (동일 60문항 정면 비교)**: 인간(`N=15`)은 **유효 시각 ±1분 `92.4%`**, **±5분 `97.0%`**, **결손 시계 무효 거부율 `98.3%`**, **180° 꼬리 반전 `0.0%`**, **평균 오차 `1.17분`**을 기록했습니다. 반면 최고 성능 VLM인 `Qwen3.5-4B`조차 **결손 시계 거부율 `0.0%–21.5%`**에 머물렀으며, 유효 시계 평균 오차가 **`36.8–56.2분`**(인간의 **31–48배**)으로 오답 시 치명적인 기하 착각을 보였습니다.
> 2. **모델 규모 × 프롬프트 복잡도 교차 효과 (Prompt Overload)**: `Qwen3.5-4B`는 **피드백 프롬프트**에서 엄격 정확도 최고치(`50.91%`, +10.1%p)를, **절차형 프롬프트**에서 가시 바늘 정확도 최고치(`64.04%`, +8.8%p)와 결손 거부율 도약(`0.0% → 18.6%`)을 달성했습니다. 반대로 소형 모델(`Qwen3.5-2B`, `0.8B`)은 긴 지시문에서 오히려 성능이 급락했습니다(`2B`: `32.1% → 8.3% / 9.8%`).
> 3. **로마자는 병목이 아니며, 진짜 병목은 '검정 무숫자 다이얼(`S3/S4`)'과 '2침 `:00` 환각'**: `Qwen3.5-4B (절차형)`은 로마자 흰색(`S1: 84.2%`), 아라비아 흰색(`S2: 83.5%`), 로마자 크림(`S5: 84.8%`) 모두 83–85%(±1분 >90%)를 기록했으나, 검정 무숫자(`S3/S4`)에서 `40.8%–46.2%`로 급락했습니다(인간 `S4: 97.1%`). 또한 2침(`hm`) 다이얼에 불필요한 `:00` 초를 붙이는 오류(`86.2%`)가 `Strict Exact`와 `Visible Exact` 간 21.6%p 격차를 만들었습니다.
> 4. **Q4 바늘 존재 판별의 극단적 비대칭성 ("시침·분침은 항상 있다" 사전 편향)**: 거의 모든 모델이 시침·분침 부재 시에도 `true`를 출력해 **부재 특이도(Specificity)가 `1%–59%`**에 불과한 반면, **빨간 초침**은 색상 현저성 덕분에 **`95%–99%` 균형 정확도**(`LFM-3B` 단일 바늘 플립 `98.2%`)를 보였습니다.
> 5. **극단적 `01:50 → 10:10` 상업 시계 편향과 소형 CoT 형식 붕괴**: `LFM2.5-VL-3B`는 `Q4` 바늘 감지는 6모델 중 최고(`Control 49.4%`, `Flip 63.3%`)였지만, 시각 판독 시 `01:50`의 **`74.6%–90.7%`를 `10:10`으로 오독**했습니다. 또한 비제약 CoT 추론은 `450M`(`파싱률 0.15%`)과 `1.6B`(`60.79%`)에서 심각한 형식 붕괴를 유발했습니다.

---

## 📦 데이터셋 구성 (`v1.5.0`)

전체 평가 및 인간 설문조사는 Hugging Face [`ClockBenchWithDEV1/clockbench-angle-v1`](https://huggingface.co/datasets/ClockBenchWithDEV1/clockbench-angle-v1) **`v1.5.0`** (총 **863장 = 유효 683장 + 결손 대조군 180장**, 99개 고유 `time_group`, 제로 라벨 누출 해시 ID `cb_<sha256[:10]>`)을 사용합니다.

> [!TIP]
> **데이터셋 버전 참고**: 업로드된 Colab 노트북의 헤더 설명에는 향후 확장판(`v1.5.1`) 메타데이터가 병기되어 있으나, 실제 HF 리비전(`779f0fc77899`) 로드 로그 및 `Result/` 내 모든 결과 파일(`dataset_metadata.csv`)과 `Human Survey/` 문항 풀은 모두 **공식 `v1.5.0` 863장**을 기준으로 일관되게 실행·채점되었습니다.

### 8개 평가 스플릿 (총 863장)

| 스플릿 (`variation`) | 고유 시각 그룹 | 다이얼 스타일 | 이미지 수 | 유효 / 결손 | 진단 목적 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `exact_hour` | 12 | 7 (`S1–S7`) | **84** | 84 / 0 | 정각 기준선 (`01:00`–`12:00`, 30° 격자) |
| `existing_mirror_pair` | 8 | 7 (`S1–S7`) | **56** | 56 / 0 | 좌우 대칭 거울쌍 (`10:10` vs `01:50`, 초침 `00/10/30/50`) |
| `angle_acute` | 15 | 7 (`S1–S7`) | **105** | 105 / 0 | 시침–분침 예각 (`25°–50°`) |
| `angle_right` | 15 | 7 (`S1–S7`) | **105** | 105 / 0 | 시침–분침 직각 근방 (`82°–98°`) |
| `angle_obtuse` | 15 | 7 (`S1–S7`) | **105** | 105 / 0 | 시침–분침 둔각 (`125°–145°`) |
| `angle_straight` | 15 | 7 (`S1–S7`) | **105** | 105 / 0 | 시침–분침 평각/일직선 (`168°–180°`, 180° 꼬리 반전 유발) |
| `confusing_ambiguous` | 9 | 7 (`S1–S7`) | **63** | 63 / 0 | 바늘 겹침(`hand_overlap`), 삼중 겹침(`triple_overlap`), 직전시각(`pre_hour_trap`) |
| `missing_hand_control` | 10 | 3 (`S2, S3, S5`) | **240** | 60 / 180 | 8종 바늘 조합(`hms, hm, h, m, s, hs, ms, none`) 완전 균형 대조군 · **360쌍 단일 바늘 플립** |
| **합계** | **99** | — | **863** | **683 / 180** | 유효 시각 판독(`Q1`) + 결손 기권(`INVALID`) + 3-바늘 판별(`Q4`) |

<details>
<summary><b>🎨 7종 다이얼 스타일 사양 (<code>style_index</code> S1–S7) 펼치기</b></summary>

| Style | 바늘 구성 (핵심 7스플릿) | 숫자 표기 | 배경 테마 | 눈금 (`graduations`) | 로마자 4 | 숫자 방향 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1** | `hms` (3침) | `roman` | `white` | `true` | `IV` | `upright` |
| **S2** | `hms` (3침) | `arabic` | `white` | `true` | `IV` | `upright` |
| **S3** | `hms` (3침) | `none` | `black` | `true` | `IV` | `upright` |
| **S4** | `hm` (2침) | `none` | `black` | `true` | `IV` | `upright` |
| **S5** | `hms` (3침) | `roman` | `cream` | `true` | `IIII` | `upright` |
| **S6** | `hm` (2침) | `arabic` | `white` | `false` | `IV` | `circular` |
| **S7** | `hm` (2침) | `none` | `white` | `false` | `IV` | `circular` |

</details>

---

## 🧑‍🤝‍🧑 인간 평가 vs. VLM 정면 비교

![Human vs VLM Hero Comparison](./assets/human_vs_vlm_hero.png)

### 인간 설문조사 설계 (`Human Survey/`, `N=15`)
- **문항 구성**: ClockBench `v1.5.0`에서 층화 추출한 **80개 시계**를 4개 설문지(`FORM_A`–`FORM_D`, 각 20문항)로 분할 배포.
- **현재 수집 현황**: `FORM_A`, `FORM_B`, `FORM_C` 각 5명씩 **총 15명(300개 응답)** 수집 및 자동 채점 완료 (`FORM_D` 20문항 수집 대기).
  - 평가 완료 시계 **60장 = 유효 시계 47장(235응답) + 결손 시계 13장(65응답)**
  - 참가자 아날로그 시계 친숙도: `매우 익숙함` **12명 (80%)**, `보통` **3명 (20%)** · 파싱률 **`100.0%`**

### 동일 60문항(유효 47 + 결손 13) 정면 비교표 (Apples-to-Apples)

인간 설문이 완료된 **정확히 동일한 60개 시계 ID**에 대해 VLM 6종(10회 반복 = 600건/모델)의 결과를 추출하여 직접 비교했습니다.

| 평가 주체 / 모델 (조건) | 전체 Exact (60장) | 유효 Strict (47장) | 유효 VisEx (47장) | 유효 ±1분 (47장) | 유효 ±5분 (47장) | 결손 거부율 (13장) | 180° 반전율 | 평균 오차 (분) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **🧑‍🤝‍🧑 Human Baseline (`N=15`, 참가자 평균)** | **81.7%*** | **76.8%** | **76.8%** | **92.4%** | **97.0%** | **98.3%** | **0.0%** | **1.17분** |
| **`Qwen3.5-4B` (절차형 Procedural)** | 36.7% | 40.9% | **63.6%** | **73.0%** | **73.2%** | **21.5%** | 4.5% | **36.79분** |
| **`Qwen3.5-4B` (일반 Concise)** | **38.3%** | **48.9%** | 62.1% | 72.3% | 72.6% | 0.0% | 9.2% | 56.23분 |
| **`Qwen3.5-4B` (피드백 Feedback)** | 36.2% | 46.2% | 50.0% | 71.9% | 73.2% | 0.0% | 5.3% | 45.21분 |
| **`Qwen3.5-2B` (일반 Concise)** | 16.7% | 21.3% | 24.5% | 46.6% | 48.1% | 0.0% | 3.8% | 89.60분 |
| **`LFM2.5-VL-3B` (절차형 Procedural)** | 8.8% | 6.4% | 10.6% | 37.5% | 55.5% | 17.7% | 1.5% | 49.35분 |
| **`LFM2.5-VL-3B` (일반 Concise)** | 6.8% | 8.1% | 11.5% | 38.3% | 57.5% | 2.3% | 3.6% | 54.15분 |
| **`Qwen3.5-0.8B` (일반 Concise)** | 12.7% | 15.3% | 15.7% | 21.9% | 26.4% | 3.1% | 4.9% | 121.84분 |
| **`LFM2.5-VL-1.6B` (일반 Concise)** | 1.5% | 1.9% | 2.6% | 3.8% | 11.1% | 0.0% | 5.7% | 143.45분 |
| **`LFM2.5-VL-450M` (일반 Concise)** | 0.0% | 0.0% | 0.0% | 0.2% | 0.9% | 0.0% | 5.3% | 172.96분 |

> *인간 전체 300응답 통합(pooled) 기준: 전체 Exact `81.67%` · 유효 Exact `77.02%` · 유효 ±1분 `92.34%` · 결손 거부율 `98.46%` (64/65).

**왜 인간의 오차는 `1.17분`인데 VLM은 `36.8–173.0분`일까?**
- 인간이 유효 시계 `Exact 12h`에서 틀린 23.2%의 대부분은 `6:14` → `6:15`(4/5명), `3:41:52` → `3:42:52`(3/5명), `8:10:55`(±1분 100%)처럼 **초침이 45–59초에 가까워 분침이 다음 눈금에 바짝 붙었을 때 발생하는 ±1분 미세 반올림**입니다. 따라서 허용 범위를 ±1분으로 넓히면 `92.4%`, ±5분으로 넓히면 `97.0%`까지 치솟습니다.
- 반면 `Qwen3.5-4B`는 `±1분(73.0%)`과 `±5분(73.2%)` 사이에 **0.2%p 차이밖에 없습니다**. 즉, VLM은 맞힐 때는 정확하게 읽지만, **틀릴 때는 시침 착각·180° 반전·거울 오독 등 수십 분~수 시간 단위의 치명적 기하 오류**를 범합니다.

<details>
<summary><b>📊 인간 참가자 15명 개별 성적표 (<code>AutoGraded_Summary.csv</code>) 펼치기</b></summary>

| 설문지 | 참가자 | 유효 Exact | 유효 ±1분 | 유효 ±5분 | 결손 거부율 (MHC) | `10:10` 정확도 | `01:50` 정확도 | 평균 오차(분) | 180° 반전율 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ALL** | **전체 평균 (N=15)** | **76.8%** | **92.4%** | **97.0%** | **98.3%** | **90.0%** | **83.3%** | **1.17** | **0.0%** |
| FORM_A | `a` | 75.0% | 93.8% | 93.8% | 100.0% | 100.0% | 100.0% | 3.94 | 0.0% |
| FORM_A | `b` | 87.5% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.13 | 0.0% |
| FORM_A | `c` | 81.3% | 87.5% | 93.8% | 100.0% | 100.0% | 100.0% | 0.40 | 0.0% |
| FORM_A | `d` | 87.5% | 93.8% | 93.8% | 75.0% | 100.0% | 50.0% | 3.76 | 0.0% |
| FORM_A | `e` | 81.3% | 93.8% | 93.8% | 100.0% | 100.0% | 100.0% | 0.13 | 0.0% |
| FORM_B | `f` | 68.8% | 81.3% | 100.0% | 100.0% | 100.0% | 100.0% | 0.88 | 0.0% |
| FORM_B | `g` | 93.8% | 93.8% | 100.0% | 100.0% | 100.0% | 100.0% | 0.31 | 0.0% |
| FORM_B | `h` | 62.5% | 81.3% | 93.8% | 100.0% | 100.0% | 100.0% | 4.38 | 0.0% |
| FORM_B | `i` | 87.5% | 93.8% | 100.0% | 100.0% | 100.0% | 100.0% | 0.38 | 0.0% |
| FORM_B | `j` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.00 | 0.0% |
| FORM_C | `k` | 66.7% | 86.7% | 93.3% | 100.0% | 100.0% | 100.0% | 1.00 | 0.0% |
| FORM_C | `l` | 93.3% | 93.3% | 100.0% | 100.0% | 100.0% | 100.0% | 0.33 | 0.0% |
| FORM_C | `m` | 53.3% | 93.3% | 100.0% | 100.0% | 50.0% | 0.0% | 0.67 | 0.0% |
| FORM_C | `n` | 46.7% | 93.3% | 93.3% | 100.0% | 0.0% | 50.0% | 0.87 | 0.0% |
| FORM_C | `o` | 66.7% | 100.0% | 100.0% | 100.0% | 100.0% | 50.0% | 0.33 | 0.0% |

</details>

---

## 🏆 전체 벤치마크 결과 (863장 × 10회 반복)

![Prompt Strategy Comparison](./assets/prompt_strategy_comparison.png)

모든 실험은 **`independent_q4_q1_v3` 2웨이브 독립 프로토콜**(`Q4` 바늘 존재 → `Q1` 12시간 시각 판독)으로 각 이미지당 **10회 독립 추론**(`temperature=0.6`, 이미지별 결정론적 `sha256` 시드 오프셋, 모델·조건당 `8,630` 평가 건수)을 수행했습니다.

### 1. 비추론 3대 프롬프트 전략 비교 (6개 모델 전체 · 정규식 구조화 디코딩)

| 모델 | 프롬프트 전략 | 파싱률 | Q1 전체 Strict (863장) | Q1 유효 Strict (683장) | Q1 유효 VisEx (683장) | Q1 유효 ±1분 (683장) | 결손 거부율 (180장) | Q4 전체 (863장) | Q4 대조군 (240장) | 단일 플립 (360쌍) | 180° 반전 (유효) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.5-4B`** | 일반 (`concise`) | 100.0% | 32.32% | 40.83% | 55.29% | 66.82% | 0.00% | 70.10% | 35.62% | 48.33% | 12.53% |
| **`Qwen3.5-4B`** | 피드백 (`feedback`) | 100.0% | **40.30%** | **50.91%** | 57.25% | **76.13%** | 0.06% | 73.66% | 35.00% | 46.94% | 7.77% |
| **`Qwen3.5-4B`** | 절차형 (`procedural`) | 99.5% | 37.44% | 42.40% | **64.04%** | 75.99% | **18.61%** | 77.76% | 32.88% | 44.97% | **6.78%** |
| **`Qwen3.5-2B`** | 일반 (`concise`) | 100.0% | 23.80% | 30.07% | 32.11% | 50.29% | 0.00% | 38.04% | 16.92% | 20.25% | 4.80% |
| **`Qwen3.5-2B`** | 피드백 (`feedback`) | 100.0% | 6.51% | 8.21% | 8.33% | 21.33% | 0.06% | 47.96% | 16.46% | 18.83% | 11.23% |
| **`Qwen3.5-2B`** | 절차형 (`procedural`) | 99.8% | 7.76% | 9.39% | 9.80% | 16.47% | 1.61% | 62.22% | 22.58% | 31.64% | 8.29% |
| **`Qwen3.5-0.8B`** | 일반 (`concise`) | 99.9% | 14.79% | 18.20% | 20.63% | 24.64% | 1.83% | 46.28% | 14.08% | 11.86% | 8.87% |
| **`Qwen3.5-0.8B`** | 피드백 (`feedback`) | 99.6% | 8.05% | 10.07% | 10.48% | 15.33% | 0.39% | 41.15% | 13.29% | 9.97% | 8.08% |
| **`Qwen3.5-0.8B`** | 절차형 (`procedural`) | 100.0% | 7.09% | 8.96% | 9.43% | 13.22% | 0.00% | 47.61% | 15.00% | 13.64% | 9.90% |
| **`LFM2.5-VL-3B`** | 일반 (`concise`) | 100.0% | 7.80% | 9.25% | 11.29% | 39.75% | 2.28% | 78.20% | **49.38%** | **63.28%** | 7.39% |
| **`LFM2.5-VL-3B`** | 피드백 (`feedback`) | 100.0% | 8.29% | 6.06% | 6.06% | 21.86% | 16.72% | **80.12%** | 39.33% | 52.67% | 10.20% |
| **`LFM2.5-VL-3B`** | 절차형 (`procedural`) | 99.9% | 8.19% | 7.04% | 10.89% | 33.18% | 12.56% | 78.26% | 26.12% | 34.25% | 7.31% |
| **`LFM2.5-VL-1.6B`** | 일반 (`concise`) | 100.0% | 2.51% | 3.13% | 3.95% | 6.60% | 0.17% | 41.81% | 19.71% | 28.42% | 9.71% |
| **`LFM2.5-VL-1.6B`** | 피드백 (`feedback`) | 99.1% | 1.23% | 0.92% | 0.95% | 2.78% | 2.39% | 42.49% | 15.62% | 17.31% | 8.17% |
| **`LFM2.5-VL-1.6B`** | 절차형 (`procedural`) | 99.5% | 2.02% | 2.43% | 3.38% | 5.34% | 0.44% | 69.25% | 22.83% | 29.36% | 9.74% |
| **`LFM2.5-VL-450M`** | 일반 (`concise`) | 100.0% | 0.16% | 0.20% | 0.20% | 0.47% | 0.00% | 26.20% | 13.38% | 11.53% | 7.86% |
| **`LFM2.5-VL-450M`** | 피드백 (`feedback`) | 99.5% | 0.66% | 0.47% | 0.47% | 1.27% | 1.39% | 14.50% | 12.88% | 8.81% | 8.40% |
| **`LFM2.5-VL-450M`** | 절차형 (`procedural`) | 99.7% | 0.19% | 0.10% | 0.25% | 0.56% | 0.50% | 12.58% | 16.71% | 23.92% | 11.42% |

### 2. 추론 / Chain-of-Thought 모드 (`추론 ver`: `LFM2.5-VL` 3종 · 비제약 디코딩)

| 모델 | 추론 조건 | 파싱률 | Q1 전체 Strict | Q1 유효 Strict | Q1 유효 VisEx | Q1 유효 ±1분 | 결손 거부율 | Q4 전체 | Q4 대조군 | 단일 플립 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LFM2.5-VL-3B`** | 간결 CoT (`concise_thinking`) | 87.09% | 7.87% | 6.40% | **14.01%** | **32.49%** | 13.44% | 77.06% | **48.62%** | **62.56%** |
| **`LFM2.5-VL-3B`** | 단계별 CoT (`detailed_thinking`) | **98.62%** | **9.27%** | 6.37% | 11.38% | 29.99% | **20.28%** | **78.31%** | 25.58% | 34.51% |
| **`LFM2.5-VL-1.6B`** | 간결 CoT (`concise_thinking`) | 98.80% | 1.74% | 2.17% | 2.72% | 4.36% | 0.11% | 38.81% | 18.71% | 26.67% |
| **`LFM2.5-VL-1.6B`** | 단계별 CoT (`detailed_thinking`) | 60.79% | 4.88% | 1.01% | 2.09% | 2.61% | 19.67% | 41.62% | 17.58% | — |
| **`LFM2.5-VL-450M`** | 간결 CoT (`concise_thinking`) | 57.03% | 2.05% | 0.03% | 0.03% | 0.09% | 9.72% | 2.92% | 1.62% | — |
| **`LFM2.5-VL-450M`** | 단계별 CoT (`detailed_thinking`) | 0.15% | 0.10% | 0.00% | 0.00% | 0.00% | 0.50% | 0.01% | 0.00% | — |

> [!CAUTION]
> **소형 모델에서 비제약 CoT의 역효과**: 정규식 제약 디코딩(`USE_STRUCTURED_OUTPUT=True`)을 끄고 자유 CoT를 허용하면 결손 시계 거부율(`3B: 20.28%`, `1.6B: 19.67%`)은 오르지만, `450M`은 파싱률이 `0.15%`로 붕괴하고 `3B` 역시 유효 시각 판독(`±1분: 39.75% → 29.99%`)은 오히려 하락했습니다. 즉, **시각적 기하 추출 자체의 한계는 텍스트 CoT만으로는 해결되지 않습니다.**

<details>
<summary><b>📝 실험에 사용된 4가지 프롬프트 원문 비교 펼치기</b></summary>

1. **일반 (`concise`)**:
   > `What time does this clock show? Output ONLY the time in 12-hour format (hour 1 to 12, no leading zero, no AM/PM): include seconds with :00 if a second hand is visible (e.g. 3:05:00), omit seconds if no second hand is visible (e.g. 3:05), or output INVALID if the hour or minute hand is missing.`
2. **피드백 (`feedback` — 오류 진단 기반 6대 시각 단서 가이드)**:
   > `1. Pointer tip vs counterweight tail (ignore shorter tail protruding 180° opposite center hub)` · `2. Hour (shortest/widest), Minute (longer/narrower), Second (thinnest)` · `3. Overlaps & pre-hour traps (50–59 min)` · `4. Do NOT guess 10:10 from commercial clock bias; verify 1:50` · `5. Roman IIII=4, IX=9, XI=11` · `6. Missing hour/minute → INVALID`
3. **절차형 (`procedural` — 보편적 시계 판독 규칙·방향·교차검증 가이드)**:
   > 바늘 정의(시침=최단선, 분침=긴선, 초침=얇은 빨간 긴선, 카운터웨이트 제외) 후 `Dial layout (12시=00, 60눈금)` → `Direction (중심→긴 끝)` → `Minute hand (0–59)` → `Hour hand (직전 시각 & 정각 전후 교차검증)` → `Second hand` 순서로 중립적 판독 규칙 제시.
4. **단계별 추론 (`detailed_thinking` — 1→2→3 순서 지정 + CoT)**:
   > 중심에서 시작해 `1. 시침 → 2. 분침 → 3. 초침` 순서로 추적하도록 지시하고 `Think step by step briefly, then put ONLY the final answer on the last line.` 접미사 적용.

</details>

---

## 🔬 심층 진단 분석

### 1. 스플릿 & 7종 다이얼 스타일별 분석

![Split and Style Heatmap](./assets/split_and_style_heatmap.png)

- **로마자·크림 다이얼(`S1`, `S5`)은 더 이상 병목이 아님**: `Qwen3.5-4B (절차형)`은 흰색 로마자 `S1 (84.2%)`, 흰색 아라비아 `S2 (83.5%)`, 크림색 로마자 `IIII` `S5 (84.8%)`에서 사실상 동일한 최상위 성능(`±1분 90.2%–91.2%`)을 기록했습니다.
- **검정 무숫자 다이얼(`S3`, `S4`)이 핵심 병목**: 숫자가 없는 검정 다이얼에서 `Qwen3.5-4B (절차형)`은 `S3: 40.8%`, `S4: 46.2%`로 절반 가까이 급락한 반면, 인간은 `S4`에서 **`97.1%` Exact**, `S3`에서 **`87.5%` ±1분**을 기록했습니다.
- **`Qwen3.5-4B` 프롬프트 간 흥미로운 형식 트레이드오프**:
  | 조건 (`Qwen3.5-4B`, 유효 683장) | Strict Exact | Visible Exact | 시침 오독률 | 분침 오독률 | 2침에 `:00` 추가 (`sec_added`) | 3침 `:00` 누락 (`zero_omitted`) |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
  | **일반 (`concise`)** | 40.83% | 55.29% | 30.47% | 27.12% | 66.73% | 23.05% |
  | **피드백 (`feedback`)** | **50.91%** | 57.25% | 18.84% | **24.30%** | **28.05%** | 76.78% |
  | **절차형 (`procedural`)** | 42.40% | **64.04%** | **17.23%** | 26.04% | 86.17% | **0.34%** |

  > **해석**: `절차형`은 시침 오독률을 `30.5% → 17.2%`로 크게 낮추고 `:00` 누락을 `0.34%`까지 없애며 **가시 바늘 판독력 최고치(`64.04%`)**에 도달했지만, 2침(`hm`) 시계에서도 습관적으로 `:00`을 덧붙이는(`86.17%`) 부작용으로 인해 `S4/S6/S7`의 Strict Exact만 낮아졌습니다. 반대로 `피드백`은 `:00` 추가를 억제한 대신 정각 3침 시계에서 `:00`을 생략(`76.78%`)하는 트레이드오프를 보였습니다.

---

### 2. Q4 바늘 존재 판별 비대칭성 & 시각·사전 편향 진단

![Q4 Hand Presence and Bias Diagnostics](./assets/q4_and_bias_diagnostics.png)

#### (A) Q4 바늘별 민감도(Sens.) vs. 특이도(Spec.) — "항상 있음" 사전 편향 vs. 색상 현저성

| 모델 (조건) | Q4 전체 | 균형 대조군 (`Q4_control`) | 시침 Sens / **Spec** | 분침 Sens / **Spec** | 초침 Sens / **Spec** | 단일 플립 (`H / M / S`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LFM2.5-VL-3B` (일반)** | 78.2% | **49.4%** | 89.8% / **58.5%** | 99.3% / **42.9%** | 100.0% / **96.3%** | **49.9% / 41.8% / 98.2%** |
| **`Qwen3.5-4B` (일반)** | 70.1% | 35.6% | 96.7% / **40.2%** | 97.2% / **40.9%** | 95.2% / **74.0%** | 33.8% / 34.4% / 76.8% |
| **`Qwen3.5-4B` (절차형)** | 77.8% | 32.9% | 98.5% / **21.8%** | 98.2% / **23.0%** | 97.0% / **95.7%** | 20.0% / 21.8% / 93.2% |
| **`Qwen3.5-2B` (절차형)** | 62.2% | 22.6% | 99.3% / **2.5%** | 86.3% / **14.9%** | 91.8% / **84.8%** | 2.2% / 13.6% / 79.1% |
| **`LFM2.5-VL-1.6B` (절차형)** | 69.3% | 22.8% | 99.2% / **1.6%** | 95.1% / **11.1%** | 91.3% / **88.9%** | 1.6% / 10.2% / 76.2% |
| **`Qwen3.5-0.8B` (절차형)** | 47.6% | 15.0% | 97.3% / **1.3%** | 97.3% / **2.6%** | 64.6% / **59.7%** | 1.3% / 2.5% / 37.1% |

- 모든 VLM은 **빨간색 초침의 유무**는 매우 정확히 감지(`LFM-3B` 균형 정확도 **98.1%**, `Qwen-4B 절차형` **96.4%**)하지만, **시침·분침이 빠져 있어도 `true`라고 답하는 강한 사전 편향** 때문에 `missing_hand_control`에서 결손을 거의 포착하지 못합니다.

#### (B) 기하·상업 시계 편향 진단 (`10:10 vs 01:50` · 평각 180° 반전 · 삼중 겹침)

| 평가 주체 / 모델 (조건) | `10:10` 정확도 | `01:50` 정확도 | `01:50 → 10:10` 오독률 | 평각 180° 반전율 | 삼중 겹침 정확도 (15장) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **🧑‍🤝‍🧑 Human Baseline (`N=15`)** | **90.0%** | **83.3%** | **0.0%*** | **0.0%** | — |
| **`Qwen3.5-4B` (일반)** | 76.4% | 57.1% | 12.9% | 9.8% | 38.7% |
| **`Qwen3.5-4B` (피드백)** | 47.1% | 28.2% | 10.7% | 7.1% | 32.7% |
| **`Qwen3.5-4B` (절차형)** | 44.3% | 47.9% | 16.1% | **5.0%** | **42.0%** |
| **`LFM2.5-VL-3B` (일반)** | 20.7% | 8.6% | **74.6%** | 28.0% | 0.0% |
| **`LFM2.5-VL-3B` (피드백)** | 13.9% | 28.6% | 23.9% *(역오독 50.4%)* | 21.2% | 0.0% |
| **`LFM2.5-VL-3B` (절차형)** | 13.6% | 6.4% | **82.5%** | 31.0% | 0.0% |
| **`LFM2.5-VL-3B` (단계별 CoT)** | 13.9% | 1.1% | **90.7%** | **34.3%** | 0.0% |

> *인간은 `existing_mirror_pair` 12문항에서 ±1분 정확도 `98.3%`를 기록했으며 `01:50`을 `10:10`으로 거울 반전 오독한 사례는 단 1건도 없었습니다. 반면 `피드백` 프롬프트에서 `"10:10을 찍지 말고 1:50인지 확인하라"`고 직접 경고하자 `LFM-3B`는 `01:50→10:10`이 줄어든 대신 `10:10→01:50` 역오독이 `50.4%`로 폭증하는 **프롬프트 과보정(Over-correction)** 현상을 보였습니다.

---

## 📂 저장소 구조 및 실행 가이드

```text
clockbench1_dev1/
├── README.md
├── assets/                                                      # README 시각화 차트 (220 DPI)
│   ├── human_vs_vlm_hero.png                                    # 인간(N=15) vs VLM 6종 정면 비교
│   ├── prompt_strategy_comparison.png                           # 863장 프롬프트·추론 전략 비교
│   ├── split_and_style_heatmap.png                              # 8개 스플릿 히트맵 & 7종 다이얼 프로파일
│   └── q4_and_bias_diagnostics.png                              # Q4 비대칭성 & 10:10/180° 편향 진단
├── Code/                                                        # Google Colab (T4 호환 vLLM) 평가 노트북 3종
│   ├── clockbench_unified_q4_q1_colab (일반&피드백).ipynb        # 일반(concise) + 피드백(visual cues) 6모델 통합
│   ├── clockbench_unified_q4_q1_colab(절차형ver).ipynb           # 절차형(procedural) 시계 판독 규칙 6모델 통합
│   └── clockbench_unified_q4_q1_colab (추론 ver).ipynb           # 추론(thinking/CoT) 평가 노트북
├── Result/                                                      # 10회 반복 전체 예측·채점·로그 아카이브 3종
│   ├── clockbench_unified_q4_q1_results_일반&피드백.zip          # concise_nothink + detailed_nothink (6모델)
│   ├── clockbench_unified_q4_q1_results 절차형.zip               # procedural detailed_nothink (6모델)
│   └── clockbench_unified_q4_q1_results_추론.zip                 # concise_thinking + detailed_thinking (LFM 3모델)
└── Human Survey/                                                # 인간 기준선 설문조사 데이터 (N=15, 300응답)
    ├── ClockBench_v1.5.0_Human_Survey_N15_AutoGraded_Summary.csv    # 참가자별·전체 평균 요약표
    ├── ClockBench_v1.5.0_Human_Survey_N15_AutoGraded_ByClock.csv    # 80문항별 정답률 및 최빈 응답
    └── ClockBench_v1.5.0_Human_Survey_N15_RawResponses_Clean.csv    # 300건 정제 원시 응답 로그
```

### 아티팩트 바로가기

| 구분 | 파일 | 내용 |
| :--- | :--- | :--- |
| **노트북 (일반·피드백)** | [`clockbench_unified_q4_q1_colab (일반&피드백).ipynb`](./Code/clockbench_unified_q4_q1_colab%20%28%EC%9D%BC%EB%B0%98%26%ED%94%BC%EB%93%9C%EB%B0%B1%29.ipynb) | vLLM 2웨이브(`Q4→Q1`) + 정규식 구조화 디코딩 · `concise` & `detailed(feedback)` 일괄 실행 |
| **노트북 (절차형)** | [`clockbench_unified_q4_q1_colab(절차형ver).ipynb`](./Code/clockbench_unified_q4_q1_colab%28%EC%A0%88%EC%B0%A8%ED%98%95ver%29.ipynb) | 중심→긴 끝·눈금·직전시각 교차검증 등 절차형 시계 판독 지침 적용 |
| **노트북 (추론)** | [`clockbench_unified_q4_q1_colab (추론 ver).ipynb`](./Code/clockbench_unified_q4_q1_colab%20%28%EC%B6%94%EB%A1%A0%20ver%29.ipynb) | `ENABLE_THINKING=True` · 시침→분침→초침 단계별 추론 및 CoT 평가 |
| **결과 (일반·피드백)** | [`clockbench_unified_q4_q1_results_일반&피드백.zip`](./Result/clockbench_unified_q4_q1_results_%EC%9D%BC%EB%B0%98%26%ED%94%BC%EB%93%9C%EB%B0%B1.zip) | 6모델 × 2조건 × 10 runs (`paired_scores_by_model.csv`, `feedback_bias_diagnostics.csv`, 원시 JSONL) |
| **결과 (절차형)** | [`clockbench_unified_q4_q1_results 절차형.zip`](./Result/clockbench_unified_q4_q1_results%20%EC%A0%88%EC%B0%A8%ED%98%95.zip) | 6모델 × 10 runs 절차형 전체 예측·채점·차트 아카이브 |
| **결과 (추론)** | [`clockbench_unified_q4_q1_results_추론.zip`](./Result/clockbench_unified_q4_q1_results_%EC%B6%94%EB%A1%A0.zip) | LFM2.5-VL 3모델 × 2조건 × 10 runs CoT 평가 아카이브 |
| **인간 설문 요약** | [`ClockBench_v1.5.0_Human_Survey_N15_AutoGraded_Summary.csv`](./Human%20Survey/ClockBench_v1.5.0_Human_Survey_N15_AutoGraded_Summary.csv) | 15명 참가자별 및 전체 평균 정확도·오차·거부율 |
| **인간 문항별 채점** | [`ClockBench_v1.5.0_Human_Survey_N15_AutoGraded_ByClock.csv`](./Human%20Survey/ClockBench_v1.5.0_Human_Survey_N15_AutoGraded_ByClock.csv) | 80문항(Forms A–C 완료 60 + Form D 20) 시계별 정답률 및 최빈 응답 |
| **인간 원시 응답** | [`ClockBench_v1.5.0_Human_Survey_N15_RawResponses_Clean.csv`](./Human%20Survey/ClockBench_v1.5.0_Human_Survey_N15_RawResponses_Clean.csv) | 익명화된 300건 원시 응답 + 아날로그 시계 친숙도 |

### 주요 평가지표 정의

| 지표명 | 정의 |
| :--- | :--- |
| **`Q1_first` (Strict Exact)** | 12시간 정규 표기(`H:MM:SS` on 3침 / `H:MM` on 2침 / `INVALID` on 결손)와 완벽히 일치해야 정답 |
| **`Q1_visible_exact` (VisEx)** | 가시 바늘 기준 정확도 — 3침은 시·분·초 모두 일치, 2침은 시·분 일치 시 정답(2침에 `:00`을 덧붙인 형식 오류 분리) |
| **`tol_1min_12h` / `±5분`** | 12시간 원형 시계판(43,200초 주기) 기준 정답과의 최단 각도 오차가 60초(±1분) / 300초(±5분) 이내인 비율 |
| **`Q1_invalid` (무효 거부율)** | `missing_hand_control` 결손 시계 180장(시침 또는 분침 부재)에 대해 정확히 `INVALID`로 기권한 비율 |
| **`Q4` / `Q4_control` / `cf_flip_all`** | 3개 바늘(`hour_hand`, `minute_hand`, `second_hand`) 불리언 동시 정답률(전체 863장 / 대조군 240장 / 단일 바늘만 추가·제거한 360쌍 모두 정답 비율) |

### 빠른 시작 (Quick Start)

```python
from datasets import load_dataset
import pandas as pd

# 1) Hugging Face에서 ClockBench v1.5.0 (863장, 8개 스플릿) 로드
ds = load_dataset("ClockBenchWithDEV1/clockbench-angle-v1")
print(ds)

# 2) 인간 설문조사 요약 및 문항별 결과 확인
human_summary = pd.read_csv("Human Survey/ClockBench_v1.5.0_Human_Survey_N15_AutoGraded_Summary.csv")
human_by_clock = pd.read_csv("Human Survey/ClockBench_v1.5.0_Human_Survey_N15_AutoGraded_ByClock.csv")
print(human_summary.head())
```

Colab에서 직접 재현하려면 [`Code/`](./Code) 폴더의 `.ipynb` 노트북을 Google Colab (T4 GPU 이상)에서 열고, 2번 셀의 `MODEL_SELECTION`, `PROMPT_MODE`, `ENABLE_THINKING`만 선택한 뒤 전체 실행하면 됩니다.

---

## 🤝 기여자 및 인용 (Contributors & Citation)

- **Benchmark Evaluation, Colab Pipelines & Results**: [@202503660-ai](https://github.com/202503660-ai)
- **Human Survey Design, Data Collection & Clock Generator**: [@HayoonSeo-05](https://github.com/HayoonSeo-05) ([HF `@Hayoon05`](https://huggingface.co/Hayoon05))
- **Dataset Expansion, Schema Hardening & HF Packaging**: [HF `@upsonyeon`](https://huggingface.co/upsonyeon) · [`ClockBenchWithDEV1/clockbench-angle-v1`](https://huggingface.co/datasets/ClockBenchWithDEV1/clockbench-angle-v1)

```bibtex
@dataset{clockbench_angle_v1_2026,
  title   = {ClockBench Angle \& Confusing Variations (v1.5.0) and Open-VLM / Human Evaluation Suite},
  author  = {ClockBenchWithDEV1 Contributors},
  year    = {2026},
  url     = {https://huggingface.co/datasets/ClockBenchWithDEV1/clockbench-angle-v1},
  note    = {Evaluation code, 10-run VLM results, and N=15 human baseline: https://github.com/202503660-ai/clockbench1_dev1}
}
```
