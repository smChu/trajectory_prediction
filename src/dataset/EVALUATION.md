# 원본 VIRAT GT 정량 평가

새 패키지·DIVA Annotation 없이 `Resources/annotations/*.viratdata.objects.txt`의
사람 클래스 1을 사용한다. GT는 추적, EKF 갱신, 직선 예측에 입력하지 않는다.
Homography의 물리 단위가 확인되지 않아 모든 거리는 **Scene 좌표 단위**이며,
서로 다른 Scene의 거리를 합쳐 하나의 ADE/FDE로 보고하지 않는다.

## 데이터 분할

```bash
# 저장소 루트에서 실행
source .venv/bin/activate
python src/dataset/evaluate.py --prepare-split
```

분할은 `runs/evaluation/original_gt_split.json`에 저장되며 기존 파일을 덮어쓰지 않는다.
현재 보정된 R이 있는 0100·0101·0102만 포함한다. 영상 이름의 6자리 촬영본 번호로
그룹화하여 같은 촬영본의 클립이 다른 역할에 들어가지 않게 한다.
기존 R의 원본 촬영본과 그 형제 클립 전체를 보정용으로 예약하고,
나머지 촬영본을 결정적인 해시 순서로 validation/test로 나눈다.
이는 카메라 내 평가이며 새 카메라 일반화 평가는 아니다.
이미 개발 중 관찰한 클립이 있으므로 완전히 보지 않은 blind test로 표현하지 않는다.

## 실행

한 영상에 대한 평가와 기존 화면/영상 저장:

```bash
python "src/dataset/track.py" \
  --source Resources/videos_original/VIRAT_S_010208_07_000768_000791.mp4 \
  --device 0 --evaluate
```

이 명령은 manifest의 split을 강제하지 않는 개별 진단 실행이다.
정식 split별 실행은 다음을 사용한다. 결과와 로그는 매번 새로운
`runs/evaluation/validation_날짜_시간/` 또는 `test_날짜_시간/`에 저장된다.
배치 평가에서는 GUI와 MP4 저장을 생략한다.

```bash
# 먼저 Scene별 가장 짧은 영상 하나씩으로 동작 확인. 전체 성능이 아님.
python src/dataset/evaluate.py --split validation --limit-per-scene 1 --device 0

# 전체 검증 세트: Q 조정에 사용
python src/dataset/evaluate.py --split validation --device 0

# Q 후보를 비교할 때는 동일한 검증 세트와 모든 조건을 유지
python src/dataset/evaluate.py --split validation --device 0 \
  --ekf-q 0.001 0.001 0.0001 0.0001 0.00001

# Q를 결정한 다음, 선택한 동일 Q를 고정하여 최종 평가
python src/dataset/evaluate.py --split test --device 0 \
  --ekf-q 0.001 0.001 0.0001 0.0001 0.00001
```

위 Q는 사용자 요청으로 복원한 기존 고정 기본값이다.
0102 validation에서 10배 후보가 더 낮은 ADE/FDE를 기록했지만 현재 기본값에는 적용하지 않는다.
현재 자동 Q 탐색/선택은 수행하지 않는다. test 결과를 보고 Q를 선택하지 않는다.
새 Scene은 그 Scene의 보정용 데이터와 R을 먼저 준비해야 한다.

## 예측 구간별 원인 분석과 보완

데이터셋의 기본 `--ekf-forecast-mode adaptive`는 갱신 중인 EKF 상태와 공분산을
유지하고 미래 예측 복사본만 보완한다. 최근 9개 실제 위치를 두 구간(1~5, 5~9)으로
회귀해 같은 이동 방향인지 확인한다. 다음 조건을 함께 만족하는 좌표축만 보완한다.

- EKF 속력이 기존 `min_speed` 이상이면서 최근 회귀 속력의 절반 미만이다.
- EKF와 회귀 속도의 해당 축 방향이 반대이고 두 회귀 구간의 방향은 일치한다.
- 관측 구간의 이동량과 현재 위치 지연이 해당 축 회귀 잔차 RMS의 3배를 넘는다.
- 최근 위치와 박스 9개의 관측 시각이 일치하고 마지막 관측은 현재 시점이다.
- 박스 상단 중심과 하단 중심의 이동 방향 cosine이 0.8 이상이고,
  상단 이동 속력이 하단의 절반 이상이다. 높이 흔들림을 이동으로 오인하지 않기 위한 조건이다.

조건이 맞으면 회귀 종점과 속도로 해당 축을 보완해 직진 예측하고, 공분산은
Cartesian 속도 좌표로 변환한 뒤 보완 축의 불확실성을 추가하여 다시 변환한다.
Q와 기본 R, P0, 필터 갱신, 초기화, 준비 구간은 바꾸지 않는다. 이 조건들은
휴리스틱이며 회귀 잔차 3배를 보정된 3-sigma 확률로 해석하지 않는다.
선택 분기와 공분산을 포함한 실제 95% coverage 보정이 완료됐다는 뜻도 아니다.

`legacy`는 변경 전 예측이고, `damped`는 미래 회전율만 지수 감쇠시키는 비교 모드다
(반감기 6프레임 또는 0.25초). 감쇠의 평균과 Jacobian을 함께 변경한다.
감쇠만 적용한 ADE/FDE는 개선되지 않아 기본 adaptive는 정상 구간에서 legacy를 유지한다.
실시간 카메라의 기본값은 기존 legacy이며, 실시간 성능 개선으로 일반화하지 않는다.

```bash
python -B -m src.dataset.track \
  --source Resources/videos_original/VIRAT_S_010208_07_000768_000791.mp4 \
  --ekf-forecast-mode adaptive --evaluate --device 0

# 이전 전체 동작과 비교하려면 legacy와 속도 재획득 비활성화를 함께 지정한다.
python src/dataset/evaluate.py --split validation --device 0 \
  --manifest runs/evaluation/original_gt_split_0102.json --ekf-forecast-mode legacy \
  --no-ekf-motion-reacquisition

# 저장된 기준 평가/관측과 변경 전 코드 스냅샷으로 동일 구간 비교·원인 분석.
# output-dir은 새 경로여야 한다. 여러 영상은 --reference를 반복한다.
python -B -m src.dataset.analyze_forecast_cases \
  --reference runs/benchmark/linear_ekf_20261107_182151_493651/ekf_01.json \
  --baseline-source runs/benchmark/forecast_repair_20261108_174123_143439/ekf_before.py \
  --output-dir runs/benchmark/forecast_case_analysis_new --label development
```

분석 도구는 각 프레임의 모든 필터 상태·공분산이 변경 전 스냅샷과 동일함을 확인한다.
예측 시작 프레임·track ID·GT ID와 12개 미래 GT를 고정하고, 예측이 사라진 구간이나
큰 오차를 제외하지 않는다. GT는 채점과 원인 설명에만 쓰인다. `windows.csv`와
`windows.json`에는 개선·악화 및 기존 Linear 대비 성능을 분리할 수 있는 값을 남긴다.
`render_forecast_cases`는 기존 포스터의 두 대표 구간을 그대로 사용하고,
남은 악화 또는 큰 오차 구간도 함께 그린다. 전체 처리 FPS를 재는 도구는 아니다.

이번 개발에 사용한 3개 영상 120구간과 추가 2개 영상 88구간은 검증 세트 일부다.
추가 검증 결과도 분기 조건 점검에 사용했으므로 blind test나 완전히 독립적인
최종 성능 추정으로 표현하지 않는다. 최종 일반화 확인에는 고정한 정책으로
별도 test를 평가해야 한다. 같은 Scene 안에서만 거리 평균을 합산한다.

## 추가 Scene 사전 보정

Scene별 R은 `runs/calibration/ekf_r_SCENE_yolo26s_imgsz960_maxage60_nms0p65.json`에서
영상 이름을 기준으로 자동 선택한다. Homography도 동일한 Scene 접두사로 선택한다.
`VIRAT_S_000006.mp4` 같은 전체 촬영본 이름도 지원한다.
Q는 여전히 기존 고정값이며, R 사전 보정이 Q 최적화나 ADE/FDE 평가 완료를 의미하지 않는다.

긴 원본은 GT 보행자가 충분한 연속 구간으로 R을 보정할 수 있다. 예:

```bash
python src/dataset/estimate_r.py --source Resources/videos_original/VIRAT_S_000001.mp4 \
  --device 0 --imgsz 960 --start-frame 5700 --max-frames 1800
```

사용한 구간 `[5700, 7500)`은 R JSON의 `frame_range`에 원본 영상 프레임 번호로 기록한다.
최소 100개의 유효 표본과 3명의 서로 다른 GT 보행자 조건은 그대로 적용한다.
GT 대응 이력의 화면 표시 완화는 R 보정에 사용하지 않는다.
특정 구간에서 구한 R은 Scene 전체의 고정 근사값이며, 모든 거리·위치에서 최적이라는 의미가 아니다.

전체 Scene 분할은 기존 0100~0102 분할을 보존하고 **다른 manifest 파일**로 만든다.

```bash
python src/dataset/evaluate.py --prepare-split --all-scenes \
  --manifest runs/evaluation/original_gt_split_all_scenes.json
python src/dataset/evaluate.py --split validation --device 0 \
  --manifest runs/evaluation/original_gt_split_all_scenes.json
```

원본 GT 누락·열 형식 오류는 `excluded`에 기록하고 해당 영상을 평가 목록에서 제외한다.
원본 데이터는 고치거나 삭제하지 않는다. 촬영본 수가 부족한 Scene은
`scene_constraints`에 독립 평가 제한을 기록한다. 같은 보정 촬영본의 다른 클립을
test로 옮겨서 인위적으로 분할하지 않는다.

## 평가 규칙과 지표

- VIRAT EKF의 초기 관측 9개에는 영상 경계 1픽셀 이내에 닿거나 영상 밖으로
  나간 박스를 넣지 않는다. 원본 해상도와 DeepSORT 갱신 박스로 판단하며 GT를
  사용하지 않는다. `--ekf-init-border-margin`으로 여유 폭을 지정할 수 있다.
  유효 관측의 실제 프레임 간격으로 기존 두 구간 회귀를 수행한다.
  초기화 전 마지막 유효 관측과 새 유효 관측의 프레임 번호 차이가 3을 넘으면
  오래된 표본을 버리고 새 관측부터 다시 모은다. 경계 접촉/검출 누락으로 멀리
  떨어진 9개 위치를 합쳐 초기화하는 문제를 막는 공통 규칙이다.
  초기화 이후의 관측 갱신과 DeepSORT 자체는 그대로 유지한다.
  이것은 경계 접촉 필터이며 가림 전체를 판별하거나 운동 추정의 수렴을 보장하지 않는다.
  초기화 후 9프레임 대기는 그대로다. 추가 회귀 안정성 판정·자동 Q 조정은 하지 않는다.
  평가 JSON의 `initialization_policy`에 사용한 조건을 기록하므로 이전 정책의
  결과와 같은 실험으로 섞지 않는다. 기존 Scene별 R은 EKF 이전의 오차로 계산되어
  이 초기화 조건 변경 때문에 다시 계산할 필요는 없다.
- 노란 예측 궤적은 t에서 계산한 t+1~t+12 예측을 t+12까지 고정하고, t+13에 교체한다.
  공분산 타원을 켜면 타원도 같은 구간 동안 고정된다. 그동안 EKF와 미래 예측 계산은
  매 프레임 계속 수행하며, 주황색 GT 경로를 현재 프레임까지 누적한다.
- 정량 평가도 같은 고정 예측을 사용하고, 같은 ID의 다음 평가 구간은 t+13 이후에
  시작한다. 겹치는 미래 구간을 매 프레임 새 평가 표본으로 중복 집계하지 않는다.
- IoU>=0.5, 후보 간 차이>=0.1, 상호 최우선 대응, 3프레임 연속 조건으로
  기준 시점의 GT ID를 결정하고 12프레임 동안 고정한다. 번호가 같다고 대응하지 않는다.
  이후 Track ID가 바뀌거나 없어져도 저장한 예측은 원래 GT ID와 비교한다.
  화면은 한 번 확인한 동일 Track의 GT 대응 이력을 이용해 표시를 유지할 수 있다.
  화면용 `display_gt_id`와 평가용 `gt_id`는 별개이며, 시작 시점에 확정되지 않은
  구간은 이후 GT가 화면에 표시되더라도 평가에는 추가하지 않는다.
- `ADE = (1/12) Σ ||예측(t+k) - GT(t+k)||`, `FDE = ||예측(t+12) - GT(t+12)||`.
  12개 미래 GT가 전부 있고, 박스가 영상 안에 있으며, 투영이 유한한 구간만 평가한다.
  GT 누락은 보간하지 않고, 큰 오차도 제거하지 않는다.
- 기준 방법은 최근 9개 실제 관측과 프레임 번호로 회귀한 직선 예측이다.
  마지막 실제 관측 위치에서 출발하고 누락 프레임 시간도 반영한다.
  EKF와 직선 예측은 정확히 같은 GT/시작 시점/평가 구간을 사용한다.
- 현재 위치 오차는 확정 매칭되고 실제 관측이 있으며 초기화된 EKF의 같은 프레임에서
  관측 지면 위치와 EKF 위치를 GT에 각각 비교한 거리의 평균 및 RMSE이다.
  여기서 관측은 원시 YOLO 박스가 아닌 DeepSORT 갱신 박스의 Bottom Center이다.
- 95% 타원 포함률은 미래 위치 공분산 2x2의 Mahalanobis 제곱거리<=5.991인 GT 비율이다.
  역행렬이 없는 공분산은 포함률 분모에서 제외하고 유효 점 수를 별도로 기록한다.
  이는 조건부 경험적 포함률이며, 명목 95%를 보장하지 않는다.

## 결과 해석

`summary.json`은 Scene별 영상 수, ADE/FDE, 현재 위치 오차, 타원 포함률과 평가 비율을 제공한다.
개별 JSON에는 GT/예측 좌표, 각 미래 프레임의 오차, 모든 예측 구간의 포함/제외 사유가 있다.
표본이 없으면 0 대신 null로 기록한다. 같은 Scene 내에서는 구간별 값을 표본 수로 합산한다.

`evaluated_fraction`은 **생성한 고정 평가 구간 중 평가된 구간 비율**이다.
`association_fraction`은 **보행자 GT 프레임 표본 중 확정 매칭된 비율**이다.
둘 다 전체 시스템의 예측 recall을 대신하지 않는다. IoU와 연속성 조건을 통과한
부분집합이므로 쉬운 사례가 더 포함되는 선택 편향이 있을 수 있다.
`association_changes`는 대응 관계 변경 진단값이며 표준 MOT IDSW 점수가 아니다.
검출되지 않은 사람, 초기화 전 사람, GT가 누락된 사례의 성능이 ADE/FDE에 포함되지 않는 한계를 함께 보고한다.

## Linear / EKF 여섯 지표 한 번에 비교

```bash
python src/dataset/benchmark_linear_ekf.py \
  --source Resources/videos_original/VIRAT_S_010208_07_000768_000791.mp4 \
  --miss-threshold 1.0 \
  --repeats 5 \
  --device 0
```

EKF와 Linear는 CPU, YOLO는 지정한 장치에서 실행한다. 위 명령은 **각 모델을
5회씩, 총 10번** 독립 프로세스로 실행한다. 화면과 MP4 저장을 끄고, STATE
로그와 동일한 관측 JSONL 기록은 두 실행 모두 유지한다. 결과는 매번 새
`runs/benchmark/linear_ekf_날짜_시간/summary.json`과 터미널 표에 저장한다.
동작 확인은 `--repeats 1`로 실행할 수 있다.

| 지표 | 정의 |
|---|---|
| ADE | 공통 평가 구간의 12개 미래 위치 오차 평균 |
| FDE | 공통 평가 구간의 12번째 미래 위치 오차 평균 |
| FPS | 별도 실행한 전체 처리 속도. 반복별 측정 프레임 합 / 측정 시간 합 |
| Mean ms | 예측기 자체 지연시간 평균 |
| P95 ms | 예측기 자체 지연시간의 95백분위 |
| MR (%) | `FDE > --miss-threshold`인 공통 평가 구간 비율 × 100 |

`--miss-threshold 1.0`은 사용자가 정할 허용 거리의 **예시값**이다.
단위는 scene units이며 1m라는 뜻이 아니다. 검증 데이터와 사용 목적에 맞게
임계값을 미리 결정하고, 비교 모델에 동일하게 적용한다. 이 명령은 임계값을
자동으로 최적화하지 않는다.

Linear는 마지막 9개의 실제 관측 위치/시각으로 속도를 회귀하고 마지막 실제
위치에서 미래를 외삽한다. 기존 평가 코드의 Linear와 동일한 함수이며 EKF
갱신이나 공분산 계산을 실행하지 않는다. 초기 관측에는 EKF와 같은 경계/시간
간격 정책을 적용하고 관측 9개 수집 후 9프레임 준비 구간을 사용한다.
EKF의 정지→이동 재초기화는 Linear에는 없으므로 자연스러운 예측 가능 시점은
일부 다를 수 있다.

정확도 평가 시작 시점은 첫 EKF 보고서에 고정한다. 원본 관측/활성 Track ID/GT
대응 JSONL의 해시, 평가 구간과 GT 좌표가 모든 실행에서 같은지 검사한다.
실제 Linear 예측이 기존 EKF 보고서의 Linear 예측과 같은지도 확인한다.
불일치·평가 구간 없음·영상 미완료는 0점으로 대신하지 않고 오류로 알린다.
반복 실행은 속도 측정용이며 정확도 표본 수를 반복 횟수만큼 늘리지 않는다.

지연시간은 최초 50프레임을 제외하고, 두 실행에서 **동일한 프레임에 정확히
동일한 비어 있지 않은 Track ID 집합에 예측을 반환한 경우**만 합산한다.
`manager.step + collect_forecasts`의 실제 벽시계 시간이며, 모든 활성 ID의
이력/상태 갱신과 12단계 예측 패킷 생성을 포함한다. EKF는 공분산 전파/검사도
포함한다. 단위는 모든 활성 ID에 대한 ms/영상 프레임이며 ms/사람이 아니다.
검출·추적·GT 평가·그리기·로그·IO는 이 시간에서 제외한다.

FPS는 초기 10프레임을 제외한 전체 처리 속도로, 예측 지연시간과 다르다.
GT 평가·오버레이 계산·로그·관측 기록도 포함한다. 예측 가능 시점/공분산 처리 등
모델 고유의 작업 차이를 유지하므로 순수 예측 계산 비교에는 Mean/P95 ms를 쓴다.
실행 순서는 첫 반복 EKF→Linear, 두 번째 Linear→EKF로 교대한다.

Linear를 단독 실행해 화면을 확인하는 명령도 지원한다:

```bash
python src/dataset/track.py \
  --source Resources/videos_original/VIRAT_S_010208_07_000768_000791.mp4 \
  --predictor linear --device 0 --evaluate
```

이 단독 실행은 고유 시작 시점을 사용한다. EKF와 같은 평가 구간/속도 조건으로
여섯 지표를 비교할 때는 위의 `benchmark_linear_ekf.py`를 사용한다.

## 추적 중 속도 재획득 비교

기본 활성인 `--ekf-motion-reacquisition`은 최근 관측 속도의 1/4 미만으로 느려진 EKF의
실제 상태를 복구한다. 거의 정지한 상태와 같은 방향의 심한 속도 과소추정을
포함한다. 최근 9개 실제 관측의 두 구간이 같은 방향을 지지하고, 이동량과
위치 지연이 회귀 잔차 RMS의 3배 및 측정 표준편차보다 커야 한다. 박스 상단과
하단의 움직임 검사도 통과해야 하며, 같은 축·방향의 증거가 3회 연속 필요하다.
관측 또는 박스 누락과 조건 실패는 확인 횟수를 초기화한다. Q/R/초기 P0는
바꾸지 않으며 복구 시 현재 공분산을 관측에 기반해 다시 구성한다.

`track.py`, `evaluate.py`, `benchmark_linear_ekf.py`에서 같은 옵션을 지원한다.
이전 adaptive 결과를 재현할 때는 `--no-ekf-motion-reacquisition`을 지정한다.
미래 예측 모델을 바꾸는 `--ekf-forecast-mode`와는 별도 옵션이다.

검출을 다시 실행하지 않고 동일한 관측으로 정확도를 비교하려면 변경 전
`ekf.py`와 `forecast_motion.py`를 함께 보관하고, 완전한 변경 전 평가 JSON과
동일 이름의 관측 JSONL을 준비한다. 다음 명령은 모든 고정 구간을 유지하고
복구를 끈 상태의 매 프레임 x/P가 보관한 구현과 일치하는지도 검사한다.

```bash
python -m src.dataset.benchmark_reacquisition \
  --baseline-src <변경전_src_디렉터리> \
  --reference <변경전_평가.json> \
  --output-dir <새_비교결과_디렉터리>
```

`--reference`는 여러 번 지정할 수 있다. `summary.json`은 전체/영상별 ADE/FDE와
개선·악화·동일 구간 수를, `windows.json`은 악화 사례를 포함한 모든 구간을,
`events.json`은 실제 상태 복구 시점과 원인을 기록한다. 이 재생 비교는 전체
처리 FPS 측정이 아니다. FPS/예측 지연시간은 앞의 독립 실행 벤치마크로 측정한다.

## 정확도를 유지하는 실행 성능 비교

기본 활성인 `--pipeline-detection`은 다음 프레임의 GPU 검출을 현재 프레임의 CPU 특징 추출,
추적, EKF, 평가 및 그리기와 겹친다. 검출은 한 작업 스레드에서 순서대로 실행하고
완료된 CPU 결과를 전달한다. 한 프레임만 미리 준비하며 프레임 생략이나 검출 주기
변경은 없다. 오류는 소비자에 전달하고 종료 시 작업 스레드를 정리한 뒤 영상을 닫는다.
`--no-pipeline-detection`으로 순차 실행할 수 있다.

고정 예측 궤적의 화면 좌표를 재사용하고 기본적으로 숨긴 공분산 타원의 불필요한
경계 계산을 생략한다. `--draw-uncertainty`로 타원 표시를 켜면 실제 공분산으로
계산·표시한다. 예측 공분산 전파와 평가의 타원 포함률 계산은 항상 유지한다.
STATE 로그는 프레임별로 묶되 기존 내용은 유지한다. `--no-log-state`는 로그를 끈다.

변경 전 전체 `src` 사본을 준비하면 다음 명령으로 두 구현을 독립 프로세스에서
교대로 비교할 수 있다. `--source`는 여러 번 지정할 수 있다.

```bash
python -m src.dataset.benchmark_runtime \
  --baseline-src <변경전_src_사본> \
  --source Resources/videos_original/VIRAT_S_010203_08_000895_000975.mp4 \
  --source Resources/videos_original/VIRAT_S_010208_07_000768_000791.mp4 \
  --repeats 2 --device 0 \
  --output-dir <새_결과_디렉터리>
```

모든 관측/Track ID/GT 대응의 해시와 전체 평가 구간, 예측/GT/CV 좌표,
ADE/FDE 및 현재 위치 오차를 정확히 비교한다. 일치하지 않으면 FPS 개선으로
채택하지 않는다. FPS는 전체 측정 프레임 합/시간 합으로 집계하고, 반복 횟수는
정확도 표본 수를 늘리지 않는다. 궤적 그리기·GT 평가·상태 로그·관측 기록을
포함하고 GUI/영상 저장은 끈다. 이는 해당 영상의 처리량이며, 전체 분할 FPS나
카메라 입력부터 표시까지의 지연을 보장하는 수치가 아니다.
