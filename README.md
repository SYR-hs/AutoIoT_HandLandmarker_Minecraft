# AutoIoT_HandLandmarker_Minecraft

**oneM2M 표준 플랫폼과 MediaPipe Hand Landmarker 기반 양손 비접촉 자율지능 디지털 트윈 제어 시스템**

AIoT 디지털 트윈 시스템 프로젝트입니다. **MediaPipe Hand Landmarker**로 양손 제스처를 인식하고, oneM2M 표준 플랫폼(nCube:Thyme·Mobius)·MQTT·Freeboard 대시보드를 거쳐 **Minecraft 디지털 트윈**을 자율 제어합니다.

실험실·클린룸처럼 키보드와 마우스를 직접 만지기 어려운 비접촉 작업 환경과, 신체적 제약이나 반복 입력 피로를 겪는 사용자를 위한 보조 인터페이스를 목표로 합니다. 단순 리모컨이 아니라 **인지 → 판단 → 실행 → 피드백**이 순환하는 자율지능 시스템을 지향합니다(예: 전방 절벽 감지 시 자동 Shift 보호, 블록 파괴·설치 결과를 `getBlockWithData()`로 되읽어 검증).

## 데모 영상

- **YouTube**: https://youtu.be/lF1hqjeQBus

---

## 1. 시스템 아키텍처 및 핵심 구성

```
[노트북 웹캠 / 라즈베리파이 카메라]
        │  HTTP MJPEG(포트 5000) 또는 --cam 0 (직접 연결)
        ▼
[라즈베리파이 5 / Raspberry Pi 5]  handmove_test.py / hand_stream_sender.py
   MediaPipe Hand Landmarker (LIVE_STREAM, num_hands=2, 21 landmarks)
   classify_hand() + 비대칭 HoldTimer (이동·액션 1.00s / STOP·FIST 0.45s)
        │  확정 상태 변경 시 즉시 + 0.5초 Heartbeat (JSON)
        ├─ HTTP REST ─▶ Mobius http://<MOBIUS_HOST>:7579/Mobius/SYR_DEMO/hand_gesture
        └─ TCP 3105  ─▶ nCube:Thyme (TAS)
                              │
                              ▼
                  Mobius (oneM2M, 포트 7579, hand_gesture 컨테이너)
                     ├─▶ Freeboard 대시보드 (dashboard_hand.json, 1초 주기)
                     └─▶ MQTT (/oneM2M/req/Mobius2/SSYR_DEMO/json, sub_hand_gesture)
                              │
                              ▼
[Windows 노트북]  hand_minecraft_controller.py
   MQTT 구독 → 왼손 이동(key/pos) + 오른손 액션(재무장) + 자율 판단(절벽 Shift·블록 검증)
        │  pydirectinput (w/a/d/shift/space/1~9/좌클릭) + mcpi (getBlock/setBlock/getBlockWithData/postToChat)
        ▼
[Spigot Minecraft 1.21.8 + RaspberryJuice :4711] 디지털 트윈
```

라즈베리파이 5, Mobius 서버, Windows 노트북은 **사용 중인 무선 Wi-Fi 네트워크**로 연결되어 동작합니다.

### 계층별 구성

| 계층 | 구성 요소 | 역할 |
| --- | --- | --- |
| 디바이스 계층 | 웹캠 → 라즈베리파이 5 (`handmove_test.py`, `hand_stream_sender.py`) | MediaPipe Hand Landmarker `LIVE_STREAM` 양손 추론, 9동작 판별·홀드 확정, 확정 상태 비동기 전송 |
| 플랫폼 계층 | nCube:Thyme(&Cube, TCP 3105) / HTTP REST → Mobius(`SYR_DEMO`, 포트 7579) → MQTT / Freeboard(`dashboard_hand.json`) | `hand_gesture` 컨테이너에 JSON 저장·중계, 대시보드 실시간 표시(`refresh: 1`) |
| 응용/실행 계층 | Windows 노트북 (`hand_minecraft_controller.py`, `mcpi` + `pydirectinput`) | 상태 해석, 자율 안전 판단(전 방향 절벽 감지·Shift 보호), Minecraft 1.21.8(Spigot + RaspberryJuice) 디지털 트윈 제어 및 피드백 |

### 저장소 파일 구조

| 파일 | 역할 |
| --- | --- |
| `README.md` | 프로젝트 개요·아키텍처·동작 매핑·설치·실행·검증 결과 문서 |
| `handmove_test.py` | 웹캠 단독 양손 9동작 테스트 스크립트(v4 + 온보딩 가이드). `hand_stream_sender.py`가 import하는 공통 판별 모듈 역할도 겸함 |
| `hand_stream_sender.py` | 확정 상태를 Mobius REST 또는 nCube TCP 3105로 비동기 전송(즉시 CHANGE + 0.5초 Heartbeat) + 웹캠 HUD·`H` 키 가이드 |
| `hand_minecraft_controller.py` | Mobius `hand_gesture` MQTT 구독 → 자율 판단·Minecraft 제어기(v2 + 인게임 채팅 가이드) |
| `dashboard_hand.json` | Freeboard 대시보드 설정(`hand_gesture` 데이터소스, 왼손/오른손/seq/메타 위젯) |
| `.gitignore` | Python 캐시·모델 파일(`*.task`)·비밀 정보 등 제외 |

> `hand_landmarker.task` 모델 파일(대용량 바이너리)은 저장소에 포함하지 않습니다. 아래 설치 방법으로 내려받으세요.

---

## 2. 양손 9동작 매핑

거울 반전(`cv2.flip`) 화면 기준으로 **왼손 영역(0.00~0.45) = 이동**, **오른손 영역(0.55~1.00) = 액션**, 가운데(0.45~0.55)는 데드존입니다. 왼손 4종(이동)과 오른손 6종(액션 5종 + 재무장 1종)으로 구성되며, 출발·액션은 **1.00s**, 정지·재무장은 **0.45s**의 비대칭 홀드를 적용합니다.

### 왼손 — 이동 (상태 유지형)

| 동작 | 제스처 | 실행 | 확정 유지 시간 |
| --- | --- | --- | --- |
| `STOP` | 네 손가락 접힘 + 엄지 접힘(꽉 쥔 주먹 포함) | 정지 (`keyUp`) | 0.45s |
| `FORWARD` | 완전 편 손 (손바닥 + 엄지 오른쪽) | 시선 방향 전진 (`w`) | 1.00s |
| `RIGHT` | 손바닥 정면 + 엄지 단독(엄지 끝 오른쪽) | 우방향 걷기 (`d`) | 1.00s |
| `LEFT` | 손등 정면 + 엄지 단독(엄지 끝 왼쪽) | 좌방향 걷기 (`a`) | 1.00s |

### 오른손 — 액션 (1회 실행 후 주먹/중립 복귀 시 재무장)

| 동작 | 제스처 | 실행 | 확정 유지 시간 |
| --- | --- | --- | --- |
| `NEUTRAL(FIST)` | 주먹 (재무장) | 다음 액션 재무장, 입력 없음 | 0.45s |
| `1:JUMP` | 숫자 1 (검지만) | 제자리 점프 (`space` 0.06s, 이동 키 유지) | 1.00s |
| `2:BREAK` | 숫자 2 (검지+중지 V) | 보고 있는 방향 블록 파괴 (`getBlockWithData()` 검증) | 1.00s |
| `3:PLACE` | 숫자 3 (검지+중지+약지) | 인접면에 블록 설치 (기본 조약돌 id=4, 검증) | 1.00s |
| `4:SCROLL` | 숫자 4 (엄지 제외 네 손가락, 손바닥 정면) | 핫바 1→2→…→9→1 순환 (`--scroll-mode wheel` 선택 가능) | 1.00s |
| `5:ATTACK` | 숫자 5 (다섯 손가락) | 한 번 때리기/공격 (좌클릭) | 1.00s |

### 오인식 방지 가드

| 상태 | 의미 |
| --- | --- |
| `IGNORE(THUMBS_UP)` | 엄지를 수직 위로 든 일반 따봉 → 무시 |
| `IGNORE(BACK_VIEW)` | 오른손 등 정면 → 주먹(NEUTRAL) 외 액션 차단 |
| `IGNORE(UPSIDE_DOWN)` | 손이 180° 뒤집힘 → 무시 |
| `UNMAPPED` / `DEADZONE` | 매핑 외 자세 / 중앙 데드존 → 후보 타이머 리셋, 직전 확정 상태 유지 |

- 전환 중 잠깐 나타나는 중간 프레임 때문에 명령이 오발동하지 않도록 `UNMAPPED`·`IGNORE`·`DEADZONE`은 확정 후보에서 제외합니다.
- 손이 화면에서 사라지면(1.0초 미감지) 왼손은 자동 `STOP`, 오른손은 `NONE`으로 복귀합니다.
- `hand_stream_sender.py`는 확정 상태 변화가 없어도 0.5초마다 Heartbeat를 보내고, 노트북 제어기는 2.0초 이상 패킷이 없으면 자동으로 `STOP`합니다.

---

## 3. 주요 기능 및 핵심 로직

- **`palm_scale` 정규화**: 손바닥 너비 `dist(#5, #17)`를 `palm_scale`로 사용해 손과 카메라 사이 거리가 달라져도 같은 기준으로 판정합니다. 모든 손가락 거리·비율 임계값을 `palm_scale`로 나누어 정규화합니다.
- **2D 외적 기반 손바닥/손등 판별**: 손목(`#0`)→검지 뿌리(`#5`) 벡터와 `#0`→소지 뿌리(`#17`) 벡터의 2D 외적(`orient_score`, 회전 불변)으로 손바닥 정면(`PALM`)·손등 정면(`BACK`)·측면(`EDGE`, `|orient_score| < 0.10`)을 구분합니다.
- **`4:SCROLL` 오인식 가드**: 오른손 `4:SCROLL`은 `PALM`, 정립 상태(`is_upright`), 4개 손가락의 엄격한 신전(거리비·코사인 직선도), 엄지 비돌출 조건을 모두 충족할 때만 인정해 손 뒤집힘이나 엄지 단독 자세에서의 오인식을 차단합니다.
- **양손 공통 주먹 판별(`is_fist_pose`)**: 손바닥 중심(`#9`·`#13` 중점)과 손목(`#0`) 대비 거리 비율을 함께 계산해 꽉 쥔 주먹도 `STOP`·`NEUTRAL(FIST)`로 안정적으로 인식하고, 수직 따봉(`IGNORE(THUMBS_UP)`)만 별도로 제외합니다.
- **비대칭 Hold Timer**: `FORWARD`/`LEFT`/`RIGHT`/`1~5`는 1.00초 유지 시 확정, `STOP`/`NEUTRAL(FIST)`는 0.45초로 단축해 반응성과 안정성을 함께 확보합니다.
- **비동기 송신 큐(LatestPacketQueue)**: 크기 4의 큐와 별도 송신 스레드로 웹캠 루프가 송신 지연에 멈추지 않게 하고, 큐가 가득 차면 오래된 `HEARTBEAT`를 먼저 버려 최신 `CHANGE`가 유실되지 않게 합니다.
- **이중 이동 모드(`--move-mode key|pos`)**: 기본 `key` 모드는 `pydirectinput.keyDown('w'/'a'/'d')` 지속 입력으로 물리 엔진 위에서 부드럽게 이동하고, 비교 실험용 `pos` 모드는 `mc.entity.setPos` 0.16초 좌표 이동을 사용합니다. `1:JUMP`는 별도 스레드에서 `space`를 0.06초 입력해 이동이 끊기지 않게 합니다.
- **자율 지형 판단(`--auto-mode on|off`)**: 진행 방향(`FORWARD`=yaw, `LEFT`=yaw−90°, `RIGHT`=yaw+90°)의 전방 1.0~1.5칸 발밑 2칸이 모두 공기 블록인지 감시하고, 2칸 이상 낙차가 감지되면 즉시 이동 키를 해제한 뒤 `Shift`(웅크리기)를 자동 개입시켜 추락을 막습니다. 방향 전환·`STOP`·절벽 해소·통신 지연·창 비활성·종료 시 자동 해제합니다.
- **핫바 스크롤(`--scroll-mode key`)**: `4:SCROLL`은 핫바 숫자키 `1~9` 순환을 기본으로 하며, `wheel` 모드로 마우스 휠 방식을 선택할 수 있습니다.
- **Closed-loop `[VERIFY]` 피드백**: `2:BREAK`/`3:PLACE`는 시선 레이캐스트(최대 4.5칸)로 대상 블록을 찾은 뒤 `setBlock` → `getBlockWithData()`로 결과를 다시 읽어 `[VERIFY]` 채팅 로그를 남깁니다.
- **온보딩 가이드**: 웹캠 하단에 `H` 키로 켜고 끌 수 있는 2줄 조작 요약(`draw_guide_overlay`)을 표시하고, 제어기 시작 시 인게임 채팅창과 콘솔에 4줄 조작 가이드(`_print_startup_guide()`)를 출력합니다.
- **수신 무결성**: MQTT `vrq` 확인 패킷 무시, `seq` 단조 검사(중복·역순 폐기), 2.0초 패킷 미수신 시 자동 `STOP`, Minecraft 창 활성 시에만 OS 입력 전송, 종료 시 `release_all_keys()`로 `w`/`a`/`d`/`shift`/`space` 전부 해제를 보장합니다.

---

## 4. 설치

### 요구 환경

- Raspberry Pi 5 (라즈베리파이 5, Python 3.10+) — 손 인식·전송
- 노트북 Windows PC — Minecraft 1.21.8 Java Edition + Spigot 서버 + RaspberryJuice(포트 4711)
- nCube:Thyme(&Cube) + Mobius(oneM2M) 서버 (사용 중인 무선 Wi-Fi 네트워크 내, Mobius 포트 7579, CSE `Mobius` / AE `SYR_DEMO`)
- 웹캠 (라즈베리파이 직접 연결 또는 노트북 MJPEG 스트림)

### Python 패키지

```bash
pip install mediapipe opencv-python numpy requests paho-mqtt huggingface_hub
# 노트북(제어기)에서만 추가
pip install mcpi pydirectinput pygetwindow
```

### Hand Landmarker 모델 파일

`handmove_test.py`와 같은 폴더(또는 실행 작업 폴더)에 `hand_landmarker.task`가 필요합니다.

```bash
pip install huggingface_hub
python -c "import shutil; from huggingface_hub import hf_hub_download; p = hf_hub_download(repo_id='litert-community/MediaPipe-HandLandmarker-Full', filename='hand_landmarker.task'); shutil.copy(p, 'hand_landmarker.task'); print('Saved:', p)"
```

### nCube / Mobius / Freeboard 설정

- nCube `conf.js`의 컨테이너 목록에 `hand_gesture`를 추가한 뒤 `node thyme.js`를 재실행합니다. `hand_gesture`는 기존 `facial_recognition`과 분리된 전용 컨테이너입니다.
- Mobius 서버는 사용 중인 무선 Wi-Fi 네트워크 내에서 포트 7579로 동작합니다. 실행 명령의 호스트 부분은 `<MOBIUS_HOST>`로 표기하며, 실제 서버 주소를 지정하세요.
- Freeboard에서 `dashboard_hand.json`을 불러오고, 데이터소스 URL의 호스트를 사용 환경의 Mobius 주소(예: `http://<MOBIUS_HOST>:7579/Mobius/SYR_DEMO/hand_gesture/la`)로 맞춥니다. 설정에는 `Accept: application/json`, `X-M2M-Origin: SSYR_DEMO`, `X-M2M-RI: 12345`, `use_thingproxy: false`, `refresh: 1`이 포함되어 있습니다.
- `SYR_DEMO`는 예시 AE 이름이며, 아래 CLI 옵션 또는 코드 상수로 실행 환경에 맞게 조정할 수 있습니다.

---

## 5. 실행 방법

### 1) 웹캠 단독 손 인식 테스트

```bash
python handmove_test.py
```

- `H` 키: 하단 조작 가이드 오버레이 ON/OFF (기본 ON)
- `Q` / `ESC`: 종료

### 2) Mobius / nCube 전송

```bash
# Mobius REST 직접 전송 (hand_gesture 컨테이너가 없으면 자동 생성 시도)
python hand_stream_sender.py --mode REST --cam http://<CAMERA_STREAM_HOST>:5000/video --mobius http://<MOBIUS_HOST>:7579/Mobius/SYR_DEMO

# 라즈베리파이에 웹캠을 직접 연결한 경우 (nCube TCP 3105)
python hand_stream_sender.py --mode TCP --cam 0 --ncube-host 127.0.0.1 --ncube-port 3105
```

| 옵션 | 설명 |
| --- | --- |
| `--mode rest\|tcp` | `REST`=Mobius 직접 POST, `TCP`=nCube Thyme TCP 3105 |
| `--cam 0\|URL` | 로컬 웹캠 번호 또는 노트북 MJPEG 스트림 URL |
| `--mobius URL` | Mobius AE URL (예: `http://<MOBIUS_HOST>:7579/Mobius/SYR_DEMO`) |
| `--cnt NAME` | 컨테이너 이름 (기본 `hand_gesture`) |
| `--ncube-host` / `--ncube-port` | nCube TCP 주소 (기본 `127.0.0.1:3105`) |
| `--hold SEC` | 확정 유지 시간(초) |
| `--no-gui` | 창 없이 실행 (헤드리스) |

- 웹캠 화면에서도 `H` 키로 조작 가이드를 토글할 수 있습니다.
- 상태 변화 시 즉시 `CHANGE` 패킷을, 변화가 없으면 0.5초마다 `HEARTBEAT` 패킷을 전송합니다.

전송 JSON 예시:

```json
{"seq": 12, "ts": 1766235123.456, "left_hand": "FORWARD", "right_hand": "NONE", "frames": 13, "event": "CHANGE", "left_hold_s": 1.04, "right_hold_s": 0.0}
```

### 3) Minecraft 자율 제어기

```bash
python hand_minecraft_controller.py --host <MOBIUS_HOST>
python hand_minecraft_controller.py --host <MOBIUS_HOST> --move-mode pos --auto-mode off          # 비교 실험용
python hand_minecraft_controller.py --host <MOBIUS_HOST> --pulse-sec 1.5 --scroll-mode wheel     # 펄스 정지 + 휠 스크롤
python hand_minecraft_controller.py --host <MOBIUS_HOST> --dry-run                               # 연결·입력 없이 로그 검증
```

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `--host` | `<MOBIUS_HOST>` | Mobius·MQTT 공통 호스트 (별도 지정: `--mobius-host`, `--mqtt-host`) |
| `--mc-host` / `--mc-port` | `127.0.0.1` / `4711` | Spigot + RaspberryJuice 주소 |
| `--move-mode key\|pos` | `key` | `key`=지속 키 입력(`w`/`a`/`d` KeyDown), `pos`=좌표 이동(비교용) |
| `--auto-mode on\|off` | `on` | 전 방향 절벽 감지 + `AUTO-SHIFT` 자율 보호 on/off |
| `--scroll-mode key\|wheel` | `key` | `4:SCROLL`: 핫바 1~9 숫자키 순환 또는 마우스 휠 |
| `--pulse-sec SEC` | `0` | 이동 시작 후 지정 시간이 지나면 자동 `STOP` (0=비활성) |
| `--dry-run` | off | Minecraft 연결·OS 입력 없이 로그만 출력 |
| `--continuous-break` | off | `2:BREAK` 유지 시 0.45초 간격 연속 파괴 허용 |
| `--place-block-id ID` | `4` | `3:PLACE` 설치 블록 ID (기본 조약돌) |

- 시작 시 MQTT 구독과 `[READY]` 출력 직후, 인게임 채팅창과 콘솔에 4줄 조작 가이드(`_print_startup_guide()`)가 한 번 출력됩니다.
- 오른손 액션의 OS 입력(`1:JUMP`, `4:SCROLL`, `5:ATTACK`)은 Minecraft 창이 활성일 때만 전송합니다.
- `Ctrl+C` 또는 예외 상황에서 `release_all_keys()`로 `w`/`a`/`d`/`shift`/`space`를 전부 해제합니다.

### 조작 가이드 요약 (웹캠 HUD / 인게임 채팅)

```
L: Fist=STOP(0.45s) | Open+ThR=FWD | Palm=R | Back=L
R: Fist=REARM | 1=JMP 2=BRK 3=PLC 4=SCR 5=ATK | [H] [Q]
```

```
[HandGuide] Ready (move=key, auto=on, scroll=key)
[L-Move] Fist=STOP | Open+ThumbR=FWD | Palm+ThumbR=RIGHT | Back+ThumbL=LEFT
[R-Act] Fist=REARM | 1=JUMP | 2=BREAK | 3=PLACE | 4=SCROLL(1-9) | 5=ATTACK
[Hold] Action/Move 1.0s | STOP/Fist 0.45s | No hand 1.0s -> auto STOP
```

---

## 6. 실측 성능 및 검증 결과

| 측정 항목 | 실측 결과 |
| --- | --- |
| 카메라 루프 | CAM 25.0~25.2 fps |
| AI 추론 | AI 11.5~15.4 fps (라즈베리파이 5, `LIVE_STREAM`, 양손 21관절) |
| v3 단독 테스트 (47.87초 녹화 영상) | 전 동작 1.00~1.12 s(11~14 f) 확정, `UNMAPPED`/`IGNORE` 오확정 0건 |
| 비대칭 홀드 실측 | `STOP` 0.56 s / `NEUTRAL(FIST)` 0.48~0.52 s vs 이동·액션 1.00~1.08 s |
| Closed-loop 피드백 | `[VERIFY] PLACE OK (68, 1, 11) (id=4)` — `getBlockWithData()`로 설치 결과 재확인 |
| End-to-End 연동 | nCube `hand_gesture` → Mobius `SYR_DEMO/hand_gesture` → Freeboard 실시간 표시, Minecraft 인게임 제어 확인 |

### 1~4차 반복 테스트 요약

| 차수 | 대상 | 발견된 문제 | 적용 해결책 | 결과 |
| --- | --- | --- | --- | --- |
| 1차 | v1 | 왼손 소지 단독 인식 저조 | 손등 정면+엄지 좌측으로 변경 | 오른손 5동작 정상 |
| 2차 | v2→v3 | `4:SCROLL` 오인식·`UNMAPPED` 튐 | `PALM`·정립 가드 + 1.0s Hold | 1.00~1.12s 확정, 오확정 0건 |
| 3차 | Mobius 연동 | 대시보드 미갱신 | `hand_gesture` 분리·1초 새로고침 | 실시간 표시 성공 |
| 4차 | v4+v2+가이드 | 실전 5종 이슈·학습 부담 | `key` 이동·0.45s 홀드·핫바·`AUTO-SHIFT`·가이드 | 스크롤·주먹·가이드 확인 |

- 4차 실전 테스트에서 확인된 5가지 개선점(좌표 순간이동 끊김, `STOP` 전까지 무한 이동, 꽉 쥔 주먹 `STOP` 인식 실패, `pydirectinput.scroll(-120)` 미동작, 점프+이동 포물선 저하)을 `key` 지속 입력·비차단 `space`(0.06초) 점프·`is_fist_pose()`·0.45초 비대칭 홀드·핫바 `1~9` 순환으로 해결했습니다.
- 웹캠 `H` 토글 가이드와 마인크래프트 채팅 4줄 가이드가 실제 인게임에서 정상 표시됨을 확인했습니다.

---

## 7. 한계점 및 향후 계획

- **시점 회전(Yaw/Pitch)**: IoT 서버 경유 지연과 9동작 혼선을 피하기 위해 손동작에서 제외하고 마우스 입력을 유지합니다.
- **핫바 슬롯 추적**: `--scroll-mode key`는 내부 카운터(`1~9` 순환)를 사용하므로 사용자가 직접 마우스 휠로 슬롯을 바꾸면 실제 슬롯과 어긋날 수 있습니다(`--scroll-mode wheel` 병행 가능).
- **검증 범위**: 단일 사용자·정면 고정 환경을 기준으로 검증했으며, 다중 사용자 환경과 극단적 저조도 조건에 대한 추가 검증이 필요합니다.
- **향후 계획**: 다중 사용자 필터링, 음성·표정 멀티모달 보조 제어, 실제 로봇팔·스마트 장비 디지털 트윈으로의 확장을 진행합니다.

---

## 8. AI 활용 내역

- **설계·코드 검토 및 디버깅 보조**: 생성형 AI(Google Gemini 등)를 활용해 MediaPipe Hand Landmarker 기반 양손 동작 판별 구조, 비대칭 Hold Timer, 안전 제어 로직(`AUTO-SHIFT` 등) 코드 초안 작성·오류 원인 분석 및 리팩토링을 보조받았습니다.
- **도식 제작**: 시스템·판별 구조·제어 흐름 도식은 GPAI Figure Generator를 활용해 생성하고 내용을 검수·수정했습니다.
- **문서 정리 및 교정**: 참고문헌 조사 정리, 보고서 초안 구성 및 문장 교정에 생성형 AI를 활용했으며, 민감 정보와 불필요한 추정 수치가 포함되지 않도록 작성자가 직접 검토했습니다.
- **직접 수행 범위**: 라즈베리파이 5·노트북 환경 구축, 웹캠·Mobius·Freeboard·마인크래프트 실전 테스트, 결과 영상·캡처 수집 및 GitHub 최종 업로드는 작성자가 직접 수행하여 동작을 검증했습니다.

---

## 참고 자료

- MediaPipe Hand Landmarker 공식 문서: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker
- MediaPipe Hand Landmarker 모델: `litert-community/MediaPipe-HandLandmarker-Full` (`hand_landmarker.task`)
- oneM2M / Mobius / nCube-Thyme(&Cube), Freeboard, Spigot + RaspberryJuice
- 관련 선행 연구:
  - 위규준 외, 「oneM2M 플랫폼 기반 손 제스처 인식 디지털 트윈 제어 시스템」, 2026.
  - F. Zhang et al., "MediaPipe Hands: On-device Real-time Hand Tracking," arXiv:2006.10214, 2020.
  - G. Sung et al., "On-device Real-time Hand Gesture Recognition," arXiv:2111.00038, 2021.
  - T. Hobbs and A. Ali, "Smart Home Control Using Real-Time Hand Gesture Recognition and Artificial Intelligence on Raspberry Pi 5," Electronics, vol. 14, no. 20, 3976, 2025.
