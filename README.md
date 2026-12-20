# AutoIoT_HandLandmarker_Minecraft

한신대학교 **자율지능IoT 시스템** 프로젝트입니다.
**MediaPipe Hand Landmarker**로 양손 제스처를 인식하고, oneM2M/Mobius를 거쳐 **Minecraft 디지털 트윈**을 자율 제어하는 시스템을 구현합니다.

단순 리모컨이 아니라 **인지 → 판단 → 실행 → 피드백**이 순환하는 자율지능 시스템을 목표로 합니다.
(예: 전방 절벽 감지 시 자동 Shift 보호, 블록 파괴·설치 결과를 `getBlockWithData`로 되읽어 검증)

---

## 1. 시스템 아키텍처

```
[노트북 웹캠 / 라즈베리파이 카메라]
        │  HTTP MJPEG(포트 5000) 또는 --cam 0 (직접 연결)
        ▼
[라즈베리파이 5]  handmove_test.py / hand_stream_sender.py
   MediaPipe Hand Landmarker (LIVE_STREAM, num_hands=2, 21 landmarks)
   classify_hand() + 비대칭 HoldTimer (출발·액션 1.0s / STOP·FIST 0.45s)
        │  확정 상태 변경 시 즉시 + 0.5초 Heartbeat (JSON)
        ├─ REST ─▶ Mobius http://<host>:7579/Mobius/SYR_DEMO/hand_gesture
        └─ TCP  ─▶ nCube:Thyme (TAS) TCP 3105
                          │
                          ▼
                    Mobius (oneM2M) ──▶ Freeboard 대시보드 (dashboard_hand.json)
                          │  MQTT (sub_hand_gesture)
                          ▼
[노트북 PC]  hand_minecraft_controller.py
   MQTT 구독 → 왼손 이동(key/pos) + 오른손 액션(재무장) + 자율 판단(절벽 Shift·블록 검증)
        │  pydirectinput (w/a/d/shift/space/1~9/좌클릭) + mcpi (getBlock/setBlock/getBlockWithData/postToChat)
        ▼
[Spigot Minecraft + RaspberryJuice :4711] 디지털 트윈
```

### 계층별 구성

| 계층 | 구성 요소 | 역할 |
| --- | --- | --- |
| 디바이스 계층 | 웹캠 → 라즈베리파이 5 | MediaPipe Hand Landmarker `LIVE_STREAM` 양손 추론, 9동작 판별·홀드 확정 |
| 플랫폼 계층 | nCube:Thyme(&Cube) → Mobius(`SYR_DEMO`) → MQTT / Freeboard | `hand_gesture` 컨테이너에 JSON 저장·중계, 대시보드 실시간 표시(`refresh: 1`) |
| 응용/실행 계층 | 노트북 PC (`mcpi` + `pydirectinput`) | 상태 해석, 자율 안전 판단(절벽 감지·Shift 보호), Minecraft 디지털 트윈 제어 및 피드백 |

### 저장소 파일

| 파일 | 역할 |
| --- | --- |
| `handmove_test.py` | 웹캠 단독 양손 9동작 테스트 스크립트 (v4 + 온보딩 가이드). `hand_stream_sender.py`가 import하는 공통 모듈 역할도 겸함 |
| `hand_stream_sender.py` | 확정 상태를 Mobius REST 또는 nCube TCP 3105로 비동기 전송 (즉시 CHANGE + 0.5초 Heartbeat) + 웹캠 HUD·`H` 키 가이드 |
| `hand_minecraft_controller.py` | Mobius `hand_gesture` MQTT 구독 → 자율 판단·Minecraft 제어기 (v2 + 인게임 채팅 가이드) |
| `dashboard_hand.json` | Freeboard 대시보드 설정 (`hand_gesture` 데이터소스, 왼손/오른손/seq/메타 위젯) |
| `.gitignore` | Python 캐시·모델 파일(`*.task`)·비밀 정보 등 제외 |

> `hand_landmarker.task` 모델 파일(대용량 바이너리)은 저장소에 포함하지 않습니다. 아래 설치 방법으로 내려받으세요.

---

## 2. 양손 9동작 명세

거울 반전(`cv2.flip`) 화면 기준으로 **왼손 영역(0.00~0.45) = 이동**, **오른손 영역(0.55~1.00) = 액션**, 가운데(0.45~0.55)는 데드존입니다.

### 왼손 — 이동 (상태 유지형)

| 동작 | 제스처 | 실행 | 확정 유지 시간 |
| --- | --- | --- | --- |
| `STOP` | 네 손가락 접힘 + 엄지 접힘(꽉 쥔 주먹 포함) | 정지 (`keyUp`) | 0.45s |
| `FORWARD` | 완전 편 손 (손바닥 + 엄지 오른쪽) | 전진 (`w`) | 1.0s |
| `RIGHT` | 손바닥 정면 + 엄지 단독(엄지 끝 오른쪽) | 우방향 걷기 (`d`) | 1.0s |
| `LEFT` | 손등 정면 + 엄지 단독(엄지 끝 왼쪽) | 좌방향 걷기 (`a`) | 1.0s |

### 오른손 — 액션 (1회 실행 후 주먹/중립 복귀 시 재무장)

| 동작 | 제스처 | 실행 | 확정 유지 시간 |
| --- | --- | --- | --- |
| `NEUTRAL(FIST)` | 주먹 (재무장) | 다음 액션 재무장, 입력 없음 | 0.45s |
| `1:JUMP` | 숫자 1 (검지만) | 제자리 점프 (`space` 0.06s, 이동 키 유지) | 1.0s |
| `2:BREAK` | 숫자 2 (검지+중지 V) | 보고 있는 방향 블록 파괴 (`getBlockWithData` 검증) | 1.0s |
| `3:PLACE` | 숫자 3 (검지+중지+약지) | 인접면에 블록 설치 (기본 조약돌 id=4, 검증) | 1.0s |
| `4:SCROLL` | 숫자 4 (엄지 제외 네 손가락, 손바닥 정면) | 핫바 1→2→…→9→1 순환 (`--scroll-mode wheel` 선택 가능) | 1.0s |
| `5:ATTACK` | 숫자 5 (다섯 손가락) | 한 번 때리기/공격 (좌클릭) | 1.0s |

### 오인식 방지 가드

| 상태 | 의미 |
| --- | --- |
| `IGNORE(THUMBS_UP)` | 엄지를 수직 위로 든 일반 따봉 → 무시 |
| `IGNORE(BACK_VIEW)` | 오른손 등 정면 → 주먹(NEUTRAL) 외 액션 차단 |
| `IGNORE(UPSIDE_DOWN)` | 손이 180° 뒤집힘 → 무시 |
| `UNMAPPED` / `DEADZONE` | 매핑 외 자세 / 중앙 데드존 → 후보 타이머 리셋, 직전 확정 상태 유지 |

- 손이 화면에서 사라지면(1.0초 미감지) 왼손은 자동 `STOP`, 오른손은 `NONE`으로 복귀합니다.
- `hand_stream_sender.py`는 확정 상태 변화가 없어도 0.5초마다 Heartbeat를 보내고, 노트북 제어기는 2.0초 이상 패킷이 없으면 자동으로 `STOP`합니다.

---

## 3. 설치

### 요구 환경

- 라즈베리파이 5 (Python 3.10+) — 손 인식·전송
- 노트북 Windows PC — Minecraft Java Edition + Spigot 서버 + RaspberryJuice(포트 4711)
- nCube:Thyme(&Cube) + Mobius(oneM2M) 서버 (예: `http://<host>:7579/Mobius`, CSE `Mobius` / AE `SYR_DEMO`)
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

- nCube `conf.js`의 컨테이너 목록에 `hand_gesture`를 추가한 뒤 `node thyme.js`를 재실행합니다.
- Freeboard에서 `dashboard_hand.json`을 불러옵니다. 데이터소스 URL·헤더(`Accept: application/json`, `X-M2M-Origin: SSYR_DEMO`, `use_thingproxy: false`, `refresh: 1`)는 실제 서버 IP에 맞게 수정하세요.
- 코드에 들어 있는 사설 IP(`192.168.219.100`, `192.168.219.104`)과 `SYR_DEMO` 등은 실습 환경 예시값이며, 아래 CLI 옵션 또는 상수로 바꿀 수 있습니다.

---

## 4. 실행 방법

### 1) 웹캠 단독 손 인식 테스트

```bash
python handmove_test.py
```

- `H` 키: 하단 조작 가이드 오버레이 ON/OFF (기본 ON)
- `Q` / `ESC`: 종료

### 2) Mobius / nCube 전송

```bash
# Mobius REST 직접 전송 (hand_gesture 컨테이너가 없으면 자동 생성 시도)
python hand_stream_sender.py --mode REST --cam http://192.168.219.104:5000/video --mobius http://192.168.219.100:7579/Mobius/SYR_DEMO

# 라즈베리파이에 웹캠을 직접 연결한 경우 (nCube TCP 3105)
python hand_stream_sender.py --mode TCP --cam 0 --ncube-host 127.0.0.1 --ncube-port 3105
```

| 옵션 | 설명 |
| --- | --- |
| `--mode rest\|tcp` | `REST`=Mobius 직접 POST, `TCP`=nCube Thyme TCP 3105 |
| `--cam 0\|URL` | 로컬 웹캠 번호 또는 노트북 MJPEG 스트림 URL |
| `--mobius URL` | Mobius AE URL (기본 `http://192.168.219.104:7579/Mobius/SYR_DEMO`) |
| `--cnt NAME` | 컨테이너 이름 (기본 `hand_gesture`) |
| `--ncube-host` / `--ncube-port` | nCube TCP 주소 (기본 `127.0.0.1:3105`) |
| `--hold SEC` | 확정 유지 시간(초) |
| `--no-gui` | 창 없이 실행 (헤드리스) |

- 웹캠 화면에서도 `H` 키로 조작 가이드를 토글할 수 있습니다.

전송 JSON 예시:

```json
{"seq": 12, "ts": 1766235123.456, "left_hand": "FORWARD", "right_hand": "NONE", "frames": 13, "event": "CHANGE", "left_hold_s": 1.04, "right_hold_s": 0.0}
```

### 3) Minecraft 자율 제어기

```bash
python hand_minecraft_controller.py
python hand_minecraft_controller.py --move-mode pos --auto-mode off          # 비교 실험용
python hand_minecraft_controller.py --pulse-sec 1.5 --scroll-mode wheel     # 펄스 정지 + 휠 스크롤
python hand_minecraft_controller.py --dry-run                               # 연결·입력 없이 로그 검증
```

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `--host` | `192.168.219.100` | Mobius·MQTT 공통 호스트 (별도 지정: `--mobius-host`, `--mqtt-host`) |
| `--mc-host` / `--mc-port` | `127.0.0.1` / `4711` | Spigot + RaspberryJuice 주소 |
| `--move-mode key\|pos` | `key` | `key`=지속 키 입력(`w`/`a`/`d` KeyDown), `pos`=기존 좌표 이동(비교용) |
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

## 5. 판별·제어 핵심 로직

- **구역 분리**: 거울 반전 화면 기준 손목 X좌표로 왼손(<0.45)·데드존·오른손(>0.55) 구분, MediaPipe `handedness`와 교차 검증 (거울 반전 보정).
- **손바닥/손등 판별**: `#0→#5`와 `#0→#17`의 2D 외적(`orient_score`, 회전 불변) + 데드밴드(`|orient_score| < 0.10` → `EDGE`).
- **정규화**: 손바닥 너비 `dist(#5,#17)`를 `palm_scale`로 사용해 엄지·손가락 비율 판정.
- **꽉 쥔 주먹 판별**: 손바닥 중심(`#9·#13` 중점) 거리 비율 `< 0.85` 또는 `#4·#5` 비율 `< 0.65`, 네 손가락 접힘을 손목 거리(`×1.05`)·Y축·손바닥 중심 거리(`< 0.72`) 중 하나로 인정 (양손 공통 `is_fist_pose`).
- **비대칭 Hold Timer**: `FORWARD`/`LEFT`/`RIGHT`/`1~5`는 1.0초 유지 시 확정, `STOP`/`NEUTRAL(FIST)`는 0.45초로 단축. `UNMAPPED`·`IGNORE`·`DEADZONE`은 후보 리셋, 손 이탈은 1.0초 후 자동 `STOP`/`NONE`.
- **4:SCROLL / 5:ATTACK 가드**: 손바닥 정면(`PALM`) + 정립(`is_upright`) + 4손가락 엄격 신전(Y 순서·손목/MCP 거리 비율·직선도) + 엄지 비돌출 조건.
- **자율 안전 판단**: `FORWARD(yaw)`·`LEFT(yaw-90°)`·`RIGHT(yaw+90°)` 방향 벡터로 전방 1.0~1.5칸 발밑 2칸이 비었으면 이동 키를 즉시 해제하고 `shift`(웅크리기)를 자동 `keyDown`, 방향 변경·`STOP`·절벽 해소·패킷 지연·창 비활성·종료 시 `keyUp`.
- **Closed-loop 검증**: `2:BREAK`/`3:PLACE`는 시선 레이캐스트(최대 4.5칸)로 대상 블록을 찾은 뒤 `setBlock` → `getBlockWithData`로 결과를 다시 읽어 `[VERIFY]` 채팅 로그를 남깁니다.
- **중복·역순 방지**: MQTT `vrq` 무시, `seq` 단조 검사, 2.0초 패킷 미수신 시 자동 `STOP`.

---

## 6. 개선 이력

### `handmove_test.py` (v1 → v4)

| 버전 | 주요 변경 |
| --- | --- |
| v1 | 로컬 웹캠 단독 `LIVE_STREAM`(640×480, `cv2.flip` 거울 반전), 양손 21관절, 왼손 X구역(0.45/0.55) 분리, 기본 9동작 판별. 1차 테스트에서 오른손 5동작은 정상, 왼손 소지(새끼) 단독 동작 인식 저하 확인 |
| v2 | 왼손 `LEFT`를 '손등 정면 + 엄지 단독'으로 변경. `orient_score` 2D 외적 기반 `PALM`/`BACK` 판별·데드밴드 도입, 손등 정면 주먹 4손가락 보정, `!MISMATCH` 오경고 억제(`raw_score < 0.80`), 일반 따봉 `IGNORE(THUMBS_UP)` 분리 |
| v3 | 오른손 `4:SCROLL` 오인식 보강(`hand_face`, `is_upright`, `thumb_up_only`, `_is_finger_strictly_extended`), 1.0초 `HoldTimer` 확정 트리거 도입, HUD에 `RAW`/`CFM`/`HOLD` 진행 바·축약 태그 적용. 3차 테스트: 전 동작 1.00~1.12초 확정, 오확정 0건 |
| v4 (+guide) | 양손 공통 주먹 판별 헬퍼(`is_fist_pose` — 꽉 쥔 주먹 인식 개선), 비대칭 홀드(`STOP`·`NEUTRAL(FIST)` 0.45초), 웹캠 하단 `H` 키 토글 조작 가이드 오버레이(52/55자 축약) 추가 |

### `hand_stream_sender.py` (v1 → guide)

| 버전 | 주요 변경 |
| --- | --- |
| v1 | Mobius REST·nCube TCP 3105 이중 전송, `seq`/`event`(CHANGE·HEARTBEAT) 패킷, 0.5초 Heartbeat, 오래된 패킷 우선 폐기 큐, `--cam 0` 직접 웹캠 지원, Mobius `hand_gesture` 컨테이너 자동 생성 시도 |
| guide | `draw_hud_panels(..., show_guide=True)`로 가이드 호출 통합(단독 실행 시에도 표시), `H` 키 토글 추가 |

### `hand_minecraft_controller.py` (v1 → v2)

| 버전 | 주요 변경 |
| --- | --- |
| v1 | Mobius `hand_gesture` MQTT 구독, 오른손 재무장, `mc.entity.setPos` 0.16초 좌표 이동 + 레이캐스트 `2:BREAK`/`3:PLACE`(`getBlockWithData` 검증), `pydirectinput` `1:JUMP`/`4:SCROLL`(휠)/`5:ATTACK`(좌클릭), 2.0초 패킷 지연 자동 `STOP`, `--dry-run`, `--continuous-break` |
| v2 (+guide) | 기본 이동을 `pydirectinput.keyDown('w'/'a'/'d')` 지속 입력으로 전환(`--move-mode key\|pos`), 전 방향(`w`/`a`/`d`) 절벽 감지 + `AUTO-SHIFT` 자동 개입·해제, `release_all_keys()`(`w`/`a`/`d`/`shift`/`space`) 종료 보장, `--auto-mode on\|off`·`--pulse-sec` 옵션, `4:SCROLL` 핫바 1~9 숫자키 순환(`--scroll-mode key\|wheel`), `1:JUMP` 비차단 `space` 0.06초 처리, 시작 시 인게임 채팅 4줄 가이드(`_print_startup_guide()`) 추가 |

### `dashboard_hand.json`

- `dashboard_fixed.json`의 설정(`use_thingproxy: false`, `Accept: application/json`, `X-M2M-Origin: SSYR_DEMO`, `refresh: 1`)을 유지하고, `hand_gesture` 데이터소스의 `m2m:cin.con`(객체/문자열 모두 대응)에서 `left_hand`·`right_hand`·`seq`·`event`·`frames`·`ts`를 표시하도록 구성했습니다.

---

## 7. 검증 기록 요약

| 항목 | 결과 |
| --- | --- |
| 라즈베리파이 5 실시간 성능 | CAM 25.0~25.2 fps / AI 추론 11.5~15.4 fps |
| 3차 단독 테스트 (`handmove_test_v3.py`, 47.87초 영상) | 전 동작 확정 1.00~1.12초(11~14프레임), `UNMAPPED`/`IGNORE` 오확정 0건 |
| 2단계 서버·대시보드 | nCube `hand_gesture` → Mobius `SYR_DEMO/hand_gesture` → Freeboard 실시간 표시 확인 |
| 4차 실전 테스트 (`hand_minecraft_controller.py` v1) | 마인크래프트 연동 성공, 5가지 개선점(좌표 이동 부자연스러움·무한 이동·꽉 쥔 주먹 인식·스크롤 미동작·점프+이동 충돌) 도출 |
| 최종 개선(v4/v2 + guide) | 스크롤 정상 작동, 꽉 쥔 주먹 감지 성능 향상, 웹캠 `H` 가이드·마크 인게임 채팅 4줄 가이드 실제 확인 |

---

## 8. 한계 및 향후 계획

- **시선 회전(Yaw/Pitch)**: IoT 서버 경유 지연과 9동작 혼선을 피하기 위해 손동작에서 제외하고 마우스 입력을 유지합니다.
- **핫바 슬롯 추적**: `--scroll-mode key`는 내부 카운터(`1~9` 순환)를 사용하므로 사용자가 직접 마우스 휠로 슬롯을 바꾸면 실제 슬롯과 어긋날 수 있습니다(`--scroll-mode wheel` 병행 가능).
- **네트워크**: 사설 LAN IP·`SYR_DEMO` 이름은 실습 환경 기준이며, 다른 환경에서는 상수/CLI 옵션으로 조정해야 합니다.

---

## 참고 자료

- MediaPipe Hand Landmarker 공식 문서: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker
- MediaPipe Hand Landmarker 모델: `litert-community/MediaPipe-HandLandmarker-Full` (`hand_landmarker.task`)
- oneM2M / Mobius / nCube-Thyme(&Cube), Freeboard, Spigot + RaspberryJuice
