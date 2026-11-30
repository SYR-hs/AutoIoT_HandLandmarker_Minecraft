# AutoIoT_HandLandmarker_Minecraft

한신대학교 **자율지능IoT 시스템** 프로젝트입니다.
**MediaPipe Hand Landmarker**로 양손 제스처를 인식하고, oneM2M/Mobius를 거쳐 **Minecraft 디지털 트윈**을 자율 제어하는 시스템을 구현합니다.

## 개요

- 입력: 웹캠 영상
- 인식: 라즈베리파이에서 MediaPipe Hand Landmarker(`LIVE_STREAM`, `detect_async` + `result_callback`)로 양손의 21개 관절·handedness·제스처 추론
- 전송: nCube-Thyme/&Cube(TAS)를 통해 Mobius(oneM2M) 컨테이너로 JSON 전송
- 제어: PC 판단 모듈이 상태를 해석해 Minecraft 디지털 트윈(캐릭터 이동·블록 액션)을 수행하고, 결과를 다시 피드백

단순 리모컨이 아니라 **인지 → 판단 → 실행 → 피드백**이 순환하는 자율지능 시스템을 목표로 합니다.
(예: 전방 블록 확인·지형 판단 후 이동 결정, 실행 결과를 `getBlockWithData` 등으로 되읽어 다음 판단에 반영)

## 시스템 흐름

```
Webcam → Raspberry Pi (MediaPipe Hand Landmarker LIVE_STREAM)
       → &Cube (TAS) → Mobius (oneM2M)
       → PC Decision Module & Minecraft Digital Twin
```

## 폴더 / 모듈 구성 (예정)

| 경로 | 역할 |
| --- | --- |
| `raspberrypi/` | 웹캠 입력, Hand Landmarker 추론, 제스처 판정, &Cube 전송 |
| `mobius/` | &Cube 리소스 구조·컨테이너 정의 (JSON 직렬화 전송 규격) |
| `pc/` | 판단 모듈(지형 자율 판단), Minecraft 디지털 트윈 제어, 피드백 루프 |
| `docs/` | 설계 문서 및 실습 자료 정리 |

> 구성은 진행하면서 채워 나갑니다.

## 제스처 매핑 (확정 예정)

| 손 | 역할 | 제스처 |
| --- | --- | --- |
| 왼손 | 캐릭터 이동 (앞/뒤/좌/우) | 미정 |
| 오른손 | 블록 액션 (설치/파괴 등) | 미정 |

## 환경

- Raspberry Pi 5, Camera Module / USB Webcam
- Python 3, `mediapipe`, `opencv-python`
- nCube-Thyme(&Cube), Mobius (oneM2M)
- Minecraft Java Edition + Python 제어 모듈
