# -*- coding: utf-8 -*-
"""
handmove_test.py (v4 - 양손 공통 주먹 판별 헬퍼 + 비대칭 홀드 STOP/NEUTRAL 0.45s)
로컬 웹캠 단독 MediaPipe Hand Landmarker (LIVE_STREAM) 테스트 스크립트
- hand_stream_sender.py와 100% 호환되는 심볼·함수 시그니처·반환 키 유지
- 종료: 'q' 또는 'ESC'
"""

import math
import sys
import threading
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

# ========= 사용자 설정 상수 =========
CAMERA_SOURCE = 0       # 기본 웹캠(0). 노트북 MJPEG 스트림 사용 시 URL 문자열로 변경 가능
CAPTURE_WIDTH = 640
CAPTURE_HEIGHT = 480

# 화면 정규화 X좌표 구역 (거울 반전 화면 기준)
LEFT_ZONE_MAX = 0.45    # 0.00 ~ 0.45: 왼손 영역 (이동)
RIGHT_ZONE_MIN = 0.55   # 0.55 ~ 1.00: 오른손 영역 (액션) / 사이 구간: 데드존

# 손바닥 너비(#5~#17) 정규화 기반 손가락 판별 임계값
THUMB_EXTEND_RATIO = 0.75
THUMB_TUCK_RATIO = 0.65
RING_Y_MARGIN_RATIO = 0.04
SIDEWAYS_DX_DY_MIN = 1.00      # 수평 ±45° 이내 엄지 폄 판별: |dx| > |dy| * 1.00
THUMBS_UP_DY_DX_MIN = 1.10     # 일반 따봉 판별: -dy > |dx| * 1.10
THUMBS_UP_MIN_DY_RATIO = 0.45  # 일반 따봉 최소 수직 길이: -dy > 0.45 * palm_scale
THUMBS_UP_ABOVE_MCP = 0.15     # 느슨한 주먹 오인 방지: 엄지 끝(#4)이 검지 뿌리(#5)보다 위
PALM_ORIENT_MIN = 0.10         # 손바닥/손등 판별 데드밴드 (|orient_score| < 0.10 -> EDGE)
BACK_FOLD_DIST_RATIO = 1.05    # 손등 정면 주먹 접힘 판별용 거리 비율 (dist(tip,0) < dist(pip,0)*1.05)
MISMATCH_MIN_SCORE = 0.80      # PALM 상태에서 MISMATCH 경고를 띄울 최소 handedness 신뢰도

# 양손 공통 주먹 판별 임계값 (손바닥 중심 #9·#13 중점 및 손목 #0 대비 비율)
FIST_TIP_WRIST_RATIO = 1.05
FIST_TIP_CENTER_RATIO = 0.72
FIST_THUMB_CENTER_RATIO = 0.85

# 오른손 4:SCROLL / 5:ATTACK 신전 검증 임계값 (기울임·손등 오인식 방지)
STRICT_WRIST_EXT_RATIO = 1.15  # dist(tip, wrist) > dist(pip, wrist) * 1.15
STRICT_MCP_EXT_RATIO = 1.10    # dist(tip, mcp) > dist(pip, mcp) * 1.10
STRICT_STRAIGHT_COS_MIN = 0.65 # (pip-mcp)·(tip-pip) 코사인 유사도 > 0.65
UPRIGHT_MCP_DY_MIN = 0.35      # 손목(#0) 대비 중지 뿌리(#9)가 위쪽(거꾸로 뒤집힘 차단)

# 비대칭 홀드 타이머 설정
HOLD_CONFIRM_SECONDS = 1.0            # 출발·액션 확정 유지 시간(초)
STOP_HOLD_CONFIRM_SECONDS = 0.45      # 정지(STOP)·재무장(NEUTRAL(FIST)) 단축 유지 시간(초)
FAST_HOLD_STATES = frozenset({"STOP", "NEUTRAL(FIST)"})
AI_STALE_TIMEOUT_SEC = 1.0            # AI 콜백이 1초 이상 멈출 경우 안전하게 None 처리

# MediaPipe Tasks API 별칭
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# 21개 손 관절 연결선 (MediaPipe 버전에 의존하지 않도록 직접 정의)
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # 엄지
    (0, 5), (5, 6), (6, 7), (7, 8),          # 검지
    (0, 9), (9, 10), (10, 11), (11, 12),     # 중지
    (0, 13), (13, 14), (14, 15), (15, 16),   # 약지
    (0, 17), (17, 18), (18, 19), (19, 20),   # 소지
    (5, 9), (9, 13), (13, 17),               # 손바닥 아치
)
FINGERTIP_IDS = {4, 8, 12, 16, 20}

# 오버레이 태그 축약 표기 (손 위 긴 문자열 겹침 완화)
SHORT_GESTURE_TAGS = {
    "STOP": "STOP",
    "FORWARD": "FWD",
    "RIGHT": "RIGHT",
    "LEFT": "LEFT",
    "NEUTRAL(FIST)": "FIST",
    "1:JUMP": "1:JMP",
    "2:BREAK": "2:BRK",
    "3:PLACE": "3:PLC",
    "4:SCROLL": "4:SCR",
    "5:ATTACK": "5:ATK",
    "IGNORE(THUMBS_UP)": "IGN:TU",
    "IGNORE(BACK_VIEW)": "IGN:BK",
    "IGNORE(UPSIDE_DOWN)": "IGN:UD",
    "UNMAPPED": "UNMAP",
    "DEADZONE": "DEAD",
}

# ========= 모델 파일 확인 =========
def resolve_model_path() -> Path:
    """스크립트 폴더 -> 현재 작업 폴더 순으로 hand_landmarker.task 탐색"""
    script_dir_model = Path(__file__).resolve().parent / "hand_landmarker.task"
    cwd_model = Path.cwd() / "hand_landmarker.task"

    if script_dir_model.is_file():
        return script_dir_model
    if cwd_model.is_file():
        return cwd_model

    print("=" * 68)
    print("[ERROR] 'hand_landmarker.task' 모델 파일을 찾을 수 없습니다.")
    print(f"  - 확인 경로 1: {script_dir_model}")
    print(f"  - 확인 경로 2: {cwd_model}")
    print("\n[해결 방법] 아래 명령으로 현재 폴더에 모델 파일을 내려받은 뒤 다시 실행하세요:")
    print("  pip install huggingface_hub")
    print(
        '  python -c "import shutil; from huggingface_hub import hf_hub_download; '
        "p = hf_hub_download(repo_id='litert-community/MediaPipe-HandLandmarker-Full', "
        "filename='hand_landmarker.task'); shutil.copy(p, 'hand_landmarker.task'); "
        "print('Saved:', p)\""
    )
    print("\n  공식 문서: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker")
    print("=" * 68)
    sys.exit(1)

# ========= 스레드 안전 결과 공유 객체 =========
class SharedDetectionState:
    def __init__(self):
        self._lock = threading.Lock()
        self._latest_result = None
        self._latest_ts_ms = -1
        self._callback_count = 0
        self._last_callback_mono = time.monotonic()
        self._stopped = False

    def update(self, result, timestamp_ms: int):
        with self._lock:
            if self._stopped:
                return
            self._latest_result = result
            self._latest_ts_ms = timestamp_ms
            self._callback_count += 1
            self._last_callback_mono = time.monotonic()

    def read(self):
        with self._lock:
            return self._latest_result, self._latest_ts_ms, self._callback_count

    def read_with_age(self):
        with self._lock:
            age = max(0.0, time.monotonic() - self._last_callback_mono)
            return self._latest_result, self._latest_ts_ms, self._callback_count, age

    def stop(self):
        with self._lock:
            self._stopped = True

# ========= 비대칭 홀드 타이머 (일반 1.0초 / STOP·NEUTRAL(FIST) 0.45초) =========
def is_ignored_state(state) -> bool:
    """확정 후보에서 제외할 과도·무시 상태 판별"""
    return (
        state is None
        or state in ("UNMAPPED", "DEADZONE")
        or str(state).startswith("IGNORE(")
    )

class HoldTimer:
    """
    raw_state를 시간(monotonic) 기준으로 감시하여 유지 조건 충족 시 confirmed_state를 갱신한다.
    - 일반 출발/액션(FORWARD, LEFT, RIGHT, 1~5): hold_seconds(기본 1.0초)
    - 명시적 정지/재무장(STOP, NEUTRAL(FIST)): short_hold_seconds(기본 0.45초)
    - 손 화면 이탈(None): 오작동 방지를 위해 항상 hold_seconds(기본 1.0초) 적용
    - UNMAPPED / IGNORE(...) / DEADZONE: 후보 타이머 리셋, 직전 confirmed_state 유지
    """

    def __init__(
        self,
        hold_seconds: float = HOLD_CONFIRM_SECONDS,
        initial_state: str = "STOP",
        no_hand_state: str = "STOP",
        auto_reset_on_no_hand: bool = True,
        short_hold_seconds: float = STOP_HOLD_CONFIRM_SECONDS,
        short_hold_states=FAST_HOLD_STATES,
    ):
        self.hold_seconds = max(0.0, float(hold_seconds))
        self.short_hold_seconds = max(0.0, min(self.hold_seconds, float(short_hold_seconds)))
        self.short_hold_states = frozenset(short_hold_states or ())
        self.confirmed_state = initial_state
        self.no_hand_state = no_hand_state
        self.auto_reset_on_no_hand = auto_reset_on_no_hand

        self.candidate_state = None
        self.candidate_start = None
        self.candidate_frames = 0
        self.hold_elapsed = 0.0
        self.active_target_seconds = self.hold_seconds

        self.confirmed_hold_s = 0.0
        self.confirmed_frames = 0

    def _reset_candidate(self):
        self.candidate_state = None
        self.candidate_start = None
        self.candidate_frames = 0
        self.hold_elapsed = 0.0
        self.active_target_seconds = self.hold_seconds

    def _required_seconds(self, raw_state, target: str) -> float:
        if raw_state is not None and target in self.short_hold_states:
            return self.short_hold_seconds
        return self.hold_seconds

    def update(self, raw_state, now_mono: float):
        """
        반환: (changed: bool, confirmed_state: str, confirmed_hold_s: float, confirmed_frames: int)
        """
        if raw_state is None:
            if not self.auto_reset_on_no_hand:
                self._reset_candidate()
                return False, self.confirmed_state, self.confirmed_hold_s, self.confirmed_frames
            target = self.no_hand_state
        elif is_ignored_state(raw_state):
            self._reset_candidate()
            return False, self.confirmed_state, self.confirmed_hold_s, self.confirmed_frames
        else:
            target = raw_state

        if target == self.confirmed_state:
            self._reset_candidate()
            return False, self.confirmed_state, self.confirmed_hold_s, self.confirmed_frames

        req_sec = self._required_seconds(raw_state, target)

        if target != self.candidate_state:
            self.candidate_state = target
            self.candidate_start = now_mono
            self.candidate_frames = 1
            self.hold_elapsed = 0.0
            self.active_target_seconds = req_sec
            return False, self.confirmed_state, self.confirmed_hold_s, self.confirmed_frames

        self.active_target_seconds = req_sec
        self.candidate_frames += 1
        self.hold_elapsed = max(0.0, now_mono - self.candidate_start)

        if self.hold_elapsed >= req_sec:
            self.confirmed_state = target
            self.confirmed_hold_s = round(self.hold_elapsed, 3)
            self.confirmed_frames = self.candidate_frames
            elapsed_out = self.confirmed_hold_s
            frames_out = self.confirmed_frames
            self._reset_candidate()
            return True, self.confirmed_state, elapsed_out, frames_out

        return False, self.confirmed_state, self.confirmed_hold_s, self.confirmed_frames

    def progress_ratio(self) -> float:
        denom = self.active_target_seconds if self.candidate_state is not None else self.hold_seconds
        if self.candidate_state is None or denom <= 0.0:
            return 0.0
        return min(1.0, max(0.0, self.hold_elapsed / denom))

# ========= 기하학 유틸 및 양손 공통 주먹 판별 헬퍼 =========
def _dist(p1, p2) -> float:
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

def _palm_center(lm):
    """손바닥 중심 좌표 (#9 중지 뿌리와 #13 약지 뿌리의 중점)"""
    return ((lm[9].x + lm[13].x) * 0.5, (lm[9].y + lm[13].y) * 0.5)

def _dist_xy(p, xy) -> float:
    return math.hypot(p.x - xy[0], p.y - xy[1])

def is_fist_pose(lm, palm_scale: float, thumb_up_only: bool):
    """
    양손 공통 주먹 판별 헬퍼 (손바닥 중심 #9·#13 중점 + 손목 #0 거리 비율)
    - 꽉 쥔 주먹에서 엄지가 중지·약지 위로 말려 dist(#4,#5)가 커져도 안정 인식
    - 실제 수직 따봉(thumb_up_only)은 명시적으로 제외
    반환: (is_fist: bool, four_all_folded: bool, thumb_tucked_for_fist: bool, t_center_ratio: float)
    """
    wrist = lm[0]
    center_xy = _palm_center(lm)
    t_center_ratio = _dist_xy(lm[4], center_xy) / palm_scale

    if thumb_up_only:
        return False, False, False, t_center_ratio

    four_folded = []
    for _mcp_id, pip_id, tip_id in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        tip, pip = lm[tip_id], lm[pip_id]
        y_folded = tip.y > pip.y
        wrist_folded = _dist(tip, wrist) < (_dist(pip, wrist) * FIST_TIP_WRIST_RATIO)
        center_folded = (_dist_xy(tip, center_xy) / palm_scale) < FIST_TIP_CENTER_RATIO
        four_folded.append(y_folded or wrist_folded or center_folded)

    four_all_folded = all(four_folded)
    t_idx_ratio = _dist(lm[4], lm[5]) / palm_scale
    thumb_tucked = (t_idx_ratio < THUMB_TUCK_RATIO) or (t_center_ratio < FIST_THUMB_CENTER_RATIO)

    return (four_all_folded and thumb_tucked), four_all_folded, thumb_tucked, t_center_ratio

def _cos_extension(mcp, pip, tip) -> float:
    """mcp->pip 벡터와 pip->tip 벡터의 코사인 유사도 (곧게 펴질수록 +1.0)"""
    v1x, v1y = pip.x - mcp.x, pip.y - mcp.y
    v2x, v2y = tip.x - pip.x, tip.y - pip.y
    denom = max(math.hypot(v1x, v1y) * math.hypot(v2x, v2y), 1e-6)
    return (v1x * v2x + v1y * v2y) / denom

def _is_folded_back_view(tip, pip, wrist) -> bool:
    """손등 정면일 때 손가락 접힘 판별: Y축 하강 또는 손목 대비 거리 축소"""
    return (tip.y > pip.y) or (_dist(tip, wrist) < _dist(pip, wrist) * BACK_FOLD_DIST_RATIO)

def _is_finger_strictly_extended(mcp, pip, tip, wrist) -> bool:
    """
    기울어짐/뒤집힘 오인식을 줄이기 위한 엄격 신전 판별:
    1) Y축 순서: tip < pip < mcp
    2) 손목 거리 증가: dist(tip, wrist) > dist(pip, wrist) * STRICT_WRIST_EXT_RATIO
    3) MCP 거리 증가: dist(tip, mcp) > dist(pip, mcp) * STRICT_MCP_EXT_RATIO
    4) 직선도: cos(mcp->pip, pip->tip) > STRICT_STRAIGHT_COS_MIN
    """
    y_open = tip.y < pip.y < mcp.y
    wrist_ext = _dist(tip, wrist) > _dist(pip, wrist) * STRICT_WRIST_EXT_RATIO
    mcp_ext = _dist(tip, mcp) > _dist(pip, mcp) * STRICT_MCP_EXT_RATIO
    straight = _cos_extension(mcp, pip, tip) > STRICT_STRAIGHT_COS_MIN
    return y_open and wrist_ext and mcp_ext and straight

def classify_hand(lm, raw_label: str, raw_score: float) -> dict:
    """
    거울 반전(cv2.flip(frame, 1)) 프레임 기준 단일 손 분석 (기존 v3 시그니처·반환 키 호환 유지)
    - 양손 공통 주먹 판별(is_fist_pose)로 꽉 쥔 주먹의 STOP / NEUTRAL(FIST) 인식률 보강
    - 왼손: PALM+엄지 오른쪽 = RIGHT / BACK+엄지 왼쪽 = LEFT
    - 오른손: 4:SCROLL은 PALM + 정립 + 4손가락 엄격 신전 + 엄지 비돌출 시에만 성립
    """
    wrist = lm[0]

    # 거울 반전 프레임은 MediaPipe handedness 라벨이 반대로 출력되므로 보정
    if raw_label == "Right":
        mp_role = "LEFT"
    elif raw_label == "Left":
        mp_role = "RIGHT"
    else:
        mp_role = "UNKNOWN"

    # 화면 X좌표 구역 분리 (중앙 데드존 포함)
    if wrist.x < LEFT_ZONE_MAX:
        zone_role = "LEFT"
    elif wrist.x > RIGHT_ZONE_MIN:
        zone_role = "RIGHT"
    else:
        zone_role = "DEADZONE"

    zone_mismatch = (
        zone_role in ("LEFT", "RIGHT")
        and mp_role in ("LEFT", "RIGHT")
        and zone_role != mp_role
    )

    palm_scale = max(_dist(lm[5], lm[17]), 1e-5)

    # 2D 외적 기반 손바닥/손등 판별 (#0->#5 x #0->#17, 회전 불변)
    v1x, v1y = lm[5].x - wrist.x, lm[5].y - wrist.y
    v2x, v2y = lm[17].x - wrist.x, lm[17].y - wrist.y
    denom = max(math.hypot(v1x, v1y) * math.hypot(v2x, v2y), 1e-6)
    orient_score = (v1x * v2y - v1y * v2x) / denom
    mcp_dx = (lm[5].x - lm[17].x) / palm_scale

    is_upright = (wrist.y - lm[9].y) > (UPRIGHT_MCP_DY_MIN * palm_scale)

    # 기본 4손가락(검·중·약·소) 펴짐 판정 (이미지 Y축은 위쪽이 더 작음)
    index_open = lm[8].y < lm[6].y
    middle_open = lm[12].y < lm[10].y
    ring_open = lm[16].y < (lm[14].y + RING_Y_MARGIN_RATIO * palm_scale)
    pinky_open = lm[20].y < lm[18].y
    four_pattern = (index_open, middle_open, ring_open, pinky_open)

    # 4손가락 엄격 신전 여부 (오른손 4:SCROLL / 5:ATTACK 보강용)
    strict_four = (
        _is_finger_strictly_extended(lm[5], lm[6], lm[8], wrist),
        _is_finger_strictly_extended(lm[9], lm[10], lm[12], wrist),
        _is_finger_strictly_extended(lm[13], lm[14], lm[16], wrist),
        _is_finger_strictly_extended(lm[17], lm[18], lm[20], wrist),
    )

    # 엄지 거리 비율 및 방향 편차
    t_ratio = _dist(lm[4], lm[5]) / palm_scale
    t_dx = lm[4].x - lm[2].x
    t_dy = lm[4].y - lm[2].y
    thumb_tucked = t_ratio < THUMB_TUCK_RATIO

    # 수직 일반 따봉 판별 (실제 따봉만 명확히 제외)
    thumb_up_only = (
        lm[4].y < lm[3].y < lm[2].y
        and (-t_dy > abs(t_dx) * THUMBS_UP_DY_DX_MIN)
        and (-t_dy > THUMBS_UP_MIN_DY_RATIO * palm_scale)
        and ((lm[5].y - lm[4].y) > THUMBS_UP_ABOVE_MCP * palm_scale)
    )

    # 양손 공통 주먹 판별 헬퍼 호출
    is_fist, _fist_four_folded, fist_thumb_tucked, t_center_ratio = is_fist_pose(
        lm, palm_scale, thumb_up_only
    )

    thumb_flag = "?"
    disp_four = four_pattern
    hand_face = "-"
    hd_note = ""
    gesture = "DEADZONE"

    if zone_role == "LEFT":
        # 거울 반전 왼손: orient_score 음수 = PALM, 양수 = BACK
        if orient_score <= -PALM_ORIENT_MIN:
            hand_face = "PALM"
        elif orient_score >= PALM_ORIENT_MIN:
            hand_face = "BACK"
        else:
            hand_face = "EDGE"

        if hand_face == "BACK":
            disp_four = (
                not _is_folded_back_view(lm[8], lm[6], wrist),
                not _is_folded_back_view(lm[12], lm[10], wrist),
                not _is_folded_back_view(lm[16], lm[14], wrist),
                not _is_folded_back_view(lm[20], lm[18], wrist),
            )
        else:
            disp_four = four_pattern

        four_all_folded = not any(disp_four)
        four_all_open = all(disp_four)

        if zone_mismatch and (hand_face == "BACK" or raw_score < MISMATCH_MIN_SCORE):
            zone_mismatch = False
            hd_note = "ok"

        thumb_open_right = (lm[4].x > lm[3].x) and (t_dx > 0) and (t_ratio > THUMB_EXTEND_RATIO)
        thumb_sideways_right = thumb_open_right and (t_dx > abs(t_dy) * SIDEWAYS_DX_DY_MIN)

        thumb_open_left = (lm[4].x < lm[3].x) and (t_dx < 0) and (t_ratio > THUMB_EXTEND_RATIO)
        thumb_sideways_left = thumb_open_left and (-t_dx > abs(t_dy) * SIDEWAYS_DX_DY_MIN)

        if thumb_up_only:
            thumb_flag = "U"
        elif thumb_sideways_right and hand_face != "BACK":
            thumb_flag = "R"
        elif thumb_sideways_left and hand_face != "PALM":
            thumb_flag = "L"
        elif thumb_open_right:
            thumb_flag = "O"
        elif thumb_tucked or fist_thumb_tucked:
            thumb_flag = "X"
        else:
            thumb_flag = "?"

        # 따봉 가드를 최우선 검사하고, 꽉 쥔 주먹(is_fist)을 STOP으로 안정 분류
        if four_all_folded and thumb_up_only:
            gesture = "IGNORE(THUMBS_UP)"
        elif four_all_folded and thumb_sideways_right and hand_face == "PALM":
            gesture = "RIGHT"
        elif four_all_folded and thumb_sideways_left and hand_face == "BACK":
            gesture = "LEFT"
        elif is_fist or (four_all_folded and thumb_tucked):
            gesture = "STOP"
        elif four_all_open and thumb_open_right and hand_face != "BACK":
            gesture = "FORWARD"
        else:
            gesture = "UNMAPPED"

    elif zone_role == "RIGHT":
        # 거울 반전 오른손: orient_score 부호가 왼손의 반대 (양수 = PALM, 음수 = BACK)
        if orient_score >= PALM_ORIENT_MIN:
            hand_face = "PALM"
        elif orient_score <= -PALM_ORIENT_MIN:
            hand_face = "BACK"
        else:
            hand_face = "EDGE"

        if hand_face == "BACK":
            disp_four = (
                not _is_folded_back_view(lm[8], lm[6], wrist),
                not _is_folded_back_view(lm[12], lm[10], wrist),
                not _is_folded_back_view(lm[16], lm[14], wrist),
                not _is_folded_back_view(lm[20], lm[18], wrist),
            )
            if zone_mismatch:
                zone_mismatch = False
                hd_note = "ok"
        elif zone_mismatch and raw_score < MISMATCH_MIN_SCORE:
            zone_mismatch = False
            hd_note = "ok"
        else:
            disp_four = four_pattern

        four_all_folded = not any(disp_four)
        strict_open_count = sum(strict_four)

        thumb_dir_left = lm[4].x < lm[3].x < lm[2].x
        thumb_open_left = thumb_dir_left and (t_ratio > THUMB_EXTEND_RATIO)
        thumb_extended_out_left = thumb_dir_left and (lm[4].x < lm[5].x - 0.20 * palm_scale)

        if thumb_up_only:
            thumb_flag = "U"
        elif thumb_open_left:
            thumb_flag = "O"
        elif thumb_tucked or fist_thumb_tucked:
            thumb_flag = "X"
        else:
            thumb_flag = "?"

        # 가드 1: 거꾸로 뒤집힌 손 차단 (180° 회전 포함)
        if not is_upright:
            gesture = "IGNORE(UPSIDE_DOWN)"
        # 가드 2: 오른손 엄지 단독(따봉) 차단 (주먹·미세 튐·손등 무관)
        elif thumb_up_only and strict_open_count == 0:
            gesture = "IGNORE(THUMBS_UP)"
        # 가드 3: 손등 정면 시 주먹(NEUTRAL(FIST))만 허용하고 나머지 액션은 차단
        elif hand_face == "BACK":
            if is_fist or (four_all_folded and thumb_tucked):
                gesture = "NEUTRAL(FIST)"
            else:
                gesture = "IGNORE(BACK_VIEW)"
        # 가드 4: 정상 확인된 1~3 동작 유지 + 4:SCROLL / 5:ATTACK 엄격 신전·PALM 조건 적용
        elif four_pattern == (True, False, False, False) and not thumb_open_left and not thumb_up_only:
            gesture = "1:JUMP"
        elif four_pattern == (True, True, False, False) and not thumb_open_left and not thumb_up_only:
            gesture = "2:BREAK"
        elif four_pattern == (True, True, True, False) and not thumb_open_left and not thumb_up_only:
            gesture = "3:PLACE"
        elif (
            hand_face == "PALM"
            and all(strict_four)
            and not thumb_open_left
            and not thumb_up_only
            and not thumb_extended_out_left
        ):
            gesture = "4:SCROLL"
        elif (
            hand_face == "PALM"
            and all(strict_four)
            and thumb_open_left
        ):
            gesture = "5:ATTACK"
        elif is_fist or (four_all_folded and thumb_tucked):
            gesture = "NEUTRAL(FIST)"
        else:
            gesture = "UNMAPPED"

    else:
        thumb_flag = "X" if (thumb_tucked or fist_thumb_tucked) else "-"
        gesture = "DEADZONE"

    return {
        "role": zone_role,
        "mp_role": mp_role,
        "raw_label": raw_label,
        "raw_score": raw_score,
        "zone_mismatch": zone_mismatch,
        "hd_note": hd_note,
        "hand_face": hand_face,
        "orient_score": orient_score,
        "mcp_dx": mcp_dx,
        "is_upright": is_upright,
        "strict_four": strict_four,
        "is_fist": is_fist,
        "t_center_ratio": t_center_ratio,
        "fingers": {
            "T": thumb_flag,
            "I": "O" if disp_four[0] else "X",
            "M": "O" if disp_four[1] else "X",
            "R": "O" if disp_four[2] else "X",
            "P": "O" if disp_four[3] else "X",
        },
        "t_ratio": t_ratio,
        "t_dx": t_dx,
        "t_dy": t_dy,
        "palm_scale": palm_scale,
        "gesture": gesture,
    }

# ========= 시각화 유틸 =========
def draw_zones(frame):
    h, w, _ = frame.shape
    x_left = int(w * LEFT_ZONE_MAX)
    x_right = int(w * RIGHT_ZONE_MIN)

    cv2.line(frame, (x_left, 0), (x_left, h), (180, 180, 180), 1, cv2.LINE_AA)
    cv2.line(frame, (x_right, 0), (x_right, h), (180, 180, 180), 1, cv2.LINE_AA)

    cv2.putText(frame, "LEFT ZONE (MOVE)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 220, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, "DEAD", (x_left + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(frame, "RIGHT ZONE (ACTION)", (x_right + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 200, 0), 1, cv2.LINE_AA)

def draw_hand_skeleton(frame, lm, info: dict):
    h, w, _ = frame.shape

    if info["zone_mismatch"]:
        line_color = (0, 110, 255)
    elif info["role"] == "LEFT":
        line_color = (0, 220, 140) if info["hand_face"] == "BACK" else (0, 220, 0)
    elif info["role"] == "RIGHT":
        line_color = (80, 140, 255) if info["hand_face"] == "BACK" else (255, 190, 0)
    else:
        line_color = (160, 160, 160)

    pts = [(int(p.x * w), int(p.y * h)) for p in lm]

    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], line_color, 2, cv2.LINE_AA)

    for idx, (px, py) in enumerate(pts):
        radius = 5 if idx in FINGERTIP_IDS else 3
        joint_color = (0, 255, 255) if idx in FINGERTIP_IDS else (255, 255, 255)
        cv2.circle(frame, (px, py), radius, joint_color, -1, cv2.LINE_AA)
        cv2.circle(frame, (px, py), radius, line_color, 1, cv2.LINE_AA)

    short_g = SHORT_GESTURE_TAGS.get(info["gesture"], info["gesture"][:8])
    face_ch = info["hand_face"][0] if info["hand_face"] in ("PALM", "BACK", "EDGE") else "-"
    role_ch = info["role"][0] if info["role"] in ("LEFT", "RIGHT", "DEADZONE") else "?"
    tag = f"{role_ch}[{face_ch}] {short_g}"
    if info["zone_mismatch"]:
        tag += "!"

    min_x = min(max(8, min(p[0] for p in pts)), max(8, w - 140))
    min_y = max(42, min(p[1] for p in pts) - 10)

    cv2.putText(frame, tag, (min_x, min_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, tag, (min_x, min_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, line_color, 1, cv2.LINE_AA)

def _draw_progress_bar(frame, x: int, y: int, width: int, height: int, ratio: float, color):
    cv2.rectangle(frame, (x, y), (x + width, y + height), (70, 70, 70), -1)
    fill_w = int(width * min(1.0, max(0.0, ratio)))
    if fill_w > 0:
        cv2.rectangle(frame, (x, y), (x + fill_w, y + height), color, -1)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (140, 140, 140), 1)

def draw_hud_panels(
    frame,
    left_info,
    right_info,
    cam_fps: float,
    cb_fps: float,
    left_timer: HoldTimer = None,
    right_timer: HoldTimer = None,
    status_line: str = "",
    show_guide: bool = True,
):
    h, w, _ = frame.shape

    fps_text = f"CAM {cam_fps:.1f} | AI {cb_fps:.1f} fps"
    cv2.putText(frame, fps_text, (w - 190, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, fps_text, (w - 190, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 230, 230), 1, cv2.LINE_AA)

    if status_line:
        cv2.putText(frame, status_line[:52], (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, status_line[:52], (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 235, 255), 1, cv2.LINE_AA)

    panel_top = h - 108
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, panel_top), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)
    cv2.line(frame, (w // 2, panel_top), (w // 2, h), (90, 90, 90), 1)

    def _draw_side(x_offset: int, title: str, info, timer: HoldTimer, accent):
        half_w = w // 2 - 20
        if info is None:
            cfm = timer.confirmed_state if timer else "-"
            cv2.putText(frame, f"{title}: No hand | CFM:{cfm}", (x_offset, panel_top + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 160, 160), 1, cv2.LINE_AA)
            if timer and timer.candidate_state is not None:
                req = timer.active_target_seconds
                bar_txt = f"HOLD->{timer.candidate_state} {timer.hold_elapsed:.2f}/{req:.2f}s"
                cv2.putText(frame, bar_txt[:43], (x_offset, panel_top + 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 120), 1, cv2.LINE_AA)
                _draw_progress_bar(frame, x_offset, panel_top + 60, half_w, 8, timer.progress_ratio(), (0, 200, 255))
            return

        f = info["fingers"]
        raw_short = (info["raw_label"] or "?")[0]
        warn = " !MM" if info["zone_mismatch"] else (f"({info['hd_note']})" if info["hd_note"] else "")
        side_accent = (0, 220, 140) if (title == "L" and info["hand_face"] == "BACK") else (
            (80, 140, 255) if (title == "R" and info["hand_face"] == "BACK") else accent
        )
        color1 = (0, 120, 255) if info["zone_mismatch"] else side_accent

        line1 = f"{title}[{info['hand_face']}] ori:{info['orient_score']:+.2f} r:{raw_short}({info['raw_score']:.2f}){warn}"
        line2 = f"T:{f['T']} I:{f['I']} M:{f['M']} R:{f['R']} P:{f['P']} | RAW:{info['gesture']}"
        cfm = timer.confirmed_state if timer else info["gesture"]
        tc = info.get("t_center_ratio", 0.0)
        line3 = f"CFM:{cfm} | t_r={info['t_ratio']:.2f} tc={tc:.2f}"

        cv2.putText(frame, line1[:43], (x_offset, panel_top + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color1, 1, cv2.LINE_AA)
        cv2.putText(frame, line2[:43], (x_offset, panel_top + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, line3[:43], (x_offset, panel_top + 61), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (140, 255, 160), 1, cv2.LINE_AA)

        if timer is not None:
            if timer.candidate_state is not None:
                req = timer.active_target_seconds
                bar_label = f"HOLD {timer.candidate_state}: {timer.hold_elapsed:.2f}/{req:.2f}s"
                bar_color = (0, 255, 180) if req < timer.hold_seconds else (0, 215, 255)
            else:
                bar_label = f"LOCKED ({timer.hold_seconds:.1f}s / STOP {timer.short_hold_seconds:.2f}s)"
                bar_color = (90, 200, 90)
            _draw_progress_bar(frame, x_offset, panel_top + 72, half_w, 10, timer.progress_ratio(), bar_color)
            cv2.putText(frame, bar_label[:43], (x_offset, panel_top + 98), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (215, 215, 215), 1, cv2.LINE_AA)

    _draw_side(10, "L", left_info, left_timer, (0, 220, 0))
    _draw_side(w // 2 + 10, "R", right_info, right_timer, (255, 200, 0))
    if show_guide:
        draw_guide_overlay(frame)

def draw_guide_overlay(frame):
    """H 키 토글용 경량 조작 요약 오버레이 (OpenCV 기본 폰트 호환 ASCII, 60자 이내)"""
    h, w = frame.shape[:2]
    box_h = 54
    y2 = max(box_h + 1, h - 116)
    y1 = y2 - box_h
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y1), (w, y2), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.line(frame, (0, y1), (w, y1), (90, 90, 90), 1)
    cv2.putText(
        frame,
        "L: Fist=STOP(0.45s) | Open+ThR=FWD | Palm=R | Back=L",
        (12, y1 + 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (170, 255, 170),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "R: Fist=REARM | 1=JMP 2=BRK 3=PLC 4=SCR 5=ATK | [H] [Q]",
        (12, y1 + 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (255, 230, 140),
        1,
        cv2.LINE_AA,
    )

# ========= 메인 실행 =========
def main():
    model_path = resolve_model_path()
    print(f"[INFO] 모델 파일 로드: {model_path}")
    print(
        f"[INFO] 비대칭 홀드: 출발·액션 {HOLD_CONFIRM_SECONDS:.1f}s / "
        f"STOP·NEUTRAL(FIST) {STOP_HOLD_CONFIRM_SECONDS:.2f}s / 손 이탈 {HOLD_CONFIRM_SECONDS:.1f}s"
    )
    print("[INFO] 왼손: STOP(주먹) / FORWARD / RIGHT(PALM+엄지우) / LEFT(BACK+엄지좌)")
    print("[INFO] 오른손: NEUTRAL(FIST) / 1:JUMP / 2:BREAK / 3:PLACE / 4:SCROLL / 5:ATTACK")
    print("[INFO] 조작 가이드 토글: 'h' | 종료: 'q' 또는 'ESC'")
    show_guide = True

    cap = cv2.VideoCapture(CAMERA_SOURCE)
    if not cap.isOpened():
        print(f"[ERROR] 카메라({CAMERA_SOURCE})를 열 수 없습니다. 연결 상태와 권한을 확인하세요.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
    if isinstance(CAMERA_SOURCE, str):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    shared = SharedDetectionState()

    def on_result(result, output_image: mp.Image, timestamp_ms: int):
        shared.update(result, timestamp_ms)

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionRunningMode.LIVE_STREAM,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        result_callback=on_result,
    )

    left_timer = HoldTimer(
        HOLD_CONFIRM_SECONDS,
        initial_state="STOP",
        no_hand_state="STOP",
        short_hold_seconds=STOP_HOLD_CONFIRM_SECONDS,
    )
    right_timer = HoldTimer(
        HOLD_CONFIRM_SECONDS,
        initial_state="NONE",
        no_hand_state="NONE",
        short_hold_seconds=STOP_HOLD_CONFIRM_SECONDS,
    )

    last_sent_ts = -1
    last_cb_ts = -1
    prev_loop_time = time.monotonic()
    fps_timer = prev_loop_time
    prev_cb_count = 0
    cam_fps = 0.0
    cb_fps = 0.0
    read_fail_count = 0

    window_name = "Hand Landmarker Test v4 (Fist Helper + Asymmetric Hold)"

    try:
        with HandLandmarker.create_from_options(options) as landmarker:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    read_fail_count += 1
                    if read_fail_count >= 15:
                        print("[ERROR] 웹캠 프레임 수신에 연속 실패하여 종료합니다.")
                        break
                    time.sleep(0.02)
                    continue
                read_fail_count = 0

                display_frame = cv2.flip(frame, 1)
                rgb_frame = np.ascontiguousarray(cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB))
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                ts_ms = int(time.monotonic() * 1000)
                if ts_ms <= last_sent_ts:
                    ts_ms = last_sent_ts + 1
                last_sent_ts = ts_ms

                landmarker.detect_async(mp_image, ts_ms)

                result, res_ts, cb_count, cb_age = shared.read_with_age()

                now = time.monotonic()
                dt = max(now - prev_loop_time, 1e-6)
                cam_fps = 0.9 * cam_fps + 0.1 * (1.0 / dt) if cam_fps > 0 else (1.0 / dt)
                prev_loop_time = now

                if now - fps_timer >= 0.5:
                    cb_fps = (cb_count - prev_cb_count) / (now - fps_timer)
                    prev_cb_count = cb_count
                    fps_timer = now

                draw_zones(display_frame)
                left_info = None
                right_info = None

                if result and result.hand_landmarks:
                    handedness_list = result.handedness or []
                    for idx, lm in enumerate(result.hand_landmarks):
                        raw_label = "Unknown"
                        raw_score = 0.0
                        if idx < len(handedness_list) and handedness_list[idx]:
                            raw_label = handedness_list[idx][0].category_name
                            raw_score = float(handedness_list[idx][0].score)

                        info = classify_hand(lm, raw_label, raw_score)
                        draw_hand_skeleton(display_frame, lm, info)

                        if info["role"] == "LEFT":
                            if left_info is None or info["raw_score"] > left_info["raw_score"]:
                                left_info = info
                        elif info["role"] == "RIGHT":
                            if right_info is None or info["raw_score"] > right_info["raw_score"]:
                                right_info = info

                # 새 AI 결과가 왔거나 콜백이 오래 멈춘 경우에만 홀드 타이머 갱신
                if res_ts != last_cb_ts or cb_age > AI_STALE_TIMEOUT_SEC:
                    last_cb_ts = res_ts
                    raw_left = None if (cb_age > AI_STALE_TIMEOUT_SEC or not left_info) else left_info["gesture"]
                    raw_right = None if (cb_age > AI_STALE_TIMEOUT_SEC or not right_info) else right_info["gesture"]

                    l_chg, l_cfm, l_hs, l_fr = left_timer.update(raw_left, now)
                    r_chg, r_cfm, r_hs, r_fr = right_timer.update(raw_right, now)

                    if l_chg or r_chg:
                        print(
                            f"[CONFIRM] LEFT={l_cfm} ({l_hs:.2f}s/{l_fr}f) "
                            f"| RIGHT={r_cfm} ({r_hs:.2f}s/{r_fr}f)"
                        )

                draw_hud_panels(
                    display_frame,
                    left_info,
                    right_info,
                    cam_fps,
                    cb_fps,
                    left_timer=left_timer,
                    right_timer=right_timer,
                    status_line="ACTION 1.0s | STOP/FIST 0.45s | [H] GUIDE",
                    show_guide=show_guide,
                )
                cv2.imshow(window_name, display_frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("h"), ord("H")):
                    show_guide = not show_guide
                    print(f"[INFO] 조작 가이드 오버레이: {'ON' if show_guide else 'OFF'}")
                elif key in (ord("q"), ord("Q"), 27):
                    print("[INFO] 사용자 종료 요청을 받았습니다.")
                    break
    finally:
        shared.stop()
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] 카메라 및 창 리소스를 정리하고 종료했습니다.")

if __name__ == "__main__":
    main()