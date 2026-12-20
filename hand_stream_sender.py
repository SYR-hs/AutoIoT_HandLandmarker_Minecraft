# -*- coding: utf-8 -*-
"""
hand_stream_sender.py
handmove_test.py(v3)의 양손 1.0초 확정 상태(confirmed_state)를
Mobius REST(1차 검증) 또는 nCube-Thyme TCP 3105(2차 검증)로 비동기 전송하는 모듈
"""

import argparse
import json
import socket
import sys
import threading
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import requests

from handmove_test import (
    AI_STALE_TIMEOUT_SEC,
    BaseOptions,
    CAPTURE_HEIGHT,
    CAPTURE_WIDTH,
    HOLD_CONFIRM_SECONDS,
    HandLandmarker,
    HandLandmarkerOptions,
    HoldTimer,
    SharedDetectionState,
    VisionRunningMode,
    classify_hand,
    draw_hand_skeleton,
    draw_hud_panels,
    draw_zones,
    is_ignored_state,
    resolve_model_path,
)

# ========= 전송 경로 및 Mobius / nCube 설정 =========
MODE = "REST"                                        # "REST" (Mobius 직접 POST) 또는 "TCP" (nCube TCP 3105)
CAMERA_SOURCE = "http://192.168.219.104:5000/video"  # 노트북 MJPEG 스트림 (로컬 웹캠이면 0)

MOBIUS_BASE_URL = "http://192.168.219.104:7579/Mobius/SYR_DEMO"
CNT_NAME = "hand_gesture"                            # 기존 facial_recognition과 분리된 전용 컨테이너
X_M2M_ORIGIN = "SSYR_DEMO"
X_M2M_RI = "12345"

NCUBE_HOST = "127.0.0.1"
NCUBE_PORT = 3105
TCP_STRINGIFY_CON = False                            # thyme_tas.js가 문자열 con을 요구하면 True로 전환

HEARTBEAT_INTERVAL_SEC = 0.5                         # 확정 상태 변화가 없을 때 0.5초 간격 Heartbeat 전송
HTTP_TIMEOUT = (1.0, 1.5)                            # (connect, read) 타임아웃
TCP_TIMEOUT = 1.0
MAX_QUEUE_SIZE = 4                                   # 송신 지연 시 오래된 패킷 누적 방지


# ========= 송신 패킷 큐 (오래된 Heartbeat 우선 폐기) =========
class LatestPacketQueue:
    def __init__(self, maxsize: int = MAX_QUEUE_SIZE):
        self._maxsize = max(1, int(maxsize))
        self._buf = deque()
        self._cond = threading.Condition()
        self._closed = False

    def put_nonblocking(self, item: dict):
        """웹캠 루프를 블로킹하지 않고 큐에 삽입 (포화 시 오래된 HEARTBEAT 우선 폐기)"""
        with self._cond:
            if self._closed:
                return
            if len(self._buf) >= self._maxsize:
                dropped = False
                for idx, old in enumerate(self._buf):
                    if old.get("event") == "HEARTBEAT":
                        del self._buf[idx]
                        dropped = True
                        break
                if not dropped:
                    self._buf.popleft()
            self._buf.append(item)
            self._cond.notify()

    def get(self, timeout: float = 0.5):
        with self._cond:
            if not self._buf and not self._closed:
                self._cond.wait(timeout=timeout)
            if self._buf:
                return self._buf.popleft()
            return None

    def size(self) -> int:
        with self._cond:
            return len(self._buf)

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()


# ========= REST / TCP 전송 유틸 =========
def build_payload(
    seq: int,
    left_hand: str,
    right_hand: str,
    frames: int,
    event: str,
    left_hold_s: float,
    right_hold_s: float,
) -> dict:
    """전송 JSON 생성 (UNMAPPED/IGNORE 유입 차단 방어)"""
    safe_left = "STOP" if is_ignored_state(left_hand) else str(left_hand)
    safe_right = "NONE" if is_ignored_state(right_hand) else str(right_hand)
    return {
        "seq": int(seq),
        "ts": round(time.time(), 3),
        "left_hand": safe_left,
        "right_hand": safe_right,
        "frames": int(frames),
        "event": event,
        "left_hold_s": round(float(left_hold_s), 3),
        "right_hold_s": round(float(right_hold_s), 3),
    }


def format_tcp_message(cnt_name: str, payload: dict, stringify_con: bool = TCP_STRINGIFY_CON) -> bytes:
    con_value = json.dumps(payload, ensure_ascii=False) if stringify_con else payload
    raw = json.dumps({"ctname": cnt_name, "con": con_value}, ensure_ascii=False) + "<EOF>"
    return raw.encode("utf-8")


def ensure_mobius_container(session: requests.Session, base_url: str, cnt_name: str) -> bool:
    """REST 모드 1차 검증 편의를 위해 hand_gesture 컨테이너가 없으면 자동 생성 (ty=3)"""
    headers = {
        "Accept": "application/json",
        "X-M2M-RI": X_M2M_RI,
        "X-M2M-Origin": X_M2M_ORIGIN,
        "Content-Type": "application/vnd.onem2m-res+json; ty=3",
    }
    body = {"m2m:cnt": {"rn": cnt_name, "lbl": [cnt_name]}}
    try:
        res = session.post(base_url.rstrip("/"), headers=headers, json=body, timeout=HTTP_TIMEOUT)
        if res.status_code in (200, 201):
            print(f"[MOBIUS] 컨테이너 생성 완료: {base_url.rstrip('/')}/{cnt_name}")
            return True
        if res.status_code in (409, 4105):
            print(f"[MOBIUS] 기존 컨테이너 확인: {base_url.rstrip('/')}/{cnt_name}")
            return True
        print(f"[MOBIUS-WARN] 컨테이너 확인 응답 {res.status_code}: {res.text[:160]}")
        return False
    except Exception as e:
        print(f"[MOBIUS-WARN] 컨테이너 생성 확인 실패(송신은 계속 진행): {e}")
        return False


class AsyncSenderWorker(threading.Thread):
    def __init__(self, mode: str, mobius_base_url: str, cnt_name: str, ncube_host: str, ncube_port: int):
        super().__init__(daemon=True)
        self.mode = mode.upper()
        self.mobius_base_url = mobius_base_url.rstrip("/")
        self.cnt_url = f"{self.mobius_base_url}/{cnt_name}"
        self.cnt_name = cnt_name
        self.ncube_host = ncube_host
        self.ncube_port = int(ncube_port)

        self.packet_queue = LatestPacketQueue(MAX_QUEUE_SIZE)
        self._stop_event = threading.Event()
        self._status_lock = threading.Lock()
        self._last_status = f"TX READY [{self.mode}]"
        self._last_ok_seq = 0
        self._err_count = 0

    def enqueue(self, payload: dict):
        self.packet_queue.put_nonblocking(payload)

    def get_status(self) -> str:
        with self._status_lock:
            return f"{self._last_status} | Q:{self.packet_queue.size()}"

    def _set_status(self, text: str, ok_seq: int = None, is_err: bool = False):
        with self._status_lock:
            self._last_status = text
            if ok_seq is not None:
                self._last_ok_seq = ok_seq
            if is_err:
                self._err_count += 1

    def stop(self):
        self._stop_event.set()
        self.packet_queue.close()

    def _send_rest(self, session: requests.Session, payload: dict):
        headers = {
            "Accept": "application/json",
            "X-M2M-RI": X_M2M_RI,
            "X-M2M-Origin": X_M2M_ORIGIN,
            "Content-Type": "application/vnd.onem2m-res+json; ty=4",
        }
        body = {"m2m:cin": {"con": payload}}
        res = session.post(self.cnt_url, headers=headers, json=body, timeout=HTTP_TIMEOUT)
        if res.status_code in (200, 201):
            ev = "CHG" if payload["event"] == "CHANGE" else "HB"
            self._set_status(f"TX OK #{payload['seq']} [{ev}] REST", ok_seq=payload["seq"])
        else:
            self._set_status(f"TX HTTP {res.status_code} #{payload['seq']}", is_err=True)
            print(f"[TX-REST-ERR] status={res.status_code} body={res.text[:140]}")

    def _send_tcp(self, payload: dict):
        msg = format_tcp_message(self.cnt_name, payload, TCP_STRINGIFY_CON)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(TCP_TIMEOUT)
            s.connect((self.ncube_host, self.ncube_port))
            s.sendall(msg)
        ev = "CHG" if payload["event"] == "CHANGE" else "HB"
        self._set_status(f"TX OK #{payload['seq']} [{ev}] TCP", ok_seq=payload["seq"])

    def run(self):
        session = requests.Session()
        if self.mode == "REST":
            ensure_mobius_container(session, self.mobius_base_url, self.cnt_name)

        try:
            while not self._stop_event.is_set():
                payload = self.packet_queue.get(timeout=0.3)
                if payload is None:
                    continue
                try:
                    if self.mode == "REST":
                        self._send_rest(session, payload)
                    else:
                        self._send_tcp(payload)
                except Exception as e:
                    short_err = str(e).splitlines()[0][:26]
                    self._set_status(f"TX ERR #{payload['seq']} {short_err}", is_err=True)
                    print(f"[TX-{self.mode}-ERR] seq={payload['seq']} err={e}")
        finally:
            session.close()


# ========= CLI 인자 파싱 =========
def parse_args():
    parser = argparse.ArgumentParser(description="AIoT 양손 확정 상태 Mobius/nCube 비동기 송신기")
    parser.add_argument("--mode", choices=["REST", "TCP", "rest", "tcp"], default=MODE)
    parser.add_argument("--cam", default=str(CAMERA_SOURCE), help="0(로컬 웹캠) 또는 MJPEG URL")
    parser.add_argument("--mobius", default=MOBIUS_BASE_URL, help="Mobius AE URL")
    parser.add_argument("--cnt", default=CNT_NAME, help="컨테이너 이름 (기본: hand_gesture)")
    parser.add_argument("--ncube-host", default=NCUBE_HOST)
    parser.add_argument("--ncube-port", type=int, default=NCUBE_PORT)
    parser.add_argument("--hold", type=float, default=HOLD_CONFIRM_SECONDS, help="확정 유지 시간(초)")
    parser.add_argument("--no-gui", action="store_true", help="헤드리스 실행 시 창 표시 비활성화")
    return parser.parse_args()


# ========= 메인 실행 =========
def main():
    args = parse_args()
    mode = args.mode.upper()
    cam_src = int(args.cam) if str(args.cam).isdigit() else str(args.cam)
    if isinstance(cam_src, str) and not cam_src.startswith(("http://", "https://")):
        print(f"[ERROR] 허용되지 않는 카메라 소스 형식입니다: {cam_src}")
        sys.exit(1)

    model_path = resolve_model_path()
    print(f"[INFO] MODE={mode} | CAM={cam_src} | HOLD={args.hold:.1f}s | HB={HEARTBEAT_INTERVAL_SEC:.1f}s")
    if mode == "REST":
        print(f"[INFO] Mobius URL: {args.mobius.rstrip('/')}/{args.cnt}")
    else:
        print(f"[INFO] nCube TCP: {args.ncube_host}:{args.ncube_port} (ctname={args.cnt})")

    cap = cv2.VideoCapture(cam_src)
    if not cap.isOpened():
        print(f"[ERROR] 카메라({cam_src})를 열 수 없습니다.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
    if isinstance(cam_src, str):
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

    left_timer = HoldTimer(args.hold, initial_state="STOP", no_hand_state="STOP")
    right_timer = HoldTimer(args.hold, initial_state="NONE", no_hand_state="NONE")

    sender = AsyncSenderWorker(mode, args.mobius, args.cnt, args.ncube_host, args.ncube_port)
    sender.start()

    seq = 0
    last_sent_mono = 0.0
    last_sent_ts = -1
    last_cb_ts = -1
    prev_loop_time = time.monotonic()
    fps_timer = prev_loop_time
    prev_cb_count = 0
    cam_fps = 0.0
    cb_fps = 0.0
    read_fail_count = 0
    confirmed_frames_total = 0

    window_name = f"Hand Stream Sender [{mode}]"
    show_guide = True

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

                if not args.no_gui:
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
                        if not args.no_gui:
                            draw_hand_skeleton(display_frame, lm, info)

                        if info["role"] == "LEFT":
                            if left_info is None or info["raw_score"] > left_info["raw_score"]:
                                left_info = info
                        elif info["role"] == "RIGHT":
                            if right_info is None or info["raw_score"] > right_info["raw_score"]:
                                right_info = info

                changed = False
                if res_ts != last_cb_ts or cb_age > AI_STALE_TIMEOUT_SEC:
                    last_cb_ts = res_ts
                    raw_left = None if (cb_age > AI_STALE_TIMEOUT_SEC or not left_info) else left_info["gesture"]
                    raw_right = None if (cb_age > AI_STALE_TIMEOUT_SEC or not right_info) else right_info["gesture"]

                    l_chg, l_cfm, l_hs, l_fr = left_timer.update(raw_left, now)
                    r_chg, r_cfm, r_hs, r_fr = right_timer.update(raw_right, now)

                    if l_chg or r_chg:
                        changed = True
                        confirmed_frames_total = max(l_fr if l_chg else 0, r_fr if r_chg else 0)
                        print(f"[CONFIRM] LEFT={l_cfm} ({l_hs:.2f}s) | RIGHT={r_cfm} ({r_hs:.2f}s)")

                # 확정 상태 변화 시 즉시 전송 / 변화 없으면 0.5초 Heartbeat 전송
                if changed or (now - last_sent_mono >= HEARTBEAT_INTERVAL_SEC):
                    seq += 1
                    event = "CHANGE" if changed else "HEARTBEAT"
                    payload = build_payload(
                        seq=seq,
                        left_hand=left_timer.confirmed_state,
                        right_hand=right_timer.confirmed_state,
                        frames=confirmed_frames_total,
                        event=event,
                        left_hold_s=left_timer.confirmed_hold_s,
                        right_hold_s=right_timer.confirmed_hold_s,
                    )
                    sender.enqueue(payload)
                    last_sent_mono = now

                if not args.no_gui:
                    draw_hud_panels(
                        display_frame,
                        left_info,
                        right_info,
                        cam_fps,
                        cb_fps,
                        left_timer=left_timer,
                        right_timer=right_timer,
                        status_line=sender.get_status(),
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
    except KeyboardInterrupt:
        print("[INFO] KeyboardInterrupt로 안전 종료합니다.")
    finally:
        shared.stop()
        sender.stop()
        sender.join(timeout=1.5)
        cap.release()
        if not args.no_gui:
            cv2.destroyAllWindows()
        print(f"[INFO] 종료 완료 (총 큐잉 seq={seq})")


if __name__ == "__main__":
    main()
