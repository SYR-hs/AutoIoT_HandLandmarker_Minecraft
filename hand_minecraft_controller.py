# -*- coding: utf-8 -*-
"""
hand_minecraft_controller.py (v2)
Mobius(hand_gesture) MQTT 알림 → 양손 Hand Landmarker 기반 자율지능 Minecraft 제어기
- --move-mode key|pos (기본: key, pydirectinput.keyDown 지속 입력)
- 전 방향(w/a/d) 절벽 감지 + 자율 Shift 개입/자동 해제 (--auto-mode on|off)
- 4:SCROLL 핫바 숫자키 1~9 순환 (--scroll-mode key|wheel)
- 1:JUMP 별도 스레드 비차단 space(0.06s) 처리 (이동 키 유지)
- --pulse-sec 자동 정지 옵션, release_all_keys() 종료 보장, --dry-run 지원
- 종료: Ctrl+C
"""

import argparse
import json
import math
import threading
import time

import paho.mqtt.client as mqtt
import requests

# 선택적 의존성 (--dry-run 모드에서는 미설치 환경에서도 동작하도록 안전 임포트)
try:
    from mcpi.minecraft import Minecraft
    from mcpi.connection import RequestError
except ImportError:
    Minecraft = None
    RequestError = RuntimeError

try:
    import pydirectinput
    pydirectinput.PAUSE = 0.0
except ImportError:
    pydirectinput = None

try:
    import pygetwindow as gw
except ImportError:
    gw = None

# ========= Mobius / MQTT 기본 설정 =========
MOBIUS_HOST = "192.168.219.100"
HTTP_PORT = 7579
CSE_BASE = "Mobius"
CSE_ID = "Mobius2"                  # 앞에 '/' 붙이지 않음

MQTT_HOST = "192.168.219.100"
MQTT_PORT = 1883

AE_NAME = "SYR_DEMO"
AE_ID = f"S{AE_NAME}"
CLIENT_ID = "hand_gesture_mc"

CNT_NAME = "hand_gesture"
SUB_RN = "sub_hand_gesture"

# ========= Minecraft & 제어 기본 설정 =========
MC_HOST = "127.0.0.1"
MC_PORT = 4711
KEY_LOOP_INTERVAL_SEC = 0.10        # key 모드 감시(절벽·포커스·펄스) 주기
POS_MOVE_INTERVAL_SEC = 0.16        # pos 모드 좌표 이동 주기
STALE_TIMEOUT_SEC = 2.0             # MQTT 패킷 미수신 시 자동 STOP 기준(초)
BREAK_REPEAT_SEC = 0.45             # --continuous-break 연속 파괴 간격(초)
JUMP_HOLD_SEC = 0.06                # keyDown('space') 유지 시간(초)
CLIFF_CHECK_DISTANCES = (1.0, 1.5)  # 전방 절벽 감지 거리(칸)
RAYCAST_MAX_DIST = 4.5
RAYCAST_STEP = 0.25
DEFAULT_PLACE_BLOCK_ID = 4          # 조약돌(Cobblestone) ID
AIR_BLOCK_ID = 0

MOVE_KEY_MAP = {
    "FORWARD": "w",
    "LEFT": "a",
    "RIGHT": "d",
}
ALL_CONTROL_KEYS = ("w", "a", "d", "shift", "space")

VALID_MOVES = {"STOP", "NONE", "FORWARD", "LEFT", "RIGHT"}
VALID_ACTIONS = {
    "NONE",
    "NEUTRAL(FIST)",
    "1:JUMP",
    "2:BREAK",
    "3:PLACE",
    "4:SCROLL",
    "5:ATTACK",
}

def is_ignored_label(label) -> bool:
    """UNMAPPED / IGNORE(...) / DEADZONE 등 비정상·과도 상태 차단"""
    if label is None:
        return True
    s = str(label).strip()
    return (
        not s
        or s in ("UNMAPPED", "DEADZONE")
        or s.startswith("IGNORE(")
    )

def _safe_parse_con(con_raw):
    """hand_stream_sender.py가 보낸 JSON 객체 또는 문자열 con을 안전하게 dict로 변환"""
    if isinstance(con_raw, dict):
        return con_raw
    if isinstance(con_raw, str):
        parsed = json.loads(con_raw)
        return parsed if isinstance(parsed, dict) else None
    return None

def _create_mqtt_client(client_id: str):
    """paho-mqtt 1.x / 2.x 호환 클라이언트 생성"""
    if hasattr(mqtt, "CallbackAPIVersion"):
        try:
            return mqtt.Client(
                callback_api_version=mqtt.CallbackAPIVersion.VERSION1,
                client_id=client_id,
                clean_session=True,
            )
        except Exception:
            pass
    return mqtt.Client(client_id=client_id, clean_session=True)

def _direction_vector_from_yaw(yaw_deg: float, cmd: str):
    """
    Minecraft Yaw(0°=+Z 남쪽, 90°=-X 서쪽) 기준 단위 벡터 반환
    - FORWARD: yaw
    - RIGHT: yaw + 90°
    - LEFT: yaw - 90°
    """
    if cmd == "RIGHT":
        angle_deg = yaw_deg + 90.0
    elif cmd == "LEFT":
        angle_deg = yaw_deg - 90.0
    else:
        angle_deg = yaw_deg
    rad = math.radians(angle_deg)
    return -math.sin(rad), math.cos(rad)

class HandMinecraftController:
    def __init__(
        self,
        mobius_host: str,
        mqtt_host: str,
        mc_host: str,
        mc_port: int,
        move_mode: str = "key",
        auto_mode: str = "on",
        scroll_mode: str = "key",
        pulse_sec: float = 0.0,
        dry_run: bool = False,
        continuous_break: bool = False,
        place_block_id: int = DEFAULT_PLACE_BLOCK_ID,
    ):
        self.mobius_host = mobius_host
        self.mqtt_host = mqtt_host
        self.mc_host = mc_host
        self.mc_port = mc_port
        self.move_mode = move_mode.lower()
        self.auto_mode = (auto_mode.lower() == "on")
        self.scroll_mode = scroll_mode.lower()
        self.pulse_sec = max(0.0, float(pulse_sec))
        self.dry_run = dry_run
        self.continuous_break = continuous_break
        self.place_block_id = place_block_id

        self.mc = None
        if not self.dry_run:
            if Minecraft is None:
                raise RuntimeError("mcpi 패키지가 설치되어 있지 않습니다. (pip install mcpi)")
            self.mc = Minecraft.create(self.mc_host, self.mc_port)
            print(f"[MC] Connected : {self.mc_host}:{self.mc_port}")
        else:
            print("[DRY-RUN] Minecraft 연결 및 OS 입력 없이 로그 검증 모드로 실행합니다.")

        self.state_lock = threading.Lock()
        self.keys_lock = threading.Lock()
        self.stop_event = threading.Event()

        self.current_move = "STOP"
        self.move_started_mono = 0.0
        self.last_seq = -1
        self.last_packet_mono = 0.0
        self.stale_stopped = True

        # 키 입력 상태 추적
        self.held_move_key = None
        self.shift_held = False
        self.space_held = False
        self.jump_in_flight = False
        self.last_cliff_alert_cmd = None
        self.focus_warned = False

        # 오른손 액션 및 핫바 슬롯 상태
        self.armed_right = True
        self.last_right_action = "NONE"
        self.last_break_mono = 0.0
        self.hotbar_slot = 1

    # ========= OS 키 안전 제어 & 전체 해제 =========
    def _raw_key_down(self, key: str):
        if self.dry_run or pydirectinput is None:
            return
        try:
            pydirectinput.keyDown(key)
        except Exception as e:
            print(f"[KEY-DOWN-ERR] key={key} err={e}")

    def _raw_key_up(self, key: str):
        if self.dry_run or pydirectinput is None:
            return
        try:
            pydirectinput.keyUp(key)
        except Exception as e:
            print(f"[KEY-UP-ERR] key={key} err={e}")

    def _set_move_key(self, target_key):
        with self.keys_lock:
            if self.held_move_key == target_key:
                return
            if self.held_move_key is not None:
                self._raw_key_up(self.held_move_key)
                self.held_move_key = None
            if target_key is not None:
                self._raw_key_down(target_key)
                self.held_move_key = target_key

    def _set_shift_key(self, hold: bool):
        with self.keys_lock:
            if self.shift_held == hold:
                return
            if hold:
                self._raw_key_down("shift")
                self.shift_held = True
                print("[AUTO-SHIFT] keyDown('shift') 활성화")
            else:
                self._raw_key_up("shift")
                self.shift_held = False
                print("[AUTO-SHIFT] keyUp('shift') 해제")

    def release_all_keys(self, force: bool = False):
        """w, a, d, shift, space 전체 키 안전 해제 (종료·중단·포커스 이탈 보장)"""
        with self.keys_lock:
            if force:
                for key in ALL_CONTROL_KEYS:
                    self._raw_key_up(key)
                self.held_move_key = None
                self.shift_held = False
                self.space_held = False
                return

            if self.held_move_key is not None:
                self._raw_key_up(self.held_move_key)
                self.held_move_key = None
            if self.shift_held:
                self._raw_key_up("shift")
                self.shift_held = False
            if self.space_held:
                self._raw_key_up("space")
                self.space_held = False

    # ========= 플레이어 식별 & 창 포커스 확인 =========
    def _get_player_id(self) -> int:
        try:
            ids = self.mc.getPlayerEntityIds()
            if ids:
                return int(ids[0])
        except Exception:
            pass

        ids_csv = self.mc.conn.sendReceive(b"world.getPlayerIds")
        ids = [int(x) for x in ids_csv.split(b",") if x]
        if not ids:
            raise RequestError(b"no players online")
        return ids[0]

    def _get_player_tile_pos(self, pid: int):
        try:
            return self.mc.player.getTilePos()
        except Exception:
            return self.mc.entity.getTilePos(pid)

    def _get_player_pos(self, pid: int):
        try:
            return self.mc.player.getPos()
        except Exception:
            return self.mc.entity.getPos(pid)

    def _get_rot_pitch(self, pid: int):
        try:
            return float(self.mc.entity.getRotation(pid)), float(self.mc.entity.getPitch(pid))
        except Exception:
            return float(self.mc.player.getRotation()), float(self.mc.player.getPitch())

    def _is_minecraft_focused(self) -> bool:
        if self.dry_run:
            return True
        if gw is None:
            print("[WARN] pygetwindow 미설치로 활성 창 확인 불가 -> OS 입력 보류")
            return False
        try:
            title = gw.getActiveWindowTitle() or ""
            return "Minecraft" in title
        except Exception:
            return False

    def _chat(self, msg: str):
        print(f"[CHAT] {msg}")
        if not self.dry_run and self.mc is not None:
            try:
                self.mc.postToChat(msg)
            except Exception as e:
                print(f"[MC-CHAT-ERR] {e}")

    def _print_startup_guide(self):
        guide_lines = [
            f"[HandGuide] Ready (move={self.move_mode}, auto={'on' if self.auto_mode else 'off'}, scroll={self.scroll_mode})",
            "[L-Move] Fist=STOP | Open+ThumbR=FWD | Palm+ThumbR=RIGHT | Back+ThumbL=LEFT",
            "[R-Act] Fist=REARM | 1=JUMP | 2=BREAK | 3=PLACE | 4=SCROLL(1-9) | 5=ATTACK",
            "[Hold] Action/Move 1.0s | STOP/Fist 0.45s | No hand 1.0s -> auto STOP",
        ]
        for line in guide_lines:
            self._chat(line)

    # ========= 시선(Yaw, Pitch) 기반 블록 레이캐스트 =========
    def _raycast_target_block(self, pid: int):
        pos = self._get_player_pos(pid)
        yaw_deg, pitch_deg = self._get_rot_pitch(pid)
        yaw = math.radians(yaw_deg)
        pitch = math.radians(pitch_deg)

        dx = -math.sin(yaw) * math.cos(pitch)
        dy = -math.sin(pitch)
        dz = math.cos(yaw) * math.cos(pitch)

        eye_x, eye_y, eye_z = pos.x, pos.y + 1.62, pos.z
        prev_tile = (math.floor(eye_x), math.floor(eye_y), math.floor(eye_z))

        dist = 0.5
        while dist <= RAYCAST_MAX_DIST:
            bx = math.floor(eye_x + dx * dist)
            by = math.floor(eye_y + dy * dist)
            bz = math.floor(eye_z + dz * dist)

            if (bx, by, bz) != prev_tile:
                bid = self.mc.getBlock(bx, by, bz)
                if bid != AIR_BLOCK_ID:
                    return (bx, by, bz), prev_tile
                prev_tile = (bx, by, bz)
            dist += RAYCAST_STEP
        return None, None

    # ========= 전 방향 절벽 감지 =========
    def _check_cliff_ahead(self, pid: int, cmd: str):
        """
        이동 방향 벡터(FORWARD=yaw, LEFT=yaw-90°, RIGHT=yaw+90°) 기준으로
        전방 1.0~1.5칸 발밑 2칸(y-1, y-2)이 모두 AIR인지 확인.
        반환: (is_cliff: bool, check_coord: tuple|None)
        """
        pos = self._get_player_pos(pid)
        yaw_deg, _ = self._get_rot_pitch(pid)
        fx, fz = _direction_vector_from_yaw(yaw_deg, cmd)
        base_y = math.floor(pos.y)

        checked = set()
        for dist in CLIFF_CHECK_DISTANCES:
            nx = math.floor(pos.x + fx * dist)
            nz = math.floor(pos.z + fz * dist)
            if (nx, nz) in checked:
                continue
            checked.add((nx, nz))

            g1 = self.mc.getBlock(nx, base_y - 1, nz)
            g2 = self.mc.getBlock(nx, base_y - 2, nz)
            if g1 == AIR_BLOCK_ID and g2 == AIR_BLOCK_ID:
                return True, (nx, base_y, nz)
        return False, None

    # ========= 비차단 점프 (이동 키 유지) =========
    def _trigger_nonblocking_jump(self):
        with self.keys_lock:
            if self.jump_in_flight:
                return
            self.jump_in_flight = True

        def _jump_worker():
            try:
                if not self._is_minecraft_focused():
                    print("[SKIP-FOCUS] Minecraft 창 비활성 -> 1:JUMP 보류")
                    return
                with self.keys_lock:
                    self._raw_key_down("space")
                    self.space_held = True
                print("[ACTION] 1:JUMP -> space(0.06s)")
                time.sleep(JUMP_HOLD_SEC)
            finally:
                with self.keys_lock:
                    if self.space_held:
                        self._raw_key_up("space")
                        self.space_held = False
                    self.jump_in_flight = False

        threading.Thread(target=_jump_worker, daemon=True).start()

    # ========= 오른손 액션 (1회 실행 + NEUTRAL/NONE 복귀 재무장) =========
    def _execute_right_action(self, action: str):
        if self.dry_run:
            if action == "4:SCROLL" and self.scroll_mode == "key":
                self.hotbar_slot = (self.hotbar_slot % 9) + 1
                print(f"[DRY-RUN][ACTION] 4:SCROLL -> slot {self.hotbar_slot}")
            else:
                print(f"[DRY-RUN][ACTION] execute={action}")
            return

        if action in ("1:JUMP", "4:SCROLL", "5:ATTACK"):
            if pydirectinput is None:
                print(f"[SKIP] pydirectinput 미설치로 '{action}' 보류")
                return
            if not self._is_minecraft_focused():
                print(f"[SKIP-FOCUS] Minecraft 창 비활성 상태 -> '{action}' 입력 보류")
                return

            if action == "1:JUMP":
                self._trigger_nonblocking_jump()
            elif action == "4:SCROLL":
                if self.scroll_mode == "key":
                    self.hotbar_slot = (self.hotbar_slot % 9) + 1
                    pydirectinput.press(str(self.hotbar_slot))
                    print(f"[ACTION] 4:SCROLL -> slot {self.hotbar_slot}")
                else:
                    pydirectinput.scroll(-120)
                    print("[ACTION] 4:SCROLL -> wheel(-120)")
            elif action == "5:ATTACK":
                pydirectinput.click(button="left")
                print("[ACTION] 5:ATTACK -> left click")
            return

        try:
            pid = self._get_player_id()
            if action == "2:BREAK":
                target, _ = self._raycast_target_block(pid)
                if not target:
                    print("[ACTION] 2:BREAK -> 시선 범위 내 블록 없음")
                    return
                self.mc.setBlock(*target, AIR_BLOCK_ID)
                verified = self.mc.getBlockWithData(*target)
                ok = verified.id == AIR_BLOCK_ID
                self._chat(f"[VERIFY] BREAK {'OK' if ok else 'FAIL'} {target} (id={verified.id})")

            elif action == "3:PLACE":
                target, adjacent = self._raycast_target_block(pid)
                if not (target and adjacent):
                    print("[ACTION] 3:PLACE -> 시선 범위 내 설치 대상 없음")
                    return
                self.mc.setBlock(*adjacent, self.place_block_id)
                verified = self.mc.getBlockWithData(*adjacent)
                ok = verified.id == self.place_block_id
                self._chat(f"[VERIFY] PLACE {'OK' if ok else 'FAIL'} {adjacent} (id={verified.id})")
        except Exception as e:
            print(f"[ACTION-ERR] action={action} err={e}")

    def _handle_right_state(self, raw_right: str):
        if is_ignored_label(raw_right):
            print(f"[IGNORE] right_hand={raw_right}")
            return

        action = str(raw_right).strip()
        if action not in VALID_ACTIONS:
            print(f"[IGNORE] unknown right_hand={action}")
            return

        if action in ("NONE", "NEUTRAL(FIST)"):
            if not self.armed_right:
                print(f"[RE-ARM] right_hand={action}")
            self.armed_right = True
            self.last_right_action = action
            return

        now = time.monotonic()
        if action == "2:BREAK" and self.continuous_break:
            if (not self.armed_right) and action == self.last_right_action:
                if now - self.last_break_mono < BREAK_REPEAT_SEC:
                    return
            self.last_break_mono = now
            self.armed_right = False
            self.last_right_action = action
            self._execute_right_action(action)
            return

        if not self.armed_right:
            return

        self.armed_right = False
        self.last_right_action = action
        if action == "2:BREAK":
            self.last_break_mono = now
        self._execute_right_action(action)

    # ========= 왼손 이동 스레드 (key / pos 이중 모드 + 자율 절벽 방지) =========
    def movement_loop(self):
        interval = KEY_LOOP_INTERVAL_SEC if self.move_mode == "key" else POS_MOVE_INTERVAL_SEC
        prev_cmd = "STOP"

        while not self.stop_event.is_set():
            now = time.monotonic()
            with self.state_lock:
                cmd = self.current_move
                started = self.move_started_mono
                age = (now - self.last_packet_mono) if self.last_packet_mono > 0 else 0.0

                # 안전 1: MQTT 패킷 미수신 -> 자동 STOP
                if cmd in MOVE_KEY_MAP and age > STALE_TIMEOUT_SEC:
                    self.current_move = "STOP"
                    cmd = "STOP"
                    if not self.stale_stopped:
                        self.stale_stopped = True
                        print(f"[SAFETY] MQTT 수신 지연({age:.1f}s > {STALE_TIMEOUT_SEC:.1f}s) -> 자동 STOP")

                # 안전 2: --pulse-sec 경과 시 자동 STOP
                elif cmd in MOVE_KEY_MAP and self.pulse_sec > 0.0 and started > 0.0:
                    if now - started >= self.pulse_sec:
                        self.current_move = "STOP"
                        cmd = "STOP"
                        print(f"[PULSE] {self.pulse_sec:.2f}s 경과 -> 자동 STOP")

            # 방향 변경 시 이전 절벽 경고/Shift 상태 초기화
            if cmd != prev_cmd:
                self.last_cliff_alert_cmd = None
                if self.move_mode == "key":
                    self._set_shift_key(False)
                prev_cmd = cmd

            if self.move_mode == "key":
                self._tick_key_mode(cmd)
            else:
                if cmd in MOVE_KEY_MAP:
                    if self.dry_run:
                        print(f"[DRY-RUN][MOVE-POS] {cmd}")
                    else:
                        self._step_pos_with_autonomy(cmd)

            time.sleep(interval)

    def _tick_key_mode(self, cmd: str):
        if cmd not in MOVE_KEY_MAP:
            self._set_move_key(None)
            self._set_shift_key(False)
            return

        if self.dry_run:
            target_key = MOVE_KEY_MAP[cmd]
            if self.held_move_key != target_key:
                print(f"[DRY-RUN][MOVE-KEY] {cmd} -> keyDown('{target_key}')")
                self.held_move_key = target_key
            return

        if not self._is_minecraft_focused():
            if not self.focus_warned:
                print("[SKIP-FOCUS] Minecraft 창 비활성 -> 이동·Shift 키 해제 대기")
                self.focus_warned = True
            self.release_all_keys()
            return
        self.focus_warned = False

        target_key = MOVE_KEY_MAP[cmd]

        if self.auto_mode:
            try:
                pid = self._get_player_id()
                is_cliff, coord = self._check_cliff_ahead(pid, cmd)
                if is_cliff:
                    # 절벽 감지: 이동 키 즉시 해제 + Shift 자동 개입
                    self._set_move_key(None)
                    self._set_shift_key(True)
                    if self.last_cliff_alert_cmd != cmd:
                        self._chat(f"[SAFETY] {cmd} 절벽 감지 {coord} -> 이동 중단 + Shift 보호")
                        self.last_cliff_alert_cmd = cmd
                    return

                # 절벽 해소 -> Shift 자동 해제 후 정상 이동 재개
                self._set_shift_key(False)
                self.last_cliff_alert_cmd = None
            except Exception as e:
                print(f"[CLIFF-CHECK-ERR] {e}")
                self._set_move_key(None)
                self._set_shift_key(False)
                return
        else:
            self._set_shift_key(False)

        self._set_move_key(target_key)

    def _step_pos_with_autonomy(self, cmd: str):
        """비교 실험용 기존 좌표 이동 모드 (--move-mode pos)"""
        try:
            pid = self._get_player_id()
            pos = self._get_player_tile_pos(pid)
            yaw_deg, _ = self._get_rot_pitch(pid)
            fx, fz = _direction_vector_from_yaw(yaw_deg, cmd)

            scale = max(abs(fx), abs(fz), 1e-5)
            step_x = round(fx / scale)
            step_z = round(fz / scale)

            nx, ny, nz = pos.x + step_x, pos.y, pos.z + step_z
            front_foot = self.mc.getBlock(nx, ny, nz)
            front_head = self.mc.getBlock(nx, ny + 1, nz)
            ground_1 = self.mc.getBlock(nx, ny - 1, nz)
            ground_2 = self.mc.getBlock(nx, ny - 2, nz)

            if self.auto_mode:
                if ground_1 == AIR_BLOCK_ID and ground_2 == AIR_BLOCK_ID:
                    with self.state_lock:
                        self.current_move = "STOP"
                    self._chat(f"[SAFETY] 절벽 감지 ({nx},{ny},{nz}) -> 자동 STOP")
                    return

                if front_foot != AIR_BLOCK_ID and front_head == AIR_BLOCK_ID:
                    self.mc.entity.setPos(pid, nx + 0.5, float(ny + 1), nz + 0.5)
                    print(f"[AUTO-STEP] 1칸 턱 자동 점프 -> ({nx}, {ny + 1}, {nz})")
                    return

            if front_foot == AIR_BLOCK_ID and front_head == AIR_BLOCK_ID:
                self.mc.entity.setPos(pid, nx + 0.5, float(ny), nz + 0.5)
        except Exception as e:
            print(f"[MOVE-POS-ERR] {e}")

    # ========= Mobius 구독 생성 =========
    def ensure_subscription(self):
        url = f"http://{self.mobius_host}:{HTTP_PORT}/{CSE_BASE}/{AE_NAME}/{CNT_NAME}"
        headers = {
            "Accept": "application/json",
            "X-M2M-RI": "ri-sub-hand",
            "X-M2M-Origin": AE_ID,
            "Content-Type": "application/vnd.onem2m-res+json; ty=23",
        }
        payload = {
            "m2m:sub": {
                "rn": SUB_RN,
                "enc": {"net": [3]},
                "nu": [f"mqtt://{self.mqtt_host}/{AE_ID}?ct=json"],
                "exc": 0,
            }
        }
        try:
            res = requests.post(url, headers=headers, json=payload, timeout=5)
            if res.status_code == 201:
                print(f"[SUB] created ({SUB_RN} -> {CNT_NAME})")
            elif res.status_code == 409:
                print(f"[SUB] already exists -> OK ({SUB_RN})")
            else:
                print(f"[SUB-ERROR] {res.status_code} {res.text[:200]}")
        except Exception as e:
            print(f"[SUB-ERROR] {e}")

    # ========= MQTT 콜백 =========
    def on_message(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            sgn = payload.get("pc", {}).get("m2m:sgn", {})
            if sgn.get("vrq"):
                return

            cin = sgn["nev"]["rep"]["m2m:cin"]
            data = _safe_parse_con(cin.get("con"))
            if not data:
                print("[PARSE-SKIP] con이 유효한 JSON이 아닙니다.")
                return

            now = time.monotonic()
            seq = data.get("seq")
            if isinstance(seq, int):
                with self.state_lock:
                    if seq <= self.last_seq:
                        return
                    self.last_seq = seq
                    self.last_packet_mono = now
                    self.stale_stopped = False
            else:
                with self.state_lock:
                    self.last_packet_mono = now
                    self.stale_stopped = False

            left_raw = data.get("left_hand", "STOP")
            right_raw = data.get("right_hand", "NONE")
            event = data.get("event", "-")
            frames = data.get("frames", 0)
            l_hold = data.get("left_hold_s", 0.0)
            r_hold = data.get("right_hold_s", 0.0)

            print(
                f"[NOTI] seq={seq} ev={event} L={left_raw}({l_hold}s) "
                f"R={right_raw}({r_hold}s) f={frames}"
            )

            # 왼손 이동 상태 갱신 (무시 상태는 안전 차단)
            if is_ignored_label(left_raw):
                print(f"[IGNORE] left_hand={left_raw}")
            else:
                left_cmd = str(left_raw).strip()
                if left_cmd == "NONE":
                    left_cmd = "STOP"
                if left_cmd in VALID_MOVES:
                    with self.state_lock:
                        if left_cmd != self.current_move:
                            self.current_move = left_cmd
                            self.move_started_mono = now if left_cmd in MOVE_KEY_MAP else 0.0
                else:
                    print(f"[IGNORE] unknown left_hand={left_cmd}")

            # 오른손 액션 처리
            self._handle_right_state(right_raw)
        except Exception as e:
            print(f"[PARSE-ERROR] {e}")

    def run(self):
        self.ensure_subscription()

        move_thread = threading.Thread(target=self.movement_loop, daemon=True)
        move_thread.start()

        client = _create_mqtt_client(CLIENT_ID)
        client.on_message = self.on_message
        client.connect(self.mqtt_host, MQTT_PORT, 60)

        topic = f"/oneM2M/req/{CSE_ID}/{AE_ID}/json"
        client.subscribe(topic, qos=0)
        print(f"[MQTT] Subscribed : {topic}")
        print(
            f"[READY] move={self.move_mode} auto={'on' if self.auto_mode else 'off'} "
            f"scroll={self.scroll_mode} pulse={self.pulse_sec}s | Ctrl+C 종료"
        )
        self._print_startup_guide()

        try:
            client.loop_forever()
        except KeyboardInterrupt:
            print("\n[SYSTEM] Ctrl+C 감지 -> 전체 키 해제 및 안전 종료 중...")
        finally:
            self.stop_event.set()
            with self.state_lock:
                self.current_move = "STOP"
            move_thread.join(timeout=1.0)
            self.release_all_keys(force=True)
            try:
                client.disconnect()
            except Exception:
                pass
            print("[SYSTEM] 전체 키 해제 및 종료 완료")

def parse_args():
    parser = argparse.ArgumentParser(description="Mobius hand_gesture -> Minecraft 자율 제어기 v2")
    parser.add_argument("--host", default=MOBIUS_HOST, help="Mobius 및 MQTT 호스트 IP (기본: 192.168.219.100)")
    parser.add_argument("--mobius-host", default=None, help="Mobius HTTP 호스트 별도 지정")
    parser.add_argument("--mqtt-host", default=None, help="MQTT 브로커 호스트 별도 지정")
    parser.add_argument("--mc-host", default=MC_HOST, help="Minecraft Spigot 호스트 (기본: 127.0.0.1)")
    parser.add_argument("--mc-port", type=int, default=MC_PORT, help="Minecraft RaspberryJuice 포트 (기본: 4711)")
    parser.add_argument("--move-mode", choices=["key", "pos"], default="key", help="이동 제어 방식 (기본: key)")
    parser.add_argument("--auto-mode", choices=["on", "off"], default="on", help="자율 안전 판단(절벽 Shift 등) on/off (기본: on)")
    parser.add_argument("--scroll-mode", choices=["key", "wheel"], default="key", help="4:SCROLL 방식 (기본: key=1~9 순환)")
    parser.add_argument("--pulse-sec", type=float, default=0.0, help="이동 시작 후 자동 STOP 시간(초), 0=비활성")
    parser.add_argument("--dry-run", action="store_true", help="Minecraft/OS 입력 없이 로그만 검증")
    parser.add_argument("--continuous-break", action="store_true", help="2:BREAK 유지 시 0.45초 간격 연속 파괴 허용")
    parser.add_argument("--place-block-id", type=int, default=DEFAULT_PLACE_BLOCK_ID, help="3:PLACE 설치 블록 ID (기본: 4 조약돌)")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    mobius_h = args.mobius_host or args.host
    mqtt_h = args.mqtt_host or args.host

    controller = HandMinecraftController(
        mobius_host=mobius_h,
        mqtt_host=mqtt_h,
        mc_host=args.mc_host,
        mc_port=args.mc_port,
        move_mode=args.move_mode,
        auto_mode=args.auto_mode,
        scroll_mode=args.scroll_mode,
        pulse_sec=args.pulse_sec,
        dry_run=args.dry_run,
        continuous_break=args.continuous_break,
        place_block_id=args.place_block_id,
    )
    controller.run()