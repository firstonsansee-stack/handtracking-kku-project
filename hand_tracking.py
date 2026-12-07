import os
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# =====================================================================
# ส่วนที่ 1: ตั้งค่าระบบและเตรียมโมเดล AI (Setup & Config)
# =====================================================================
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
FILTER_NAMES = ["Grayscale", "Invert", "Canny Edge", "Rainbow", "Pixelate", "Sepia"]

# ค่าควบคุมความนิ่งของระบบ Tracking และกันท่าทางลั่น
FRAME_HOLD_MAX = 5          # ยอมให้มือหลุดได้สูงสุด 5 เฟรมก่อนซ่อนกรอบ (กันกระพริบ)
GESTURE_HOLD_FRAMES = 4     # ต้องทำท่าค้าง 4 เฟรมต่อเนื่องถึงจะทำงาน (กันลั่น)
DRAW_MISS_MAX = 3           # ยอมให้มือหายชั่วคราวในโหมดวาดได้ 3 เฟรม (กันเส้นขาด)


def init_hand_detector():
    """ดาวน์โหลดโมเดลอัตโนมัติ (ถ้ายังไม่มี) และสร้างตัวตรวจจับมือโหมด VIDEO"""
    if not os.path.exists(MODEL_PATH):
        print("กำลังดาวน์โหลดโมเดล AI (Hand Landmarker)...")
        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print("ดาวน์โหลดโมเดลเรียบร้อยครับ")
        except Exception as e:
            print(f"ดาวน์โหลดโมเดลไม่สำเร็จ: {e}")
            sys.exit(1)

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,  # ใช้ Temporal Tracking เสถียรกว่าโหมด IMAGE
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    return vision.HandLandmarker.create_from_options(options)


def open_camera(width=640, height=480):
    """เปิดกล้องเว็บแคม (ใช้ DirectShow บน Windows เพื่อให้เปิดกล้องไวขึ้น)"""
    for cam_idx in (0, 1):
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(cam_idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            return cap
        cap.release()
    raise RuntimeError("ไม่สามารถเปิดกล้องเว็บแคมได้ กรุณาตรวจสอบการเชื่อมต่อกล้อง")


# =====================================================================
# ส่วนที่ 2: ฟังก์ชันคณิตศาสตร์และการอ่านท่าทางมือ (Math & Gestures)
# =====================================================================

def smooth_point(new_pt, old_pt, min_alpha=0.18, max_alpha=0.65, deadzone=2.0, fast_dist=30.0):
    """ลดอาการสั่นแบบ Adaptive + Deadzone (นิ่งสนิทตอนถือมือค้าง แต่ตามทันตอนขยับไว)"""
    if old_pt is None:
        return new_pt.copy()

    dist = float(np.linalg.norm(new_pt - old_pt))
    if dist < deadzone:
        return old_pt

    t = min(1.0, (dist - deadzone) / max(1.0, fast_dist - deadzone))
    alpha = min_alpha + t * (max_alpha - min_alpha)
    return alpha * new_pt + (1.0 - alpha) * old_pt


def get_palm_size(landmarks, w, h):
    """คำนวณความยาวฝ่ามือ (ข้อมือจุด 0 ถึงโคนนิ้วกลางจุด 9) เพื่อใช้เป็นสัดส่วนอ้างอิง"""
    wrist = np.array([landmarks[0].x * w, landmarks[0].y * h], dtype=np.float32)
    mcp_middle = np.array([landmarks[9].x * w, landmarks[9].y * h], dtype=np.float32)
    return max(1.0, float(np.linalg.norm(wrist - mcp_middle)))


def is_fist(landmarks, w, h):
    """เช็กท่ากำมือโดยเทียบระยะปลายนิ้วกับขนาดฝ่ามือ (แม่นยำทั้งใกล้และไกลกล้อง)"""
    wrist = np.array([landmarks[0].x * w, landmarks[0].y * h], dtype=np.float32)
    palm_size = get_palm_size(landmarks, w, h)

    tips = [8, 12, 16, 20]  # ปลายนิ้วชี้ กลาง นาง ก้อย
    closed_count = 0
    for tip_id in tips:
        tip = np.array([landmarks[tip_id].x * w, landmarks[tip_id].y * h], dtype=np.float32)
        if np.linalg.norm(tip - wrist) < palm_size * 1.25:
            closed_count += 1

    return closed_count >= 3


def is_pinky_folded(landmarks, w, h):
    """เช็กท่าพับนิ้วก้อย (ปลายนิ้วต้องใกล้ข้อมือมากกว่าข้อกลางนิ้ว และไม่เกิน 1.25 เท่าของโคนนิ้ว)"""
    wrist = np.array([landmarks[0].x * w, landmarks[0].y * h], dtype=np.float32)
    pinky_tip = np.array([landmarks[20].x * w, landmarks[20].y * h], dtype=np.float32)
    pinky_pip = np.array([landmarks[18].x * w, landmarks[18].y * h], dtype=np.float32)
    pinky_mcp = np.array([landmarks[17].x * w, landmarks[17].y * h], dtype=np.float32)

    dist_tip = np.linalg.norm(pinky_tip - wrist)
    dist_pip = np.linalg.norm(pinky_pip - wrist)
    dist_mcp = np.linalg.norm(pinky_mcp - wrist)
    return dist_tip < dist_pip and dist_tip < dist_mcp * 1.25


# =====================================================================
# ส่วนที่ 3: ฟังก์ชันแต่งภาพ ซ้อนกรอบฟิลเตอร์ และหน้าจอ UI (Image & HUD)
# =====================================================================

def apply_filter(frame, style):
    """รวมฟิลเตอร์แต่งภาพทั้งหมด 6 แบบไว้ที่เดียว"""
    h, w, _ = frame.shape

    if style == 0:  # ขาว-ดำ (Grayscale)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    elif style == 1:  # สีกลับด้าน (Invert)
        return cv2.bitwise_not(frame)

    elif style == 2:  # ตรวจจับขอบภาพ (Canny Edge)
        edges = cv2.Canny(frame, 100, 200)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    elif style == 3:  # สีรุ้งขยับตามเวลา (คำนวณแบบ int16 แล้ว % 180 กันค่า Hue ล้น)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hue_shift = int(time.time() * 60) % 180
        hsv[:, :, 0] = ((hsv[:, :, 0].astype(np.int16) + hue_shift) % 180).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    elif style == 4:  # พิกเซล / โมเสก (ย่อภาพลง 16 เท่าแล้วขยายกลับ)
        small = cv2.resize(frame, (max(1, w // 16), max(1, h // 16)), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    elif style == 5:  # สีซีเปีย (คูณเมทริกซ์สี 3x3)
        sepia_kernel = np.array([
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189],
        ], dtype=np.float32)
        sepia = cv2.transform(frame.astype(np.float32), sepia_kernel)
        return np.clip(sepia, 0, 255).astype(np.uint8)

    return frame.copy()


def blend_with_mask(original_frame, filtered_frame, mask):
    """ตัดแปะภาพฟิลเตอร์ลงเฉพาะพื้นที่ด้านใน Mask"""
    inverse_mask = cv2.bitwise_not(mask)
    background = cv2.bitwise_and(original_frame, original_frame, mask=inverse_mask)
    foreground = cv2.bitwise_and(filtered_frame, filtered_frame, mask=mask)
    return cv2.add(background, foreground)


def draw_hud(frame, current_mode, filter_style):
    """วาดกล่องข้อความบอกโหมดและวิธีใช้งานบนหน้าจอ"""
    cv2.rectangle(frame, (10, 10), (580, 110), (10, 10, 10), -1)
    cv2.rectangle(frame, (10, 10), (580, 110), (0, 255, 255), 1)
    cv2.putText(
        frame, f"MODE [F]: {current_mode}", (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA
    )

    if current_mode == "FRAME":
        cv2.putText(
            frame, "2 Hands: Filter Frame | Fold Both Pinkies / 'V': Switch Filter", (20, 62),
            cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"Filter: [{filter_style}] {FILTER_NAMES[filter_style]} | Press 'F' for DRAW", (20, 88),
            cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA
        )
    else:
        cv2.putText(
            frame, "Pinch Index & Thumb: Draw | Hold Fist: Clear Canvas", (20, 62),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, "Press 'F' to Switch to FRAME Mode | Press 'Q' to Exit", (20, 88),
            cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA
        )


# =====================================================================
# ส่วนที่ 4 & 5: ลูปหลักของโปรแกรม (รับภาพ -> AI -> โหมด FRAME/DRAW -> แสดงผล)
# =====================================================================
def main():
    detector = init_hand_detector()
    cap = open_camera()

    # ตัวแปรสถานะเริ่มต้นของระบบ
    canvas = None
    current_mode = "FRAME"
    filter_style = 0
    last_clear_time = 0.0
    last_gesture_switch_time = 0.0
    last_timestamp_ms = 0

    pinky_hold_frames = 0
    fist_hold_frames = 0
    frame_missing_count = 0

    frame_corners = None   # เก็บพิกัด 4 มุมที่ผ่านการลดสั่นแล้วในโหมด FRAME
    prev_hand_dict = {}    # เก็บประวัติมือแต่ละข้างในโหมด DRAW (จับคู่ด้วยข้อมือ)
    next_hand_id = 0

    print("เริ่มทำงานระบบ Dual-Mode Hand Tracking (Stable Version) แล้วครับ")
    print(" - กด [F] : สลับโหมด FRAME / DRAW")
    print(" - โหมด FRAME : ใช้ 2 มือสร้างกรอบฟิลเตอร์ | พับนิ้วก้อย 2 ข้าง (หรือกด V) เปลี่ยนฟิลเตอร์")
    print(" - โหมด DRAW  : จีบนิ้วชี้กับนิ้วโป้งเพื่อวาด | กำมือค้างเล็กน้อยเพื่อล้างกระดาน")
    print(" - กด [Q] : ออกจากโปรแกรม")

    try:
        while cap.isOpened():
            # --- ขั้นที่ 1: รับภาพจากกล้องและส่งให้ MediaPipe โหมด VIDEO ---
            success, frame = cap.read()
            if not success:
                print("อ่านภาพจากกล้องไม่สำเร็จ")
                break

            frame = cv2.flip(frame, 1)  # กลับด้านซ้าย-ขวาให้เหมือนกระจก
            h, w, _ = frame.shape

            if canvas is None:
                canvas = np.zeros_like(frame)

            # สร้าง Timestamp แบบเพิ่มขึ้นตลอดเวลาสำหรับ detect_for_video
            timestamp_ms = int(time.perf_counter() * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = detector.detect_for_video(mp_image, timestamp_ms)

            # --- ขั้นที่ 2: ประมวลผลตามโหมดที่เลือก ---
            if current_mode == "FRAME":
                hands = detection_result.hand_landmarks or []

                if len(hands) >= 2:
                    frame_missing_count = 0

                    # เช็กพับนิ้วก้อย 2 ข้างค้างไว้เพื่อเปลี่ยนฟิลเตอร์ (กันลั่น + หน่วง 1.2 วิ)
                    both_pinkies = all(is_pinky_folded(hlms, w, h) for hlms in hands[:2])
                    if both_pinkies:
                        pinky_hold_frames += 1
                        if pinky_hold_frames >= GESTURE_HOLD_FRAMES and (time.time() - last_gesture_switch_time > 1.2):
                            filter_style = (filter_style + 1) % len(FILTER_NAMES)
                            last_gesture_switch_time = time.time()
                            pinky_hold_frames = 0
                            print(f"เปลี่ยนฟิลเตอร์เป็น: {FILTER_NAMES[filter_style]}")
                    else:
                        pinky_hold_frames = 0

                    # เรียงมือซ้าย-ขวาตามแกน X บนหน้าจอ (เสถียรกว่าพึ่ง Label Left/Right ที่ AI อาจทายสลับ)
                    sorted_hands = sorted(hands[:2], key=lambda hlms: hlms[9].x)
                    left_hand, right_hand = sorted_hands[0], sorted_hands[1]

                    raw_corners = {
                        "idx_l": np.array([left_hand[8].x * w, left_hand[8].y * h], dtype=np.float32),
                        "idx_r": np.array([right_hand[8].x * w, right_hand[8].y * h], dtype=np.float32),
                        "thumb_r": np.array([right_hand[4].x * w, right_hand[4].y * h], dtype=np.float32),
                        "thumb_l": np.array([left_hand[4].x * w, left_hand[4].y * h], dtype=np.float32),
                    }

                    if frame_corners is None:
                        frame_corners = raw_corners
                    else:
                        frame_corners = {
                            k: smooth_point(raw_corners[k], frame_corners[k])
                            for k in raw_corners
                        }
                else:
                    pinky_hold_frames = 0
                    # คงกรอบไว้ชั่วคราวไม่เกิน FRAME_HOLD_MAX เฟรม กันกรอบกระพริบตอนหลุดจับมือแป๊บเดียว
                    if frame_corners is not None:
                        frame_missing_count += 1
                        if frame_missing_count >= FRAME_HOLD_MAX:
                            frame_corners = None
                            frame_missing_count = 0

                # วาดกรอบฟิลเตอร์สี่เหลี่ยมเมื่อมีพิกัดครบ 4 มุม
                if frame_corners is not None:
                    idx_l = tuple(frame_corners["idx_l"].astype(int))
                    idx_r = tuple(frame_corners["idx_r"].astype(int))
                    thumb_r = tuple(frame_corners["thumb_r"].astype(int))
                    thumb_l = tuple(frame_corners["thumb_l"].astype(int))

                    polygon_pts = np.array([idx_l, idx_r, thumb_r, thumb_l], dtype=np.int32)
                    if cv2.contourArea(polygon_pts) > 3000:
                        mask = np.zeros((h, w), dtype=np.uint8)
                        cv2.fillPoly(mask, [polygon_pts], 255)
                        filtered = apply_filter(frame, filter_style)
                        frame = blend_with_mask(frame, filtered, mask)

                    # วาดเส้นกรอบและจุดมุมทั้ง 4 จุด (LINE_AA ให้เส้นเนียน)
                    cv2.line(frame, idx_l, idx_r, (0, 255, 255), 3, cv2.LINE_AA)
                    cv2.line(frame, thumb_l, thumb_r, (255, 0, 255), 3, cv2.LINE_AA)
                    cv2.line(frame, idx_l, thumb_l, (255, 255, 255), 3, cv2.LINE_AA)
                    cv2.line(frame, idx_r, thumb_r, (255, 255, 255), 3, cv2.LINE_AA)

                    for pt, color in [
                        (idx_l, (0, 255, 0)),
                        (idx_r, (0, 255, 0)),
                        (thumb_l, (255, 0, 0)),
                        (thumb_r, (255, 0, 0)),
                    ]:
                        cv2.circle(frame, pt, 6, color, -1, cv2.LINE_AA)

            elif current_mode == "DRAW":
                current_frame_hands = []
                any_fist = False

                # 2.1 อ่านข้อมูลมือในเฟรมปัจจุบัน + คำนวณสัดส่วนการจีบนิ้วเทียบฝ่ามือ
                if detection_result.hand_landmarks:
                    for hand_lms in detection_result.hand_landmarks:
                        wrist = np.array([hand_lms[0].x * w, hand_lms[0].y * h], dtype=np.float32)
                        index_tip = np.array([hand_lms[8].x * w, hand_lms[8].y * h], dtype=np.float32)
                        thumb_tip = np.array([hand_lms[4].x * w, hand_lms[4].y * h], dtype=np.float32)
                        palm_size = get_palm_size(hand_lms, w, h)
                        pinch_ratio = float(np.linalg.norm(index_tip - thumb_tip)) / palm_size

                        if is_fist(hand_lms, w, h):
                            any_fist = True

                        for lm in hand_lms:
                            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 2, (0, 200, 255), -1)

                        current_frame_hands.append({
                            "wrist": wrist,
                            "index_tip": index_tip,
                            "pinch_ratio": pinch_ratio,
                        })

                # เช็กกำมือค้างต่อเนื่องเพื่อล้างกระดาน (กันลั่น + หน่วง 1.0 วิ)
                if any_fist:
                    fist_hold_frames += 1
                    if fist_hold_frames >= GESTURE_HOLD_FRAMES and (time.time() - last_clear_time > 1.0):
                        canvas = np.zeros_like(frame)
                        last_clear_time = time.time()
                        fist_hold_frames = 0
                        print("ตรวจพบการกำมือ: ล้างกระดานแล้ว")
                else:
                    fist_hold_frames = 0

                # 2.2 จับคู่ ID มือกับเฟรมก่อนหน้าด้วยระยะข้อมือที่ใกล้ที่สุด (< 140 px)
                matched_hands = []
                used_prev_ids = set()

                for h_curr in current_frame_hands:
                    best_match = None
                    min_dist = float("inf")

                    for prev_id, p_data in prev_hand_dict.items():
                        if prev_id in used_prev_ids:
                            continue
                        dist = float(np.linalg.norm(h_curr["wrist"] - p_data["wrist"]))
                        if dist < 140 and dist < min_dist:
                            min_dist = dist
                            best_match = prev_id

                    if best_match is not None:
                        used_prev_ids.add(best_match)
                        matched_hands.append((best_match, h_curr))
                    else:
                        matched_hands.append((next_hand_id, h_curr))
                        next_hand_id += 1

                # 2.3 ลากเส้นลงกระดานด้วย Smoothing + Hysteresis (เริ่มวาด < 0.32, ปล่อยปากกา > 0.45)
                new_hand_dict = {}
                for hand_id, h_curr in matched_hands:
                    prev_data = prev_hand_dict.get(hand_id)
                    was_pinching = prev_data["pinching"] if prev_data else False
                    is_pinching = (h_curr["pinch_ratio"] < 0.45) if was_pinching else (h_curr["pinch_ratio"] < 0.32)

                    prev_pt = prev_data["last_pt"] if prev_data else None
                    smoothed_pt = smooth_point(
                        h_curr["index_tip"], prev_pt,
                        min_alpha=0.25, max_alpha=0.75, deadzone=1.5, fast_dist=25.0
                    )
                    curr_pt_int = tuple(smoothed_pt.astype(int))

                    if is_pinching:
                        cv2.circle(frame, curr_pt_int, 6, (255, 0, 0), cv2.FILLED, cv2.LINE_AA)
                        if prev_data and was_pinching and np.linalg.norm(smoothed_pt - prev_pt) < 120:
                            prev_pt_int = tuple(prev_pt.astype(int))
                            cv2.line(canvas, prev_pt_int, curr_pt_int, (255, 0, 0), 4, cv2.LINE_AA)
                    else:
                        cv2.circle(frame, curr_pt_int, 5, (200, 50, 0), cv2.FILLED, cv2.LINE_AA)

                    new_hand_dict[hand_id] = {
                        "wrist": h_curr["wrist"],
                        "pinching": is_pinching,
                        "last_pt": smoothed_pt,
                        "missed": 0,
                    }

                # เก็บสถานะมือที่หายไปชั่วคราวไม่เกิน DRAW_MISS_MAX เฟรม กันเส้นขาด
                for prev_id, p_data in prev_hand_dict.items():
                    if prev_id not in new_hand_dict and p_data["missed"] < DRAW_MISS_MAX:
                        new_hand_dict[prev_id] = {**p_data, "missed": p_data["missed"] + 1}

                prev_hand_dict = new_hand_dict
                frame = cv2.addWeighted(frame, 1.0, canvas, 0.85, 0)

            # --- ขั้นที่ 3: วาดกล่องข้อความ UI และแสดงผล ---
            draw_hud(frame, current_mode, filter_style)
            cv2.imshow("Dual-Mode Hand Tracking - KKU AI", frame)

            # --- ขั้นที่ 4: รับปุ่มกดจากคีย์บอร์ด ---
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("f"), ord("F")):
                current_mode = "DRAW" if current_mode == "FRAME" else "FRAME"
                frame_corners = None
                frame_missing_count = 0
                prev_hand_dict.clear()
                pinky_hold_frames = 0
                fist_hold_frames = 0
                print(f"สลับโหมดเป็น: {current_mode}")
            elif key in (ord("v"), ord("V")) and current_mode == "FRAME":
                filter_style = (filter_style + 1) % len(FILTER_NAMES)
                print(f"เปลี่ยนฟิลเตอร์เป็น: {FILTER_NAMES[filter_style]}")

    finally:
        # คืนทรัพยากรกล้องและโมเดลเสมอเมื่อจบโปรแกรม (Cleanup)
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
