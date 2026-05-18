import cv2
import mediapipe as mp
from collections import deque
import numpy as np
import os

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
FaceLandmarkerResult = mp.tasks.vision.FaceLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode

latest_hand = None
latest_face = None

GESTURE_IMAGES = {
    "absolute_cinema": "image/miku-absolute-cinema.png",
    "monyet_dagu": "image/monyet1.jpg",
    "monyet_garuk": "image/goodjob.jpg",
    "monyet_tunjuk": "image/monyet2.jpg",
}

gambar_cache = {}
for key, path in GESTURE_IMAGES.items():
    if os.path.exists(path):
        gambar_cache[key] = cv2.imread(path, cv2.IMREAD_UNCHANGED)

def on_hand(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global latest_hand
    latest_hand = result

def on_face(result: FaceLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global latest_face
    latest_face = result
    if result.face_landmarks:
        print(f"[callback] Wajah terdeteksi: {len(result.face_landmarks)} wajah")
    else:
        print("[callback] on_face dipanggil tapi landmarks kosong")

hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=2,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3,
    result_callback=on_hand
)

face_options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='face_landmarker.task'),
    running_mode=VisionRunningMode.LIVE_STREAM,
    min_face_detection_confidence=0.3,
    min_face_presence_confidence=0.3,
    min_tracking_confidence=0.3,
    result_callback=on_face
)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 60)

timestamp = 0
SMOOTH = 4
history = [[deque(maxlen=SMOOTH) for _ in range(21)] for _ in range(2)]

def get_smooth(hand_idx, lm_idx, x, y):
    history[hand_idx][lm_idx].append((x, y))
    avg_x = int(np.mean([p[0] for p in history[hand_idx][lm_idx]]))
    avg_y = int(np.mean([p[1] for p in history[hand_idx][lm_idx]]))
    return avg_x, avg_y

def cek_jari(lm, is_right):
    jari = []
    jari.append(lm[4].x < lm[3].x if is_right else lm[4].x > lm[3].x)
    jari.append(lm[8].y < lm[6].y)
    jari.append(lm[12].y < lm[10].y)
    jari.append(lm[16].y < lm[14].y)
    jari.append(lm[20].y < lm[18].y)
    return jari

def dekat(ax, ay, bx, by, threshold=60):
    return np.sqrt((ax - bx) ** 2 + (ay - by) ** 2) < threshold

def kenali_gesture(hand_result, face_result, w, h):
    if not hand_result or not hand_result.hand_landmarks:
        return None

    hands = hand_result.hand_landmarks
    handedness_list = hand_result.handedness

    jari_list = []
    posisi_list = []
    for i, lm in enumerate(hands):
        is_right = handedness_list[i][0].category_name == "Left"
        jari_list.append(cek_jari(lm, is_right))
        posisi_list.append({
            "wrist": (int(lm[0].x * w), int(lm[0].y * h)),
            "telunjuk": (int(lm[8].x * w), int(lm[8].y * h)),
            "tengah_tangan": (int(lm[9].x * w), int(lm[9].y * h)),
        })

    dagu = dahi = None
    if face_result and face_result.face_landmarks:
        fl = face_result.face_landmarks[0]
        dagu = (int(fl[152].x * w), int(fl[152].y * h))
        dahi = (int(fl[10].x * w), int(fl[10].y * h))
        print(f"dagu={dagu}, dahi={dahi}")
    else:
        print(f"face_result di kenali_gesture: {face_result}")

    if len(hands) == 2:
        j0, j1 = jari_list[0], jari_list[1]
        p0, p1 = posisi_list[0], posisi_list[1]
        keduanya_naik = p0["wrist"][1] < h * 0.6 and p1["wrist"][1] < h * 0.6
        if keduanya_naik:
            return "absolute_cinema"

    if len(hands) >= 1:
        j0 = jari_list[0]
        p0 = posisi_list[0]

        if dagu and dekat(p0["tengah_tangan"][0], p0["tengah_tangan"][1], dagu[0], dagu[1]):
            return "monyet_dagu"

        if dahi and dekat(p0["tengah_tangan"][0], p0["tengah_tangan"][1], dahi[0], dahi[1], threshold=80):
            return "monyet_garuk"

        if j0 == [False, True, False, False, False]:
            if p0["telunjuk"][1] < p0["wrist"][1] - 50:
                return "monyet_tunjuk"

    return None

def tampilkan_meme(frame, gesture_key):
    if gesture_key not in gambar_cache:
        h, w = frame.shape[:2]
        panel = np.zeros((h, 200, 3), dtype=np.uint8)
        cv2.putText(panel, gesture_key, (10, h // 2),
                    cv2.FONT_HERSHEY_COMPLEX, 0.5, (255, 255, 255), 1)
        return np.hstack([frame, panel])

    h, w = frame.shape[:2]
    img = gambar_cache[gesture_key].copy()
    img = cv2.resize(img, (200, h))

    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    return np.hstack([frame, img])

def tampilkan_kosong(frame):
    h = frame.shape[0]
    panel = np.zeros((h, 200, 3), dtype=np.uint8)
    cv2.putText(panel, "No Gesture", (10, h // 2),
                cv2.FONT_HERSHEY_COMPLEX, 0.5, (100, 100, 100), 1)
    return np.hstack([frame, panel])

with HandLandmarker.create_from_options(hand_options) as hand_landmarker, FaceLandmarker.create_from_options(face_options) as face_landmarker:

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        hand_landmarker.detect_async(mp_image, timestamp)
        face_landmarker.detect_async(mp_image, timestamp)
        timestamp += 1

        hand_result = latest_hand
        face_result = latest_face

        if face_result:
            if face_result.face_landmarks:
                print(f"[loop] Wajah terdeteksi: {len(face_result.face_landmarks)} wajah")
            else:
                print("[loop] face_result ada tapi landmarks kosong")
        else:
            print("[loop] face_result masih None")

        h, w, c = frame.shape

        if hand_result and hand_result.hand_landmarks and hand_result.handedness:
            num_hands = min(len(hand_result.hand_landmarks), len(hand_result.handedness))
            for hand_idx in range(num_hands):
                lm = hand_result.hand_landmarks[hand_idx]
                for connection in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS:
                    start = lm[connection.start]
                    end = lm[connection.end]
                    x0, y0 = get_smooth(hand_idx, connection.start, int(start.x * w), int(start.y * h))
                    x1, y1 = get_smooth(hand_idx, connection.end, int(end.x * w), int(end.y * h))
                    cv2.line(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
                for lm_idx, lm_pt in enumerate(lm):
                    cx, cy = get_smooth(hand_idx, lm_idx, int(lm_pt.x * w), int(lm_pt.y * h))
                    cv2.circle(frame, (cx, cy), 5, (255, 0, 255), -1)
        else:
            for hand in history:
                for buf in hand:
                    buf.clear()

        if face_result and face_result.face_landmarks:
            fl = face_result.face_landmarks[0]
            for lm_pt in fl:
                cx, cy = int(lm_pt.x * w), int(lm_pt.y * h)
                cv2.circle(frame, (cx, cy), 1, (0, 200, 255), -1)
            dagu = (int(fl[152].x * w), int(fl[152].y * h))
            dahi = (int(fl[10].x * w), int(fl[10].y * h))
            cv2.circle(frame, dagu, 8, (0, 0, 255), -1)
            cv2.circle(frame, dahi, 8, (255, 0, 0), -1)
            cv2.putText(frame, "dagu", dagu, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            cv2.putText(frame, "dahi", dahi, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

        gesture = kenali_gesture(hand_result, face_result, w, h)

        if gesture:
            output = tampilkan_meme(frame, gesture)
        else:
            output = tampilkan_kosong(frame)

        cv2.imshow("Hand Tracking", output)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()