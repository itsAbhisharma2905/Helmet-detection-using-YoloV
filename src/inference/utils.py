# src/inference/utils.py
import os
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
import threading
import queue
import time

# optional libs (already in requirements)
try:
    from plyer import notification
except:
    notification = None

try:
    from twilio.rest import Client
except:
    Client = None

try:
    import easyocr
    OCR_READER = easyocr.Reader(['en'], gpu=False)
except Exception:
    OCR_READER = None

# ---------- violation saving ----------
def save_violation(frame, folder):
    Path(folder).mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".jpg"
    path = os.path.join(folder, name)
    cv2.imwrite(path, frame)
    return path

# ---------- popup queue (avoid duplicates) ----------
popup_queue = queue.Queue()
_popup_thread_started = False
_popup_last_time = 0
POPUP_COOLDOWN = 3  # seconds

def _popup_worker():
    while True:
        msg = popup_queue.get()
        if msg is None:
            break
        # show system notification if available
        if notification:
            try:
                notification.notify(title="Helmet Violation", message=msg, timeout=5)
            except Exception:
                pass
        popup_queue.task_done()

def enqueue_popup(msg):
    global _popup_thread_started, _popup_last_time
    if not _popup_thread_started:
        threading.Thread(target=_popup_worker, daemon=True).start()
        _popup_thread_started = True
    # cooldown check
    now = time.time()
    if now - _popup_last_time < POPUP_COOLDOWN:
        return
    _popup_last_time = now
    if popup_queue.empty():
        popup_queue.put(msg)

# ---------- SMS cooldown ----------
_sms_last_time = 0
SMS_COOLDOWN = 20  # seconds

def send_sms_cooldown(text, sid, token, from_no, to_no):
    global _sms_last_time
    now = time.time()
    if now - _sms_last_time < SMS_COOLDOWN:
        return
    _sms_last_time = now
    if not all([sid, token, from_no, to_no]):
        return
    if Client:
        try:
            c = Client(sid, token)
            c.messages.create(body=text, from_=from_no, to=to_no)
        except Exception:
            pass

# ---------- simple plate detection + preprocessing ----------
def preprocess_plate(img):
    # img: BGR patch expected to contain plate; returns enhanced grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # increase contrast
    gray = cv2.equalizeHist(gray)
    # bilateral filter keeps edges
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    # adaptive threshold to highlight text
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, 11, 2)
    return th

def extract_plate_text_from_crop(crop_bgr):
    """
    crop_bgr: BGR image containing potential plate
    returns: list of candidate texts
    """
    results = []
    if OCR_READER is None:
        return results
    try:
        # create 3 versions (original, preprocessed, sharpened) and merge results
        imgs = []
        imgs.append(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))  # easyocr expects RGB
        imgs.append(cv2.cvtColor(preprocess_plate(crop_bgr), cv2.COLOR_GRAY2RGB))
        # slightly sharpened
        kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
        sharp = cv2.filter2D(crop_bgr, -1, kernel)
        imgs.append(cv2.cvtColor(sharp, cv2.COLOR_BGR2RGB))

        seen = set()
        for img in imgs:
            ocr_res = OCR_READER.readtext(img)
            for (_bbox, text, prob) in ocr_res:
                text = text.strip()
                # basic filter: alnum, length and probability
                if len(text) >= 4 and prob > 0.3:
                    cleaned = ''.join(ch for ch in text if ch.isalnum())
                    if len(cleaned) >= 4:
                        seen.add(cleaned.upper())
        results = list(seen)
    except Exception:
        pass
    return results

# ---------- high-level helper to find plate candidate regions ----------
def find_plate_candidates(frame, motorbike_bbox=None):
    """
    Try to guess plate region using heuristics:
    - If motorbike bbox provided: crop lower half of bike bbox (where plate usually lies)
    - Else run a simple MSER/contour search on entire frame (slower)
    Returns list of crop images
    """
    candidates = []
    h, w = frame.shape[:2]
    if motorbike_bbox is not None:
        x1,y1,x2,y2 = motorbike_bbox
        # expand a bit
        x1 = max(0, x1-10)
        y1 = max(0, int(y1 + (y2-y1)*0.5))  # lower half
        x2 = min(w, x2+10)
        y2 = min(h, y2+10)
        crop = frame[y1:y2, x1:x2]
        if crop.size != 0:
            candidates.append(crop)
        return candidates

    # fallback: use MSER to find text-like regions (slower)
    try:
        mser = cv2.MSER_create(_delta=5)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        regions, _ = mser.detectRegions(gray)
        for p in regions[:20]:  # limit number
            x, y, w0, h0 = cv2.boundingRect(p.reshape(-1, 1, 2))
            if w0 < 30 or h0 < 10:
                continue
            crop = frame[y:y+h0, x:x+w0]
            candidates.append(crop)
    except Exception:
        pass
    return candidates

# ---------- Voice TTS with cooldown & queue ----------
import pyttsx3
import threading
import queue
import time

engine = pyttsx3.init()
voice_queue = queue.Queue()
_voice_thread_started = False
_last_voice_time = 0
VOICE_COOLDOWN = 5  # seconds

def _voice_worker():
    while True:
        text = voice_queue.get()
        if text is None:
            break
        engine.say(text)
        engine.runAndWait()
        voice_queue.task_done()

def voice_warning():
    global _voice_thread_started, _last_voice_time

    # Start worker thread only once
    if not _voice_thread_started:
        threading.Thread(target=_voice_worker, daemon=True).start()
        _voice_thread_started = True

    # cooldown check
    now = time.time()
    if now - _last_voice_time < VOICE_COOLDOWN:
        return
    _last_voice_time = now

    # enqueue only if queue is empty
    if voice_queue.empty():
        voice_queue.put("Warning! Please wear a helmet.")

def buzzer():
    print("\a")  # simple safe beep
