# src/inference/app.py
import os
import cv2
import time
import threading
import queue
import json
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from .detector import HelmetDetector, associate_helmet_to_person
from .utils import save_violation, enqueue_popup, buzzer, voice_warning, send_sms_cooldown, \
                find_plate_candidates, extract_plate_text_from_crop


load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH", "models/yolov8n.pt")
SAVE_DIR = os.getenv("SAVE_DIR", "runtime/violations")
CONF = float(os.getenv("CONFIDENCE_THRESHOLD", 0.35))

SID = os.getenv("TWILIO_SID")
TOKEN = os.getenv("TWILIO_TOKEN")
FROM_NO = os.getenv("TWILIO_FROM")
TO_NO = os.getenv("TWILIO_TO")

app = FastAPI(title="Helmet Detection")
# serve frontend static files
app.mount("/static", StaticFiles(directory="src/frontend"), name="static")

# in-memory violations list
violations = []

# ----- websocket manager (broadcast violations to connected clients) -----
class ConnectionManager:
    def __init__(self):
        self.active: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active.remove(websocket)

    async def broadcast(self, message: dict):
        data = json.dumps(message)
        for conn in list(self.active):
            try:
                await conn.send_text(data)
            except Exception:
                try:
                    conn.close()
                except:
                    pass

manager = ConnectionManager()

# ----- detector -----
detector = HelmetDetector(MODEL_PATH, CONF)

# ----- producer-consumer queues for frames -----
frame_queue = queue.Queue(maxsize=4)   # small buffer
result_queue = queue.Queue(maxsize=8)

# control flags
running = True

def capture_thread(source=0, skip_frames=2):
    """
    Captures frames from camera in separate thread and pushes to frame_queue.
    skip_frames: capture every (skip_frames)th frame for inference
    """
    try:
        src = int(source) if str(source).isdigit() else source
    except:
        src = source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print("Unable to open source", src)
        return
    idx = 0
    while running:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue
        idx += 1
        # skip frames to increase FPS
        if idx % skip_frames != 0:
            continue
        # try to put latest frame (drop oldest if queue full)
        try:
            if frame_queue.full():
                try:
                    frame_queue.get_nowait()
                except:
                    pass
            frame_queue.put(frame, timeout=0.1)
        except Exception:
            pass
    cap.release()

def inference_thread():
    """
    Takes frames from frame_queue, runs detection, places annotated frames in result_queue.
    """
    while running:
        try:
            frame = frame_queue.get(timeout=0.5)
        except Exception:
            continue
        # run detector (use smaller size if needed)
        dets = detector.predict(frame)
        assoc = associate_helmet_to_person(dets)

        # annotate frame with boxes
        annotated = frame.copy()
        for d in dets:
            x1,y1,x2,y2 = d['bbox']
            label = f"{d['name']} {d['conf']:.2f}"
            color = (0,255,0) if d['name']=='helmet' else (0,0,255) if d['name']=='no_helmet' else (255,0,0)
            cv2.rectangle(annotated, (x1,y1), (x2,y2), color, 2)
            cv2.putText(annotated, label, (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # check violations
        for a in assoc:
            p = a['person']; helmet = a['helmet']
            if helmet is None or helmet.get('name') == 'no_helmet':
                path = save_violation(frame, SAVE_DIR)
                # attempt plate read using motorbike bbox if available
                motor_bbox = None
                for cls_det in dets:
                    if cls_det['name'] in ('motorbike', 'motorcycle', 'bike'):
                        motor_bbox = cls_det['bbox']
                        break
                plates = []
                for crop in find_plate_candidates(frame, motor_bbox):
                    texts = extract_plate_text_from_crop(crop)
                    plates.extend(texts)
                plates = list(set(plates))
                entry = {"time": str(__import__('datetime').datetime.now()), "image": path, "plates": plates}
                violations.append(entry)

                # alerts w/ cooldowns
                enqueue_popup(f"Helmet violation saved: {os.path.basename(path)}")
                threading.Thread(target=voice_warning, daemon=True).start()
                threading.Thread(target=send_sms_cooldown, args=(f"Helmet violation at {entry['time']}", SID, TOKEN, FROM_NO, TO_NO), daemon=True).start()

                # broadcast to websocket clients
                try:
                    import asyncio
                    asyncio.run(manager.broadcast(entry))
                except Exception:
                    pass

        # push annotated frame to result queue (for streaming)
        try:
            if result_queue.full():
                try:
                    result_queue.get_nowait()
                except:
                    pass
            result_queue.put(annotated, timeout=0.1)
        except Exception:
            pass

# start threads lazily when streaming begins
capture_thread_handle = None
inference_thread_handle = None
current_source = None

def ensure_threads_started(source, skip_frames=2):
    global capture_thread_handle, inference_thread_handle, current_source, running
    if capture_thread_handle and capture_thread_handle.is_alive() and current_source == source:
        return
    # reset queues
    with frame_queue.mutex:
        frame_queue.queue.clear()
    with result_queue.mutex:
        result_queue.queue.clear()
    running = True
    current_source = source
    capture_thread_handle = threading.Thread(target=capture_thread, args=(source, skip_frames), daemon=True)
    inference_thread_handle = threading.Thread(target=inference_thread, daemon=True)
    capture_thread_handle.start()
    inference_thread_handle.start()

# ----- streaming endpoint reads from result_queue -----
def generate_stream():
    while True:
        try:
            frame = result_queue.get(timeout=1.0)
        except Exception:
            # if no frames, yield a small sleep
            time.sleep(0.05)
            continue
        _, buffer = cv2.imencode('.jpg', frame)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

# ----- API endpoints -----
@app.get("/")
def home():
    return {"message": "Helmet Detection running. Open /static/index.html or /stream?source=0"}

@app.get("/stream")
def stream(source: str = Query("0"), skip: int = Query(2)):
    # start threads for capture + inference with skip frames param
    ensure_threads_started(source, skip_frames=int(skip))
    return StreamingResponse(generate_stream(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/violations")
def list_violations():
    return JSONResponse(violations)

@app.get("/violation_image")
def get_violation_image(path: str):
    if os.path.exists(path):
        return FileResponse(path, media_type="image/jpeg")
    return JSONResponse({"error": "not found"}, status_code=404)

# ----- websocket for live updates ----- 
from fastapi import WebSocket

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()  # keep alive / echo not used
    except WebSocketDisconnect:
        manager.disconnect(websocket)
