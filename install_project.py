import os
import zipfile
import urllib.request

# ======================
# 1) Folder Structure
# ======================

folders = [
    "models",
    "runtime/violations",
    "src/inference",
    "src/frontend"
]

for f in folders:
    os.makedirs(f, exist_ok=True)
print("\n✔ Folders created successfully!")


# ======================
# 2) Download YOLOv8n model
# ======================

MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt"
MODEL_PATH = "models/yolov8n.pt"

print("\nDownloading YOLOv8n Model...")
urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
print("✔ Model downloaded as models/yolov8n.pt")


# ======================
# 3) Create requirements.txt
# ======================

requirements = """
fastapi
uvicorn[standard]
opencv-python
ultralytics
numpy
pillow
python-dotenv
playsound==1.2.2
plyer
twilio
pyttsx3
easyocr
"""

with open("requirements.txt", "w") as f:
    f.write(requirements.strip())

print("✔ requirements.txt created")


# ======================
# 4) Create .env file
# ======================

env_content = """
MODEL_PATH=models/yolov8n.pt
CONFIDENCE_THRESHOLD=0.35
SAVE_DIR=runtime/violations

TWILIO_SID=
TWILIO_TOKEN=
TWILIO_FROM=
TWILIO_TO=
"""

with open(".env", "w") as f:
    f.write(env_content.strip())

print("✔ .env file created")


# ======================
# 5) Create detector.py
# ======================

detector_code = """
from ultralytics import YOLO
import os

class HelmetDetector:
    def __init__(self, model_path, conf):
        self.model = YOLO(model_path)
        self.conf_threshold = conf

    def predict(self, frame):
        img_rgb = frame[:, :, ::-1]
        res = self.model(img_rgb, imgsz=640)[0]
        dets = []
        for box in res.boxes:
            conf = float(box.conf.cpu().numpy()[0])
            if conf < self.conf_threshold:
                continue
            cls = int(box.cls.cpu().numpy()[0])
            name = self.model.names[cls]
            x1,y1,x2,y2 = map(int, box.xyxy.cpu().numpy()[0])
            dets.append({'bbox':[x1,y1,x2,y2], 'name':name, 'conf':conf})
        return dets


def associate_helmet_to_person(dets):
    persons = [d for d in dets if d["name"]=="person"]
    helmets = [d for d in dets if d["name"]=="helmet"]
    no_helmets = [d for d in dets if d["name"]=="no_helmet"]

    results = []
    for p in persons:
        px1,py1,px2,py2 = p["bbox"]
        pcx = (px1+px2)/2
        pcy = (py1+py2)/2

        nearest = None
        for h in helmets + no_helmets:
            hx1,hy1,hx2,hy2 = h["bbox"]
            hcx = (hx1+hx2)/2
            hcy = (hy1+hy2)/2
            dist = (pcx-hcx)**2 + (pcy-hcy)**2
            if nearest is None or dist < nearest[0]:
                nearest = (dist, h)

        helmet_obj = nearest[1] if nearest else None
        results.append({"person": p, "helmet": helmet_obj})

    return results
"""

with open("src/inference/detector.py", "w") as f:
    f.write(detector_code.strip())

print("✔ detector.py created")


# ======================
# 6) Create utils.py
# ======================

utils_code = """
import os
from pathlib import Path
from datetime import datetime
import cv2
import pyttsx3
import easyocr
import threading

try:
    from plyer import notification
except:
    notification = None

try:
    from playsound import playsound
except:
    playsound = None

try:
    from twilio.rest import Client
except:
    Client = None

engine = pyttsx3.init()
reader = easyocr.Reader(['en'])


def save_violation(frame, folder):
    Path(folder).mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg"
    path = os.path.join(folder, name)
    cv2.imwrite(path, frame)
    return path


def popup(msg):
    if notification:
        notification.notify(title="Helmet Violation", message=msg)


def buzzer():
    print("\\a")


def voice_warning():
    engine.say("Warning! Please wear a helmet.")
    engine.runAndWait()


def read_plate(frame):
    results = reader.readtext(frame)
    plates = []
    for (bbox, text, prob) in results:
        if len(text) >= 4:
            plates.append(text)
    return plates


def send_sms(text, sid, token, from_no, to_no):
    if not all([sid, token, from_no, to_no]):
        return
    if Client:
        try:
            c = Client(sid, token)
            c.messages.create(body=text, from_=from_no, to=to_no)
        except:
            pass
"""

with open("src/inference/utils.py", "w") as f:
    f.write(utils_code.strip())

print("✔ utils.py created")


# ======================
# 7) Create app.py
# ======================

app_code = """
import os
import cv2
from fastapi import FastAPI, Query
from fastapi.responses import StreamingResponse, JSONResponse
from dotenv import load_dotenv
from .detector import HelmetDetector, associate_helmet_to_person
from .utils import save_violation, popup, buzzer, voice_warning, send_sms, read_plate
import threading

load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH")
SAVE_DIR = os.getenv("SAVE_DIR")
CONF = float(os.getenv("CONFIDENCE_THRESHOLD"))

SID = os.getenv("TWILIO_SID")
TOKEN = os.getenv("TWILIO_TOKEN")
FROM = os.getenv("TWILIO_FROM")
TO = os.getenv("TWILIO_TO")

app = FastAPI(title="Helmet Detection System")
violations = []

detector = HelmetDetector(MODEL_PATH, CONF)


def generate_frames(src):
    cap = cv2.VideoCapture(src)
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        dets = detector.predict(frame)
        assoc = associate_helmet_to_person(dets)

        for a in assoc:
            helmet = a["helmet"]
            if helmet is None or helmet["name"] == "no_helmet":
                path = save_violation(frame, SAVE_DIR)
                plates = read_plate(frame)

                entry = {"image": path, "plates": plates}
                violations.append(entry)

                threading.Thread(target=popup, args=("Helmet Violation",)).start()
                threading.Thread(target=buzzer).start()
                threading.Thread(target=voice_warning).start()
                threading.Thread(target=send_sms, args=("Helmet violation!", SID, TOKEN, FROM, TO)).start()

        _, buffer = cv2.imencode(".jpg", frame)
        yield (b"--frame\\r\\nContent-Type: image/jpeg\\r\\n\\r\\n" + buffer.tobytes() + b"\\r\\n")


@app.get("/")
def home():
    return {"message": "Helmet Detection is running!"}


@app.get("/stream")
def stream(source: str = Query("0")):
    src = int(source) if source.isdigit() else source
    return StreamingResponse(generate_frames(src), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/violations")
def get_v():
    return JSONResponse(violations)
"""

with open("src/inference/app.py", "w") as f:
    f.write(app_code.strip())

print("✔ app.py created")


# ======================
# 8) Create index.html
# ======================

html_content = """
<!doctype html>
<html>
<head>
  <title>Helmet Detection Dashboard</title>
</head>
<body>
  <h1>Live Helmet Detection</h1>
  <img src="/stream?source=0" width="800"/>

  <h2>Violations</h2>
  <button onclick="loadData()">Refresh</button>
  <ul id="list"></ul>

<script>
async function loadData() {
  let r = await fetch("/violations");
  let data = await r.json();
  let list = document.getElementById("list");
  list.innerHTML = "";
  data.forEach(v => {
    let li = document.createElement("li");
    li.innerHTML = v.image + " — Plates: " + JSON.stringify(v.plates);
    list.appendChild(li);
  });
}
</script>

</body>
</html>
"""

with open("src/frontend/index.html", "w") as f:
    f.write(html_content.strip())

print("✔ index.html created")


print("\n===================================")
print("  PROJECT INSTALLED SUCCESSFULLY!  ")
print("===================================")
print("\nNext Steps:")
print("1. pip install -r requirements.txt")
print("2. uvicorn src.inference.app:app --reload")
print("3. Open http://localhost:8000/stream")
