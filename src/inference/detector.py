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