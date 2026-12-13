"""Detect people and faces in one pass and track the people on the CPU."""

from pathlib import Path

import cv2

MODEL_DIR = "yolo11n_person_face_320_openvino_model"
IMAGE_SIZE = 320


class PersonFaceDetector:
    def __init__(self, model_path: Path):
        import openvino as ov
        import torch
        from ultralytics.data.augment import LetterBox
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import IterableSimpleNamespace, YAML
        from ultralytics.utils.checks import check_yaml
        from ultralytics.utils.nms import non_max_suppression
        from ultralytics.utils.ops import scale_boxes

        cv2.setNumThreads(2)
        torch.set_num_threads(4)
        core = ov.Core()
        self.model = core.compile_model(str(model_path), "CPU", {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_PRECISION_HINT": "f32",
            "INFERENCE_NUM_THREADS": 4,
            "ENABLE_CPU_PINNING": False,
        })
        config = YAML.load(check_yaml("bytetrack.yaml"))
        self.tracker = BYTETracker(IterableSimpleNamespace(**config))
        self.letterbox = LetterBox(new_shape=(IMAGE_SIZE, IMAGE_SIZE))
        self.boxes_type = Boxes
        self.as_tensor = torch.from_numpy
        self.nms = non_max_suppression
        self.scale_boxes = scale_boxes

    def process(self, frame):
        resized = self.letterbox(image=frame)
        rgb = cv2.dnn.blobFromImage(resized, scalefactor=1 / 255, swapRB=True)
        prediction = self.as_tensor(self.model([rgb])[0])
        detected = self.nms(prediction, conf_thres=0.20, iou_thres=0.7, nc=2)[0]
        self.scale_boxes(resized.shape[:2], detected[:, :4], frame.shape[:2])
        faces = detected[detected[:, 5] == 1, :5].tolist()
        people = detected[detected[:, 5] == 0].numpy()
        tracks = self.tracker.update(self.boxes_type(people, frame.shape[:2]), frame)
        height, width = frame.shape[:2]
        boxes = {}
        for x1, y1, x2, y2, track_id, *_ in tracks:
            left, top = max(0, int(x1)), max(0, int(y1))
            right, bottom = min(width, int(x2)), min(height, int(y2))
            if right > left and bottom > top:
                boxes[int(track_id)] = (left, top, right, bottom)
        return boxes, faces
