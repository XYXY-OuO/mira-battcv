from ultralytics import YOLO

MODEL = "/Users/xinyuan/MIRA/battcv/runs/shape_detector_v1/weights/best.pt"
VIDEO = "/Users/xinyuan/MIRA/battcv/data/video/v2.mp4"
RUNS  = "/Users/xinyuan/MIRA/battcv/runs"

def main():
    model = YOLO(MODEL)
    model.predict(
        source=VIDEO,
        imgsz=640,
        device="mps",
        conf=0.25,
        iou=0.7,
        max_det=50,
        project=RUNS,
        name="shape_video_v1",
        save=True,
        verbose=False,
    )

if __name__ == "__main__":
    main()
