from ultralytics import YOLO

DATA_YAML = "/Users/xinyuan/MIRA/battcv/configs/shape_dataset.yaml"
RUNS_DIR  = "/Users/xinyuan/MIRA/battcv/runs"

def main():
    model = YOLO("/Users/xinyuan/MIRA/battcv/weights/yolov8n.pt")

    model.train(
        data=DATA_YAML,
        imgsz=640,
        epochs=100,
        batch=8,
        device="mps",
        project=RUNS_DIR,
        name="shape_detector_v1",
    )

if __name__ == "__main__":
    main()
