import argparse, time, csv, os
import cv2, psutil
import numpy as np

def laplacian_focus_score(gray):
    import cv2
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=str, default="", help="video file or URL; empty=webcam 0")
    ap.add_argument("--use-cnn", action="store_true", help="enable ONNX")
    ap.add_argument("--model", type=str, default="models/yolov8n.onnx")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--out", type=str, default="logs/bench.csv")
    args = ap.parse_args()

    if args.src == "":
        src = 0
    else:
        src = args.src

    os.makedirs("logs", exist_ok=True)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit("Cannot open source")

    model = None
    if args.use_cnn:
        from utils.yolo_onnx import YoloONNX
        model = YoloONNX(args.model)

    t0 = time.time()
    rows = []
    for i in range(args.frames):
        ok, frame = cap.read()
        if not ok: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = laplacian_focus_score(gray)

        start = time.time()
        dets = []
        if model is not None:
            dets = model.infer(frame)
        infer_ms = (time.time() - start)*1000

        fps = (i+1) / (time.time()-t0+1e-6)
        cpu = psutil.cpu_percent()
        mem = psutil.Process().memory_info().rss / (1024*1024)
        rows.append([i, fps, infer_ms, cpu, mem, blur, len(dets)])

    cap.release()
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame","fps","infer_ms","cpu","mem_mb","blur","detections"])
        w.writerows(rows)
    print(f"Saved: {args.out} ({len(rows)} rows)")

if __name__ == "__main__":
    main()
