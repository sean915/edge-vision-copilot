# Edge Vision Safety Agent (Ubuntu + Webcam/Video + ONNX)

**3-day portfolio project** showcasing an **embedded‑style camera AI pipeline**:
real-time capture → focus quality (Laplacian) → optional ONNX detection → FPS/CPU/Mem metrics → Web UI.

> Designed to align with automotive camera / embedded AI roles (e.g., SL built‑in cam).

---

## Features
- Streamlit Web UI (runs in browser)
- Input: webcam device, video file, or RTSP/HTTP stream
- Focus quality score (Laplacian variance) + alert threshold
- Optional ONNX object detection (e.g., `yolov8n.onnx`)
- Performance metrics overlay (FPS, CPU, memory)
- Lightweight, portable; works on plain Ubuntu

## Quick Start (CPU)
```bash
sudo apt update && sudo apt install -y python3-pip python3-opencv
python3 -m pip install -r requirements.txt

# (optional) put your ONNX model at: models/yolov8n.onnx
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```
Open in browser: `http://<SERVER_IP>:8501`  
If running on a laptop, use `localhost:8501` and select **webcam** as source.

> On cloud VMs (EC2) you usually don't have a physical webcam; use **Video File** or **RTSP**.

## Files
```
edge_vision_project/
 ├ app.py                 # Streamlit Web UI
 ├ requirements.txt
 ├ README.md
 ├ Dockerfile             # optional container run
 ├ utils/
 │   └ yolo_onnx.py       # ONNX wrapper (optional)
 ├ scripts/
 │   └ run_tests.py       # simple benchmark & CSV logger
 └ models/
     └ (put your .onnx here)  # e.g., yolov8n.onnx
```

## Test Script (Bench)
```bash
python3 scripts/run_tests.py --src your_video.mp4 --use-cnn --model models/yolov8n.onnx
```
This will log FPS / CPU / MEM and save a CSV report in `./logs/`.

## Notes
- Model: any YOLOv8‑style ONNX with (N,84) head should work with the simple decoder.
- For different heads or label maps, adjust `utils/yolo_onnx.py`.
- For FP16, export an FP16 ONNX or use a runtime that supports it; CPUExecutionProvider runs FP32.

## Security
- Exposing Streamlit to the internet is for demo only. Protect with firewall / reverse proxy for real deployments.

## License
MIT
