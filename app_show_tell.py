import os, time, csv
import json
import psutil
import numpy as np
import streamlit as st
import cv2

# ============ New: WebRTC imports ============
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode, RTCConfiguration
import av
# =============================================

# ---------- Page config ----------
st.set_page_config(page_title="Edge Vision Safety Agent (Show & Tell Car)", layout="wide")
st.title("Edge Vision Safety Agent — Show & Tell Car (Vision + Narration)")

# ---------- Optional ONNX (YOLO) ----------
try:
    from utils.yolo_onnx import YoloONNX
    ONNX_OK = True
except Exception:
    ONNX_OK = False

# ---------- Helpers ----------
COCO_NAMES = {
    0:"person", 1:"bicycle", 2:"car", 3:"motorcycle", 4:"airplane", 5:"bus", 6:"train",
    7:"truck", 8:"boat", 9:"traffic light", 10:"fire hydrant", 11:"stop sign",
    12:"parking meter", 13:"bench"
}

def open_capture(src):
    # Prefer FFMPEG for file/URL
    if isinstance(src, str) and src != "":
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap = cv2.VideoCapture(src)
        return cap
    return cv2.VideoCapture(src)

def laplacian_focus_score(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def draw_perf(img, fps, blur_score=None, alert=False):
    y = 24
    if blur_score is not None:
        txt = f"BlurScore: {blur_score:.1f}" + ("  ⚠️" if alert else "")
        cv2.putText(img, txt, (10,y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255) if alert else (0,255,0), 2, cv2.LINE_AA)
        y += 28
    cv2.putText(img, f"FPS: {fps:.1f}", (10,y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA); y+=28
    cv2.putText(img, f"CPU: {psutil.cpu_percent()}%", (10,y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA); y+=28
    cv2.putText(img, f"RSS: {psutil.Process().memory_info().rss/1024/1024:.1f} MB", (10,y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)

def draw_boxes(img, dets, conf_th=0.25):
    for (x1,y1,x2,y2), cls_id, cf in dets:
        if cf < conf_th:
            continue
        color = (0,255,255)
        cv2.rectangle(img, (int(x1),int(y1)), (int(x2),int(y2)), color, 2)
        label = f"{COCO_NAMES.get(int(cls_id), str(int(cls_id)))}:{cf:.2f}"
        cv2.putText(img, label, (int(x1),max(0,int(y1)-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img

def summarize_scene(dets, W, H):
    """Produce a compact JSON-like summary for the LLM / rule captioner."""
    summary = {"counts":{}, "hazards":[], "zones": {"left":0, "center":0, "right":0}}
    for (x1,y1,x2,y2), cls_id, sc in dets:
        name = COCO_NAMES.get(int(cls_id), f"cls{int(cls_id)}")
        summary["counts"][name] = summary["counts"].get(name, 0) + 1
        # zone by center x
        cx = (x1 + x2) / 2.0
        if cx < W/3:  summary["zones"]["left"] += 1
        elif cx < 2*W/3: summary["zones"]["center"] += 1
        else: summary["zones"]["right"] += 1
        # naive hazard: big near-bottom box
        area = (x2-x1)*(y2-y1)
        if area > (W*H*0.07) and y2 > H*0.7:
            summary["hazards"].append({"type":name, "near":"front"})
    return summary

def compose_caption_rule(summary):
    counts_str = ", ".join([f"{k} {v}개" for k,v in summary["counts"].items()]) if summary["counts"] else "주요 객체 없음"
    zone_tip = None
    if sum(summary["zones"].values())>0:
        zone_tip = max(summary["zones"], key=lambda z: summary["zones"][z])
    hazard_tip = "위험요소 감지" if len(summary["hazards"])>0 else "위험요소 없음"
    base = f"전방 상황: {counts_str}. 분포는 {zone_tip or '균등'}. {hazard_tip}."
    if summary["hazards"]:
        kinds = list({h['type'] for h in summary['hazards']})
        base += f" 주의: 가까운 {', '.join(kinds)} 존재."
    return base

def compose_caption_llm(summary):
    """If OPENAI_API_KEY present, try LLM. Fall back to rule caption."""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        sys_prompt = "당신은 안전 운전을 돕는 도로 상황 내레이터입니다. 핵심만 간결하고 운전자에게 유용하게 설명하세요."
        user = f"장면 요약 JSON: {json.dumps(summary, ensure_ascii=False)}\n한국어로 1~2문장으로 설명."
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"system","content":sys_prompt},{"role":"user","content":user}],
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return compose_caption_rule(summary)

def tts_bytes(text):
    """Return MP3 bytes using gTTS (no network -> might fail silently)."""
    try:
        from gtts import gTTS
        from io import BytesIO
        mp3 = BytesIO()
        gTTS(text=text, lang="ko").write_to_fp(mp3)
        mp3.seek(0)
        return mp3.read()
    except Exception:
        return None

# ============ New: WebRTC support ============
RTC_CONFIG = RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

def get_onnx_model(model_path: str):
    """Lazy-load ONNX and cache in session."""
    if "onnx_model" not in st.session_state or st.session_state.get("onnx_model_path") != model_path:
        if not ONNX_OK:
            st.error("ONNX runtime/loader not available.")
            st.stop()
        st.session_state["onnx_model"] = YoloONNX(model_path)
        st.session_state["onnx_model_path"] = model_path
    return st.session_state["onnx_model"]

class PhoneCamTransformer(VideoTransformerBase):
    """WebRTC frame -> YOLO infer -> overlay -> return frame"""
    def __init__(self, model, conf: float, iou: float, show_blur: bool, blur_thr: float):
        self.model = model
        self.conf = conf
        self.iou = iou
        self.show_blur = show_blur
        self.blur_thr = blur_thr

    def transform(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        h, w = img.shape[:2]
        # inference (signature from project)
        try:
            dets = self.model.infer(img, conf_thres=self.conf, iou_thres=self.iou)
        except Exception:
            dets = []
        draw_boxes(img, dets, conf_th=self.conf)
        # optional blur score overlay
        if self.show_blur:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            bs = laplacian_focus_score(gray)
            bad = bs < self.blur_thr
            draw_perf(img, 0.0, blur_score=bs, alert=bad)
        return av.VideoFrame.from_ndarray(img, format="bgr24")
# ============================================

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Source & Model")
    src_type = st.radio(
        "Input Source",
        ["Webcam/Device", "Video File", "RTSP/HTTP URL", "Phone Webcam (WebRTC)"],
        index=1
    )

    if src_type == "Webcam/Device":
        device_idx = st.number_input("Device Index", 0, 10, 0)
        src = int(device_idx)
    elif src_type == "Video File":
        src = st.text_input("File Path", value="")
    elif src_type == "RTSP/HTTP URL":
        src = st.text_input("Stream URL", value="")
    else:
        src = None  # WebRTC는 별도 처리

    st.divider()
    use_cnn = st.checkbox("Use ONNX CNN", value=True)
    model_path = st.text_input("ONNX Model Path", value="models/yolov8n.onnx")
    conf_thres = st.slider("Conf", 0.1, 0.9, 0.35, 0.05)
    iou_thres = st.slider("IoU",  0.1, 0.9, 0.50, 0.05)

    st.divider()
    show_overlay = st.checkbox("Draw Overlay", value=True)
    show_perf = st.checkbox("Show FPS/CPU/Mem", value=True)
    show_blur = st.checkbox("Show Blur Score", value=True)
    blur_thr = st.slider("Blur threshold (↑ sharp)", 10, 400, 120, 5)
    disp_w = st.slider("Display width (px)", 320, 1920, 960, 10)

    st.divider()
    st.subheader("Show & Tell (Narration)")
    enable_narr = st.checkbox("Enable Narration", value=True)
    use_llm = st.checkbox("Use LLM (if OPENAI_API_KEY set)", value=False)
    narr_every = st.slider("Caption every N frames", 1, 30, 10, 1)
    enable_tts = st.checkbox("Speak (TTS)", value=True)
    save_log = st.checkbox("Save Blackbox Log (CSV)", value=True)
    log_path = st.text_input("Log file", value="logs/events.csv")

    # WebRTC 모드일 때는 Run 버튼 없이 즉시 렌더링됨
    run = st.toggle("▶ Run", value=False) if src_type != "Phone Webcam (WebRTC)" else False

# ---------- Load model ----------
model = None
if use_cnn and ONNX_OK and os.path.exists(model_path):
    try:
        model = YoloONNX(model_path)
        st.sidebar.success("ONNX model loaded")
    except Exception as e:
        st.sidebar.error(f"Model load failed: {e}")

# ---------- WebRTC path (Phone) ----------
if src_type == "Phone Webcam (WebRTC)":
    st.info("모바일 브라우저에서 HTTPS로 접속 후 카메라 권한을 허용하세요.")
    # WebRTC는 세션 캐시된 모델 사용(필요 시 로딩)
    model_webrtc = get_onnx_model(model_path) if use_cnn else None

    webrtc_streamer(
        key="phone-webcam",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIG,
        media_stream_constraints={"video": True, "audio": False},
        video_transformer_factory=(
            None if not use_cnn else
            (lambda: PhoneCamTransformer(model_webrtc, conf_thres, iou_thres, show_blur, blur_thr))
        ),
        async_processing=True,
    )
    st.stop()

# ---------- Placeholders ----------
ph_video = st.empty()
col1, col2 = st.columns(2)
ph_caption = col1.empty()
ph_audio = col1.empty()
ph_metrics = col2.empty()

# ---------- Main loop (File/RTSP/Webcam) ----------
if run:
    if save_log:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        if not os.path.exists(log_path):
            with open(log_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["ts","caption","counts","zones","hazards"])

    cap = open_capture(src)
    if not cap or not cap.isOpened():
        st.error("Cannot open source. Check path/device/URL.")
        st.stop()

    t0, frames = time.time(), 0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            st.warning("End of stream or read error.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur_score = laplacian_focus_score(gray)
        blur_bad = show_blur and (blur_score < blur_thr)

        dets = []
        if model is not None:
            try:
                dets = model.infer(frame, conf_thres=conf_thres, iou_thres=iou_thres)
            except Exception as e:
                st.error(f"Inference error: {e}")
                dets = []

        if show_overlay and dets:
            draw_boxes(frame, dets, conf_th=conf_thres)

        # display video
        h, w = frame.shape[:2]
        disp_h = int(h * (disp_w / w))
        ph_video.image(cv2.resize(frame, (disp_w, disp_h)), channels="BGR")

        # metrics
        dt = time.time() - t0
        fps = (frames + 1)/dt if dt>0 else 0.0
        if show_perf:
            with ph_metrics:
                st.metric("FPS", f"{fps:.1f}")
                st.metric("CPU(%)", f"{psutil.cpu_percent():.0f}")
                st.metric("RSS(MB)", f"{psutil.Process().memory_info().rss/1024/1024:.1f}")
                if show_blur:
                    st.metric("BlurScore", f"{blur_score:.1f}")
        if show_perf:
            draw_perf(frame, fps, blur_score if show_blur else None, blur_bad)

        # narration
        if enable_narr and (i % narr_every == 0):
            summary = summarize_scene(dets, w, h)
            if use_llm and os.getenv("OPENAI_API_KEY"):
                caption = compose_caption_llm(summary)
            else:
                caption = compose_caption_rule(summary)
            ph_caption.markdown(f"**Narration**: {caption}")
            if save_log:
                with open(log_path, "a", newline="") as f:
                    wcsv = csv.writer(f)
                    wcsv.writerow([
                        time.strftime("%Y-%m-%d %H:%M:%S"),
                        caption,
                        json.dumps(summary.get('counts',{}), ensure_ascii=False),
                        json.dumps(summary.get('zones',{}), ensure_ascii=False),
                        json.dumps(summary.get('hazards',[]), ensure_ascii=False)
                    ])
            if enable_tts:
                audio = tts_bytes(caption)
                if audio:
                    ph_audio.audio(audio, format="audio/mp3")

        frames += 1
        i += 1
        time.sleep(0.001)

    cap.release()
else:
    st.info("Toggle ▶ Run to start. Use Video File/RTSP on cloud servers. Put ONNX at models/yolov8n.onnx to enable detection.")
