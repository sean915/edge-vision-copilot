# -*- coding: utf-8 -*-
"""
Edge-Vision Copilot
-------------------
- 왼쪽: Edge-Vision Demo (TinyCNN Training/ONNX/Inference + YOLO 옵션)
- 오른쪽: 멀티 에이전트 챗봇 (웹/뉴스/유튜브 검색 + Edge-Vision 상태 조회/튜닝)

실행:
  streamlit run app_edge_vision_copilot.py
"""

import os
import io
import time
import json
import math
import pathlib
from typing import List, Tuple, Optional

import numpy as np
import cv2
import psutil
import streamlit as st

# -------- Optional ML backends --------
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
except Exception:
    torch = None
    nn = None
    F = None
    DataLoader = None
    TensorDataset = None

try:
    import onnxruntime as ort
except Exception:
    ort = None

# -------- LangChain / 멀티 에이전트 관련 --------
from dotenv import load_dotenv
from datetime import datetime
import pytz

from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
)
from langchain_core.tools import tool

from langchain_community.utilities import GoogleSerperAPIWrapper
from youtube_search import YoutubeSearch
from langchain_community.document_loaders import YoutubeLoader

# 환경 변수 로드 (.env 안에 OPENAI_API_KEY, SERPER_API_KEY 등)
load_dotenv()

# Try to import user's YOLO wrapper if present
YOLO_AVAILABLE = False
try:
    from utils.yolo_onnx import YoloONNX as UserYolo
    YOLO_AVAILABLE = True
except Exception:
    try:
        from yolo_onnx import YoloONNX as UserYolo
        YOLO_AVAILABLE = True
    except Exception:
        YOLO_AVAILABLE = False

# =============================
# Streamlit 페이지 설정
# =============================
st.set_page_config(
    page_title="Edge-Vision Copilot",
    layout="wide",
)

st.title("Edge-Vision Copilot")


# =============================
# Tiny CNN (training demo)
# =============================
class TinyCNN(nn.Module if nn else object):
    """A minimal CNN for 28x28 grayscale classification (num_classes=2 by default)."""

    def __init__(self, num_classes: int = 2):
        if nn is None:
            raise RuntimeError("PyTorch is not installed. Please `pip install torch`. ")
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, 1)
        self.conv2 = nn.Conv2d(8, 16, 3, 1)
        self.fc1 = nn.Linear(16 * 6 * 6, 32)
        self.fc2 = nn.Linear(32, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# =============================
# Utility: ONNX wrappers
# =============================
class OnnxClassifier:
    """Simple ONNX inference for classification models with input NCHW float32 and output logits."""

    def __init__(self, model_path: str):
        if ort is None:
            raise RuntimeError("onnxruntime not installed")
        if not os.path.exists(model_path):
            raise FileNotFoundError(model_path)
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )  # portable
        self.inp_name = self.session.get_inputs()[0].name
        self.out_name = self.session.get_outputs()[0].name

    def infer(self, x: np.ndarray) -> np.ndarray:
        # x: (1,1,H,W) float32
        out = self.session.run([self.out_name], {self.inp_name: x})[0]
        return out  # (1, C)


# =============================
# Image helpers
# =============================
def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def resize_to(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def laplacian_focus_score(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def draw_boxes(
    frame: np.ndarray,
    dets: List[Tuple[Tuple[int, int, int, int], int, float]],
    class_names: Optional[List[str]] = None,
    conf_th: float = 0.25,
):
    for (x1, y1, x2, y2), cid, conf in dets:
        if conf < conf_th:
            continue
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = (
            f"{cid}:{conf:.2f}"
            if not class_names
            else f"{class_names[cid]}:{conf:.2f}"
        )
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 4, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )


# =============================
# Camera Calibration & Undistort
# =============================
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def capture_calibration_frames(
    cap: cv2.VideoCapture, out_dir: str, n: int = 50, step: int = 5
) -> int:
    ensure_dir(out_dir)
    saved, idx = 0, 0
    while saved < n:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            cv2.imwrite(os.path.join(out_dir, f"calib_{saved:04d}.jpg"), frame)
            saved += 1
        idx += 1
    return saved


def quick_calibrate_from_folder(
    img_dir: str = "data/calib",
    pattern=(9, 6),
    square: float = 1.0,
    save: str = "camera.npz",
):
    import glob

    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = (
        np.mgrid[0 : pattern[0], 0 : pattern[1]].T.reshape(-1, 2) * square
    )
    objpoints, imgpoints, imsize = [], [], None

    for fn in glob.glob(os.path.join(img_dir, "*.jpg")):
        img = cv2.imread(fn)
        if img is None:
            continue
        gray = to_gray(img)
        ret, corners = cv2.findChessboardCorners(gray, pattern, None)
        if ret:
            objpoints.append(objp)
            corners2 = cv2.cornerSubPix(
                gray,
                corners,
                (11, 11),
                (-1, -1),
                criteria=(
                    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                    30,
                    0.001,
                ),
            )
            imgpoints.append(corners2)
            imsize = gray.shape[::-1]
    if not objpoints:
        return False, "No chessboard found"
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, imsize, None, None
    )
    if not ret:
        return False, "calibration failed"
    np.savez(save, mtx=mtx, dist=dist)
    return True, None


def undistort_if_enabled(
    frame: np.ndarray, enable: bool, calib_path: str
) -> np.ndarray:
    if not enable or not os.path.exists(calib_path):
        return frame
    try:
        data = np.load(calib_path)
        mtx, dist = data["mtx"], data["dist"]
        h, w = frame.shape[:2]
        newc, roi = cv2.getOptimalNewCameraMatrix(
            mtx, dist, (w, h), 1, (w, h)
        )
        return cv2.undistort(frame, mtx, dist, None, newc)
    except Exception:
        return frame


# =============================
# Timing & Governor
# =============================
class StageTimer:
    def __init__(self):
        self.t = {}

    def mark(self, key: str):
        self.t[key] = time.perf_counter()

    def elapsed(self, key: str) -> float:
        return time.perf_counter() - self.t.get(
            key, time.perf_counter()
        )


# =============================
# Quantization (dynamic)
# =============================
def dynamic_quantize_onnx(
    fp32_path: str, int8_path: str
) -> Tuple[bool, Optional[str]]:
    try:
        from onnxruntime.quantization import (
            quantize_dynamic,
            QuantType,
        )

        quantize_dynamic(
            model_input=fp32_path,
            model_output=int8_path,
            weight_type=QuantType.QInt8,
            optimize_model=True,
        )
        return True, None
    except Exception as e:
        return False, str(e)


# =============================
# Capture helpers
# =============================
def open_capture(src: str) -> Optional[cv2.VideoCapture]:
    # src can be camera index ("0"), file path, or RTSP/HTTP url
    if src.isdigit():
        cap = cv2.VideoCapture(int(src))
    else:
        cap = cv2.VideoCapture(src)
    if not cap or not cap.isOpened():
        return None
    return cap


# =============================
# 멀티 에이전트용 Tool 정의 (공통 + Edge-Vision 연동)
# =============================

@tool
def get_current_time(timezone: str, location: str) -> str:
    """현재 시각을 반환하는 함수."""
    try:
        tz = pytz.timezone(timezone)
        now = datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
        result = f"{timezone} ({location}) 현재시각 {now}"
        print(result)
        return result
    except pytz.UnknownTimeZoneError:
        return f"알 수 없는 타임존: {timezone}"


@tool
def get_web_search(query: str) -> str:
    """
    웹 검색을 수행하는 함수 (Google Serper API 사용).
    """
    print("-------- WEB SEARCH --------")
    print(f"Query: {query}")

    search = GoogleSerperAPIWrapper()
    result = search.run(query)
    return result


@tool
def get_news_search(query: str) -> str:
    """
    뉴스 검색을 수행하는 함수 (Google Serper API 사용).
    """
    print("-------- NEWS SEARCH --------")
    print(f"Query: {query}")

    search = GoogleSerperAPIWrapper(
        type="news",
        k=5,
        gl="kr",
        hl="ko",
    )
    result = search.run(query)
    return result


@tool
def get_youtube_search(query: str, max_results: int = 5) -> str:
    """
    유튜브 검색을 한 뒤, 영상들의 정보와 내용을 반환하는 함수.
    """
    print("-------- YOUTUBE SEARCH --------")
    print(f"Query: {query}")

    videos = YoutubeSearch(query, max_results=max_results).to_dict()
    # 1시간 이상의 영상은 스킵 (duration 길이로 필터링)
    videos = [v for v in videos if len(v.get("duration", "")) <= 5]

    results = []
    video_data = []

    for idx, video in enumerate(videos, 1):
        video_url = "https://youtube.com" + video["url_suffix"]
        try:
            loader = YoutubeLoader.from_youtube_url(
                video_url,
                language=["ko", "en"],
            )
            docs = loader.load()
            content = (
                docs[0].page_content if docs else "자막 없음"
            )

            video_data.append(
                {
                    "title": video["title"],
                    "url": video_url,
                    "channel": video["channel"],
                    "duration": video["duration"],
                    "views": video["views"],
                }
            )

            result = f"""
[{idx}] {video['title']}
- URL: {video_url}
- 채널: {video['channel']}
- 길이: {video['duration']}
- 조회수: {video['views']}
- 자막 내용: {content[:500]}...
"""
            results.append(result)
        except Exception as e:
            print(f"Error loading video {video_url}: {e}")
            continue

    if video_data:
        st.session_state.youtube_videos = video_data

    return "\n".join(results) if results else "검색 결과가 없습니다."


@tool
def get_edge_vision_status() -> str:
    """
    Edge-Vision 실시간 상태(FPS, blur score, 메모리, CPU 등)를 반환.
    """
    metrics = st.session_state.get("edge_metrics", None)
    if metrics is None:
        return "아직 Edge-Vision 스트림이 시작되지 않았습니다."
    return json.dumps(metrics, ensure_ascii=False)


@tool
def set_edge_vision_param(name: str, value: str) -> str:
    """
    Edge-Vision 파라미터 변경.
    name: 'target_fps', 'conf_thres', 'enable_undistort' 중 하나
    value: 문자열 (내부에서 타입 변환)
    """
    if "edge_params" not in st.session_state:
        st.session_state.edge_params = {}

    if name == "target_fps":
        st.session_state.edge_params["target_fps"] = int(value)
        return f"target_fps를 {value}로 설정했습니다."
    elif name == "conf_thres":
        st.session_state.edge_params["conf_thres"] = float(value)
        return f"conf_thres를 {value}로 설정했습니다."
    elif name == "enable_undistort":
        flag = value.lower() in ["true", "1", "yes", "y", "t"]
        st.session_state.edge_params["enable_undistort"] = flag
        return f"enable_undistort를 {flag}로 설정했습니다."
    else:
        return f"알 수 없는 파라미터 이름: {name}"


# ====================
# 에이전트 시스템 프롬프트
# ====================

WEB_AGENT_PROMPT = """
당신은 웹 검색 전문 에이전트입니다.
사용자의 질문에 대해 웹에서 정보를 검색하고 정확한 답변을 제공합니다.
get_web_search 도구를 사용하여 검색하고, 검색 결과를 분석하여 핵심 정보를 요약해서 전달하세요.
"""

YOUTUBE_AGENT_PROMPT = """
당신은 유튜브 비디오 검색 전문 에이전트입니다.
사용자가 원하는 주제의 유튜브 영상을 찾아주고,
영상 제목, URL, 채널명, 자막 내용을 분석하여 제공합니다.
get_youtube_search 도구를 사용하여 검색하세요.
"""

NEWS_AGENT_PROMPT = """
당신은 뉴스 검색 전문 에이전트입니다.
최신 뉴스와 이슈를 검색하고 요약해서 전달합니다.
get_news_search 도구를 사용하여 최신 뉴스를 검색하세요.
"""

COORDINATOR_PROMPT = """
당신은 멀티 에이전트 시스템의 조정자입니다.
사용자를 돕기 위해 최선을 다하는 인공지능 봇입니다.

사용자의 질문을 분석하여 적절한 도구를 선택하세요:
- get_current_time: 현재 시각 조회
- get_web_search: 일반 웹 검색 (정보, 지식, 사실 확인)
- get_youtube_search: 유튜브 영상 검색 (튜토리얼, 리뷰, 강의, 영상)
- get_news_search: 뉴스 검색 (최신 뉴스, 속보, 이슈)
- get_edge_vision_status: 현재 Edge-Vision 데모의 FPS, blur score, CPU/RAM 등을 조회
- set_edge_vision_param: Edge-Vision 파라미터(FPS, conf_thres, enable_undistort)를 변경

키워드 분석:
- '유튜브', '영상', '비디오', '동영상', '튜토리얼' → get_youtube_search
- '뉴스', '속보', '최신', '이슈' → get_news_search
- '시간', '시각', '몇 시' → get_current_time
- 'fps', '프레임', 'blur', '블러', '성능', '메모리', 'cpu' → get_edge_vision_status 우선 사용
- 'fps 올려', 'FPS 30', '프레임 30' 등 → set_edge_vision_param('target_fps', 적절한 값)
- '민감도', 'conf', 'confidence', '감지 임계값' 관련 조정 요청 → set_edge_vision_param('conf_thres', 적절한 값)
- '언디스토트', '왜곡 보정', '캘리브레이션 적용' 등 → set_edge_vision_param('enable_undistort', 'true' 또는 'false')
- 그 외 일반 검색 → get_web_search
"""


# ====================
# 멀티 에이전트 시스템 클래스
# ====================

class MultiAgentSystem:
    """멀티 에이전트 시스템 클래스"""

    def __init__(self):
        # LLM 초기화
        self.llm = ChatOpenAI(model="gpt-4o-mini")
        # 사용 가능한 도구 리스트
        self.tools = [
            get_current_time,
            get_web_search,
            get_youtube_search,
            get_news_search,
            get_edge_vision_status,
            set_edge_vision_param,
        ]
        self.tool_dict = {
            "get_current_time": get_current_time,
            "get_web_search": get_web_search,
            "get_youtube_search": get_youtube_search,
            "get_news_search": get_news_search,
            "get_edge_vision_status": get_edge_vision_status,
            "set_edge_vision_param": set_edge_vision_param,
        }
        self.llm_with_tools = self.llm.bind_tools(self.tools)

    def detect_agent_type(self, user_input: str) -> str:
        """
        키워드 기반으로 에이전트 타입 결정 (UI 표시용)
        """
        text = user_input.lower()
        if any(k in text for k in ["유튜브", "youtube", "영상", "비디오", "동영상", "튜토리얼"]):
            return "YouTube"
        elif any(k in text for k in ["뉴스", "news", "속보", "최신", "이슈"]):
            return "News"
        elif any(k in text for k in ["시간", "시각", "몇 시"]):
            return "Time"
        elif any(k in text for k in ["fps", "프레임", "blur", "블러", "성능", "메모리", "cpu"]):
            return "EdgeVision"
        else:
            return "Web"

    def get_system_prompt(self, agent_type: str) -> str:
        prompts = {
            "YouTube": YOUTUBE_AGENT_PROMPT,
            "News": NEWS_AGENT_PROMPT,
            "Web": WEB_AGENT_PROMPT,
            "Time": COORDINATOR_PROMPT,
            "EdgeVision": COORDINATOR_PROMPT,
        }
        return prompts.get(agent_type, COORDINATOR_PROMPT)

    def process_response(self, messages):
        """
        AI 응답 처리 (도구 호출 포함, 스트리밍)
        """
        response = self.llm_with_tools.stream(messages)
        gathered = None

        for chunk in response:
            # chunk는 스트리밍 텍스트 일부 또는 tool 호출 정보 포함
            yield chunk

            if gathered is None:
                gathered = chunk
            else:
                gathered += chunk

        # 도구 호출 처리
        if gathered and getattr(gathered, "tool_calls", None):
            st.session_state.messages.append(gathered)

            for tool_call in gathered.tool_calls:
                tool_name = tool_call["name"]
                selected_tool = self.tool_dict[tool_name]
                # LangChain Tool의 invoke는 args(dict)를 받는게 일반적이지만,
                # 사용 중인 버전에 따라 다를 수 있어 기존 패턴 유지
                tool_msg = selected_tool.invoke(tool_call)
                st.session_state.messages.append(tool_msg)
                with st.chat_message("tool"):
                    st.caption(f"🔧 {tool_name} 실행 완료")

            # 도구 실행 결과를 포함해서 다시 LLM 호출 (재귀)
            for chunk in self.process_response(st.session_state.messages):
                yield chunk


# =============================
# 세션 상태 초기화
# =============================

if "edge_params" not in st.session_state:
    st.session_state.edge_params = {
        "target_fps": 20,
        "conf_thres": 0.25,
        "enable_undistort": False,
    }

if "edge_metrics" not in st.session_state:
    st.session_state.edge_metrics = None

if "agent_system" not in st.session_state:
    st.session_state.agent_system = MultiAgentSystem()

if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(COORDINATOR_PROMPT),
        AIMessage("안녕하세요! Edge-Vision Copilot입니다. 무엇을 도와드릴까요?"),
    ]

if "youtube_videos" not in st.session_state:
    st.session_state.youtube_videos = []


# =============================
# 사이드바 (Edge-Vision 설정 위주)
# =============================

with st.sidebar:
    st.header("Edge-Vision 설정")

    mode = st.radio(
        "Mode",
        ["Inference", "Train TinyCNN"],
        index=0,
    )

    st.markdown("---")
    st.subheader("모델 파일")
    model_path = st.text_input(
        "Default ONNX (YOLO or TinyCNN)", value="models/yolov8n.onnx"
    )
    tiny_onnx_path = st.text_input("TinyCNN ONNX", value="tinycnn.onnx")
    use_tiny = st.checkbox("Use TinyCNN for inference", value=True)

    st.markdown("---")
    st.subheader("Optimizations")
    colq1, colq2 = st.columns(2)
    do_capture_calib = colq1.button("Capture Calib N=50")
    do_quantize = colq2.button("Quantize → INT8")
    calib_dir = st.text_input("Calib Dir", value="data/calib")
    quant_out = st.text_input("Quantized Path", value="models/model.int8.onnx")

    st.subheader("Camera Calibration")
    enable_undistort = st.checkbox(
        "Undistort (if camera.npz exists)",
        value=st.session_state.edge_params["enable_undistort"],
    )
    st.session_state.edge_params["enable_undistort"] = enable_undistort
    calib_file = st.text_input("Camera Param", value="camera.npz")

    st.subheader("RT Governor / Perf")
    target_fps = st.slider(
        "Target FPS", 5, 60, st.session_state.edge_params["target_fps"], 1
    )
    st.session_state.edge_params["target_fps"] = target_fps
    show_perf = st.checkbox("Show Perf Metrics", value=True)

    st.markdown("---")
    st.subheader("챗봇 설정")
    if st.button("대화 초기화"):
        st.session_state.messages = [
            SystemMessage(COORDINATOR_PROMPT),
            AIMessage("안녕하세요! Edge-Vision Copilot입니다. 무엇을 도와드릴까요?"),
        ]
        st.session_state.youtube_videos = []
        st.experimental_rerun()


# =============================
# 메인 레이아웃: 왼쪽(Edge-Vision) / 오른쪽(챗봇)
# =============================

left_col, right_col = st.columns([2, 1])

# -----------------------------
# 왼쪽: Edge-Vision
# -----------------------------
with left_col:
    if mode == "Train TinyCNN":
        st.subheader("🧠 Train Tiny CNN (PyTorch)")

        if torch is None:
            st.error("PyTorch not installed. `pip install torch torchvision`.")
        else:
            c1, c2, c3 = st.columns(3)
            epochs = c1.number_input("Epochs", 1, 20, 3)
            batch = c2.number_input("Batch Size", 1, 256, 16)
            lr = c3.number_input(
                "Learning Rate", 1e-5, 1e-1, 1e-3, format="%f"
            )

            st.markdown("#### Demo dataset")
            st.caption(
                "*샘플: 무작위 텐서에서 평균 밝기로 2-class 분류 라벨 생성 (데모용).* 실제 적용 시 데이터로 교체하세요."
            )
            N = st.slider("Samples", 100, 5000, 400, 50)

            if st.button("Train"):
                X = torch.randn(N, 1, 28, 28)
                y = (X.mean(dim=(2, 3)) > 0).long().squeeze()

                model = TinyCNN(num_classes=2)
                optim = torch.optim.Adam(model.parameters(), lr=lr)
                loss_fn = nn.CrossEntropyLoss()

                loader = DataLoader(
                    TensorDataset(X, y),
                    batch_size=batch,
                    shuffle=True,
                )
                prog = st.progress(0)
                pl = st.empty()
                for ep in range(int(epochs)):
                    total = 0.0
                    for xb, yb in loader:
                        optim.zero_grad()
                        out = model(xb)
                        loss = loss_fn(out, yb)
                        loss.backward()
                        optim.step()
                        total += float(loss.item())
                    pl.write(
                        f"Epoch {ep+1}/{epochs}  loss={total/len(loader):.4f}"
                    )
                    prog.progress(int((ep + 1) / epochs * 100))

                torch.save(model.state_dict(), "tinycnn.pth")
                st.success("Saved: tinycnn.pth")

            if st.button("Export TinyCNN → ONNX"):
                try:
                    model = TinyCNN(num_classes=2)
                    model.load_state_dict(
                        torch.load("tinycnn.pth", map_location="cpu")
                    )
                    model.eval()
                    dummy = torch.randn(1, 1, 28, 28)
                    torch.onnx.export(
                        model,
                        dummy,
                        tiny_onnx_path,
                        input_names=["input"],
                        output_names=["output"],
                        opset_version=12,
                        dynamic_axes={
                            "input": {0: "N"},
                            "output": {0: "N"},
                        },
                    )
                    st.success(f"Exported ONNX: {tiny_onnx_path}")
                except Exception as e:
                    st.error(f"Export failed: {e}")

            st.info(
                "학습한 TinyCNN을 ONNX로 내보낸 뒤, Inference 모드에서 `Use TinyCNN`을 활성화해 테스트하세요."
            )

    else:
        st.subheader("🔎 Edge-Vision Inference")

        col1, col2, col3 = st.columns(3)
        src = col1.text_input(
            "Source (cam index or path or URL)", value="0"
        )
        conf_thres = col2.slider(
            "Conf Thr (YOLO)",
            0.05,
            0.95,
            st.session_state.edge_params["conf_thres"],
            0.05,
        )
        st.session_state.edge_params["conf_thres"] = conf_thres
        iou_thres = col3.slider("IOU Thr (YOLO)", 0.1, 0.9, 0.45, 0.05)

        uploaded = st.file_uploader(
            "Image upload (TinyCNN demo)", type=["jpg", "jpeg", "png"]
        )
        run = st.checkbox("Run Camera/Stream", value=False)

        # Action buttons (need opened cap)
        if run:
            cap = open_capture(src)
            if not cap:
                st.error("Cannot open source. Check camera index/path/URL.")
            else:
                if do_capture_calib:
                    st.info("Capturing calibration frames...")
                    cnt = capture_calibration_frames(
                        cap, calib_dir, n=50, step=5
                    )
                    st.success(f"Saved {cnt} frames to {calib_dir}")
                    cap.release()
                    cap = open_capture(src)

                if do_quantize:
                    src_path = tiny_onnx_path if use_tiny else model_path
                    okq, msg = dynamic_quantize_onnx(src_path, quant_out)
                    if okq:
                        st.success(f"Quantized saved: {quant_out}")
                    else:
                        st.error(f"Quantization failed: {msg}")
                cap.release()

        # Choose model to load
        chosen_path = tiny_onnx_path if use_tiny else model_path
        if os.path.exists(quant_out):
            # quantized가 있으면 use_quantized 체크 대신 자동 사용해도 됨
            chosen_path = quant_out

        engine = None
        engine_type = None

        if use_tiny:
            try:
                if os.path.exists(chosen_path):
                    engine = OnnxClassifier(chosen_path)
                    engine_type = "cls"
                    st.success(
                        f"Loaded TinyCNN ONNX: {os.path.basename(chosen_path)}"
                    )
                else:
                    st.warning(
                        "TinyCNN ONNX not found. Export it in Train tab."
                    )
            except Exception as e:
                st.error(f"Load failed: {e}")
        else:
            if YOLO_AVAILABLE and os.path.exists(chosen_path):
                try:
                    engine = UserYolo(chosen_path)
                    engine_type = "yolo"
                    st.success(
                        f"Loaded YOLO ONNX: {os.path.basename(chosen_path)}"
                    )
                except Exception as e:
                    st.error(f"YOLO load failed: {e}")
            else:
                st.info(
                    "YOLO wrapper not found or model path missing. Using TinyCNN is recommended for demo."
                )

        # Display placeholders
        ph_img = st.empty()
        ph_metrics = st.empty()

        # Governor setup
        deadline = 1.0 / max(1, st.session_state.edge_params["target_fps"])
        T = StageTimer()

        # If uploaded image exists and TinyCNN selected, run one-shot classification
        if uploaded and engine is not None and engine_type == "cls":
            file_bytes = np.frombuffer(uploaded.read(), np.uint8)
            bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            bgr = undistort_if_enabled(
                bgr,
                st.session_state.edge_params["enable_undistort"],
                calib_file,
            )

            T.mark("pre")
            gray = to_gray(bgr)
            g28 = resize_to(gray, (28, 28)).astype(np.float32) / 255.0
            x = g28[None, None, :, :]
            pre_t = T.elapsed("pre")

            T.mark("infer")
            logits = engine.infer(x)
            infer_t = T.elapsed("infer")

            T.mark("post")
            probs = np.exp(logits - logits.max())
            probs = probs / probs.sum(axis=1, keepdims=True)
            post_t = T.elapsed("post")

            vis = bgr.copy()
            score = float(probs[0, 1])
            cv2.putText(
                vis,
                f"class1 prob: {score:.3f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                vis,
                f"blur:{laplacian_focus_score(to_gray(bgr)):.1f}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

            ph_img.image(
                cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
                caption="TinyCNN Classification (uploaded image)",
            )
            if show_perf:
                rss = (
                    psutil.Process().memory_info().rss
                    / (1024 * 1024)
                )
                cpu = psutil.cpu_percent()
                ph_metrics.markdown(
                    f"**pre** {pre_t*1000:.1f}ms | **infer** {infer_t*1000:.1f}ms | **post** {post_t*1000:.1f}ms  \\ "
                    f"**RSS** {rss:.1f} MB | **CPU** {cpu:.0f}%"
                )

        # Live loop (camera/file/URL)
        if run and engine is not None:
            cap = open_capture(src)
            if not cap:
                st.error("Cannot open source.")
            else:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        st.warning("End of stream or read error.")
                        break

                    T.mark("all")
                    T.mark("pre")
                    frame = undistort_if_enabled(
                        frame,
                        st.session_state.edge_params["enable_undistort"],
                        calib_file,
                    )
                    gray = to_gray(frame)
                    blur_score = laplacian_focus_score(gray)
                    pre_t = T.elapsed("pre")

                    dets = []
                    infer_t = 0.0
                    if engine_type == "yolo":
                        T.mark("infer")
                        try:
                            dets = engine.infer(
                                frame,
                                conf_thres=conf_thres,
                                iou_thres=iou_thres,
                            )
                        except Exception as e:
                            st.error(f"YOLO infer error: {e}")
                            dets = []
                        infer_t = T.elapsed("infer")
                    elif engine_type == "cls":
                        T.mark("infer")
                        h, w = gray.shape[:2]
                        s = min(h, w)
                        y0 = (h - s) // 2
                        x0 = (w - s) // 2
                        crop = gray[y0 : y0 + s, x0 : x0 + s]
                        g28 = (
                            resize_to(crop, (28, 28))
                            .astype(np.float32)
                            / 255.0
                        )
                        x = g28[None, None, :, :].astype(np.float32)
                        logits = engine.infer(x)
                        infer_t = T.elapsed("infer")

                    T.mark("post")
                    vis = frame.copy()
                    if engine_type == "yolo" and dets:
                        draw_boxes(
                            vis,
                            dets,
                            class_names=None,
                            conf_th=conf_thres,
                        )
                    elif engine_type == "cls":
                        probs = np.exp(logits - logits.max())
                        probs = probs / probs.sum(axis=1, keepdims=True)
                        p1 = float(probs[0, 1])
                        cv2.putText(
                            vis,
                            f"class1 prob: {p1:.3f}",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (0, 255, 0),
                            2,
                        )
                    post_t = T.elapsed("post")

                    spent = time.perf_counter() - T.t.get(
                        "all", time.perf_counter()
                    )
                    if spent < deadline:
                        time.sleep(deadline - spent)

                    ph_img.image(
                        cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
                        caption="Live",
                    )
                    if show_perf:
                        rss = (
                            psutil.Process().memory_info().rss
                            / (1024 * 1024)
                        )
                        cpu = psutil.cpu_percent()
                        fps = 1.0 / max(spent, 1e-6)
                        st.session_state.edge_metrics = {
                            "fps": fps,
                            "pre_ms": pre_t * 1000,
                            "infer_ms": infer_t * 1000,
                            "post_ms": post_t * 1000,
                            "blur_score": blur_score,
                            "rss_mb": rss,
                            "cpu_percent": cpu,
                        }
                        ph_metrics.markdown(
                            f"**FPS** {fps:.1f} | **pre** {pre_t*1000:.1f}ms | **infer** {infer_t*1000:.1f}ms | **post** {post_t*1000:.1f}ms  \\ "
                            f"**RSS** {rss:.1f} MB | **CPU** {cpu:.0f}% | **blur** {blur_score:.1f}"
                        )

                    # Streamlit에서는 체크박스 값이 바뀌면 전체 rerun이 걸리므로,
                    # 여기서는 단순히 stream 끝날 때까지 루프 돌게 둠.
                    # 카메라 끄려면 체크박스 해제 후 rerun.
                    if not run:
                        break

                cap.release()

        st.caption(
            "© Edge-Vision Demo | TinyCNN training + ONNX + Quantization + Calibration/Undistort + Perf governor"
        )


# -----------------------------
# 오른쪽: 멀티 에이전트 챗봇
# -----------------------------
with right_col:
    st.subheader("🤖 멀티 에이전트 챗봇")

    # 이전 대화 기록 표시
    for msg in st.session_state.messages:
        if not msg.content:
            continue
        if isinstance(msg, SystemMessage):
            continue
        elif isinstance(msg, AIMessage):
            st.chat_message("assistant").write(msg.content)
        elif isinstance(msg, HumanMessage):
            st.chat_message("user").write(msg.content)
        elif isinstance(msg, ToolMessage):
            with st.expander("도구 실행 결과"):
                st.text(msg.content)

    # 채팅 입력
    prompt = st.chat_input("메시지를 입력하세요...")
    if prompt:
        agent_type = st.session_state.agent_system.detect_agent_type(
            prompt
        )

        with st.chat_message("user"):
            st.write(prompt)
            st.caption(f"{agent_type} Agent 활성화")

        st.session_state.messages.append(HumanMessage(prompt))

        system_prompt = st.session_state.agent_system.get_system_prompt(
            agent_type
        )
        # 첫 메시지를 시스템 프롬프트로 유지
        st.session_state.messages[0] = SystemMessage(system_prompt)

        response = st.session_state.agent_system.process_response(
            st.session_state.messages
        )
        with st.chat_message("assistant"):
            result = st.write_stream(response)

        # 유튜브 검색 결과가 있다면 표시
        if (
            "youtube_videos" in st.session_state
            and st.session_state.youtube_videos
        ):
            with st.chat_message("assistant"):
                st.markdown("### 검색된 영상")
                for video in st.session_state.youtube_videos:
                    with st.expander(
                        f"{video['title']}", expanded=True
                    ):
                        st.video(video["url"])
                        st.caption(f"채널: {video['channel']}")
                        st.caption(f"길이: {video['duration']}")
                        st.caption(f"조회수: {video['views']}")
                        st.caption(
                            f"[YouTube에서 보기]({video['url']})"
                        )

            st.session_state.youtube_videos = []

        st.session_state.messages.append(AIMessage(result))
