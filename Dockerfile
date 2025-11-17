FROM python:3.10-slim

WORKDIR /app

# OS deps for OpenCV
RUN apt-get update && apt-get install -y libglib2.0-0 libsm6 libxrender1 libxext6 ffmpeg && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501
CMD [ "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501" ]
