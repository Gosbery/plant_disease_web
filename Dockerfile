FROM python:3.10-slim

# 让 Python 输出不缓冲、避免生成 .pyc
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 工作目录设为 /app
WORKDIR /app

# 先拷贝依赖文件并安装依赖
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# 再拷贝应用代码和模型文件
COPY src ./src
COPY models ./models

# 容器内监听 5000 端口
EXPOSE 5000

# 启动 Flask 应用
CMD ["python", "src/app.py"]
