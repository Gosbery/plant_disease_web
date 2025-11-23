# 植物病害识别 Web 服务（PyTorch + ONNX + Flask + Docker）

本项目实现了一个 **端到端的植物病害识别系统**：

- 使用 PyTorch 训练 EfficientNet-B0 模型，对叶片图片进行病害分类；
- 将训练好的模型导出为 ONNX 格式，并用 ONNX Runtime 做高性能推理；
- 使用 Flask 提供 RESTful 接口，支持通过 HTTP 上传图片并返回预测结果；
- 使用 Docker 对整个服务进行打包，做到“一条命令即可在任何机器上运行”。

适合作为：  
- 求职时展示的实际工程项目  
- AI 应用落地 / 模型部署的参考案例

---

## 一、项目功能概述

-  **植物病害图像分类**
  - 模型：EfficientNet-B0（基于 `torchvision`）
  - 类别数：23 类（多种病害 + 健康叶片）
  - 训练时将 `class_to_idx`、`num_classes` 等元数据一并保存，方便部署阶段使用

-  **ONNX 推理加速**
  - 将 PyTorch `.pth` 权重导出为 `.onnx` 模型
  - 使用 ONNX Runtime 在 CPU 环境下进行高效推理

-  **Web API 服务**
  - `GET /health`：健康检查
  - `POST /predict`：上传单张图片，返回预测类别及 Top-K 结果（JSON）

-  **Docker 容器化**
  - 基于 `python:3.10-slim`
  - 镜像中包含：
    - ONNX 模型文件
    - 推理逻辑
    - Flask Web 服务
  - 使用一条命令即可在任意支持 Docker 的环境中运行

---

## 二、技术栈说明

- 深度学习与训练：**PyTorch**, torchvision  
- 模型导出与推理：**ONNX**, ONNX Runtime  
- Web 服务：**Flask**  
- 容器化部署：**Docker**  
- 语言环境：Python 3.10

---

## 三、项目目录结构

```text
plant_disease/
├─ models/
│   ├─ efficientnet_b0_complete.pth   # 训练好的 PyTorch 模型
│   └─ efficientnet_b0.onnx           # 导出的 ONNX 模型
├─ src/
│   ├─ app.py                         # Flask Web 服务入口（提供 /health 和 /predict 接口）
│   ├─ export_to_onnx.py              # 将 .pth 导出为 .onnx 的脚本
│   └─ test_onnx_inference.py         # 本地测试 ONNX 推理的脚本
├─ demo/
│   └─ test_1.JPG                     # 示例图片（用于测试接口）
├─ requirements.txt                   # Python 依赖列表
├─ Dockerfile                         # Docker 镜像构建配置
└─ .dockerignore                      # Docker 构建时忽略的文件/目录

