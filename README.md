# 知序 · Zhixu RAG

> 把资料放上书架，提问时回到原文。

知序是一个可以自己部署、自己配置 API Key 的本地知识库。把讲义、论文和文档放进书架后，可以在自己的资料范围内提问；回答会标出原文出处，也可以生成思维导图、沿着引导问题继续追问。

知序是本地优先的中文 RAG 知识库：没有订阅、没有平台账号，也不依赖作者的服务器。打开即可使用，资料、对话和索引默认保存在你自己的电脑或服务器上；生成回答时，只把检索到的相关片段发送给你配置的模型服务。

## 界面预览

### 向书架提问

![知序提问页](docs/images/ask.png)

### 我的资料库

![知序资料库](docs/images/library.png)

### 配置自己的 API

![知序模型设置页](docs/images/settings.png)

## 系统功能介绍

- 导入 PDF、DOCX、TXT、Markdown、CSV、JSON、HTML，或直接粘贴文本
- 本地中文 Embedding：`bge-small-zh-v1.5` INT8 ONNX，CPU 即可运行
- BM25 关键词检索 + 向量语义检索的混合召回
- 带原文出处的流式问答，点击引用可回到对应片段
- 每次问答后生成 3 个引导追问
- 为每份资料生成思维导图，节点可标记“已懂 / 不懂”、查看原文或继续提问
- 普通资料列表式书架，可搜索、选择检索范围、预览和删除资料
- 本地单用户，打开直接进入应用，无需注册登录
- 自己配置 OpenAI 兼容 API，不绑定某一家模型厂商

### 工作方式

1. **导入**：把 PDF、DOCX、Markdown 等资料放进书架，系统在本机解析、切分并建立索引。
2. **检索**：提问时先用 BM25 与本地向量模型做混合召回，再由你配置的大模型理解问题、扩展子查询并对证据重排。
3. **回答**：模型只依据召回的原文片段流式作答，关键结论带出处；点击引用即可回到原文核对。
4. **继续学**：每次回答后给出深入原理、对比辨析、例题应用三个引导追问；也可以为单份资料生成带原文摘录的思维导图。
5. **查原文**：不配置模型也能用，适合先定位定义、公式和段落出处。

### 设计取向

- **本地优先**：资料、索引、对话和配置都在自己的机器上，不做订阅和额度限制。
- **出处优先**：回答不是凭空生成，证据不足时应明确说明，而不是编造。
- **模型自选**：DeepSeek、OpenAI、Ollama 或其他 OpenAI 兼容接口都可以，Key 由使用者自己保管。
- **编辑排版**：黑白灰加深红强调、细线与编号、衬线标题，像一本能提问的资料册，而不是通用 AI 卡片墙。

## 快速开始

### 方式一：Docker（推荐）

需要先安装 Docker Desktop，或 Docker Engine + Docker Compose。

```bash
git clone https://github.com/dorianxiaohao0326/zhixu-rag.git
cd zhixu-rag
docker compose up --build
```

首次构建会安装依赖并下载约 24 MB 的本地 Embedding 模型。看到服务启动后，打开：

<http://localhost:8000>

首次使用进入“设置”页，填写你自己的 OpenAI 兼容 API Key、API 地址和模型名，保存并测试连接。

后台运行：

```bash
docker compose up -d --build
docker compose logs -f
```

停止服务：

```bash
docker compose down
```

`docker compose down` 不会删除数据卷。只有执行 `docker compose down -v` 才会删除资料和对话，请谨慎使用。

### 方式二：无 Docker

需要 Python 3.11 或更高版本。

macOS / Linux：

```bash
git clone https://github.com/dorianxiaohao0326/zhixu-rag.git
cd zhixu-rag
./start.sh
```

Windows：双击 `start.bat`，或在终端运行：

```bat
start.bat
```

启动脚本会自动完成这些事：

1. 创建 `.venv` 虚拟环境
2. 安装 `backend/requirements.txt` 中的依赖
3. 下载 `bge-small-zh-v1.5` INT8 ONNX 模型到 `models/bge-small-zh-v1.5`
4. 在 <http://localhost:8000> 启动服务

之后再次运行同一脚本即可；已有依赖和模型会复用。按 `Ctrl+C` 停止。

如果 8000 端口被占用，可以换一个端口：

```bash
PORT=8010 ./start.sh
```

Windows：

```bat
set PORT=8010
start.bat
```

## 配置自己的 API

知序使用 OpenAI 兼容的 Chat Completions 接口。进入网页设置页后，填写：

- **API Key**：你自己的密钥
- **Base URL**：服务商的 OpenAI 兼容地址
- **模型**：服务商提供的模型 ID

常见示例：

| 服务 | Base URL | 模型示例 | API Key |
| --- | --- | --- | --- |
| DeepSeek | `https://api.deepseek.com` | `deepseek-chat` | DeepSeek 开放平台创建的 Key |
| OpenAI | `https://api.openai.com/v1` | 填写你的账号可用模型 ID | OpenAI API Key |
| Ollama（本机直接运行） | `http://127.0.0.1:11434/v1` | 例如 `qwen2.5:7b` | 可填任意非空字符串，如 `ollama` |
| 其他兼容服务 | 服务商文档给出的地址 | 服务商文档给出的模型 ID | 对应服务商的 Key |

注意 Base URL 的写法以服务商文档为准：有的需要带 `/v1`，有的不需要。不要把完整接口路径 `/chat/completions` 再拼到 Base URL 后面，除非设置页明确要求。

### Docker 中使用本机 Ollama

容器里的 `127.0.0.1` 指容器自身，不是宿主机。Docker 方式连接宿主机 Ollama 时，Base URL 使用：

```text
http://host.docker.internal:11434/v1
```

仓库的 `docker-compose.yml` 已为 Linux 添加 `host-gateway` 映射。若仍连不上，请确认 Ollama 正在运行、模型已下载，并检查宿主机防火墙是否允许容器访问 11434 端口。

### 用环境变量预置 API（可选）

也可以不用网页设置页，改用环境变量预置。参考 [.env.example](.env.example)：

```bash
LLM_API_KEY=replace-with-your-own-key
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
```

不要把真实 Key 写进代码、README 或提交到 Git。已经泄露的 Key 应立即到服务商后台轮换。

没有配置模型 API 时，仍可导入资料、建立索引并使用“查原文”检索；生成式问答、引导追问和思维导图需要可用的模型服务。

## 数据保存在哪里

### Docker

数据保存在 Docker 数据卷 `zhixu-data`，容器内路径为 `/app/data`，包括：

- SQLite 数据库 `rag.db`
- 上传的原始文件 `uploads/`
- 模型配置 `model-config.json`（包含 API Key，请妥善保管）

备份时请同时备份整个数据卷；其中 `model-config.json` 含 API Key，不要公开分享。

### 无 Docker

数据保存在项目根目录的 `data/`：

```text
data/
├── rag.db
├── uploads/
└── model-config.json
```

模型保存在：

```text
models/bge-small-zh-v1.5/
├── model_quantized.onnx
├── tokenizer.json
├── config.json
└── tokenizer_config.json
```

`data/`、`models/`、`.venv/` 和 `.env` 已加入 `.gitignore`，不会被提交到 Git。

## 隐私说明

- 资料解析、切分、Embedding 和检索都在本地完成。
- 使用云端模型时，知序会把你的问题、必要的对话上下文和检索到的相关原文片段发送给所配置的模型服务商；不会把整个书架无差别上传。
- 使用本机 Ollama 等本地模型时，问答也可以完全留在本机。
- API Key 保存在本机 `data/model-config.json`（文件权限 0600），接口只返回掩码、不会回填明文；运行知序的机器本身仍需妥善保管。
- 默认只监听本机地址。不要在没有 HTTPS、强密码和访问控制的情况下，把服务直接暴露到公网。

## 常见问题

### 打开页面后提示模型不可用

先确认设置页已经填写 API Key、Base URL 和模型名，并点击测试连接。常见原因是 Base URL 多写或少写 `/v1`、模型 ID 不存在、账号余额不足，或服务商暂时限流。

### 模型下载失败

重新运行启动脚本即可，已下载完成的文件会跳过。也可以单独下载：

```bash
python scripts/download_model.py
```

如果访问 Hugging Face 较慢，可以设置镜像：

```bash
HF_ENDPOINT=https://hf-mirror.com python scripts/download_model.py
```

模型来自 Hugging Face 的 `Xenova/bge-small-zh-v1.5`，脚本只下载 INT8 ONNX 推理需要的 4 个文件，并校验文件大小。模型文件不提交到 Git。

### 8000 端口被占用

无 Docker 时使用 `PORT=8010 ./start.sh`。Docker 时修改 `docker-compose.yml` 中冒号左侧的端口，例如 `"127.0.0.1:8010:8000"`，然后访问 <http://localhost:8010>。

### 导入文件失败

单文件上限为 64 MB。扫描版 PDF 如果没有可提取文字，需要先做 OCR；加密 PDF、损坏文件和不支持的格式也无法导入。

### 换电脑或备份

无 Docker：停止服务后复制整个 `data/` 目录。Docker：备份 `zhixu-data` 数据卷。模型不用备份，新机器首次启动会重新下载。

### 更新代码后数据会丢吗

正常拉取代码并重新构建不会删除数据。Docker 不要执行 `docker compose down -v`；无 Docker 不要删除 `data/`。

## 项目结构

```text
zhixu-rag/
├── index.html              # 页面结构
├── styles.css              # 全站样式
├── app.js                  # 前端交互（原生 JavaScript，无框架）
├── backend/
│   ├── app/main.py         # FastAPI 后端、检索、问答与导图
│   ├── requirements.txt    # Python 依赖
│   └── tests/              # 后端测试
├── scripts/
│   └── download_model.py   # 下载本地 Embedding 模型
├── Dockerfile
├── docker-compose.yml
├── start.sh                # macOS / Linux 启动
├── start.bat               # Windows 启动
├── .env.example            # 环境变量示例
├── docs/images/            # README 预览图
├── data/                   # 运行时生成，不提交 Git
└── models/                 # 运行时下载，不提交 Git
```

## 技术栈

- 前端：原生 HTML / CSS / JavaScript
- 后端：Python、FastAPI、Uvicorn
- 数据库：SQLite
- Embedding：`bge-small-zh-v1.5` INT8 ONNX，本地 CPU 推理
- 检索：BM25 + 向量余弦相似度
- 生成模型：用户自备的 OpenAI 兼容 API

## 说明

本项目是本地自部署版本，不提供托管服务，也不代管 API Key。模型文件遵循其上游仓库的许可与使用条款；使用云端模型时，还需遵守对应服务商的条款。
