# MCP Shopper — 电商导购 RAG + MCP 智能推荐系统

> 一个可插拔、可观测的模块化 RAG（检索增强生成）服务框架，通过 MCP（Model Context Protocol）协议对外暴露工具接口，面向**电商导购与商品推荐**场景，支持 Copilot / Claude 等 AI 助手直接调用。

---

## 📖 目录

- [项目概述](#-项目概述)
- [核心能力](#-核心能力)
- [技术亮点](#-技术亮点)
- [快速开始](#-快速开始)
- [项目结构](#-项目结构)
- [MCP Tools 一览](#-mcp-tools-一览)
- [Dashboard 管理平台](#-dashboard-管理平台)
- [配置说明](#-配置说明)
- [测试](#-测试)
- [常见问题](#-常见问题)
- [扩展方向](#-扩展方向)

---

## 🏗️ 项目概述

本项目将 RAG 核心环节——**混合检索（Hybrid Search + Rerank）**、**多模态视觉处理（Image Captioning）**、**RAG 评估（Ragas + Custom）**、**生成（LLM Response）**——与 **MCP（Model Context Protocol）** 协议相结合，构建面向电商场景的智能商品推荐与导购系统。

在通用 RAG 框架基础上，项目新增了 **5 个电商专属 MCP Tools**，支持商品语义搜索、多商品对比、个性化推荐、导购问答和商品详情查询，可直接通过 GitHub Copilot、Claude Desktop 等 MCP Client 调用。

---

## 🎯 核心能力

| 模块 | 能力 | 说明 |
|------|------|------|
| **Ingestion Pipeline** | PDF/CSV → Chunk → Transform → Embedding → Upsert | 全链路数据摄取，支持多模态图片描述（Image Captioning）与电商元数据提取 |
| **Hybrid Search** | Dense (向量) + Sparse (BM25) + RRF Fusion + Rerank | 粗排召回 + 精排重排的两段式检索架构 |
| **MCP Server** | 标准 MCP 协议暴露 8 个 Tools | 通用检索 + 电商导购（搜索/对比/推荐/问答/详情） |
| **Dashboard** | Streamlit 六页面管理平台 | 系统总览 / 数据浏览 / Ingestion 管理 / 摄取追踪 / 查询追踪 / 评估面板 |
| **Evaluation** | Ragas + Custom 评估体系 | 支持 golden test set 回归测试 |
| **Observability** | 全链路白盒化追踪 | Ingestion 与 Query 两条链路的每一个中间状态透明可见 |

---

## ✨ 技术亮点

**🔌 全链路可插拔架构**：LLM / Embedding / Reranker / Splitter / VectorStore / Evaluator 每一个核心环节均定义了抽象接口，支持"乐高积木式"替换，通过配置文件一键切换后端，零代码修改。

**🔍 混合检索 + 重排**：BM25 稀疏检索解决专有名词精确匹配 + Dense Embedding 解决同义词语义匹配，RRF 融合后可选 Cross-Encoder / LLM Rerank 精排，平衡查全率与查准率。

**🛍️ 电商垂直能力**：MetadataEnricher 自动检测商品内容并提取 price/brand/category 等电商字段，QueryProcessor 支持电商意图识别与自然语言到 Metadata Filter 的转换。

**🖼️ 多模态图像处理**：采用 Image-to-Text 策略，利用 Vision LLM 自动生成图片描述并缝合进 Chunk，复用纯文本 RAG 链路即可实现"搜文字出图"。

**📡 MCP 生态集成**：遵循 Model Context Protocol 标准，可直接对接 GitHub Copilot、Claude Desktop 等 MCP Client，零前端开发，一次开发处处可用。

**📊 可视化管理 + 自动化评估**：Streamlit Dashboard 提供完整的数据管理与链路追踪能力，集成 Ragas 等评估框架，建立基于数据的迭代反馈回路。

**🧪 三层测试体系**：Unit / Integration / E2E 分层测试，覆盖独立模块逻辑、模块间交互、完整链路（MCP Client / Dashboard）。

> 📖 详细架构设计、模块说明和任务排期请参阅 [DEV_SPEC.md](DEV_SPEC.md)

---

## 🚀 快速开始

### 1. 克隆项目

```bash
git clone <repo-url>
cd MCP-Shopper
```

### 2. 创建虚拟环境并安装依赖

```bash
python -m venv .venv

# Windows
.\.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate

pip install -e ".[dev]"
```

### 3. 配置 API Key

复制配置模板并编辑：

```bash
cp config/settings.yaml config/settings.local.yaml
```

在 `config/settings.yaml` 中配置你的 LLM / Embedding Provider 信息：

```yaml
llm:
  provider: azure  # azure | openai | ollama | deepseek
  model: gpt-4o
  api_key: "your-api-key"
  # ...

embedding:
  provider: openai
  model: text-embedding-3-small
  api_key: "your-api-key"
```

### 4. 摄取商品数据

```bash
# 摄取示例文档
python scripts/ingest.py --path data/documents/ --collection default

# 摄取商品 CSV
python scripts/ingest.py --path your_products.csv --collection products
```

### 5. 启动 Dashboard

```bash
python scripts/start_dashboard.py
```

访问 `http://localhost:8501` 查看管理平台。

### 6. 集成到 MCP Client

本项目通过 Stdio Transport 对外提供 MCP 服务。以 VS Code Copilot 为例，在 `.vscode/mcp.json` 中添加：

```json
{
  "servers": {
    "mcp-shopper": {
      "type": "stdio",
      "command": "python",
      "args": ["main.py"],
      "cwd": "<项目根目录绝对路径>"
    }
  }
}
```

配置完成后，Copilot / Claude Desktop 即可通过 MCP 协议调用项目暴露的所有 Tools。

---

## 📁 项目结构

```
├── config/                  # 配置文件
│   ├── settings.yaml        # 主配置（LLM/Embedding/VectorStore 等）
│   └── prompts/             # Prompt 模板
├── src/
│   ├── mcp_server/          # MCP Server 层（Stdio Transport + Tools）
│   ├── core/                # 核心业务逻辑（查询引擎/响应构建/追踪）
│   ├── ingestion/           # 数据摄取流水线（Loader → Splitter → Transform → Embed → Upsert）
│   ├── libs/                # 可插拔抽象层（LLM/Embedding/Splitter/VectorStore/Reranker/Evaluator）
│   └── observability/       # 可观测性（日志/Dashboard/评估）
├── data/                    # 数据目录（向量库/BM25索引/图片存储）
├── tests/                   # 三层测试（unit/integration/e2e）
├── scripts/                 # CLI 入口脚本（ingest/query/evaluate/dashboard）
├── main.py                  # MCP Server 启动入口
└── DEV_SPEC.md              # 开发规格文档
```

---

## 🛒 MCP Tools 一览

### 通用工具

| Tool | 说明 |
|------|------|
| `query_knowledge_hub` | 主检索入口，执行混合检索 + Rerank，返回带引用的结构化结果 |
| `list_collections` | 列举知识库中可用的文档集合 |
| `get_document_summary` | 获取指定文档的摘要与元信息 |

### 电商专属工具

| Tool | 说明 |
|------|------|
| `search_products` | 商品语义搜索 + 结构化筛选（价格/品牌/类目），返回商品卡片列表 |
| `compare_products` | 多商品横向对比，生成结构化对比表和 LLM 购买建议 |
| `get_recommendations` | 基于用户画像（预算/场景/品牌偏好）的个性化推荐 |
| `get_product_detail` | 根据商品 ID 或名称查询完整详情（规格/价格/评价） |
| `ask_shopping_guide` | 开放式导购问答，RAG + LLM 生成专业购买建议 |

---

## 📊 Dashboard 管理平台

基于 Streamlit 的六页面管理平台：

1. **系统总览**：展示当前可插拔组件配置与数据资产统计
2. **数据浏览器**：查看已索引的文档/Chunk/图片详情
3. **Ingestion 管理**：通过界面触发数据摄取、删除文档
4. **Ingestion 追踪**：摄取历史、各阶段耗时瀑布图
5. **Query 追踪**：查询历史、Dense/Sparse 对比、Rerank 前后变化
6. **评估面板**：运行评估任务、查看 Hit Rate/MRR/Faithfulness 等指标

---

## ⚙️ 配置说明

所有组件通过 `config/settings.yaml` 统一配置，支持零代码切换：

| 组件 | 当前默认 | 可切换选项 |
|------|---------|----------|
| LLM | Azure OpenAI | OpenAI / Ollama / DeepSeek |
| Embedding | OpenAI text-embedding-3 | Azure / Ollama |
| Vision LLM | Azure OpenAI (GPT-4o) | OpenAI Vision |
| VectorStore | ChromaDB | Qdrant / Pinecone（需扩展） |
| Reranker | LLM Rerank | Cross-Encoder / None |
| Evaluator | Ragas | Custom / DeepEval（需扩展） |

切换方式：修改 `settings.yaml` 中对应的 `provider` 字段，重启服务即可。

---

## 🧪 测试

```bash
# 运行全部测试
pytest -q

# 仅单元测试
pytest tests/unit/ -q

# 仅集成测试
pytest tests/integration/ -q

# 端到端测试
pytest tests/e2e/ -q
```

---

## ❓ 常见问题

### 如何切换 LLM Provider？

项目使用工厂模式，新增一个 Provider 只需：① 新增 Provider 类 ② 在工厂注册 ③ 更新 `settings.yaml`。已内置 Azure OpenAI / OpenAI / Ollama / DeepSeek 四种实现。

### 如何摄取 PDF 以外的文档格式？

Loader 层采用可插拔抽象设计（`BaseLoader`），目前实现了 PDF Loader。需要支持其他格式时，实现 `BaseLoader` 接口并注册即可。

### 如何集成到其他 MCP Client？

本项目是标准的 MCP Server（Stdio Transport），可集成到任何支持 MCP 协议的工具。核心是在对应工具的配置中添加 server 启动命令，具体格式参考各工具文档。

### 评估模块与 Cross-Encoder Reranker

这两个模块的框架代码已搭好但尚未完整测试。Custom Evaluator 需要定义评估方法和测试数据集；Cross-Encoder Reranker 需要下载本地重排模型。

---

## 🔮 扩展方向

- **Agent 客户端**：基于 MCP Tools 构建 Agent 端，实现多步推理与 Tool Calling
- **更多数据源**：扩展 Word / HTML / API 等 Loader
- **Graph RAG**：引入知识图谱增强检索
- **云端部署**：Docker 容器化 + API Gateway + 鉴权
- **多语言支持**：扩展 Embedding 和检索策略以支持多语言场景

---

## 📄 License

MIT
