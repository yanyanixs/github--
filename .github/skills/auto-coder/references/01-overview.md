## 1. 项目概述
本项目基于多阶段检索增强生成（RAG, Retrieval-Augmented Generation）与模型上下文协议（MCP, Model Context Protocol）设计，面向**电商导购与商品推荐**场景，目标是搭建一个可扩展、高可观测、易迭代的智能商品检索与推荐框架。

### 设计理念 (Design Philosophy)

#### 1️⃣ 开箱即用与深度扩展并重 (Plug-and-Play & Extensible)
- **开箱即用**：提供 MCP 标准接口，可直接对接 Copilot/Claude 等 AI 助手，克隆后即可运行。
- **深度扩展**：完全模块化的内部结构，开发者可自由替换组件、定制算法。
- **扩展指引**：文档中明确指出各模块的扩展方向与建议，便于二次开发。

#### 2️⃣ 电商垂直落地 (E-commerce Vertical Landing)
在通用 RAG 框架基础上，新增 5 个电商专属 MCP Tools，支持：
- 商品语义搜索与结构化筛选（价格/品牌/类目）
- 多商品横向对比与购买建议
- 基于用户画像的个性化推荐
- 开放式导购问答（RAG 驱动）
- 商品详情精确查询

#### 3️⃣ 全链路可观测 (Full-chain Observability)
- 覆盖 Ingestion 与 Query 双链路的追踪记录
- Streamlit 六页面可视化管理平台
- Ragas + Custom 评估体系，支持量化迭代

---
