# Enterprise Agent

**Enterprise AI Agent with Custom Runtime, Hybrid RAG, Evaluation, and Observability**

Enterprise Agent 是一个基于 Python 构建的企业知识问答系统，集成 Hybrid RAG、LLM Tool Calling、多轮对话、Agent Evaluation 和 OpenTelemetry Observability。

项目采用模块化架构，**自行实现核心 Agent Runtime**，不依赖 LangChain或者LangGraph 的 Agent Executor，重点探索 AI Agent 在工具调用、执行控制、可靠性和自动化评测方面的工程实践。

## 1. Overview｜项目概述

传统 RAG 系统通常采用固定的 Retrieval → Generation 流程，难以根据用户请求动态选择工具，也缺乏对 Agent 执行过程的系统化评测与追踪。

本项目主要解决以下问题：

- **Knowledge Retrieval**：结合语义检索、关键词检索与重排序，提高企业文档的检索能力。
- **Agent Orchestration**：通过自研 Agent Runtime，实现动态工具调用、多轮对话与状态管理。
- **Reliability**：通过工具参数验证、超时控制、有限重试和执行次数限制，提高 Agent 的运行可靠性。
- **Evaluation**：从工具选择、执行轨迹和回答质量等维度评估 Agent 行为。
- **Observability**：追踪 LLM 调用、工具执行和错误信息，支持故障分析与调试。

## 2. Key Features｜项目亮点

### Custom Agent Runtime

使用 Python 实现基于 LLM Tool Calling 的 Agent Runtime，支持：

- LLM → Tool → Observation → LLM 的迭代执行流程
- 基于 Pydantic 的工具输入与输出验证
- Agent State 管理与执行轨迹记录
- Redis 多轮对话记忆与上下文构建
- 最大执行步数、工具调用次数及重复调用控制
- 工具执行超时与 LLM 有界重试

提供 `search_knowledge_base`、`list_documents` 和 `get_document_metadata` 三个工具，并支持通过 MCP 进行标准化工具集成。

### Hybrid RAG Pipeline

实现完整的企业文档摄取与混合检索流程：

- **Document Ingestion**：PDF 解析、文本分块、Embedding 与 Milvus 索引
- **Dense Retrieval**：BGE-M3 + Milvus
- **Sparse Retrieval**：BM25
- **Hybrid Fusion**：Reciprocal Rank Fusion（RRF）
- **Reranking**：BGE-Reranker-v2-M3
- **Metadata**：保留文档 ID、文件名、页码等来源信息

### Agent Evaluation Framework

自行构建 Agent Evaluation Framework，评估最终回答及中间执行过程。

**Deterministic Evaluation**

- Tool Selection Accuracy
- Argument Validity
- Trajectory Exact Match
- Unnecessary / Duplicate Tool Calls
- Agent Steps、Tool Calls、Latency p50/p95

**LLM-as-a-Judge**

- Correctness
- Groundedness
- Completeness
- Citation Support
- Abstention Correctness

使用 Golden Test Cases 覆盖知识问答、工具选择、多轮对话、不可回答问题等场景，为 Agent 行为分析与回归评测提供基础。

### Observability & Reliability

集成 OpenTelemetry 与 Arize Phoenix，实现 Agent 执行过程的 Trace 追踪。

- 记录 LLM 调用、Token Usage、Retry 和 Latency
- 追踪工具参数、执行结果及错误类型
- 支持分析 LLM Timeout、Tool Timeout 和 Validation Failure
- 使用 Pytest 验证异常处理及关键 Trace Attributes / Events

通过 Evaluation 与 Observability 结合，提高 Agent 行为的可解释性与可调试性。

## 3. Architecture｜系统架构

![Enterprise Agent Architecture](images/BGE-M3 Agent Retrieval Pipeline-2026-10-27-041801.png)


## 4. Tech Stack｜技术栈

| Category | Technology |
|---|---|
| Language & API | Python, FastAPI |
| LLM | DeepSeek (OpenAI-compatible API) |
| Embedding | BGE-M3 |
| Vector Database | Milvus |
| Retrieval | BM25, RRF, BGE-Reranker-v2-M3 |
| Agent Runtime | Custom Python Implementation |
| Memory | Redis |
| Tool Protocol | MCP |
| Validation | Pydantic |
| Evaluation | Pytest, Custom Evaluation Framework, LLM-as-a-Judge |
| Observability | OpenTelemetry, Arize Phoenix |
| Infrastructure | Docker, Docker Compose |

## 5. Quick Start｜快速开始

### Prerequisites

- Python 3.11
- Docker / Docker Compose
- LLM API Key

### Installation

克隆仓库：

```bash
git clone https://github.com/milkiris/enterprise_rag.git
cd enterprise-agent
```

创建 Python 环境并安装依赖：

```bash
conda create -n enterprise-agent python=3.11
conda activate enterprise-agent

pip install -r requirements.txt
```

### Configuration

在项目根目录创建 `.env` 文件，配置 LLM API、Milvus 和 Redis 连接信息。

示例（变量名需与项目配置保持一致）：

```env
DEEPSEEK_API_KEY=your_api_key
MILVUS_URI=http://localhost:19530
```

### Start Infrastructure

启动 Milvus：

```bash
docker compose -f infra/milvus/docker-compose.yml up -d
```

根据项目部署配置启动 Redis 等其他依赖服务。

### Start API

```bash
uvicorn api.main:app --reload
```

启动后访问：

`http://localhost:8000/docs`

### Example Request

```json
{
  "conversation_id": "demo-001",
  "message": "How much annual leave do employees receive?"
}
```

Agent 根据请求决定是否调用知识检索工具，并生成最终回答。

## 6. Evaluation & Testing｜评测与测试

项目包含单元测试、集成测试、端到端测试以及 Agent Evaluation。

**测试覆盖：**

- Tool Schema Validation
- Agent Runtime & Guardrails
- LLM Retry & Tool Timeout
- PDF Ingestion & Milvus Retrieval
- Agent API & End-to-End Workflow
- Observability Attributes & Events

运行测试：

```bash
python -m pytest tests/ -v
```

运行 Agent Evaluation：

```bash
python -m eval.agent_eval
```

### Evaluation Results

以下指标用于衡量 Agent 的行为质量与执行效率。

| Metric | Result |
|---|---|
| Tool Selection Accuracy | 100.0% |
| Argument Validity | 100.0% |
| Trajectory Exact Match | 100.0% |
| Total Unnecessary Tool Calls | 6 |
| Average Judge Correctness | 1.94 / 2 |
| Latency p50 / p95 | 3.0s / 4.7s |

**Evaluation Setup**
- Dataset: 19 Golden Test Cases
- LLM: DeepSeek
- Retrieval: Hybrid RAG + Reranker


## 7. Limitations & Future Work｜局限与未来计划

当前项目主要面向企业知识问答场景，仍存在以下局限：

- **Evaluation Coverage**：评测集规模有限，需要扩展复杂多步骤任务、对抗性输入及异常场景。
- **Security**：尚未实现完整的身份认证、文档级权限控制与多租户隔离。
- **Scalability**：尚未完成高并发压力测试与大规模部署验证。
- **Agent Capabilities**：当前以工具调用驱动的迭代执行为主，尚未支持复杂任务规划与多 Agent 协作。

后续计划重点包括：

- 扩展 Golden Dataset，完善 Regression Benchmark
- 优化 Citation Support 与 Retrieval Failure Analysis
- 增加 API Authentication、Rate Limiting 和资源限制
- 建立 Evaluation 与 Trace 的关联分析
- 开展 Latency、Token Cost 和并发性能测试

---

**Enterprise Agent** 是一个以 Agent Runtime、Retrieval、Evaluation 和 Observability 为核心的工程实践项目，旨在探索如何构建可测试、可观测且具备基础可靠性保障的企业级 AI Agent 系统。