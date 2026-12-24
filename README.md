# OR Modeling Backend

## 简介

面向运筹优化题目的后端服务：把自然语言题目交给阶段 agent，完成 preflight、extract、model、code、run、review、explain 七阶段处理，返回目标值、求解方案、审核结论、用户可读报告以及完整 trace。后端只提供 HTTP API，前端独立部署。

## 流程

```text
preflight → extract → model → code ⇄ run → review → explain
```

- `preflight`：判断题目是否具备建模条件，缺数据或有歧义时拦下并生成追问。
- `extract`：把原文拆成变量、参数、目标、约束，产物是 `Spec`。
- `model`：把 `Spec` 翻译成变量、目标式与约束式，产物是 `Model`。
- `code` / `run`：code agent 写代码并通过 `run_code` 在沙箱中试跑；review 不合格时可带反馈重写。
- `review`：不调用模型的真值审核，检查求解状态、约束代回、目标合理性、变量覆盖等。
- `explain`：把模型和结果写成人能看懂的报告；失败时降级为模板。

审核若判定 `layer=model` 会回到 model 重写，判定 `layer=code` 会回到 code agent 重写。

## 技术栈

Python 3.11 + FastAPI + SQLite，模型阶段基于 function calling 的阶段 agent，求解器优先使用 PuLP/CBC，并按模型类型回退到 OR-Tools、SciPy 或 SCIP。

## 结构

```text
.
├── agent_flow.py          阶段 agent 七阶段编排入口
├── agents/                五个阶段 agent 与共享数据结构/提示词/解析
├── checks/                确定性校验（EX / MD / MV / CD 码）
├── core/                  跨层共享词表、标签与表格预处理
├── judge/                 真值审核与约束求值
├── prompts/               提示词 JSON 与 few-shot
├── runtime/               LLM 网关、沙箱、求解器、JSON 解析与配置开关
├── web/                   FastAPI 任务 API
└── requirements.txt       固定依赖
```

## 安装

环境要求：Python 3.11，Windows PowerShell 或兼容环境。

```powershell
# 在仓库根目录创建虚拟环境
python -m venv .venv

# 安装依赖
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

在仓库根目录创建 `.env`，至少配置模型密钥和初始管理员：

```text
DEEPSEEK_API_KEY=sk-xxxx
WEB_ADMIN_USERNAME=admin
WEB_ADMIN_PASSWORD=请换成至少8位的密码
```

默认使用 DeepSeek。如果使用 RAG，还需要配置阿里云 embedding 密钥；如果切换 provider，按下面的表填写对应密钥：

```text
# RAG embedding（默认 text-embedding-v4）
# DASHSCOPE_API_KEY=sk-xxxx

# 切换模型厂商示例
# LLM_PROVIDER=openai
# OPENAI_API_KEY=sk-xxxx

# 或切换 Qwen；它同时复用 DASHSCOPE_API_KEY
# LLM_PROVIDER=qwen
# DASHSCOPE_API_KEY=sk-xxxx
```

其他变量见下方「配置」。首次启动时按 `WEB_ADMIN_USERNAME` / `WEB_ADMIN_PASSWORD` 创建管理员，已有管理员不会被覆盖。

## 配置

### 模型 Provider

| 变量 | 说明 | 默认 |
|---|---|---|
| `LLM_PROVIDER` | 模型厂商：`deepseek` / `openai` / `qwen` / `local` | `deepseek` |
| `LLM_FALLBACK_PROVIDER` | 主厂商失败后的回退厂商 | 空 |
| `DEEPSEEK_API_KEY` | DeepSeek 密钥；`LLM_PROVIDER=deepseek` 时使用 | 空 |
| `OPENAI_API_KEY` | OpenAI 密钥；`LLM_PROVIDER=openai` 时使用 | 空 |
| `DASHSCOPE_API_KEY` | 阿里云百炼密钥；Qwen LLM 和 RAG embedding 使用 | 空 |
| `LOCAL_API_KEY` | 本地 OpenAI 兼容端点密钥 | 空 |
| `LLM_BASE_URL` | 自定义模型服务地址 | 空 |
| `LLM_API_KEY` | 直连网关时的 API 密钥 | 空 |
| `LLM_MODEL_STRONG` | 覆盖 strong 模型名 | 厂商默认 |
| `LLM_MODEL_CHEAP` | 覆盖 cheap 模型名 | 厂商默认 |
| `LLM_THINKING` | 开启模型思考模式 | `0` |

各 provider 的默认 strong / cheap 模型：

| provider | 密钥变量 | strong | cheap |
|---|---|---|---|
| `deepseek` | `DEEPSEEK_API_KEY` | `deepseek-v4-pro` | `deepseek-flash` |
| `openai` | `OPENAI_API_KEY` | `gpt-4o` | `gpt-4o-mini` |
| `qwen` | `DASHSCOPE_API_KEY` | `qwen-max` | `qwen-turbo` |
| `local` | `LOCAL_API_KEY`（可选） | `qwen2.5-7b-instruct` | `qwen2.5-7b-instruct` |

> RAG 的 embedding 固定使用阿里云 `text-embedding-v4`，与 LLM provider 独立；即使 LLM 使用 DeepSeek，启用 RAG 时也需要配置 `DASHSCOPE_API_KEY`。

### RAG / Embedding

| 变量 | 说明 | 默认 |
|---|---|---|
| `RAG_ENABLED` | 是否启用 extract 的 RAG 检索 | `0` |
| `RAG_CASES_PATH` | RAG 案例 JSONL 路径 | `runs/rag/pilot_cases.jsonl` |
| `RAG_DB_PATH` | Milvus Lite 数据库路径 | `runs/rag/pilot_cases.db` |
| `RAG_COLLECTION` | Milvus collection 名 | `pilot_or_cases` |
| `RAG_TOP_K` | 检索返回的案例数量 | `1` |
| `RAG_MIN_VECTOR_SCORE` | top-1 向量相似度阈值；低于阈值时回退固定 few-shot | `0.6` |
| `DASHSCOPE_BASE_URL` | 阿里云 OpenAI 兼容 embedding 接口地址 | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `EMBEDDING_MODEL` | embedding 模型名 | `text-embedding-v4` |
| `EMBEDDING_DIM` | embedding 维度 | `1024` |

### Web 与用户

| 变量 | 说明 | 默认 |
|---|---|---|
| `WEB_ADMIN_USERNAME` | 初始管理员用户名 | 空 |
| `WEB_ADMIN_PASSWORD` | 初始管理员密码，至少 8 位 | 空 |
| `WEB_SESSION_TTL_HOURS` | 登录会话有效小时数 | `168` |
| `WEB_COOKIE_SECURE` | HTTPS 生产环境设为 `1` | `0` |
| `WEB_LOGIN_RATE_PER_MIN` | 每 IP 每分钟登录尝试上限 | `10` |
| `WEB_RATE_PER_MIN` | 每 IP 每分钟提交任务上限 | `6` |
| `WEB_USER_MAX_RUNNING` | 每用户最多同时运行的任务数 | `1` |
| `WEB_USER_MAX_QUEUED` | 每用户最多排队的任务数 | `2` |
| `WEB_USER_RATE_PER_MIN` | 每用户每分钟提交任务上限 | `6` |
| `WEB_ADMIN_BYPASS_QUOTA` | 管理员是否豁免任务配额 | `0` |
| `WEB_HOST` | API 监听地址 | `127.0.0.1` |
| `WEB_PORT` | API 端口 | `8000` |
| `WEB_DB` | SQLite 任务库路径 | `runs/web.sqlite3` |
| `WEB_TRACE_DIR` | trace 与产物目录 | `runs/trace` |
| `WEB_CORS_ORIGINS` | 允许跨域的前端地址，逗号分隔 | `http://localhost:5173` |

## 启动方式

### 启动后端 API

```powershell
$env:PYTHONPATH = "."
.venv\Scripts\python.exe -m web.app
```

默认监听 `127.0.0.1:8000`，更多运行参数可通过环境变量配置。

### 命令行直接运行题目

```powershell
$env:PYTHONPATH = "."
.venv\Scripts\python.exe -m agent_flow "三家工厂的产能分别是 10/12/8，单位成本 4/5/3，最小化总成本"
```

不带参数运行时使用内置示例题。该命令会调用模型并产生费用。

## 用户与登录

- 首次启动按 `.env` 中的 `WEB_ADMIN_USERNAME` / `WEB_ADMIN_PASSWORD` 创建管理员，已有管理员不会被覆盖
- 前端登录页为 `/login`，会话使用 HttpOnly Cookie，状态修改请求需要携带 `X-CSRF-Token`
- 普通用户只能查看和操作自己的任务，管理员可以查看全部任务
- 管理员可通过 `POST /api/admin/users` 创建用户，通过 `GET /api/admin/users` 查看用户列表
- 生产环境使用 HTTPS 时设置 `WEB_COOKIE_SECURE=1`

## 验证

```powershell
Invoke-RestMethod http://127.0.0.1:8000/healthz
```

## API

启动后访问 `http://127.0.0.1:8000/docs` 查看 FastAPI 自动生成的接口文档，健康检查为 `/healthz`。

## 数据

- `.env`：本地配置
- `runs/`：trace、产物与运行结果
- `runs/web.sqlite3`：任务队列与历史记录，可通过 `WEB_DB` 修改
