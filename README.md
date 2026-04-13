# BChat — 商业对谈向 LangGraph Agent

> **一句话**：用 **检索增强 + 多阶段大纲 + 逐场剧本 + LLM 审校 + 双角色 TTS**，把一句选题想法，推进到可落地的 **双人访谈脚本与整轨旁白音频** —— 面向短视频 / 播客类内容的 **端到端 Agent 流水线**。

适合作为简历上的 **Agent / LLM 工程** 作品：展示对 **LangGraph 状态机、`interrupt` / `resume`、工具调用与产物管线** 的整合能力，而不是单一「调 API 聊天」脚本。

---

## 亮点（面试官常看的部分）

| 维度 | 说明 |
|------|------|
| **编排** | [LangGraph](https://github.com/langchain-ai/langgraph) `StateGraph`：多节点、条件边、人机协同与自动审校闭环 |
| **人机协同** | `interrupt()` 选标题 / 确认大纲；支持 **TTY 连续交互** 与 **`THREAD_ID` + `RESUME_TEXT`** 非交互续跑 |
| **RAG 风格检索** | [Tavily](https://tavily.com/) 联网检索，用于标题与大纲素材（可配置检索条数、主题域等） |
| **模型接入** | OpenAI 兼容接口（默认文档示例为 **DeepSeek**），便于切换供应商 |
| **内容质量** | 大纲分步生成与人工确认；剧本 **逐场撰写 + 决策节点自动审校**；终稿后再 **通篇审校** |
| **语音合成** | 豆包流式 TTS（WebSocket），**主持人 / 嘉宾** 分角色音色，多段拼接为 **单文件 MP3**（依赖本机 `ffmpeg` 时可用 `BCHAT_FFMPEG_DIR` 指定路径） |
| **可观测产出** | 脚本与分场景文本等写入 `artifacts/`（可用 `BCHAT_ARTIFACT_ROOT` 修改根目录） |

---

## 技术栈

Python · LangGraph · LangChain · Tavily · `python-dotenv` · `websockets`（豆包 TTS）· 本机 `ffmpeg`（拼接音频）

---

## 架构一览（与代码一致）

```mermaid
flowchart TD
  A[draft_titles] --> B[choose_title]
  B -->|换一批| C[collect_regen_feedback] --> A
  B -->|选定标题| D[outline_prepare]
  D --> E[outline_part1_generate]
  E --> F[outline_part1_review]
  F -->|修改| E
  F -->|继续| G[outline_merge_for_script]
  G --> H[script_plan]
  H --> I[script_scene_generate]
  I --> J[script_scene_agent_decide]
  J -->|退回修改| I
  J -->|通过| K[script_scene_commit]
  K -->|还有场次| I
  K -->|全部定稿| L[script_finalize]
  L --> M[script_final_whole_review]
  M --> N[script_export_and_tts]
```

---

## 快速开始

**环境**：建议 **Python 3.10+**，Windows / macOS / Linux 均可。

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

复制或新建 `.env`（勿提交真实密钥），至少配置 **LLM**、**Tavily**，若需要导出语音再配置 **豆包 TTS**。见下一节。

```bash
python run.py
```

首次运行可在弹窗中输入选题；若已在 `.env` 设置 `TOPIC_INPUT`，则跳过弹窗。

---

## 环境变量

### 必填（跑通主流程）

```env
# LLM（OpenAI 兼容；示例为 DeepSeek）
LLM_API_KEY=你的_key
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat

# 亦兼容 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL

TAVILY_API_KEY=你的_key
```

### 语音导出（豆包 TTS）

```env
DOUBAO_TTS_APP_ID=...
DOUBAO_TTS_ACCESS_KEY=...
# 可选：资源 ID，默认见代码内说明
# DOUBAO_TTS_RESOURCE_ID=seed-tts-2.0

# 主持人 / 嘉宾音色（示例：刘飞 × 豆包）
DOUBAO_TTS_SPEAKER_HOST=...
DOUBAO_TTS_SPEAKER_GUEST_A=...
```

仅想跑剧本、暂时不合成音频时，可设 `BCHAT_SKIP_TTS=1`。

### 常用可选

```env
TAVILY_MAX_RESULTS=6
OUTLINE_TAVILY_MAX_RESULTS=8
TOPIC_INPUT=一句话选题，跳过首次弹窗
BCHAT_ARTIFACT_ROOT=artifacts
BCHAT_FFMPEG_DIR=C:\path\to\ffmpeg\bin
```

更多调优项（如场景级 Tavily、审校轮次上限等）见源码中 `os.getenv` 注释与默认值。

---

## 运行方式

### 交互终端（推荐本地体验）

在 **真实 TTY** 中运行 `python run.py`，按提示在 `你的选择 >` 等处输入：

| 意图 | 输入 |
|------|------|
| 选定标题 | `1`～`5`，或与列表**完全一致**的标题行 |
| 换一批 | `换一批` / `重新生成` / `retry`，再在 `修改意见 >` 下输入简短意见 |
| 退出 | 空回车，或 `退出` / `quit` / `exit` / `q` |

大纲阶段按提示输入 **「继续」** 或修改意见，与选标题同一进程内多轮 `resume`。

### 非交互 / CI / IDE 非 TTY

使用同一 **`THREAD_ID`**，通过环境变量 **`RESUME_TEXT`** 传入用户选择。选「换一批」需 **两次** 进程：先 `RESUME_TEXT=换一批`（或 `retry`），再第二次传入修改意见。

```powershell
$env:THREAD_ID="上次终端打印的 thread_id"
$env:RESUME_TEXT="5"
python run.py
```

### 局限说明（诚实写在简历里也很加分）

- 当前使用 **内存 Checkpointer**：**关闭进程后状态不保留**，不能仅靠旧 `THREAD_ID` 跨天续跑；若要做产品级会话，可替换为 SQLite / Redis 等持久化实现。
- **交互模式**需占用终端；无人值守批量更适合 `RESUME_TEXT` 路径。

---

## 仓库结构

| 路径 | 职责 |
|------|------|
| `run.py` | 入口：加载配置、编译图、处理 interrupt / 终端或环境变量续跑 |
| `src/bchat_agent/graph.py` | `StateGraph` 定义、边与条件路由、`MemorySaver` 编译 |
| `src/bchat_agent/state.py` | 跨节点共享状态 |
| `src/bchat_agent/nodes.py` | 各节点：检索、大纲、剧本、审校、导出与 TTS 调度 |
| `src/bchat_agent/scene_tts.py` / `doubao_ws_tts_v3.py` | 流式 TTS 与场景合成 |
| `src/bchat_agent/audio_concat.py` | 多段音频拼接 |
| `artifacts/` | 默认产出目录（脚本、分场 txt、mp3 等） |

---

## 许可证

个人作品集 / 求职展示用途；若需开源分发，请自行添加 `LICENSE` 并更新本说明。
