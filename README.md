# AgentVCR — LLM Agent 的录像机 📼

AgentVCR 是一个轻量级的 Python 中间件/SDK，为 OpenAI 等大模型 API 提供**录制与回放（Record & Replay）**功能。它让你可以像使用老式录像机一样：

- **录制（Record）**：第一次运行时调用真实的 OpenAI API，把响应永久保存到本地 JSON 文件（称为 *Cassette/磁带*）。
- **回放（Replay）**：后续运行时直接返回本地缓存的响应，**无需再消耗 Token 和等待网络延迟**。

这在 Agent 开发、自动化测试和 CI/CD 场景中特别有用——你可以录制一次真实交互，之后无数次秒级回放。

---

## ✨ 核心特性

- **零侵入设计**：通过 Python 上下文管理器（`with` 语句）使用，一行代码开启/关闭拦截。
- **三种模式**：`record`（录制）、`replay`（回放）、`auto`（先尝试回放，缺失则自动录制）。
- **确定性哈希匹配**：基于请求参数（model、messages、tools、temperature 等）生成 SHA-256 哈希，精确匹配回放请求。
- **Pydantic 对象还原**：回放时自动将 JSON 反序列化为官方的 `ChatCompletion` 对象，对业务代码完全透明。
- **安全猴子补丁**：使用 `unittest.mock.patch` 临时替换 API 方法，**退出上下文后自动复原**，不会永久污染全局环境。
- **零额外依赖**：仅依赖 `openai` 和 `pytest`（开发），无其他第三方库。

---

## 📦 安装

```bash
pip install -e .
# 或开发模式（包含 pytest）
pip install -e ".[dev]"
```

> 要求：Python 3.9+，`openai>=1.0.0`

---

## 🚀 快速开始

### 1. AUTO 模式（推荐）

先尝试回放，如果没有录过则自动录制。适合日常开发：

```python
import os
from openai import OpenAI
from agent_vcr import AgentVCR

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

with AgentVCR(mode="auto", cassette_path="./cassettes/weather_agent.json"):
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": "What is the weather in Tokyo?"}],
        tools=[{"type": "function", "function": {"name": "get_weather"}}]
    )
    print(response.choices[0].message.content)
```

**第一次运行**：调用真实 API，响应被保存到 `./cassettes/weather_agent.json`。  
**第二次运行**：直接从磁带回放，**不消耗 Token，不发起网络请求**。

---

### 2. RECORD 模式（强制录制）

如果你想重新录制某个接口的响应（例如模型升级了、Prompt 变化了），使用 `record` 模式：

```python
with AgentVCR(mode="record", cassette_path="./cassettes/weather_agent.json"):
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": "What is the weather in Tokyo?"}]
    )
```

这会**覆盖**之前相同请求哈希的缓存记录。

---

### 3. REPLAY 模式（强制回放）

在单元测试或 CI 环境中，你可以强制只回放，确保不会意外调用真实 API：

```python
from agent_vcr import VCRRecordNotFoundError

with AgentVCR(mode="replay", cassette_path="./cassettes/weather_agent.json"):
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": "What is the weather in Tokyo?"}]
        )
    except VCRRecordNotFoundError:
        print("这条请求还没录过，请先运行一次 auto/record 模式！")
```

---

## ⚙️ 模式对比

| 模式 | 行为 | 适用场景 |
|------|------|----------|
| `auto` | 先查磁带，有则回放，无则录制 | **日常开发、默认推荐** |
| `record` | 强制调用真实 API 并覆盖保存 | 更新 Prompt、换模型、刷新缓存 |
| `replay` | 强制回放，找不到则抛异常 | **单元测试、CI、防意外扣费** |

---

## 🧠 技术细节

### 请求哈希策略

为了精确匹配回放请求，AgentVCR 会计算请求参数的 SHA-256 哈希。**参与哈希的字段**：

- `model`
- `messages`（内容、角色、顺序）
- `tools` / `functions`
- `tool_choice` / `function_call`
- `temperature`、`top_p`、`presence_penalty`、`frequency_penalty`、`seed`

**不参与哈希的字段**：

- `max_tokens`（不影响语义）
- 其他非确定性元数据

所有字典在序列化前会按键排序（`sort_keys=True`），确保即使参数书写顺序不同，也能得到一致的哈希。

### Cassette 存储格式

磁带是一个标准 JSON 文件，顶层键是请求哈希，值包含原始请求和响应：

```json
{
  "a1b2c3d4...": {
    "request": {
      "model": "gpt-4o",
      "messages": [{"role": "user", "content": "hello"}],
      "tools": []
    },
    "response": {
      "id": "chatcmpl-123",
      "object": "chat.completion",
      "created": 1677652288,
      "model": "gpt-4o-0613",
      "choices": [{
        "index": 0,
        "message": {
          "role": "assistant",
          "content": "Hello! How can I help you today?"
        },
        "finish_reason": "stop"
      }],
      "usage": {"prompt_tokens": 9, "completion_tokens": 12, "total_tokens": 21}
    }
  }
}
```

---

## ⚠️ 已知限制

- **不支持流式响应**：当前 MVP 版本若传入 `stream=True` 会抛出 `NotImplementedError`。
- **仅拦截 Chat Completions**：目前专注于 `openai.resources.chat.completions.Completions.create()`。

---

## 🧪 运行测试

```bash
pytest tests/ -v
```

项目包含 27 个单元测试，覆盖哈希算法、存储引擎、三种模式逻辑、边界情况和上下文清理安全性。

---

## 📄 License

MIT
