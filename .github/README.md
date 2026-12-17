# Manga Translator Agent

日漫翻译与自动排版智能体。输入图片、章节目录、CBZ、ZIP 或 PDF，输出中文漫画、双语校对稿和可编辑的页面工程文件。

这个项目把翻译中的两类约束交给不同的模块处理。**人名沿用哪个译法**，由翻译 Agent 查阅术语表、角色档案和前页摘要后决定。**译文放不放得进气泡**，由排版引擎在实际渲染时判断。即使缩到最小字号仍然溢出，程序也会把气泡 ID 和建议字数反馈给模型，定向精简后重新排版并复检。

## 离线运行

建议使用 Python 3.12，并安装支持中日文的字体。在仓库根目录执行：

```bash
python -m pip install -r requirements.txt
python main.py demo --mock
python main.py studio --port 8765
```

`demo` 会生成 3 页示例漫画，使用预标注数据和确定性 Mock 模型运行翻译、审校和嵌字。打开 [本地工作台](http://127.0.0.1:8765) 可对照原图与译图，修改单个气泡的译文、字号和方向，查看调用轨迹。运行产物位于 `workspace/`，默认不纳入版本控制。

## 核心实现

- **ReAct 与 Tool Calling**：[模型适配层](../core/llm_client.py)统一 OpenAI 兼容接口与 Anthropic 消息格式。[Agent Loop](../core/agent_loop.py) 负责模型决策、工具执行和结果回传，限制步数与 Token 用量，检测重复调用并在连续报错时停止工具循环。
- **上下文与记忆**：[上下文管理器](../core/context_manager.py)按完整的工具调用与返回结果裁剪历史；[连载记忆](../manga/memory.py)按作品保存术语表、角色档案和剧情摘要，供后续页面查询。
- **审校与排版**：[审校器](../agents/proofreader.py)结合规则校验与模型评审，按气泡 ID 返回修改意见，超过轮次上限仍未通过的页面标记为 `needs_review`。[排版引擎](../manga/typesetter.py)在安全区域内二分搜索合适字号，支持中文横排和竖排。
- **可靠性与可观测性**：[编排器](../agents/orchestrator.py)逐页保存 Checkpoint。长任务可用相同的 `--job-id` 配合 `--resume` 跳过已完成页面。`python main.py trace` 可查看模型调用、工具结果和审校事件。
- **MCP Server**：[stdio 服务](../mcp_server/server.py)通过 JSON-RPC 提供拟声词查询、术语表管理、译文校验和单页翻译四个工具。使用 `python main.py mcp --mock` 启动离线服务。

## 评测与测试

```bash
python -m pytest -q
python main.py eval --compare --k 2 --mock
```

对同一组 [12 个用例](../eval/dataset.json) 比较两种策略：`agentic` 允许模型按需调用工具，`workflow` 由程序预装上下文后单次请求翻译。每个用例在隔离的记忆目录中运行，按关键词、禁用词、长度和译文规则判断是否通过。

`pass^k` 表示连续运行 k 次均通过的用例占比。[评测器](../eval/runner.py)同时记录平均步数、工具调用次数、延迟和 Token 消耗。Mock 模式用于回归测试，不能据此推断真实模型的翻译质量、成本或延迟。

## 接入真实模型

将 [`.env.example`](../.env.example) 复制为 `.env`，填写 `TEXT_LLM_*` 和 `VISION_LLM_*` 配置。也可按需安装 `requirements-local-vision.txt` 中的本地视觉依赖，选择 OpenCV 检测与 manga-ocr 识别。

```bash
python main.py check-env
python main.py translate ./chapter --series example --chapter ch01 --job-id example_ch01 --cbz
```

使用在线模型会向所配置的服务发送文本或图像，可能产生费用。请只处理有权使用的素材，勿提交 `.env`、原始作品或运行日志。
