# Nguồn tham khảo và giấy phép

Các phần trong `src/helpdesk/harness/` và `src/helpdesk/models/` được viết lại bằng Python dựa trên thiết kế của
những dự án dưới đây. Docstring đầu mỗi module nói rõ phần nào lấy từ đâu.

| Dự án | Commit đã đọc | Giấy phép | File chính đã tham khảo |
|---|---|---|---|
| [earendil-works/pi](https://github.com/earendil-works/pi) | `15ba979` | MIT, Copyright (c) 2026 Earendil Inc. | `packages/agent/src/agent-loop.ts`, `agent.ts`, `types.ts`; `packages/ai/src/utils/estimate.ts`, `overflow.ts`, `retry.ts` |
| [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent) | `fc72336` | MIT, Copyright (c) 2025 Nous Research | `agent/iteration_budget.py`, `tool_guardrails.py`, `turn_iteration_prep.py`, `error_classifier.py`, `retry_utils.py`, `repetition_guard.py`, `conversation_loop.py` |
| [deepseek-ai/deepseek-harness](https://github.com/deepseek-ai/deepseek-harness) | `bb6cdc3` | MIT, Copyright (c) 2026 DeepSeek | `packages/core/tools`, `packages/core/session`, `packages/guard/repeat-tool-reminder`, `packages/compaction`, `packages/interaction/user-approval` |
| [openai/codex](https://github.com/openai/codex) | `ef5c017` | Apache-2.0, Copyright 2025 OpenAI | `codex-rs/exec/src/exec_events.rs`, `codex-rs/core/src/context_manager/normalize.rs`, `codex-rs/core/src/rollout_budget.rs`, `codex-rs/utils/string/src/truncate.rs`, `codex-rs/prompts/templates/compact/prompt.md` |
| [openai/openai-agents-python](https://github.com/openai/openai-agents-python) | `f997fdc` | MIT, Copyright (c) 2025 OpenAI | `src/agents/function_schema.py`, `run_error_handlers.py`, `guardrail.py` |

## MIT License

Áp dụng cho Pi, Hermes Agent, DeepSeek Harness và OpenAI Agents SDK, với dòng bản quyền tương ứng ở bảng trên.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Apache License 2.0

Áp dụng cho Codex. Toàn văn: <https://www.apache.org/licenses/LICENSE-2.0>.
