"""大模型结构化调用客户端：原生兼容 DeepSeek API 与 OpenAI 格式接口，内置离线教学演示模式。"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """从模型输出中稳健提取 JSON 对象（兼容包裹了 ```json 代码块的情况）。"""
    text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("模型未返回合法的 JSON 对象")
    return parsed


class LLMClient:
    """轻量级 OpenAI-Compatible 客户端（默认配置 DeepSeek API）。"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int = 45,
    ) -> None:
        self.api_key = (api_key or os.getenv("DEEPSEEK_API_KEY") or "").strip()
        raw_base = (
            base_url
            or os.getenv("DEEPSEEK_BASE_URL")
            or "https://api.deepseek.com"
        ).rstrip("/")
        self.base_url = raw_base
        self.model = (model or os.getenv("DEEPSEEK_MODEL") or "deepseek-chat").strip()
        self.timeout = timeout

    @property
    def is_demo(self) -> bool:
        return not self.api_key or self.api_key.upper() == "DEMO"

    def chat_json(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.3,
        api_key_override: str | None = None,
        demo_stage: str | None = None,
    ) -> dict[str, Any]:
        """请求大模型并解析结构化 JSON 输出；当处于 DEMO 模式时返回内置教学示范数据。"""
        effective_key = (api_key_override or self.api_key).strip()
        if not effective_key or effective_key.upper() == "DEMO":
            return self._demo_response(messages, demo_stage or "diagnose")

        endpoint = (
            f"{self.base_url}/chat/completions"
            if not self.base_url.endswith("/chat/completions")
            else self.base_url
        )
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {effective_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"大模型 API 请求失败 (HTTP {exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"网络连接失败，请检查网络或 API 地址: {exc.reason}") from exc

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"API 响应结构异常: {body}") from exc

        return extract_json_object(content)

    def _demo_response(
        self, messages: list[dict[str, str]], stage: str
    ) -> dict[str, Any]:
        """离线演示模式：无需消耗 Token 即可完整走通三级苏格拉底引导与变式巩固闭环。"""
        last_user = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
        )
        if stage == "diagnose":
            return {
                "subject": "数据结构与算法",
                "knowledge_point": "二分查找循环边界与区间定义",
                "bloom_level": "应用",
                "error_type": "审题偏差",
                "diagnosis_summary": "混淆了左闭右闭 [left, right] 与左闭右开 [left, right) 的区间不变量，导致单元素区间漏判。",
                "reference_solution": "当 right = len(nums) - 1 时，搜索区间为左闭右闭 [left, right]，left == right 仍有1个待查元素，因此循环条件应为 while left <= right，且收缩右边界应为 right = mid - 1。",
                "tutor_reply": "我看到你已经正确写出了 `mid = (left + right) // 2`，说明对二分折半的核心思路很清晰！不过我们先不急着改代码，想一想：当你初始化 `left = 0, right = len(nums) - 1` 时，如果数组里**只剩下 1 个元素**（比如 `nums = [5]`，要找 `5`），此时 `left` 和 `right` 的值分别是多少？你的 `while left < right:` 会执行循环体吗？",
            }
        if stage == "scaffold":
            solved_keywords = ["<=", "等于", "不会执行", "0", "mid - 1", "mid-1", "左闭右闭"]
            hit_count = sum(1 for kw in solved_keywords if kw in last_user.lower())
            if hit_count >= 2 or "while left <= right" in last_user.lower():
                return {
                    "is_solved": True,
                    "understanding_score": 5,
                    "should_advance_to_quiz": True,
                    "tutor_reply": "完全正确！你抓住了二分查找最核心的**区间不变量**：因为初始化是左闭右闭 `[left, right]`，当 `left == right` 时区间依然有效，所以必须用 `while left <= right`；同时 `nums[mid]` 已经检查过了，下一步自然要把 `mid` 排除在外（`right = mid - 1`）。接下来我们用一道同考点变式题检验一下！",
                }
            return {
                "is_solved": False,
                "understanding_score": 3,
                "should_advance_to_quiz": False,
                "tutor_reply": "非常接近了！顺着刚才的例子：在 `nums = [5]` 中，`left = 0` 且 `right = 0`，此时 `left < right` 为假，循环直接跳过了，导致唯一的正确元素被漏掉。那为了让 `left == right` 这个合法位置也能被检查到，循环条件应该怎么微调？而且一旦 `nums[mid] > target`，既然 `mid` 位置已经确定不是答案了，右边界 `right` 应该更新为 `mid` 还是 `mid - 1` 呢？",
            }
        return {
            "question": "【同考点变式】若我们在二分查找中改为初始化 `left = 0, right = len(nums)`（即采用**左闭右开**区间 `[left, right)`），那么对应的循环条件与右边界更新写法应当是？",
            "options": {
                "A": "while left <= right: ... right = mid - 1",
                "B": "while left < right: ... right = mid",
                "C": "while left < right: ... right = mid - 1",
                "D": "while left <= right: ... right = mid",
            },
            "correct_option": "B",
            "explanation": "在左闭右开区间 [left, right) 中，left == right 代表空区间，故循环条件为 left < right；当排除 mid 后，新的左闭右开左半区间为 [left, mid)，因此右边界应更新为 right = mid。选项 C 误用了闭区间更新方式，容易漏掉 mid-1 位置。",
        }
