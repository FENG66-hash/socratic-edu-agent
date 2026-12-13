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
        """离线演示模式：无需消耗 Token 即可按题型匹配完整走通三级苏格拉底引导与变式巩固闭环。"""
        full_context = "\n".join(
            m.get("content", "") for m in messages if m.get("role") == "user"
        )
        last_user = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
        )

        if "f(x)" in full_context or "对称轴" in full_context or "二次函数" in full_context:
            topic = "quadratic"
        elif "TCP" in full_context or "握手" in full_context or "计算机网络" in full_context:
            topic = "tcp"
        else:
            topic = "binary_search"

        if topic == "quadratic":
            if stage == "diagnose":
                return {
                    "subject": "高中数学",
                    "knowledge_point": "二次函数定轴动区间分类讨论",
                    "bloom_level": "分析",
                    "error_type": "推理断层",
                    "diagnosis_summary": "默认对称轴 x=a 必然落在闭区间 [-1, 2] 内部，未按对称轴与区间的位置关系分类讨论。",
                    "reference_solution": "开口向上，对称轴 x=a。① a < -1 时，f(-1)=4+2a=1 得 a=-3/2；② -1 <= a <= 2 时，f(a)=3-a^2=1 得 a=√2（a=-√2<-1 舍去）；③ a > 2 时，f(2)=7-4a=1 得 a=3/2（不在 a>2 内舍去）。综上 a=-3/2 或 √2。",
                    "tutor_reply": "你用顶点公式算出对称轴 `x = a` 并代入顶点值这一步思路是对的！不过先停下来画个草图想一想：题目要求的是**闭区间 `[-1, 2]`** 上的最小值，如果 `a = -2`，此时顶点 `x = -2` 还在 `[-1, 2]` 里面吗？如果不在，最小值还会是顶点纵坐标 `3 - a^2` 吗？",
                }
            if stage == "scaffold":
                solved_kw = ["分类", "左", "右", "-3/2", "√2", "舍去", "端点", "f(-1)", "f(2)"]
                if sum(1 for k in solved_kw if k in last_user) >= 2:
                    return {
                        "is_solved": True,
                        "understanding_score": 5,
                        "should_advance_to_quiz": True,
                        "tutor_reply": "太棒了！你已经掌握了**含参二次函数最值分类讨论**的核心：对称轴 `x = a` 必须按 `a < -1`（在区间左侧取 `f(-1)`）、`-1 <= a <= 2`（在区间内取顶点，注意检验 `a = -√2 < -1` 需舍去）和 `a > 2`（在区间右侧取 `f(2)`）三段检验，最终解得 `a = -3/2` 或 `√2`。来做一道同考点变式题巩固一下！",
                    }
                return {
                    "is_solved": False,
                    "understanding_score": 3,
                    "should_advance_to_quiz": False,
                    "tutor_reply": "好问题！因为开口向上，当对称轴 `x = a` 跑到区间 `[-1, 2]` **左边**（即 `a < -1`）时，函数在 `[-1, 2]` 上单调递增，最小值就只能取左端点 `f(-1)` 了；同理，`a > 2` 时取右端点 `f(2)`。顺着这个思路，你先检查一下你刚才算出的 `a = -√2`（约 `-1.414`），它满足 `-1 <= a <= 2` 吗？",
                }
            return {
                "question": "【同考点变式】已知函数 f(x) = x^2 - 2ax + 1 在闭区间 [0, 2] 上的最小值为 -3，则符合条件的实数 a 的值为？",
                "options": {
                    "A": "a = ±2",
                    "B": "a = 2",
                    "C": "a = -2 或 a = 2",
                    "D": "a = 2 或 a = 3",
                },
                "correct_option": "B",
                "explanation": "对称轴为 x = a。当 0 <= a <= 2 时，f(a) = 1 - a^2 = -3，得 a = 2（a = -2 不在 [0, 2] 内舍去）；当 a < 0 时 f(0) = 1 != -3；当 a > 2 时 f(2) = 5 - 4a = -3 得 a = 2（不在 a > 2 内舍去）。故仅有 a = 2。",
            }

        if topic == "tcp":
            if stage == "diagnose":
                return {
                    "subject": "计算机网络",
                    "knowledge_point": "TCP 三次握手机制与历史失效连接",
                    "bloom_level": "理解",
                    "error_type": "概念混淆",
                    "diagnosis_summary": "仅考虑了正常网络下的双方收发确认，忽略了网络延迟导致的“已失效历史 SYN 报文”风险。",
                    "reference_solution": "三次握手核心目的：1）确认双方发送与接收能力均正常；2）同步初始序列号 ISN；3）防止已失效的历史连接请求报文突然到达服务器，导致服务器白白建立连接并浪费资源。",
                    "tutor_reply": "你对前两次握手确认“双向可达”的理解很直观！但计算机网络里经常会出现**报文在网络中滞留延迟**的情况。设想一下：如果只有两次握手，客户端之前发了一个超时重传后已经废弃的旧 `SYN` 请求，结果它绕了一圈晚到了服务器——服务器收到后直接回 `SYN+ACK` 并立刻分配资源进入 `ESTABLISHED` 状态，你觉得接下来会发生什么？",
                }
            if stage == "scaffold":
                solved_kw = ["浪费", "资源", "空等", "失效", "旧", "历史", "不理", "序列号"]
                if sum(1 for k in solved_kw if k in last_user) >= 2:
                    return {
                        "is_solved": True,
                        "understanding_score": 5,
                        "should_advance_to_quiz": True,
                        "tutor_reply": "完全抓住了本质！如果只有两次握手，服务器收到延迟的历史 `SYN` 就会单方面建立连接并一直傻等客户端发数据，白白耗尽连接资源；而有了第三次 `ACK`，客户端可以拒绝确认这个旧连接，从而把资源损耗挡在门外。来挑战一道同考点变式题！",
                    }
                return {
                    "is_solved": False,
                    "understanding_score": 3,
                    "should_advance_to_quiz": False,
                    "tutor_reply": "提示一下：客户端早就忘了那个旧请求，所以客户端**不会理会**服务器发来的 `SYN+ACK`。但服务器并不知道这是一个迟到的旧请求啊！如果两次握手就算连接成功，服务器会一直保持这个连接处于什么状态？这对服务器有什么危害？",
                }
            return {
                "question": "【同考点变式】关于 TCP 为什么采用“三次握手”而不是“两次握手”建立连接，下列核心原因描述最准确的是？",
                "options": {
                    "A": "三次握手可以加密传输层数据包，防止中间人窃听",
                    "B": "防止已失效的旧连接请求报文突然传到服务端，避免服务端空耗资源",
                    "C": "两次握手无法传输超过 1500 字节的报文段",
                    "D": "第三次握手用于协商 HTTP 协议版本号",
                },
                "correct_option": "B",
                "explanation": "三次握手不仅同步初始序列号并确认双方收发能力，最关键的是防止滞留在网络中的历史失效 SYN 报文到达服务端后导致服务端单方面建立无效连接、浪费内存与端口资源。",
            }

        # 默认示例：数据结构二分查找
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
