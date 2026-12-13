"""大模型结构化调用客户端：原生兼容 DeepSeek API 与 OpenAI 格式接口，内置多学科分级离线演示引擎。"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """从模型输出中稳健提取 JSON 对象（兼容包裹了 ```json 代码块或前后缀说明文字的情况）。"""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("模型返回内容为空")

    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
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
        demo_level: int = 1,
        problem_hint: str = "",
    ) -> dict[str, Any]:
        """请求大模型并解析结构化 JSON 输出；未配置密钥时运行分级离线教学演示引擎。"""
        effective_key = (
            api_key_override if api_key_override is not None else self.api_key
        ).strip()
        if not effective_key or effective_key.upper() == "DEMO":
            return self._demo_response(
                messages=messages,
                stage=demo_stage or "diagnose",
                current_level=demo_level,
                problem_hint=problem_hint,
            )

        if not effective_key.isascii() or " " in effective_key:
            raise ValueError("API Key 格式无效（包含空格或非英文字符），请检查后重新粘贴。")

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
            if exc.code == 401:
                raise ValueError("DeepSeek API Key 无效或已过期，请检查左侧边栏密钥。") from exc
            if exc.code == 402:
                raise ValueError("DeepSeek 账户余额不足，请充值或清空密钥体验离线演示模式。") from exc
            raise RuntimeError(f"大模型 API 请求失败 (HTTP {exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"网络连接失败，请检查网络或切换离线演示模式: {exc.reason}") from exc

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"API 响应结构异常: {body}") from exc

        return extract_json_object(content)

    @staticmethod
    def _detect_demo_topic(text: str) -> str:
        lower = text.lower()
        if any(k in text for k in ("f(x)", "对称轴", "二次函数", "闭区间", "最小值")):
            return "quadratic"
        if any(k in lower for k in ("tcp", "三次握手", "两次握手", "syn")):
            return "tcp"
        if any(k in lower for k in ("二分", "left", "right", "nums", "mid")):
            return "binary_search"
        return "custom_offline"

    def _demo_response(
        self,
        messages: list[dict[str, str]],
        stage: str,
        current_level: int = 1,
        problem_hint: str = "",
    ) -> dict[str, Any]:
        """离线演示引擎：支持三大预设学科全流程分级引导，并对自定义题目提供通用元认知引导。"""
        user_context = problem_hint + "\n" + "\n".join(
            m.get("content", "") for m in messages if m.get("role") == "user"
        )
        last_user = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
        )
        topic = self._detect_demo_topic(user_context)

        # 1. 高中数学：二次函数含参区间最值
        if topic == "quadratic":
            if stage == "diagnose":
                return {
                    "subject": "高中数学",
                    "knowledge_point": "二次函数定轴动区间分类讨论",
                    "bloom_level": "分析",
                    "error_type": "推理断层",
                    "diagnosis_summary": "默认对称轴 x=a 必然落在闭区间 [-1, 2] 内部，未按对称轴与区间的位置关系进行分类讨论。",
                    "reference_solution": "函数开口向上，对称轴 x=a。① 当 a < -1 时，区间上单调递增，f(-1)=4+2a=1，解得 a=-3/2（符合）；② 当 -1 <= a <= 2 时，顶点在区间内，f(a)=3-a^2=1，解得 a=√2（a=-√2 < -1 舍去）；③ 当 a > 2 时，区间上单调递减，f(2)=7-4a=1，解得 a=3/2（不符合 a>2，舍去）。综上 a = -3/2 或 √2。",
                    "tutor_reply": "你用配方法算出对称轴 `x = a` 并写出顶点纵坐标 `3 - a^2`，说明二次函数基本功很扎实！不过先停下来想一想：题目限定了 `x` 只能在**闭区间 `[-1, 2]`** 取值——如果 `a = -2`，此时抛物线顶点 `x = -2` 还在区间 `[-1, 2]` 里面吗？如果不在，最小值还能在顶点处取到吗？",
                }
            if stage == "scaffold":
                solved_kw = ["分类", "-3/2", "√2", "舍去", "端点", "f(-1)", "单调"]
                if sum(1 for k in solved_kw if k in last_user) >= 2:
                    return {
                        "is_solved": True,
                        "understanding_score": 5,
                        "should_advance_to_quiz": True,
                        "tutor_reply": "太棒了，完全正确！你精准补上了这道题的分类讨论闭环：① `a < -1` 时取左端点 `f(-1) = 4 + 2a = 1` 得 `a = -3/2`；② `-1 <= a <= 2` 时取顶点得 `a = √2`（把不在区间内的 `-√2` 舍去）；③ `a > 2` 时取右端点解得 `3/2` 同样舍去。下面做一道同考点变式题检验一下！",
                    }
                if current_level == 1:
                    return {
                        "is_solved": False,
                        "understanding_score": 3,
                        "should_advance_to_quiz": False,
                        "tutor_reply": "没关系，我们拆成更小一步来看（L2 子问题拆解）：因为 `f(x) = x^2 - 2ax + 3` 开口向上，对称轴是 `x = a`。如果对称轴在区间 `[-1, 2]` 的**左侧**（即 `a < -1`），那么从 `-1` 到 `2` 这一段图像是一直上升还是一直下降？此时最小值应该代入哪个端点计算？",
                    }
                if current_level == 2:
                    return {
                        "is_solved": False,
                        "understanding_score": 3,
                        "should_advance_to_quiz": False,
                        "tutor_reply": "我们搭最后一步桥（L3 关键步提示）：当 `a < -1` 时图像在 `[-1, 2]` 单调递增，最小值在左端点 `x = -1` 取到，即 `f(-1) = 1 + 2a + 3 = 1`；而当 `-1 <= a <= 2` 时才取顶点 `3 - a^2 = 1`（注意你算出的 `-√2 ≈ -1.414` 其实小于 `-1`，必须舍去！）。试着算出 `f(-1) = 1` 对应的 `a`，看看最终有哪两个合法解？",
                    }
                return {
                    "is_solved": False,
                    "understanding_score": 3,
                    "should_advance_to_quiz": True,
                    "tutor_reply": "我们来完整复盘一下这题的关键突破口：含参二次函数在闭区间求最值，必须按**对称轴与区间位置**分三类讨论：① `a < -1` 时取左端点 `f(-1) = 4 + 2a = 1` 解得 `a = -3/2`（就是你之前漏掉的解）；② `-1 <= a <= 2` 时取顶点解得 `a = √2`（`-√2 < -1` 越界舍去，就是你多算错的解）；③ `a > 2` 时无解。记住“先分区间、再验根”！下面用一道变式题趁热打铁巩固一下。",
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
                "explanation": "对称轴为 x = a。① 当 0 <= a <= 2 时，顶点在区间内，f(a) = 1 - a^2 = -3，得 a = 2（a = -2 不在 [0, 2] 内必须舍去，选 A/C 均落入了未验根陷阱）；② 当 a < 0 时最小值为 f(0) = 1 != -3；③ 当 a > 2 时最小值为 f(2) = 5 - 4a = -3 得 a = 2（与 a > 2 矛盾舍去）。故仅有 a = 2。",
            }

        # 2. 计算机网络：TCP 三次握手
        if topic == "tcp":
            if stage == "diagnose":
                return {
                    "subject": "计算机网络",
                    "knowledge_point": "TCP 三次握手机制与历史失效连接防范",
                    "bloom_level": "理解",
                    "error_type": "概念混淆",
                    "diagnosis_summary": "仅考虑了理想信道下的双向收发确认，忽略了复杂网络延迟导致的“已失效历史 SYN 报文”资源浪费问题。",
                    "reference_solution": "三次握手核心原因：1）确认客户端与服务端双方的发送、接收能力均正常；2）可靠同步双方初始序列号 ISN；3）最核心的是防止网络中滞留的历史失效 SYN 连接请求突然到达服务端，避免服务端误建立连接空耗资源。",
                    "tutor_reply": "你注意到“一去一回服务器就能响应”，直觉很敏锐！但在真实的互联网路由中，数据包经常会在某个拥塞节点**滞留延迟**。设想这样一个场景：客户端发出的第一个 `SYN` 卡在半路，超时后客户端早就重连并结束通信了；结果那个迟到的旧 `SYN` 突然到了服务器——如果只有两次握手（服务器一回包就算连接建立），会发生什么问题？",
                }
            if stage == "scaffold":
                solved_kw = ["浪费", "资源", "空等", "失效", "旧", "历史", "拒绝", "序列号"]
                if sum(1 for k in solved_kw if k in last_user) >= 2:
                    return {
                        "is_solved": True,
                        "understanding_score": 5,
                        "should_advance_to_quiz": True,
                        "tutor_reply": "一针见血！如果只有两次握手，服务器一收到迟到的历史 `SYN` 就会单方面分配内存进入 `ESTABLISHED` 状态傻等数据，造成资源白白耗尽；而有了第三次握手，客户端看到上下文不对会直接发 `RST` 拒绝，阻止脏连接建立。来做一道变式题检验一下！",
                    }
                if current_level == 1:
                    return {
                        "is_solved": False,
                        "understanding_score": 3,
                        "should_advance_to_quiz": False,
                        "tutor_reply": "我们顺着时间线拆解（L2 子问题拆解）：客户端早就关闭连接了，所以根本**不会理会**服务器针对那个迟到旧报文回传的 `SYN+ACK`。但如果是“两次握手即建连”，服务器此时认为连接已经成功建立了，服务器接下来会一直做什么？",
                    }
                if current_level == 2:
                    return {
                        "is_solved": False,
                        "understanding_score": 3,
                        "should_advance_to_quiz": False,
                        "tutor_reply": "关键点拨（L3 关键步搭桥）：服务器会为这个根本不存在的会话分配缓冲区与端口，一直空等客户端发数据，导致**服务器资源被无效占用**！反过来想，如果强制要求“客户端必须再回第三次 ACK 服务器才算建连”，当客户端收到莫名其妙的旧连接确认时就可以不予确认，这样是不是就保护了服务器？用你自己的话总结一下第三次握手的作用吧！",
                    }
                return {
                    "is_solved": False,
                    "understanding_score": 3,
                    "should_advance_to_quiz": True,
                    "tutor_reply": "我们来完整梳理并复盘一下：TCP 必须三次握手而非两次握手，最核心的工程原因是**防止网络中滞留的“已失效历史连接请求报文（SYN）”突然送达服务器**。若仅两次握手，服务器发送确认后即单方面建立连接并空耗内存等待；有了第三次握手，客户端才能甄别并拦截过期的历史连接，同时完成双方初始序列号（ISN）的可靠确认。接下来通过一道变式题巩固记忆！",
                }
            return {
                "question": "【同考点变式】在《计算机网络》（谢希仁版）中，TCP 建立连接必须采用“三次握手”而非“两次握手”的最主要原因是？",
                "options": {
                    "A": "三次握手可以对传输层载荷进行对称加密，防止窃听",
                    "B": "防止已失效的历史连接请求报文突然传到服务端，避免服务端错误建连并空耗资源",
                    "C": "两次握手无法协商窗口大小（Window Size）字段",
                    "D": "第三次握手专门用于探测链路最大传输单元 MTU",
                },
                "correct_option": "B",
                "explanation": "两次握手下服务端一旦发出确认即进入连接建立状态，若收到的是网络滞留的失效旧 SYN 请求，服务端将单方面长期占用连接资源空等；三次握手交由客户端做最终上下文核验，可彻底拦截失效历史连接。",
            }

        # 3. 数据结构与算法：二分查找
        if topic == "binary_search":
            if stage == "diagnose":
                return {
                    "subject": "数据结构与算法",
                    "knowledge_point": "二分查找循环边界与区间不变量",
                    "bloom_level": "应用",
                    "error_type": "审题偏差",
                    "diagnosis_summary": "混淆了左闭右闭 [left, right] 与左闭右开 [left, right) 的区间定义，导致单元素有效区间被循环条件提前跳过。",
                    "reference_solution": "当初始化 right = len(nums) - 1 时，搜索区间为左闭右闭 [left, right]，当 left == right 时区间内仍有 1 个合法待查元素，因此循环条件必须为 while left <= right，且右边界收缩为 right = mid - 1。",
                    "tutor_reply": "你初始化了 `left = 0, right = len(nums) - 1` 并且写出了 `right = mid - 1`，其实已经搭好了一大半框架！我们先不急着看复杂数组，拿题干里出错的最简输入 `nums = [5], target = 5` 代入一下：刚进入函数时，`left` 和 `right` 分别是几？此时 `while left < right:` 判断结果是 `True` 还是 `False`？",
                }
            if stage == "scaffold":
                solved_keywords = ["<=", "等于", "不会执行", "false", "mid - 1", "mid-1", "左闭右闭"]
                hit_count = sum(1 for kw in solved_keywords if kw in last_user.lower())
                if hit_count >= 2 or "while left <= right" in last_user.lower():
                    return {
                        "is_solved": True,
                        "understanding_score": 5,
                        "should_advance_to_quiz": True,
                        "tutor_reply": "完全正确！你抓住了二分查找最核心的**区间不变量**：因为初始化 `right = len(nums) - 1` 定义的是**左闭右闭 `[left, right]`** 区间，当 `left == right` 时区间依然包含 1 个待查元素，所以循环条件必须用 `while left <= right:`！接下来我们做一道同考点变式题检验一下。",
                    }
                if current_level == 1:
                    return {
                        "is_solved": False,
                        "understanding_score": 3,
                        "should_advance_to_quiz": False,
                        "tutor_reply": "我们一步步代入看（L2 子问题拆解）：当 `nums = [5]` 时，数组长度为 1，所以 `left = 0`，`right = 1 - 1 = 0`。这时候 `left` 和 `right` 相等（都是 0），`0 < 0` 成立吗？如果不成立，循环体没跑就直接返回 `-1` 了，那应该把 `<` 改成什么符号才能让 `left == right` 也进去检查一次？",
                    }
                if current_level == 2:
                    return {
                        "is_solved": False,
                        "understanding_score": 3,
                        "should_advance_to_quiz": False,
                        "tutor_reply": "关键步搭桥（L3 提示）：既然 `left == right` 时代表闭区间 `[0, 0]` 里还剩最后 1 个元素没查，只需把循环条件从 `while left < right:` 改成 `while left <= right:` 即可！同时因为 `nums[mid]` 已经比较过了，往左收缩就是 `right = mid - 1`。试着写出修改后的循环条件确认一下？",
                    }
                return {
                    "is_solved": False,
                    "understanding_score": 3,
                    "should_advance_to_quiz": True,
                    "tutor_reply": "我们来完整复盘一下二分查找不踩坑的口诀：**看初始化定区间**。你写了 `right = len(nums) - 1`，这就是**左闭右闭 `[left, right]`**，此时 `left == right` 依然是含 1 个元素的合法区间，所以必须配对 `while left <= right:` 以及 `right = mid - 1`、`left = mid + 1`。下面用一道“左闭右开”的变式题对比检验一下！",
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
                "explanation": "在左闭右开区间 [left, right) 中，left == right 代表空区间，故循环条件为 left < right；当排除 mid 后，左半边新的左闭右开区间应为 [left, mid)，因此右边界应更新为 right = mid。",
            }

        # 4. 其他自定义题目（离线兜底：诚实提示 + 通用苏格拉底元认知四步法，绝不张冠李戴）
        if stage == "diagnose":
            return {
                "subject": "通用学科（离线演示模式）",
                "knowledge_point": "问题拆解与条件映射（填入 API Key 可解锁实时学科推理）",
                "bloom_level": "分析",
                "error_type": "推理断层",
                "diagnosis_summary": "当前处于未配置密钥的离线演示模式（内置完整题库覆盖上方 3 个预设案例）；对自定义题目采用通用苏格拉底元认知提问引导。",
                "reference_solution": "离线通用演示模式无特定学科标准答案；在左侧边栏填入 DeepSeek API Key 后即可针对任意自定义题目生成真实学科推导锚点。",
                "tutor_reply": "💡 **温馨提示**：检测到当前未填写 DeepSeek API Key（处于离线演示模式，完整学科题库支持上方 **示例1 二分查找 / 示例2 二次函数 / 示例3 TCP握手**；填入 API Key 即可对任意自定义题目做真实 AI 诊断）。\n\n不过我们依然可以用**苏格拉底通用审题法（L1）**来梳理你刚提交的这道题：请先用自己的话找一找，题干中给出的**核心已知条件**和**最终求解目标**分别是什么？",
            }
        if stage == "scaffold":
            if current_level == 1:
                return {
                    "is_solved": False,
                    "understanding_score": 3,
                    "should_advance_to_quiz": False,
                    "tutor_reply": "很好！进入第二步（L2 子问题拆解）：回顾一下课本中和这些已知条件最相关的**核心公式、定理或语法定义**是什么？是否存在你容易忽略的**边界或限制条件**？",
                }
            return {
                "is_solved": True,
                "understanding_score": 4,
                "should_advance_to_quiz": True,
                "tutor_reply": "思路越来越清晰了！通过“提取已知条件 → 映射核心概念与边界 → 逐步验证推导”，你已经走完了苏格拉底自主解题的核心骨架（如需针对本题获取具体计算批改，可在左侧填入 DeepSeek API Key 开启新会话）。最后完成一道苏格拉底学习法小测验来归档本次练习吧！",
            }
        return {
            "question": "【元认知巩固测验】在遇到复杂错题卡壳时，最符合“苏格拉底认知脚手架”的高效自主排查顺序是？",
            "options": {
                "A": "直接搜索完整标准答案并背诵步骤",
                "B": "提取题干约束与隐含边界 → 定位关联核心概念 → 拆解最小子问题逐步验证",
                "C": "跳过审题直接套用上次做过的相似公式",
                "D": "反复重算最后一步数值而不检查前提假设",
            },
            "correct_option": "B",
            "explanation": "苏格拉底启发式学习强调先厘清已知约束与边界条件（防审题偏差），再激活准确概念定义（防概念混淆），最后通过子问题搭桥填补推理断层。",
        }
