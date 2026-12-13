"""端到端单元测试：验证 JSON 提取、多学科离线引擎、三级状态机兜底、防剧透护栏、异常密钥拦截与 HTTP 接口。"""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from app import ExclusiveThreadingHTTPServer, create_app_handler
from socratic_agent.llm_client import LLMClient, extract_json_object
from socratic_agent.orchestrator import SocraticOrchestrator, TutorState
from socratic_agent.storage import MistakeStorage


class SocraticAgentTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_mistakes.db"
        self.storage = MistakeStorage(self.db_path)
        self.llm = LLMClient(api_key="DEMO")
        self.orchestrator = SocraticOrchestrator(storage=self.storage, llm=self.llm)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_extract_json_with_markdown_fences(self) -> None:
        raw = '下面是诊断结果：\n```json\n{"subject": "数据结构", "error_type": "审题偏差"}\n```'
        parsed = extract_json_object(raw)
        self.assertEqual(parsed["subject"], "数据结构")
        self.assertEqual(parsed["error_type"], "审题偏差")

    def test_full_socratic_fsm_and_anti_spoiler_guardrail(self) -> None:
        session = self.orchestrator.start_diagnosis(
            problem_text="二分查找 while left < right 在单元素数组 nums=[5] 漏判",
            student_attempt="我初始化了 right = len(nums) - 1",
        )
        sid = session["id"]
        self.assertEqual(session["subject"], "数据结构与算法")
        self.assertEqual(session["state"], TutorState.SCAFFOLD_L1.value)
        self.assertIsNone(session["reference_solution"])
        raw_in_db = self.storage.get_session(sid)
        self.assertTrue(len(raw_in_db["reference_solution"]) > 10)

        step2 = self.orchestrator.reply_to_student(sid, "我还是不太确定怎么改")
        self.assertEqual(step2["state"], TutorState.SCAFFOLD_L2.value)
        self.assertEqual(step2["scaffold_level"], 2)

        step3 = self.orchestrator.reply_to_student(
            sid, "应该改成 while left <= right，并且 right = mid - 1"
        )
        self.assertEqual(step3["state"], TutorState.VARIANT_QUIZ.value)
        self.assertIsNotNone(step3["variant_quiz"])
        self.assertNotIn("correct_option", step3["variant_quiz"])

        completed = self.orchestrator.submit_variant_answer(sid, "B")
        self.assertEqual(completed["state"], TutorState.COMPLETED.value)
        self.assertEqual(completed["mastery_status"], "mastered")
        self.assertIsNotNone(completed["reference_solution"])

    def test_quadratic_l3_wrapup_and_matching_variant_quiz(self) -> None:
        """验证高中数学二次函数在连续3轮未解出时逐级递进并复盘收尾，且生成二次函数同考点变式题。"""
        s = self.orchestrator.start_diagnosis(
            problem_text="已知函数 f(x) = x^2 - 2ax + 3 在闭区间 [-1, 2] 上的最小值为 1，求实数 a 的值。",
            student_attempt="我直接算顶点 3 - a^2 = 1 得 a = ±√2",
        )
        sid = s["id"]
        self.assertEqual(s["subject"], "高中数学")

        r1 = self.orchestrator.reply_to_student(sid, "啊？不太懂")
        self.assertEqual(r1["state"], TutorState.SCAFFOLD_L2.value)

        r2 = self.orchestrator.reply_to_student(sid, "还是不太明白")
        self.assertEqual(r2["state"], TutorState.SCAFFOLD_L3.value)

        r3 = self.orchestrator.reply_to_student(sid, "请帮我总结一下")
        self.assertEqual(r3["state"], TutorState.VARIANT_QUIZ.value)
        self.assertIn("f(x)", r3["variant_quiz"]["question"])
        self.assertNotIn("二分查找", r3["variant_quiz"]["question"])

    def test_tcp_and_custom_offline_fallback(self) -> None:
        """验证计算机网络预设与非预设自定义题目在离线模式下均不会误匹配为二分查找。"""
        tcp_s = self.orchestrator.start_diagnosis(
            problem_text="TCP 建立连接为什么要进行三次握手？",
            student_attempt="我觉得两次握手就够了",
        )
        self.assertEqual(tcp_s["subject"], "计算机网络")

        custom_s = self.orchestrator.start_diagnosis(
            problem_text="一物体在倾角为30度的斜面上匀速下滑，求动摩擦因数。",
            student_attempt="不知道怎么分解重力",
        )
        self.assertEqual(custom_s["subject"], "通用学科（离线演示模式）")
        self.assertNotIn("mid", custom_s["messages"][-1]["content"])

    def test_invalid_non_ascii_api_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.orchestrator.start_diagnosis(
                problem_text="测试题目",
                student_attempt="测试想法",
                api_key_override="错误的中文密钥",
            )

    def test_http_server_endpoints_and_delete(self) -> None:
        server = ExclusiveThreadingHTTPServer(
            ("127.0.0.1", 0), create_app_handler(self.orchestrator)
        )
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"

        try:
            with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
                html = resp.read().decode("utf-8")
                self.assertIn("Socratic-EduAgent", html)

            req = urllib.request.Request(
                f"{base}/api/sessions",
                data=json.dumps(
                    {
                        "problem_text": "已知函数 f(x) = x^2 - 2ax + 3 在闭区间 [-1, 2] 上的最小值为 1",
                        "student_attempt": "对称轴 x=a",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 201)
                created = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(created["subject"], "高中数学")
                sid = created["id"]

            del_req = urllib.request.Request(
                f"{base}/api/sessions/{sid}", method="DELETE"
            )
            with urllib.request.urlopen(del_req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)

            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"{base}/api/sessions/{sid}", timeout=5)
            self.assertEqual(ctx.exception.code, 404)
            ctx.exception.close()
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
