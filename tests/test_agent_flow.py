"""端到端单元测试：验证 JSON 解析稳健性、苏格拉底状态机流转、防剧透护栏与 HTTP 接口。"""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from app import create_app_handler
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
        # 1. 初始错因诊断 -> 进入 SCAFFOLD_L1，且前端不可见后台标准答案锚点
        session = self.orchestrator.start_diagnosis(
            problem_text="二分查找 while left < right 在单元素数组漏判",
            student_attempt="我初始化了 right = len(nums) - 1",
        )
        sid = session["id"]
        self.assertEqual(session["state"], TutorState.SCAFFOLD_L1.value)
        self.assertIsNone(session["reference_solution"])
        raw_in_db = self.storage.get_session(sid)
        self.assertTrue(len(raw_in_db["reference_solution"]) > 10)

        # 2. 学生第一次模糊回答 -> 推进到 SCAFFOLD_L2
        step2 = self.orchestrator.reply_to_student(sid, "我还是不太确定怎么改")
        self.assertEqual(step2["state"], TutorState.SCAFFOLD_L2.value)
        self.assertEqual(step2["scaffold_level"], 2)

        # 3. 学生领悟核心区间条件 -> 推进到 VARIANT_QUIZ，且变式题正确答案未提前暴露
        step3 = self.orchestrator.reply_to_student(
            sid, "应该改成 while left <= right，并且 right = mid - 1"
        )
        self.assertEqual(step3["state"], TutorState.VARIANT_QUIZ.value)
        self.assertIsNotNone(step3["variant_quiz"])
        self.assertNotIn("correct_option", step3["variant_quiz"])

        # 4. 提交变式题正确选项 B -> 状态变为 COMPLETED，解锁标准答案并计入已掌握
        completed = self.orchestrator.submit_variant_answer(sid, "B")
        self.assertEqual(completed["state"], TutorState.COMPLETED.value)
        self.assertEqual(completed["mastery_status"], "mastered")
        self.assertIsNotNone(completed["reference_solution"])

        stats = self.storage.get_dashboard_stats()
        self.assertEqual(stats["total_mistakes"], 1)
        self.assertEqual(stats["mastered_count"], 1)
        self.assertEqual(stats["mastery_rate"], 100.0)

    def test_http_server_endpoints(self) -> None:
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), create_app_handler(self.orchestrator)
        )
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"

        try:
            # 验证首页加载
            with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
                html = resp.read().decode("utf-8")
                self.assertIn("Socratic-EduAgent", html)

            # 验证创建导学会话接口
            req = urllib.request.Request(
                f"{base}/api/sessions",
                data=json.dumps(
                    {"problem_text": "测试题目", "student_attempt": "测试想法"}
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 201)
                created = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(created["state"], "SCAFFOLD_L1")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
