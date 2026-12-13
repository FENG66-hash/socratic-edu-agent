"""苏格拉底导学有限状态机 (FSM Orchestrator)：编排错因诊断、三级脚手架引导与同构变式测评。"""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any

from .llm_client import LLMClient
from .prompts import (
    DIAGNOSE_SYSTEM_PROMPT,
    SCAFFOLD_SYSTEM_PROMPT,
    VARIANT_QUIZ_SYSTEM_PROMPT,
)
from .storage import MistakeStorage


class TutorState(str, Enum):
    SCAFFOLD_L1 = "SCAFFOLD_L1"
    SCAFFOLD_L2 = "SCAFFOLD_L2"
    SCAFFOLD_L3 = "SCAFFOLD_L3"
    VARIANT_QUIZ = "VARIANT_QUIZ"
    COMPLETED = "COMPLETED"


VALID_ERROR_TYPES = {"概念混淆", "审题偏差", "推理断层", "计算或实现失误"}


def _safe_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes"}
    return bool(val)


def _safe_int(val: Any, default: int = 3, min_v: int = 1, max_v: int = 5) -> int:
    try:
        if isinstance(val, str):
            m = re.search(r"-?\d+", val)
            num = int(m.group(0)) if m else default
        else:
            num = int(val)
    except (TypeError, ValueError):
        num = default
    return max(min_v, min(max_v, num))


class SocraticOrchestrator:
    """管理单个学生会话从错题诊断到举一反三归档的完整 Agent 闭环。"""

    def __init__(self, storage: MistakeStorage, llm: LLMClient) -> None:
        self.storage = storage
        self.llm = llm

    def start_diagnosis(
        self,
        problem_text: str,
        student_attempt: str,
        api_key_override: str | None = None,
    ) -> dict[str, Any]:
        """阶段 1：错因诊断 + 生成后台标准解锚点 + 发起 Level 1 苏格拉底启发追问。"""
        problem_clean = problem_text.strip()
        attempt_clean = student_attempt.strip() or "我不知道从哪里下手，请引导我。"
        if not problem_clean:
            raise ValueError("题目内容不能为空")

        user_input = f"【题目内容】\n{problem_clean}\n\n【我的当前想法/错误尝试】\n{attempt_clean}"
        result = self.llm.chat_json(
            messages=[
                {"role": "system", "content": DIAGNOSE_SYSTEM_PROMPT},
                {"role": "user", "content": user_input},
            ],
            temperature=0.2,
            api_key_override=api_key_override,
            demo_stage="diagnose",
            demo_level=1,
            problem_hint=problem_clean,
        )

        error_type = str(result.get("error_type", "推理断层")).strip()
        if error_type not in VALID_ERROR_TYPES:
            error_type = "推理断层"

        tutor_reply = str(
            result.get("tutor_reply") or "我们先来看看题干中最关键的已知条件是什么？"
        ).strip()

        session_id = self.storage.create_session(
            problem_text=problem_clean,
            student_attempt=attempt_clean,
            subject=str(result.get("subject") or "综合学科").strip(),
            knowledge_point=str(result.get("knowledge_point") or "核心概念应用").strip(),
            bloom_level=str(result.get("bloom_level") or "应用").strip(),
            error_type=error_type,
            diagnosis_summary=str(
                result.get("diagnosis_summary") or "对题目关键条件与推导桥梁存在卡点。"
            ).strip(),
            reference_solution=str(result.get("reference_solution") or "").strip(),
            state=TutorState.SCAFFOLD_L1.value,
        )

        self.storage.add_message(
            session_id, "student", "DIAGNOSE", f"题目：{problem_clean}\n我的想法：{attempt_clean}"
        )
        self.storage.add_message(
            session_id, "tutor", TutorState.SCAFFOLD_L1.value, tutor_reply
        )
        return self._sanitize_for_client(self.storage.get_session(session_id))

    def reply_to_student(
        self,
        session_id: str,
        student_message: str,
        api_key_override: str | None = None,
    ) -> dict[str, Any]:
        """阶段 2：在 L1 -> L2 -> L3 认知脚手架中评估学生回复并决定继续追问还是进入变式测验。"""
        session = self.storage.get_session(session_id)
        if not session:
            raise ValueError("未找到对应的导学会话")

        reply_clean = student_message.strip()
        if not reply_clean:
            raise ValueError("回复内容不能为空")

        current_state = session["state"]
        if current_state in (TutorState.VARIANT_QUIZ.value, TutorState.COMPLETED.value):
            return self._sanitize_for_client(session)

        current_level = _safe_int(session.get("scaffold_level"), default=1, min_v=1, max_v=3)
        self.storage.add_message(session_id, "student", current_state, reply_clean)

        # 若本轮未解出，下一轮应采取的脚手架提示深度（1->L2拆解，2->L3搭桥，3->收尾复盘）
        target_prompt_level = min(3, current_level + 1) if current_level < 3 else 3
        system_prompt = SCAFFOLD_SYSTEM_PROMPT.format(
            problem_text=session["problem_text"],
            knowledge_point=session["knowledge_point"],
            error_type=session["error_type"],
            reference_solution=session["reference_solution"],
            current_level=target_prompt_level,
        )
        if current_level >= 3:
            system_prompt += "\n【重要收尾指令】：当前已是第 3 轮引导结束，若学生仍未独立解出，请在 tutor_reply 中温和给出完整解题思路复盘（不要再继续追问新问题），并将 should_advance_to_quiz 设为 true。"

        history_messages = [{"role": "system", "content": system_prompt}]
        for msg in session["messages"]:
            role = "user" if msg["role"] == "student" else "assistant"
            history_messages.append({"role": role, "content": msg["content"]})
        history_messages.append({"role": "user", "content": reply_clean})

        eval_result = self.llm.chat_json(
            messages=history_messages,
            temperature=0.3,
            api_key_override=api_key_override,
            demo_stage="scaffold",
            demo_level=current_level,
            problem_hint=session["problem_text"],
        )

        is_solved = _safe_bool(eval_result.get("is_solved", False))
        score = _safe_int(eval_result.get("understanding_score"), default=3, min_v=1, max_v=5)
        should_advance = _safe_bool(eval_result.get("should_advance_to_quiz", False))
        tutor_reply = str(
            eval_result.get("tutor_reply") or "我们回顾一下刚才的关键条件，试着用下面的变式题检验一下理解。"
        ).strip()

        # 状态转移规则：已解出 或 已完成第 3 级脚手架引导 -> 自动生成同考点变式题
        if is_solved or should_advance or current_level >= 3:
            quiz = self._generate_variant_quiz(session, api_key_override=api_key_override)
            next_state = TutorState.VARIANT_QUIZ.value
            self.storage.add_message(session_id, "tutor", next_state, tutor_reply)
            self.storage.update_session(
                session_id,
                state=next_state,
                understanding_score=score,
                variant_quiz_json=json.dumps(quiz, ensure_ascii=False),
                mastery_status="guided_solved",
            )
        else:
            next_level = min(3, current_level + 1)
            next_state = (
                TutorState.SCAFFOLD_L2.value
                if next_level == 2
                else TutorState.SCAFFOLD_L3.value
            )
            self.storage.add_message(session_id, "tutor", next_state, tutor_reply)
            self.storage.update_session(
                session_id,
                state=next_state,
                scaffold_level=next_level,
                understanding_score=score,
            )

        return self._sanitize_for_client(self.storage.get_session(session_id))

    def submit_variant_answer(
        self, session_id: str, selected_option: str
    ) -> dict[str, Any]:
        """阶段 3：批改同考点变式题，更新错题本掌握状态（Mastered / Needs Review）。"""
        session = self.storage.get_session(session_id)
        if not session or not session.get("variant_quiz"):
            raise ValueError("当前会话尚未生成变式巩固题")
        if session.get("state") == TutorState.COMPLETED.value:
            return self._sanitize_for_client(session)

        choice = selected_option.strip().upper()
        if choice not in {"A", "B", "C", "D"}:
            raise ValueError("请选择有效的选项 (A/B/C/D)")

        quiz = session["variant_quiz"]
        correct_opt = str(quiz.get("correct_option", "A")).strip().upper()
        is_correct = choice == correct_opt
        mastery_status = "mastered" if is_correct else "needs_review"

        feedback = (
            f"🎉 变式题回答正确（你选了 {choice}）！该考点已标记为【已掌握】并归档至错题本。\n\n"
            f"解析：{quiz.get('explanation', '')}"
            if is_correct
            else f"💡 这道变式题选错了（你选了 {choice}，正确答案是 {correct_opt}）。已将该考点标记为【待重点复习】放入错题本。\n\n"
            f"解析：{quiz.get('explanation', '')}"
        )

        self.storage.add_message(
            session_id, "student", TutorState.VARIANT_QUIZ.value, f"变式题提交选项：{choice}"
        )
        self.storage.add_message(
            session_id, "tutor", TutorState.COMPLETED.value, feedback
        )
        self.storage.update_session(
            session_id,
            state=TutorState.COMPLETED.value,
            variant_user_answer=choice,
            variant_is_correct=1 if is_correct else 0,
            mastery_status=mastery_status,
            understanding_score=5 if is_correct else 3,
        )
        return self._sanitize_for_client(self.storage.get_session(session_id))

    def get_public_session(self, session_id: str) -> dict[str, Any] | None:
        session = self.storage.get_session(session_id)
        if not session:
            return None
        return self._sanitize_for_client(session)

    def _generate_variant_quiz(
        self, session: dict[str, Any], api_key_override: str | None = None
    ) -> dict[str, Any]:
        prompt = VARIANT_QUIZ_SYSTEM_PROMPT.format(
            problem_text=session["problem_text"],
            knowledge_point=session["knowledge_point"],
            error_type=session["error_type"],
        )
        quiz = self.llm.chat_json(
            messages=[
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": f"请围绕考点【{session['knowledge_point']}】生成1道针对性的同考点变式单选题。",
                },
            ],
            temperature=0.4,
            api_key_override=api_key_override,
            demo_stage="variant_quiz",
            problem_hint=session["problem_text"],
        )
        raw_options = quiz.get("options") or {}
        normalized_options: dict[str, str] = {}
        keys = ("A", "B", "C", "D")
        if isinstance(raw_options, list):
            for idx, key in enumerate(keys):
                val = str(raw_options[idx]).strip() if idx < len(raw_options) else f"选项 {key}"
                val = re.sub(rf"^{key}[\.、:：\)\s]+", "", val)
                normalized_options[key] = val
        elif isinstance(raw_options, dict):
            for key in keys:
                val = str(raw_options.get(key) or f"选项 {key}").strip()
                val = re.sub(rf"^{key}[\.、:：\)\s]+", "", val)
                normalized_options[key] = val
        else:
            normalized_options = {k: f"选项 {k}" for k in keys}

        correct = str(quiz.get("correct_option", "A")).strip().upper()[:1]
        if correct not in {"A", "B", "C", "D"}:
            correct = "A"
        return {
            "question": str(quiz.get("question") or "请完成同考点巩固练习：").strip(),
            "options": normalized_options,
            "correct_option": correct,
            "explanation": str(quiz.get("explanation") or "").strip(),
        }

    @staticmethod
    def _sanitize_for_client(session: dict[str, Any] | None) -> dict[str, Any]:
        """防剧透护栏：在学生完成整个学习闭环前，绝不向前端暴露后台标准解答锚点与变式题答案。"""
        if not session:
            return {}
        data = dict(session)
        data.pop("variant_quiz_json", None)
        if data.get("state") != TutorState.COMPLETED.value:
            data["reference_solution"] = None
            if data.get("variant_quiz"):
                quiz_public = dict(data["variant_quiz"])
                quiz_public.pop("correct_option", None)
                quiz_public.pop("explanation", None)
                data["variant_quiz"] = quiz_public
        return data
