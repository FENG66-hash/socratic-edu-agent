# 🎓 Socratic-EduAgent：苏格拉底启发式答疑与错题诊断 Agent

> **拒绝“直接抄 AI 答案”的伪学习** —— 融合教育技术学【布鲁姆认知分类法】【维果茨基最近发展区 (ZPD)】与【有限状态机 (FSM) Agent 编排】的启发式导学与错题闭环系统。

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)
![LLM: DeepSeek / OpenAI Compatible](https://img.shields.io/badge/LLM-DeepSeek%20API-0ca678.svg)

---

## 📌 项目背景与解决痛点

在一线教学辅导与课程助教实践中，传统大模型搜题/答疑存在三大典型痛点：
1. **直接剧透答案导致“习得性无助”**：通用大模型倾向于一次性输出完整解题过程，学生“看懂了但没学会”，换一道同考点题依然做错。
2. **缺乏结构化错因归因**：没有区分学生到底是“概念混淆”“审题偏差”“推理断层”还是“计算/实现失误”。
3. **缺少“举一反三”检验闭环**：讲完原题后没有即时进行同构变式测试与薄弱知识点追踪。

**Socratic-EduAgent** 通过确定性的有限状态机（FSM）约束大模型行为，构建了 **「四维错因诊断 → 三级苏格拉底脚手架引导 → 同构变式题测验 → SQLite 错题本学情看板」** 的完整教学闭环。

---

## 🏗️ 系统架构与 Agent 状态流转

```mermaid
stateDiagram-v2
    [*] --> DIAGNOSE: 提交错题与学生初始思路
    DIAGNOSE --> SCAFFOLD_L1: 生成后台标准解锚点 + 四维错因标签
    SCAFFOLD_L1 --> SCAFFOLD_L2: 未解出 (升级为子问题拆解)
    SCAFFOLD_L2 --> SCAFFOLD_L3: 仍卡住 (升级为关键步搭桥)
    SCAFFOLD_L1 --> VARIANT_QUIZ: 学生自主悟出核心解法
    SCAFFOLD_L2 --> VARIANT_QUIZ: 学生自主悟出核心解法
    SCAFFOLD_L3 --> VARIANT_QUIZ: 完成关键步点拨与复盘
    VARIANT_QUIZ --> COMPLETED: 自动生成并批改同考点变式单选题
    COMPLETED --> [*]: 解锁标准答案锚点 + 归档至 SQLite 错题本
```

### 核心技术与产品设计亮点

* **🛡️ 服务端防剧透锚点护栏（Anti-Spoiler Guardrail）**：在 `DIAGNOSE` 阶段先行生成内部 `reference_solution`（标准推导锚点）持久化于服务端，防止多轮对话中大模型产生推理漂移；同时通过 `_sanitize_for_client` 序列化护栏在 `COMPLETED` 结课前对前端严格屏蔽标准答案与变式题答案。
* **🧠 教育技术学理论驱动的 Prompt 架构**：结合**布鲁姆认知目标分类法**（记忆/理解/应用/分析）与**四维错因分类**定位学习卡点，按 `L1 方向唤醒 → L2 子问题拆解 → L3 关键步搭桥` 动态调节认知负荷。
* **🎯 同构变式巩固（Isomorphic Variation）**：引导完成后自动围绕同一核心考点与原错因陷阱生成 4 选 1 变式测试题，检验知识迁移效果。
* **⚡ 零外部重依赖 & 双模式运行**：采用纯 Python 标准库 + 原生 DeepSeek / OpenAI-Compatible JSON 结构化接口构建，克隆即跑；同时内置**离线教学演示模式**，未配置密钥时亦可一键体验完整交互闭环。

---

## 📂 目录结构

```text
socratic-edu-agent/
├── app.py                      # 多线程 HTTP 服务与 RESTful JSON API 入口
├── start.bat                   # Windows 一键启动脚本
├── socratic_agent/
│   ├── __init__.py
│   ├── prompts.py              # 布鲁姆诊断、三级 ZPD 脚手架与同构变式题 Prompt 模板
│   ├── llm_client.py           # DeepSeek / OpenAI 兼容结构化 JSON 客户端（含离线演示模式）
│   ├── orchestrator.py         # 有限状态机 (FSM) 导学编排器与防剧透脱敏护栏
│   └── storage.py              # SQLite 会话历史、错题本持久化与多维学情统计聚合
├── static/
│   └── index.html              # 交互式启发导学台与错题本学情可视化看板
└── tests/
    └── test_agent_flow.py      # 覆盖 JSON 提取、状态机流转、防剧透护栏与 HTTP 接口的单元测试
```

---

## 🚀 快速开始

### 1. 配置 DeepSeek API Key（二选一）
* **方式 A（网页直接填入，最简单）**：直接启动程序，在网页左侧边栏粘贴你的 `DeepSeek API Key` 即可实时调用 `deepseek-chat`（密钥仅保存在你本地浏览器，不会上传到代码库）。
* **方式 B（环境变量文件）**：将 `.env.example` 复制为 `.env` 并填入密钥：
  ```bash
  cp .env.example .env
  # 编辑 .env 填入 DEEPSEEK_API_KEY=sk-...
  ```
*(注：如果不填 API Key，系统会自动以**离线教学演示模式**运行，可直接体验内置《数据结构》二分查找完整引导流程。)*

### 2. 启动服务
在项目根目录下运行（Windows 用户也可直接双击 `start.bat`）：
```bash
python app.py
```
浏览器将自动打开 `http://127.0.0.1:8000`。

### 3. 运行自动化测试
```bash
python -m unittest discover -s tests -v
```

---

## 🙏 开源参考与致谢 (Acknowledgements)

本项目在状态机导学流程、教育测评生成与学情记忆架构设计上参考了以下优秀开源项目的思路，特此致谢：
* [Ebimsv/AITutorAgent](https://github.com/Ebimsv/AITutorAgent) (MIT License) — 基于状态图编排与 SQLite 持久化的交互式导学设计参考
* [satvik314/educhain](https://github.com/satvik314/educhain) (MIT License) — 结合布鲁姆认知层级的结构化测验与变式题目生成思路参考
* [HKUDS/DeepTutor](https://github.com/HKUDS/DeepTutor) (Apache-2.0 License) — 个性化薄弱知识点长期追踪与学情记忆理念参考

## 📄 License

本项目采用 [MIT License](./LICENSE) 开源许可证。
