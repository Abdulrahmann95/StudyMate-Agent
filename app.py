import os, json, sqlite3
from pathlib import Path
from datetime import date, datetime, timedelta
from typing import Optional, Literal, List

import streamlit as st
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import AgentExecutor, create_structured_chat_agent
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

st.set_page_config(page_title="StudyMate Agent", page_icon="📚", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
if (BASE_DIR / "study_materials").exists():
    PROJECT_DIR = BASE_DIR
elif (BASE_DIR / "StudyMate Project" / "study_materials").exists():
    PROJECT_DIR = BASE_DIR / "StudyMate Project"
else:
    PROJECT_DIR = BASE_DIR

MATERIALS_DIR = PROJECT_DIR / "study_materials"
DB_PATH = PROJECT_DIR / "studymate.db"
CHROMA_DIR = PROJECT_DIR / "studymate_chroma"
MATERIALS_DIR.mkdir(parents=True, exist_ok=True)


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_database():
    with get_connection() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS plans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            details TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
        conn.execute("""
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plan_id INTEGER,
            title TEXT NOT NULL,
            subject TEXT NOT NULL,
            due_date TEXT,
            status TEXT NOT NULL DEFAULT 'Pending',
            priority TEXT NOT NULL DEFAULT 'Medium',
            created_at TEXT NOT NULL,
            FOREIGN KEY(plan_id) REFERENCES plans(id)
        )""")


init_database()


@st.cache_resource(show_spinner="جاري تجهيز ملفات المحاضرات (أول مرة بس بتاخد دقيقة)...")
def load_retriever():
    embeddings = HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-small",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    if CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir()):
        vector_store = Chroma(
            persist_directory=str(CHROMA_DIR),
            embedding_function=embeddings,
            collection_name="studymate_knowledge",
        )
        return vector_store.as_retriever(search_kwargs={"k": 4})

    documents = []
    for path in sorted(MATERIALS_DIR.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".pdf", ".docx", ".txt", ".md"}:
            continue
        try:
            if path.suffix.lower() == ".pdf":
                loaded = PyPDFLoader(str(path)).load()
            elif path.suffix.lower() == ".docx":
                loaded = Docx2txtLoader(str(path)).load()
            else:
                loaded = TextLoader(str(path), encoding="utf-8").load()
            for doc in loaded:
                doc.metadata["source"] = path.name
            documents.extend(loaded)
        except Exception:
            pass

    if not documents:
        return None

    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=120, add_start_index=True)
    chunks = splitter.split_documents(documents)
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_name="studymate_knowledge",
    )
    return vector_store.as_retriever(search_kwargs={"k": 4})


retriever = load_retriever()


class MaterialSearchInput(BaseModel):
    query: str = Field(..., min_length=3, description="Question or keywords to search in uploaded study materials.")


@tool("study_material_search", args_schema=MaterialSearchInput)
def study_material_search(query: str) -> str:
    """Search uploaded study documents with RAG. Use for questions about lecture slides, PDFs, and course notes."""
    if retriever is None:
        return "No study documents found in the study_materials folder."
    try:
        results = retriever.invoke(query)
        if not results:
            return "No relevant passages found in the uploaded study materials."
        output = []
        for i, doc in enumerate(results, 1):
            source = doc.metadata.get("source", "Unknown document")
            page = doc.metadata.get("page")
            page_label = f", page {page + 1}" if isinstance(page, int) else ""
            output.append(f"[Source {i}: {source}{page_label}]\n{doc.page_content.strip()}")
        return "\n\n---\n\n".join(output)
    except Exception as exc:
        return f"RAG search error: {type(exc).__name__}: {exc}"


class ScheduleInput(BaseModel):
    available_hours_per_day: float = Field(..., gt=0, le=24, description="Available study hours per day")
    start_date: str = Field(..., description="Start date in YYYY-MM-DD format")
    tasks: List[dict] = Field(
        ...,
        min_length=1,
        max_length=100,
        description='List of task dicts. Each dict MUST have keys: "subject" (str), "task" (str), "hours" (float), "due_date" ("YYYY-MM-DD"), "priority" ("Low"|"Medium"|"High").',
    )


def calculate_schedule(available_hours_per_day, start_date, tasks):
    start = date.fromisoformat(str(start_date))
    priority_weight = {"High": 3, "Medium": 2, "Low": 1}
    normalized = []
    for raw_task in tasks:
        t = raw_task.model_dump() if hasattr(raw_task, "model_dump") else dict(raw_task)
        task_name = t.get("task") or t.get("title") or t.get("name")
        subject = t.get("subject") or t.get("course") or task_name or "General"
        hours_val = (
            t.get("hours")
            or t.get("duration")
            or t.get("duration_hours")
            or t.get("estimated_hours")
            or t.get("estimated_duration")
        )
        due_str = t.get("due_date") or t.get("deadline") or t.get("due")
        priority = str(t.get("priority") or "Medium").capitalize()
        if priority not in priority_weight:
            priority = "Medium"

        if not task_name or hours_val is None or not due_str:
            raise ValueError(
                "Each task must include subject, task, hours, due_date (YYYY-MM-DD), and priority."
            )

        due = date.fromisoformat(str(due_str))
        if due < start:
            raise ValueError(f"Due date for {task_name} is before the start date.")

        normalized.append({
            "subject": str(subject),
            "task": str(task_name),
            "hours": float(hours_val),
            "due_date": str(due_str),
            "priority": priority,
            "_due": due,
        })

    normalized.sort(key=lambda x: (x["_due"], -priority_weight[x["priority"]]))

    schedule = {}
    for task in normalized:
        remaining = float(task["hours"])
        day = start
        while remaining > 1e-9 and day <= task["_due"]:
            key = day.isoformat()
            used = sum(item["hours"] for item in schedule.get(key, []))
            free = max(0.0, float(available_hours_per_day) - used)
            if free > 1e-9:
                allocated = min(free, remaining)
                schedule.setdefault(key, []).append({
                    "subject": task["subject"],
                    "task": task["task"],
                    "hours": round(allocated, 2),
                    "priority": task["priority"],
                })
                remaining -= allocated
            day += timedelta(days=1)
        if remaining > 1e-9:
            raise ValueError(
                f"Insufficient time for '{task['task']}' before {task['_due']}. "
                f"{remaining:.2f} hour(s) remain unscheduled."
            )
    return schedule


@tool("study_schedule_calculator", args_schema=ScheduleInput)
def study_schedule_calculator(available_hours_per_day: float, start_date: str, tasks: list) -> str:
    """Calculate a daily study schedule. Each item in tasks MUST be a dict with keys: subject, task, hours, due_date (YYYY-MM-DD), priority (Low/Medium/High)."""
    try:
        schedule = calculate_schedule(available_hours_per_day, start_date, tasks)
        lines = ["Calculated study schedule:"]
        for day, items in sorted(schedule.items()):
            lines.append(f"\n{day}")
            for item in items:
                lines.append(
                    f"- {item['subject']}: {item['task']} — {item['hours']} hour(s), {item['priority']} priority"
                )
        total = sum(x["hours"] for items in schedule.values() for x in items)
        lines.append(f"\nTotal allocated: {total:.2f} hours.")
        return "\n".join(lines)
    except Exception as exc:
        return f"Schedule calculation failed: {type(exc).__name__}: {exc}"


class TaskPlanManagerInput(BaseModel):
    action: Literal["create_plan", "list_plans", "get_plan", "add_task", "list_tasks", "update_task", "delete_task"]
    plan_id: Optional[int] = Field(default=None, gt=0)
    plan_name: Optional[str] = None
    details: Optional[str] = None
    task_id: Optional[int] = Field(default=None, gt=0)
    title: Optional[str] = None
    subject: Optional[str] = None
    due_date: Optional[str] = None
    status: Optional[Literal["Pending", "Completed"]] = None
    priority: Optional[Literal["Low", "Medium", "High"]] = None


def execute_pending_action(pending):
    action = pending["action"]
    p = pending["params"]
    with get_connection() as conn:
        if action == "create_plan":
            cur = conn.execute(
                "INSERT INTO plans(name,details,created_at) VALUES(?,?,?)",
                (p["plan_name"], p["details"], datetime.now().isoformat(timespec="seconds")),
            )
            return f"تم حفظ الخطة بنجاح (Plan ID: {cur.lastrowid})."
        if action == "add_task":
            cur = conn.execute(
                "INSERT INTO tasks(plan_id,title,subject,due_date,status,priority,created_at) VALUES(?,?,?,?,?,?,?)",
                (
                    p["plan_id"], p["title"], p["subject"], p["due_date"],
                    p["status"], p["priority"], datetime.now().isoformat(timespec="seconds"),
                ),
            )
            return f"تم إضافة المهمة بنجاح (Task ID: {cur.lastrowid})."
        if action == "update_task":
            conn.execute(
                "UPDATE tasks SET title=?,subject=?,due_date=?,status=?,priority=? WHERE id=?",
                (p["title"], p["subject"], p["due_date"], p["status"], p["priority"], p["task_id"]),
            )
            return f"تم تعديل المهمة رقم {p['task_id']} بنجاح."
        if action == "delete_task":
            conn.execute("DELETE FROM tasks WHERE id=?", (p["task_id"],))
            return f"تم حذف المهمة رقم {p['task_id']} بنجاح."
    return "تم التنفيذ."


@tool("task_plan_manager", args_schema=TaskPlanManagerInput)
def task_plan_manager(
    action: str,
    plan_id: Optional[int] = None,
    plan_name: Optional[str] = None,
    details: Optional[str] = None,
    task_id: Optional[int] = None,
    title: Optional[str] = None,
    subject: Optional[str] = None,
    due_date: Optional[str] = None,
    status: Optional[str] = None,
    priority: Optional[str] = None,
) -> str:
    """Create, retrieve, update, or delete saved study plans and tasks. Write actions require user confirmation via the UI button."""
    try:
        with get_connection() as conn:
            if action == "list_plans":
                rows = conn.execute("SELECT * FROM plans ORDER BY id DESC").fetchall()
                return json.dumps([dict(r) for r in rows], ensure_ascii=False, indent=2) if rows else "No saved plans."

            if action in ("get_plan", "list_tasks"):
                if not plan_id:
                    return "Provide plan_id."
                plan = conn.execute("SELECT * FROM plans WHERE id=?", (plan_id,)).fetchone()
                if not plan:
                    return f"Plan {plan_id} was not found."
                tasks = conn.execute("SELECT * FROM tasks WHERE plan_id=? ORDER BY id", (plan_id,)).fetchall()
                return json.dumps({"plan": dict(plan), "tasks": [dict(t) for t in tasks]}, ensure_ascii=False, indent=2)

            if action == "create_plan":
                if not plan_name or not details:
                    return "Provide plan_name and details."
                st.session_state["pending_action"] = {
                    "action": "create_plan",
                    "description": f"حفظ خطة جديدة باسم: {plan_name}",
                    "params": {"plan_name": plan_name, "details": details},
                }
                return "CONFIRMATION REQUIRED: Ask the user to click the Confirm (YES) button shown below to save this plan."

            if action == "add_task":
                if not plan_id or not title or not subject:
                    return "Provide plan_id, title, and subject."
                if due_date:
                    date.fromisoformat(due_date)
                st.session_state["pending_action"] = {
                    "action": "add_task",
                    "description": f"إضافة مهمة '{title}' ({subject}) للخطة رقم {plan_id}",
                    "params": {
                        "plan_id": plan_id, "title": title, "subject": subject,
                        "due_date": due_date, "status": status or "Pending", "priority": priority or "Medium",
                    },
                }
                return "CONFIRMATION REQUIRED: Ask the user to click the Confirm (YES) button shown below to add this task."

            if action == "update_task":
                if not task_id:
                    return "Provide task_id."
                old = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
                if not old:
                    return f"Task {task_id} was not found."
                values = {
                    "task_id": task_id,
                    "title": title if title is not None else old["title"],
                    "subject": subject if subject is not None else old["subject"],
                    "due_date": due_date if due_date is not None else old["due_date"],
                    "status": status if status is not None else old["status"],
                    "priority": priority if priority is not None else old["priority"],
                }
                if values["due_date"]:
                    date.fromisoformat(values["due_date"])
                st.session_state["pending_action"] = {
                    "action": "update_task",
                    "description": f"تعديل المهمة رقم {task_id}: {values['title']} ({values['status']})",
                    "params": values,
                }
                return "CONFIRMATION REQUIRED: Ask the user to click the Confirm (YES) button shown below to update this task."

            if action == "delete_task":
                if not task_id:
                    return "Provide task_id."
                old = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
                if not old:
                    return f"Task {task_id} was not found."
                st.session_state["pending_action"] = {
                    "action": "delete_task",
                    "description": f"حذف المهمة رقم {task_id}: {old['title']}",
                    "params": {"task_id": task_id},
                }
                return "CONFIRMATION REQUIRED: Ask the user to click the Confirm (YES) button shown below to delete this task."

            return "Unsupported action."
    except Exception as exc:
        return f"Task manager error: {type(exc).__name__}: {exc}"


@st.cache_resource
def build_agent(api_key: str):
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0,
        google_api_key=api_key,
    )
    tools = [study_material_search, study_schedule_calculator, task_plan_manager]
    system_instructions = """You are StudyMate, an autonomous study planning agent.

Understand the student's goal, ask for missing essential information,
and independently choose whether and which tool to call.

Tool usage:
- Use study_schedule_calculator for schedule calculations. Pass tasks as a list of dicts with keys: subject, task, hours, due_date (YYYY-MM-DD), priority (Low/Medium/High).
- Use task_plan_manager for saved plans and tasks.
- Use study_material_search only for questions about uploaded study documents.

Rules:
- Never invent facts from study files.
- Include source filenames returned by RAG.
- Never claim a database change succeeded if the tool returned CONFIRMATION REQUIRED; instead tell the user to click the Confirm (YES) button.
- Explain tool errors, empty results, and insufficient time clearly.

You have access to the following tools:

{tools}

Use a json blob to specify a tool by providing an action key (tool name) and an action_input key (tool input as a JSON object).
Valid "action" values: "Final Answer" or {tool_names}

Provide only ONE action per $JSON_BLOB, as shown:

<<<json
{{
  "action": "$TOOL_NAME",
  "action_input": $INPUT
}}
<<<

Follow this format:

Question: input question to answer
Thought: consider previous and subsequent steps
Action:
<<<json
$JSON_BLOB
<<<
Observation: action result
... (repeat Thought/Action/Observation N times)
Thought: I know what to respond
Action:
<<<json
{{
  "action": "Final Answer",
  "action_input": "Final response to human"
}}
<<<

Begin! Reminder to ALWAYS respond with a valid json blob of a single action.""".replace("<<<", "`" * 3)

    human_template = """{input}

{agent_scratchpad}
(reminder to respond in a JSON blob no matter what)"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_instructions),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", human_template),
    ])
    agent = create_structured_chat_agent(llm=llm, tools=tools, prompt=prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        max_iterations=5,
        handle_parsing_errors=True,
        return_intermediate_steps=True,
    )


if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pending_action" not in st.session_state:
    st.session_state.pending_action = None

with st.sidebar:
    st.title("📚 StudyMate")
    st.caption("Autonomous Study Planning Agent")

    api_key = st.text_input(
        "Gemini API Key",
        value=os.getenv("GOOGLE_API_KEY", ""),
        type="password",
    ).strip()

    pdf_count = len(list(MATERIALS_DIR.glob("*.pdf")))
    with get_connection() as conn:
        plans_count = conn.execute("SELECT COUNT(*) FROM plans").fetchone()[0]
        tasks_count = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]

    col1, col2, col3 = st.columns(3)
    col1.metric("الملفات", pdf_count)
    col2.metric("الخطط", plans_count)
    col3.metric("المهام", tasks_count)

    if pdf_count == 0:
        st.error("ملفات المحاضرات مش ظاهرة؛ اتأكد إن app.py محطوط جنب فولدر study_materials.")

    st.divider()
    st.subheader("أمثلة سريعة للتجربة")
    quick_prompt = None
    if st.button("🔍 بحث في المحاضرات", use_container_width=True):
        quick_prompt = "Search my uploaded materials for logistic regression."
    if st.button("📅 عمل جدول مذاكرة", use_container_width=True):
        quick_prompt = "Create a study schedule starting 2026-12-24. I can study 3 hours per day. Tasks: Database revision (4 hours, due 2026-12-27, High priority) and AI revision (3 hours, due 2026-12-29, Medium priority)."
    if st.button("📋 عرض الخطط المحفوظة", use_container_width=True):
        quick_prompt = "Show my saved plans."

    st.divider()
    if st.button("🗑️ مسح المحادثة", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.session_state.pending_action = None
        st.rerun()

st.header("🤖 StudyMate — المساعد الذكي لتنظيم المذاكرة")

if not api_key:
    st.warning("حط الـ Gemini API Key في القائمة الجانبية على الشمال عشان تبدأ.")
    st.stop()

agent_executor = build_agent(api_key)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("steps"):
            with st.expander("عرض الأدوات المستخدمة"):
                for step in msg["steps"]:
                    st.markdown(f"**الأداة:** `{step['tool']}`")
                    st.code(step["input"], language="json")

if st.session_state.pending_action:
    st.warning(f"⚠️ **مطلوب تأكيد قبل التعديل في قاعدة البيانات:** {st.session_state.pending_action['description']}")
    c1, c2 = st.columns(2)
    if c1.button("✅ تأكيد الحفظ (YES)", type="primary", use_container_width=True):
        res_msg = execute_pending_action(st.session_state.pending_action)
        st.session_state.pending_action = None
        st.session_state.messages.append({"role": "assistant", "content": f"✅ {res_msg}"})
        st.session_state.chat_history.append(AIMessage(content=res_msg))
        st.rerun()
    if c2.button("❌ إلغاء", use_container_width=True):
        st.session_state.pending_action = None
        st.session_state.messages.append({"role": "assistant", "content": "❌ تم إلغاء العملية ولم يتم حفظ أي تغيير."})
        st.rerun()

user_input = st.chat_input("اكتب سؤالك عن المحاضرات أو اطلب جدول مذاكرة...") or quick_prompt

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("StudyMate بيفكر وبيختار الأداة المناسبة..."):
            try:
                result = agent_executor.invoke({
                    "input": user_input.strip(),
                    "chat_history": st.session_state.chat_history,
                })
                answer = result.get("output", "No response generated.")
                if not isinstance(answer, str):
                    answer = json.dumps(answer, ensure_ascii=False, indent=2)

                steps = []
                for action, _ in result.get("intermediate_steps", []):
                    steps.append({
                        "tool": getattr(action, "tool", "unknown"),
                        "input": json.dumps(getattr(action, "tool_input", ""), ensure_ascii=False, indent=2),
                    })

                st.markdown(answer)
                if steps:
                    with st.expander("عرض الأدوات المستخدمة"):
                        for step in steps:
                            st.markdown(f"**الأداة:** `{step['tool']}`")
                            st.code(step["input"], language="json")

                st.session_state.messages.append({"role": "assistant", "content": answer, "steps": steps})
                st.session_state.chat_history.extend([
                    HumanMessage(content=user_input.strip()),
                    AIMessage(content=answer),
                ])
                st.session_state.chat_history = st.session_state.chat_history[-12:]
                if st.session_state.pending_action:
                    st.rerun()
            except Exception as exc:
                st.error(f"حصل خطأ: {type(exc).__name__}: {exc}")
