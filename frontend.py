from __future__ import annotations

import json
import os
import re
import uuid
import zipfile
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional, List, Iterator, Tuple

import pandas as pd
import streamlit as st
import pypdf
_PYPDF_OK = True



# -----------------------------
# Import your compiled LangGraph app
# -----------------------------
from langgraph.types import Command
from backend import app, PLATFORM_CONFIG, DEFAULT_PLATFORM


# -----------------------------
# Helpers
# -----------------------------
def safe_slug(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s or "blog"


def bundle_zip(md_text: str, md_filename: str, images_dir: Path) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(md_filename, md_text.encode("utf-8"))

        if images_dir.exists() and images_dir.is_dir():
            for p in images_dir.rglob("*"):
                if p.is_file():
                    z.write(p, arcname=str(p))
    return buf.getvalue()


def images_zip(images_dir: Path) -> Optional[bytes]:
    if not images_dir.exists() or not images_dir.is_dir():
        return None
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in images_dir.rglob("*"):
            if p.is_file():
                z.write(p, arcname=str(p))
    return buf.getvalue()


def try_stream(graph_app, inputs: Dict[str, Any]) -> Iterator[Tuple[str, Any]]:
    """
    Stream graph progress if available; else invoke.
    Yields ("updates"/"values"/"final", payload).
    """
    try:
        for step in graph_app.stream(inputs, stream_mode="updates"):
            yield ("updates", step)
        out = graph_app.invoke(inputs)
        yield ("final", out)
        return
    except Exception:
        pass

    try:
        for step in graph_app.stream(inputs, stream_mode="values"):
            yield ("values", step)
        out = graph_app.invoke(inputs)
        yield ("final", out)
        return
    except Exception:
        pass

    out = graph_app.invoke(inputs)
    yield ("final", out)


def extract_latest_state(current_state: Dict[str, Any], step_payload: Any) -> Dict[str, Any]:
    if isinstance(step_payload, dict):
        if len(step_payload) == 1 and isinstance(next(iter(step_payload.values())), dict):
            inner = next(iter(step_payload.values()))
            current_state.update(inner)
        else:
            current_state.update(step_payload)
    return current_state


# -----------------------------
# HITL graph runner
# -----------------------------
def run_graph_step(graph_app, inputs_or_command, config: Dict) -> tuple:
    """
    Stream the graph until it hits an interrupt() or finishes.
    Returns:
        ("interrupted", interrupt_payload, node_log)  — graph paused for human review
        ("done", final_state_dict, node_log)           — graph finished
        ("error", error_message, node_log)             — unrecoverable error
    """
    node_log: List[str] = []
    try:
        for chunk in graph_app.stream(inputs_or_command, config=config, stream_mode="updates"):
            if "__interrupt__" in chunk:
                interrupts = chunk["__interrupt__"]
                payload = interrupts[0].value if hasattr(interrupts[0], "value") else interrupts[0]
                return "interrupted", payload, node_log
            # Log node progress
            for node_name in chunk:
                if node_name not in node_log:
                    node_log.append(node_name)
        # Graph finished — read final state from checkpointer
        final = graph_app.get_state(config).values
        return "done", final, node_log
    except Exception as exc:
        return "error", str(exc), node_log


# -----------------------------
# Markdown renderer that supports local images
# -----------------------------
_MD_IMG_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)]+)\)")
_CAPTION_LINE_RE = re.compile(r"^\*(?P<cap>.+)\*$")


def _resolve_image_path(src: str) -> Path:
    src = src.strip().lstrip("./")
    return Path(src).resolve()


def render_markdown_with_local_images(md: str):
    matches = list(_MD_IMG_RE.finditer(md))
    if not matches:
        st.markdown(md, unsafe_allow_html=False)
        return

    parts: List[Tuple[str, str]] = []
    last = 0
    for m in matches:
        before = md[last : m.start()]
        if before:
            parts.append(("md", before))

        alt = (m.group("alt") or "").strip()
        src = (m.group("src") or "").strip()
        parts.append(("img", f"{alt}|||{src}"))
        last = m.end()

    tail = md[last:]
    if tail:
        parts.append(("md", tail))

    i = 0
    while i < len(parts):
        kind, payload = parts[i]

        if kind == "md":
            st.markdown(payload, unsafe_allow_html=False)
            i += 1
            continue

        alt, src = payload.split("|||", 1)

        caption = None
        if i + 1 < len(parts) and parts[i + 1][0] == "md":
            nxt = parts[i + 1][1].lstrip()
            if nxt.strip():
                first_line = nxt.splitlines()[0].strip()
                mcap = _CAPTION_LINE_RE.match(first_line)
                if mcap:
                    caption = mcap.group("cap").strip()
                    rest = "\n".join(nxt.splitlines()[1:])
                    parts[i + 1] = ("md", rest)

        if src.startswith("http://") or src.startswith("https://"):
            st.image(src, caption=caption or (alt or None), use_container_width=True)
        else:
            img_path = _resolve_image_path(src)
            if img_path.exists():
                st.image(str(img_path), caption=caption or (alt or None), use_container_width=True)
            else:
                st.warning(f"Image not found: `{src}` (looked for `{img_path}`)")

        i += 1


# -----------------------------
# ✅ NEW: Past blogs helpers
# -----------------------------
def list_past_blogs() -> List[Path]:
    """
    Returns .md files in current working directory, newest first.
    Filters out obvious non-blog markdown files if needed.
    """
    cwd = Path(".")
    files = [p for p in cwd.glob("*.md") if p.is_file()]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def read_md_file(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def extract_title_from_md(md: str, fallback: str) -> str:
    """
    Use first '# ' heading as title if present.
    """
    for line in md.splitlines():
        if line.startswith("# "):
            t = line[2:].strip()
            return t or fallback
    return fallback


# -----------------------------
# PDF text extraction
# -----------------------------
def extract_pdf_text(uploaded_files, max_words: int = 6000) -> tuple:
    """
    Extract text from a list of Streamlit UploadedFile objects.
    Returns (combined_text, list_of_filenames, list_of_errors).
    """
    if not _PYPDF_OK:
        return "", [], ["pypdf not installed — run: pip install pypdf"]

    texts, names, errors = [], [], []
    words_so_far = 0

    for f in (uploaded_files or []):
        names.append(f.name)
        try:
            reader = pypdf.PdfReader(f)
            pages_text = []
            for page in reader.pages:
                t = page.extract_text() or ""
                pages_text.append(t)
                words_so_far += len(t.split())
                if words_so_far >= max_words:
                    break
            texts.append(f"=== {f.name} ===\n" + "\n".join(pages_text))
        except Exception as exc:
            errors.append(f"{f.name}: {exc}")

        if words_so_far >= max_words:
            break  # stop reading more files once budget exhausted

    combined = "\n\n".join(texts)
    # Hard truncate to max_words
    words = combined.split()
    if len(words) > max_words:
        combined = " ".join(words[:max_words]) + "\n[...truncated to stay within context budget...]"

    return combined, names, errors


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="LangGraph Blog Writer", layout="wide")

st.title("Blog Writing Agent")

with st.sidebar:
    st.header("Generate New Blog")
    topic = st.text_area(
        "Topic",
        placeholder="e.g. 'How transformers work' or leave blank if uploading a PDF",
        height=100,
    )
    as_of = st.date_input("As-of date", value=date.today())

    # ── Target Audience ───────────────────────────────────────────────────
    st.markdown("**Target Audience**")
    _AUDIENCE_PRESETS = [
        "Beginners", "Junior Developers", "Senior Engineers",
        "Data Scientists", "Product Managers", "Executives",
        "Students", "General Public",
    ]
    audience_preset = st.selectbox(
        "Quick pick",
        ["(custom)"] + _AUDIENCE_PRESETS,
        index=0,
        label_visibility="collapsed",
    )
    target_audience = st.text_input(
        "Audience (free text)",
        value="" if audience_preset == "(custom)" else audience_preset,
        placeholder="e.g. 'senior Python engineers with ML background'",
        label_visibility="collapsed",
    )

    # ── PDF Source Documents ───────────────────────────────────────────────
    st.markdown("**Source PDFs** *(optional)*")
    uploaded_pdfs = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        help="Upload one or more PDFs. The LLM will use them as primary source material.",
    )
    if uploaded_pdfs:
        st.caption(f"📄 {len(uploaded_pdfs)} PDF(s) selected — text will be extracted before generation.")
        if not _PYPDF_OK:
            st.warning("⚠️ `pypdf` not installed. Run `pip install pypdf` then restart.")

    st.markdown("**Target Platform**")
    platform_names = list(PLATFORM_CONFIG.keys())
    platform = st.selectbox(
        "Platform",
        options=platform_names,
        index=platform_names.index(DEFAULT_PLATFORM),
        label_visibility="collapsed",
    )
    pcfg = PLATFORM_CONFIG[platform]
    st.caption(
        f"📝 {pcfg['description']}  \n"
        f"ℹ️ Optimal: **{pcfg['optimal_range']} words**  \n"
        f"🛑 Hard limit: **{pcfg['max_words']} words**"
    )

    st.markdown("**Human-in-the-Loop Checkpoints**")
    hitl_router = st.checkbox(
        "✋ Review routing & queries",
        value=False,
        help="Pause after the router decides mode and search queries, before research runs.",
    )
    hitl_plan = st.checkbox(
        "✋ Review blog plan",
        value=True,
        help="Pause after the orchestrator generates the plan, before workers write sections.",
    )
    hitl_sections = st.checkbox(
        "✋ Review written sections",
        value=False,
        help="Pause after all workers finish, before images are placed.",
    )

    run_btn = st.button("🚀 Generate Blog", type="primary")

    # ✅ NEW: Past blogs list (keeps everything else intact)
    st.divider()
    st.subheader("Past blogs")

    past_files = list_past_blogs()
    if not past_files:
        st.caption("No saved blogs found (*.md in current folder).")
        selected_md_file = None
    else:
        # Build labels from file name + (optional) parsed title
        options: List[str] = []
        file_by_label: Dict[str, Path] = {}
        for p in past_files[:50]:
            try:
                md_text = read_md_file(p)
                title = extract_title_from_md(md_text, p.stem)
            except Exception:
                title = p.stem
            label = f"{title}  ·  {p.name}"
            options.append(label)
            file_by_label[label] = p

        selected_label = st.radio(
            "Select a blog to load",
            options=options,
            index=0,
            label_visibility="collapsed",
        )
        selected_md_file = file_by_label.get(selected_label)

        if st.button("📂 Load selected blog"):
            if selected_md_file:
                md_text = read_md_file(selected_md_file)
                # Load into session_state as if it were a run output
                st.session_state["last_out"] = {
                    "plan": None,          # old files don't include plan
                    "evidence": [],        # old files don't include evidence
                    "image_specs": [],     # optional (not persisted)
                    "final": md_text,      # markdown body
                    "platform": DEFAULT_PLATFORM,
                }
                # also update the topic input to the title (best-effort) without changing UI
                st.session_state["topic_prefill"] = extract_title_from_md(md_text, selected_md_file.stem)

    

# Keep your topic input as-is; optionally prefill for next run after loading a blog
if "topic_prefill" in st.session_state and isinstance(st.session_state["topic_prefill"], str):
    # Do not mutate widgets; just keep as a hint.
    pass

# Storage for latest run
if "last_out" not in st.session_state:
    st.session_state["last_out"] = None

# HITL state
for _k, _v in {
    "hitl_interrupted": False,
    "hitl_interrupt_payload": None,
    "hitl_config": None,
    "hitl_node_log": [],
    "show_rethink_router": False,
    "show_rethink_plan": False,
    "show_rethink_sections": False,
}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# Layout
tab_plan, tab_evidence, tab_preview, tab_images, tab_sources, tab_logs = st.tabs(
    ["🧩 Plan", "🔎 Evidence", "📝 Markdown Preview", "🖼️ Images", "📄 Sources", "🧾 Logs"]
)

logs: List[str] = []


def log(msg: str):
    logs.append(msg)


# -------------------------------------------------------
# HITL review helpers
# -------------------------------------------------------
def _build_hitl_checkpoints() -> List[str]:
    pts = []
    if hitl_router:
        pts.append("router")
    if hitl_plan:
        pts.append("plan")
    if hitl_sections:
        pts.append("sections")
    return pts


def _do_run(inputs_or_command, config: Dict):
    """Run graph step, update session state, and rerun Streamlit."""
    with st.spinner("Running graph…"):
        status_result, payload, node_log = run_graph_step(app, inputs_or_command, config)

    st.session_state["hitl_node_log"].extend(node_log)

    if status_result == "interrupted":
        st.session_state["hitl_interrupted"] = True
        st.session_state["hitl_interrupt_payload"] = payload
        st.session_state["hitl_config"] = config
    elif status_result == "done":
        st.session_state["hitl_interrupted"] = False
        st.session_state["hitl_interrupt_payload"] = None
        st.session_state["last_out"] = payload
        st.session_state["hitl_config"] = None
        # target_audience is in State, sync it to session state for display
        if payload.get("target_audience"):
            st.session_state["_target_audience"] = payload["target_audience"]
    else:
        st.error(f"Graph error: {payload}")


# -------------------------------------------------------
# Fresh run trigger
# -------------------------------------------------------
if run_btn:
    if not topic.strip() and not uploaded_pdfs:
        st.warning("Please enter a topic or upload at least one PDF.")
        st.stop()

    # Extract PDF text before starting the graph
    _pdf_context, _pdf_names, _pdf_errors = extract_pdf_text(uploaded_pdfs)
    if _pdf_errors:
        for _err in _pdf_errors:
            st.warning(f"PDF extraction warning: {_err}")

    # If no topic given, derive one from the first PDF name
    _effective_topic = topic.strip() or (
        f"Summary and insights from: {', '.join(_pdf_names)}" if _pdf_names else "General blog"
    )

    thread_id = str(uuid.uuid4())
    config: Dict[str, Any] = {"configurable": {"thread_id": thread_id}}

    hitl_checkpoints = _build_hitl_checkpoints()

    inputs: Dict[str, Any] = {
        "topic": _effective_topic,
        "platform": platform,
        "target_audience": target_audience.strip() or "general readers",
        "pdf_context": _pdf_context,
        "mode": "",
        "needs_research": False,
        "queries": [],
        "evidence": [],
        "plan": None,
        "as_of": as_of.isoformat(),
        "recency_days": 7,
        "sections": [],
        "reviewed_sections": [],
        "merged_md": "",
        "md_with_placeholders": "",
        "image_specs": [],
        "final": "",
        "hitl_checkpoints": hitl_checkpoints,
        "rethink_node": "",
        "rethink_feedback": "",
    }

    # Store PDF names + audience for display even before graph finishes
    st.session_state["_pdf_names"] = _pdf_names
    st.session_state["_target_audience"] = target_audience.strip() or "general readers"

    # Reset HITL state for new run
    st.session_state["hitl_interrupted"] = False
    st.session_state["hitl_interrupt_payload"] = None
    st.session_state["hitl_node_log"] = []
    st.session_state["last_out"] = None
    st.session_state["show_rethink_router"] = False
    st.session_state["show_rethink_plan"] = False
    st.session_state["show_rethink_sections"] = False

    _do_run(inputs, config)
    st.rerun()


# -------------------------------------------------------
# HITL review UI (shown when graph is paused)
# -------------------------------------------------------
if st.session_state.get("hitl_interrupted") and st.session_state.get("hitl_interrupt_payload"):
    payload = st.session_state["hitl_interrupt_payload"]
    resume_config = st.session_state["hitl_config"]
    checkpoint = payload.get("checkpoint", "")

    st.divider()

    # --- Router review ---
    if checkpoint == "router":
        st.subheader("✋ Router Review")
        st.caption("The agent decided on a research mode and search queries. Edit below, then continue.")

        col1, col2 = st.columns([1, 2])
        with col1:
            edited_mode = st.selectbox(
                "Research mode",
                ["closed_book", "hybrid", "open_book"],
                index=["closed_book", "hybrid", "open_book"].index(payload.get("mode", "closed_book")),
            )
        with col2:
            st.metric("Recency window", f"{payload.get('recency_days', 7)} days")

        st.markdown("**Search queries** (one per line — edit or remove):")
        _queries_joined = "\n".join(payload.get("queries") or [])
        queries_text = st.text_area(
            "Queries",
            value=_queries_joined,
            height=160,
            label_visibility="collapsed",
        )

        c1, c2, c3 = st.columns(3)
        if c1.button("✅ Approve & Continue", type="primary", key="router_approve"):
            edited_queries = [q.strip() for q in queries_text.splitlines() if q.strip()]
            _do_run(
                Command(resume={"mode": edited_mode, "queries": edited_queries}),
                resume_config,
            )
            st.rerun()
        if c2.button("🔄 Rethink", key="router_rethink_toggle"):
            st.session_state["show_rethink_router"] = not st.session_state.get("show_rethink_router", False)
            st.rerun()
        if c3.button("❌ Abort run", key="router_abort"):
            st.session_state["hitl_interrupted"] = False
            st.session_state["hitl_interrupt_payload"] = None
            st.rerun()

        if st.session_state.get("show_rethink_router"):
            st.markdown("**Tell the router what to do differently:**")
            router_rethink_text = st.text_area(
                "Rethink instructions",
                placeholder="e.g. 'Use open_book mode and focus queries on recent benchmarks'",
                height=100,
                key="router_rethink_text",
                label_visibility="collapsed",
            )
            if st.button("🚀 Send Rethink", type="primary", key="router_rethink_send"):
                st.session_state["show_rethink_router"] = False
                _do_run(Command(resume={"rethink": True, "feedback": router_rethink_text}), resume_config)
                st.rerun()

    # --- Plan review ---
    elif checkpoint == "plan":
        st.subheader("✋ Plan Review")
        st.caption("The agent drafted a blog plan. Edit the title, meta, and tasks below, then continue.")

        plan_dict = payload.get("plan", {})
        tasks = plan_dict.get("tasks", [])

        edited_title = st.text_input("Blog title", value=plan_dict.get("blog_title", ""))
        col1, col2, col3 = st.columns(3)
        edited_audience = col1.text_input("Audience", value=plan_dict.get("audience", ""))
        edited_tone = col2.text_input("Tone", value=plan_dict.get("tone", ""))
        blog_kind_options = ["explainer", "tutorial", "news_roundup", "comparison", "system_design"]
        edited_kind = col3.selectbox(
            "Blog kind",
            blog_kind_options,
            index=blog_kind_options.index(plan_dict.get("blog_kind", "explainer")),
        )

        st.markdown("**Tasks** — expand each to edit:")
        edited_tasks = []
        for i, task in enumerate(tasks):
            with st.expander(f"Task {task.get('id')}: {task.get('title')}", expanded=False):
                t_title = st.text_input("Title", value=task.get("title", ""), key=f"t_title_{i}")
                t_goal = st.text_input("Goal", value=task.get("goal", ""), key=f"t_goal_{i}")
                t_words = st.number_input(
                    "Target words", value=task.get("target_words", 200),
                    min_value=60, max_value=800, step=10, key=f"t_words_{i}"
                )
                _bullets_joined = "\n".join(task.get("bullets") or [])
                t_bullets_raw = st.text_area(
                    "Bullets (one per line)",
                    value=_bullets_joined,
                    height=100,
                    key=f"t_bullets_{i}",
                )
                c1, c2, c3 = st.columns(3)
                t_research = c1.checkbox("Requires research", value=task.get("requires_research", False), key=f"t_res_{i}")
                t_citations = c2.checkbox("Requires citations", value=task.get("requires_citations", False), key=f"t_cit_{i}")
                t_code = c3.checkbox("Requires code", value=task.get("requires_code", False), key=f"t_code_{i}")

                edited_tasks.append({
                    "id": task.get("id"),
                    "title": t_title,
                    "goal": t_goal,
                    "target_words": int(t_words),
                    "bullets": [b.strip() for b in t_bullets_raw.splitlines() if b.strip()],
                    "tags": task.get("tags", []),
                    "requires_research": t_research,
                    "requires_citations": t_citations,
                    "requires_code": t_code,
                })

        c1, c2, c3 = st.columns(3)
        if c1.button("✅ Approve & Continue", type="primary", key="plan_approve"):
            edited_plan = {
                **plan_dict,
                "blog_title": edited_title,
                "audience": edited_audience,
                "tone": edited_tone,
                "blog_kind": edited_kind,
                "tasks": edited_tasks,
            }
            _do_run(Command(resume={"plan": edited_plan}), resume_config)
            st.rerun()
        if c2.button("🔄 Rethink", key="plan_rethink_toggle"):
            st.session_state["show_rethink_plan"] = not st.session_state.get("show_rethink_plan", False)
            st.rerun()
        if c3.button("❌ Abort run", key="plan_abort"):
            st.session_state["hitl_interrupted"] = False
            st.session_state["hitl_interrupt_payload"] = None
            st.rerun()

        if st.session_state.get("show_rethink_plan"):
            st.markdown("**Tell the planner what to do differently:**")
            plan_rethink_text = st.text_area(
                "Rethink instructions",
                placeholder="e.g. 'Make it more beginner-friendly, reduce to 5 sections, add a real-world case study section'",
                height=100,
                key="plan_rethink_text",
                label_visibility="collapsed",
            )
            if st.button("🚀 Send Rethink", type="primary", key="plan_rethink_send"):
                st.session_state["show_rethink_plan"] = False
                _do_run(Command(resume={"rethink": True, "feedback": plan_rethink_text}), resume_config)
                st.rerun()

    # --- Sections review ---
    elif checkpoint == "sections":
        st.subheader("✋ Sections Review")
        st.caption("All sections have been written. Edit any section below, then continue to image placement.")

        raw_sections = payload.get("sections", [])
        sorted_sections = sorted(raw_sections, key=lambda x: x[0])

        edited_sections = []
        for task_id, section_md in sorted_sections:
            with st.expander(f"Section {task_id}: {section_md.splitlines()[0][:60] if section_md else '(empty)'}", expanded=False):
                new_md = st.text_area(
                    "Section markdown",
                    value=section_md,
                    height=300,
                    key=f"section_{task_id}",
                    label_visibility="collapsed",
                )
                edited_sections.append((task_id, new_md))

        c1, c2, c3 = st.columns(3)
        if c1.button("✅ Approve & Continue", type="primary", key="sections_approve"):
            _do_run(Command(resume={"sections": edited_sections}), resume_config)
            st.rerun()
        if c2.button("🔄 Rethink", key="sections_rethink_toggle"):
            st.session_state["show_rethink_sections"] = not st.session_state.get("show_rethink_sections", False)
            st.rerun()
        if c3.button("❌ Abort run", key="sections_abort"):
            st.session_state["hitl_interrupted"] = False
            st.session_state["hitl_interrupt_payload"] = None
            st.rerun()

        if st.session_state.get("show_rethink_sections"):
            st.markdown("**Tell the writers what to change across ALL sections:**")
            sec_rethink_text = st.text_area(
                "Rethink instructions",
                placeholder="e.g. 'Too academic — use more conversational tone, add code examples, shorten the intro'",
                height=100,
                key="sections_rethink_text",
                label_visibility="collapsed",
            )
            if st.button("🚀 Send Rethink", type="primary", key="sections_rethink_send"):
                st.session_state["show_rethink_sections"] = False
                _do_run(Command(resume={"rethink": True, "feedback": sec_rethink_text}), resume_config)
                st.rerun()

    st.divider()

# Render last result (if any)
out = st.session_state.get("last_out")
if out:
    # --- Plan tab ---
    with tab_plan:
        st.subheader("Plan")
        plan_obj = out.get("plan")
        if not plan_obj:
            st.info("No plan found in output.")
        else:
            if hasattr(plan_obj, "model_dump"):
                plan_dict = plan_obj.model_dump()
            elif isinstance(plan_obj, dict):
                plan_dict = plan_obj
            else:
                plan_dict = json.loads(json.dumps(plan_obj, default=str))

            st.write("**Title:**", plan_dict.get("blog_title"))
            cols = st.columns(4)
            cols[0].write("**Audience:** " + str(plan_dict.get("audience")))
            cols[1].write("**Tone:** " + str(plan_dict.get("tone")))
            cols[2].write("**Blog kind:** " + str(plan_dict.get("blog_kind", "")))
            _ta = out.get("target_audience") or st.session_state.get("_target_audience") or ""
            if _ta:
                cols[3].write("**Target:** " + _ta)

            tasks = plan_dict.get("tasks", [])
            if tasks:
                df = pd.DataFrame(
                    [
                        {
                            "id": t.get("id"),
                            "title": t.get("title"),
                            "target_words": t.get("target_words"),
                            "requires_research": t.get("requires_research"),
                            "requires_citations": t.get("requires_citations"),
                            "requires_code": t.get("requires_code"),
                            "tags": ", ".join(t.get("tags") or []),
                        }
                        for t in tasks
                    ]
                ).sort_values("id")
                st.dataframe(df, use_container_width=True, hide_index=True)

                with st.expander("Task details"):
                    st.json(tasks)

    # --- Evidence tab ---
    with tab_evidence:
        st.subheader("Evidence")
        evidence = out.get("evidence") or []
        if not evidence:
            st.info("No evidence returned (maybe closed_book mode or no Tavily key/results).")
        else:
            rows = []
            for e in evidence:
                if hasattr(e, "model_dump"):
                    e = e.model_dump()
                rows.append(
                    {
                        "title": e.get("title"),
                        "published_at": e.get("published_at"),
                        "source": e.get("source"),
                        "url": e.get("url"),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # --- Preview tab ---
    with tab_preview:
        st.subheader("Markdown Preview")
        final_md = out.get("final") or ""
        if not final_md:
            st.warning("No final markdown found.")
        else:
            # --- Platform word-count badge ---
            word_count = len(final_md.split())
            _platform_key = out.get("platform") or DEFAULT_PLATFORM
            _pcfg = PLATFORM_CONFIG.get(_platform_key, PLATFORM_CONFIG[DEFAULT_PLATFORM])
            _max_w = _pcfg["max_words"]
            _pct = word_count / _max_w * 100
            _badge_color = "normal" if word_count <= _max_w else "inverse"
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Platform", _platform_key)
            col_b.metric("Word Count", f"{word_count:,}")
            col_c.metric(
                f"Limit ({_max_w:,} words)",
                f"{_pct:.0f}%",
                delta=f"{word_count - _max_w:+,} vs limit",
                delta_color=_badge_color,
            )
            if word_count > _max_w:
                st.warning(
                    f"⚠️ This blog exceeds the **{_platform_key}** word limit "
                    f"({word_count:,} / {_max_w:,} words). Consider trimming before publishing."
                )
            st.divider()
            render_markdown_with_local_images(final_md)

            plan_obj = out.get("plan")
            if hasattr(plan_obj, "blog_title"):
                blog_title = plan_obj.blog_title
            elif isinstance(plan_obj, dict):
                blog_title = plan_obj.get("blog_title", "blog")
            else:
                # fallback: parse from markdown title
                blog_title = extract_title_from_md(final_md, "blog")

            md_filename = f"{safe_slug(blog_title)}.md"
            st.download_button(
                "⬇️ Download Markdown",
                data=final_md.encode("utf-8"),
                file_name=md_filename,
                mime="text/markdown",
            )

            bundle = bundle_zip(final_md, md_filename, Path("images"))
            st.download_button(
                "📦 Download Bundle (MD + images)",
                data=bundle,
                file_name=f"{safe_slug(blog_title)}_bundle.zip",
                mime="application/zip",
            )

    # --- Images tab ---
    with tab_images:
        st.subheader("Images")
        specs = out.get("image_specs") or []
        images_dir = Path("images")

        if not specs and not images_dir.exists():
            st.info("No images generated for this blog.")
        else:
            if specs:
                st.write("**Image plan:**")
                st.json(specs)

            if images_dir.exists():
                files = [p for p in images_dir.iterdir() if p.is_file()]
                if not files:
                    st.warning("images/ exists but is empty.")
                else:
                    for p in sorted(files):
                        st.image(str(p), caption=p.name, use_container_width=True)

                z = images_zip(images_dir)
                if z:
                    st.download_button(
                        "⬇️ Download Images (zip)",
                        data=z,
                        file_name="images.zip",
                        mime="application/zip",
                    )

    # --- Sources tab ---
    with tab_sources:
        st.subheader("📄 Source Documents")
        _pdf_names_display = st.session_state.get("_pdf_names") or []
        _pdf_ctx = out.get("pdf_context") or ""
        _audience_display = (
            out.get("target_audience")
            or st.session_state.get("_target_audience")
            or ""
        )

        col_a, col_b = st.columns(2)
        col_a.metric("Target Audience", _audience_display or "general readers")
        col_b.metric("PDF docs loaded", len(_pdf_names_display))

        if _pdf_names_display:
            st.markdown("**Uploaded files:**")
            for fname in _pdf_names_display:
                st.markdown(f"- 📄 `{fname}`")
        else:
            st.info("No PDFs were uploaded for this blog run. Upload PDFs via the sidebar to ground the blog in specific documents.")

        if _pdf_ctx:
            word_count_pdf = len(_pdf_ctx.split())
            st.caption(f"Extracted text: **{word_count_pdf:,} words** fed into the LLM context.")
            with st.expander("Preview extracted text"):
                _preview_suffix = "\n\n[...truncated for preview...]" if len(_pdf_ctx) > 3000 else ""
                st.text(_pdf_ctx[:3000] + _preview_suffix)

    # --- Logs tab ---
    with tab_logs:
        st.subheader("Logs")
        if "logs" not in st.session_state:
            st.session_state["logs"] = []
        if logs:
            st.session_state["logs"].extend(logs)

        st.text_area("Event log", value="\n\n".join(st.session_state["logs"][-80:]), height=520)
else:
    st.info("Enter a topic and click **Generate Blog**.")