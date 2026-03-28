from __future__ import annotations

import operator
import os
import re
from datetime import date, timedelta
from pathlib import Path
from typing import TypedDict, List, Optional, Literal, Annotated

from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langchain_openai import ChatOpenAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
from langgraph.types import interrupt
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# ============================================================
# Blog Writer (Router → (Research?) → Orchestrator → Workers → ReducerWithImages)
# Patches image capability using your 3-node reducer flow:
#   merge_content -> decide_images -> generate_and_place_images
# ============================================================


# -----------------------------
# 1) Schemas
# -----------------------------
class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(..., description="One sentence describing what the reader should do/understand.")
    bullets: List[str] = Field(..., min_length=3, max_length=6)
    target_words: int = Field(..., description="Target words (120–550).")

    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]


class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None  # ISO "YYYY-MM-DD" preferred
    snippet: Optional[str] = None
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    reason: str
    queries: List[str] = Field(default_factory=list)
    max_results_per_query: int = Field(5)


class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)


# ---- Image planning schema (ported from your image flow) ----
class ImageSpec(BaseModel):
    placeholder: str = Field(..., description="e.g. [[IMAGE_1]]")
    filename: str = Field(..., description="Save under images/, e.g. qkv_flow.png")
    alt: str
    caption: str
    prompt: str = Field(..., description="Prompt to send to the image model.")
    size: Literal["1024x1024", "1024x1536", "1536x1024"] = "1024x1024"
    quality: Literal["low", "medium", "high"] = "medium"


class GlobalImagePlan(BaseModel):
    md_with_placeholders: str
    images: List[ImageSpec] = Field(default_factory=list)

# -------------------------------------------------------
# Platform publishing targets with word-limit constraints
# -------------------------------------------------------
PLATFORM_CONFIG: dict = {
    "LinkedIn": {
        "max_words": 1300,
        "optimal_range": "700–1300",
        "char_limit": 3000,
        "description": "Professional network post (3 000 char limit).",
        "tone_hint": "professional, insightful, first-person storytelling",
    },
    "Twitter / X (Thread)": {
        "max_words": 500,
        "optimal_range": "300–500",
        "char_limit": None,
        "description": "Tweet thread — punchy, scannable.",
        "tone_hint": "concise, punchy, numbered-thread style",
    },
    "Medium": {
        "max_words": 2500,
        "optimal_range": "1500–2500",
        "char_limit": None,
        "description": "Long-form blogging platform.",
        "tone_hint": "narrative, deep-dive, storytelling",
    },
    "Dev.to": {
        "max_words": 2000,
        "optimal_range": "1000–2000",
        "char_limit": None,
        "description": "Developer-focused community blog.",
        "tone_hint": "technical, practical, code-heavy",
    },
    "Substack": {
        "max_words": 3000,
        "optimal_range": "1500–3000",
        "char_limit": None,
        "description": "Newsletter / long-form subscriber post.",
        "tone_hint": "editorial, opinionated, subscriber-focused",
    },
    "Personal Blog": {
        "max_words": 3000,
        "optimal_range": "1000–3000",
        "char_limit": None,
        "description": "No platform constraints — go as long as needed.",
        "tone_hint": "flexible",
    },
}

DEFAULT_PLATFORM = "Personal Blog"


class State(TypedDict):
    topic: str

    # platform target
    platform: str  # key into PLATFORM_CONFIG

    # audience & source docs
    target_audience: str   # e.g. "senior engineers", "beginners", "product managers"
    pdf_context: str       # concatenated extracted text from uploaded PDFs (empty = no docs)

    # routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]

    # recency
    as_of: str
    recency_days: int

    # workers
    sections: Annotated[List[tuple[int, str]], operator.add]  # (task_id, section_md)

    # reducer/image
    merged_md: str
    md_with_placeholders: str
    image_specs: List[dict]

    final: str

    # HITL
    hitl_checkpoints: List[str]       # e.g. ["router", "plan", "sections"]
    reviewed_sections: List           # set by sections_review when user edits sections
    rethink_node: str                 # node to loop back to ("" = no rethink)
    rethink_feedback: str             # user's rethink instructions


# -----------------------------
# 2) LLM
# -----------------------------
llm = ChatOpenAI(
    model='gpt-4o-mini',
    temperature=0.2
)


# -----------------------------
# 3) Router
# -----------------------------
ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Note: If PDF source documents are provided, prefer closed_book or hybrid mode unless the topic also needs very current data not in the documents.

Modes:
- closed_book (needs_research=false): evergreen concepts.
- hybrid (needs_research=true): evergreen + needs up-to-date examples/tools/models.
- open_book (needs_research=true): volatile weekly/news/"latest"/pricing/policy.

If needs_research=true:
- Output 3–10 high-signal, scoped queries.
- For open_book weekly roundup, include queries reflecting last 7 days.
"""

def router_node(state: State) -> dict:
    decider = llm.with_structured_output(RouterDecision)
    rethink_hint = state.get("rethink_feedback") or ""
    hint_block = f"\n\nUser rethink feedback: {rethink_hint}" if rethink_hint else ""
    decision = decider.invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=(
                f"Topic: {state['topic']}\n"
                f"As-of date: {state['as_of']}\n"
                f"Target audience: {state.get('target_audience') or 'general'}\n"
                + (f"PDF source docs provided: YES ({len((state.get('pdf_context') or '').split())} words extracted)\n"
                   if state.get('pdf_context') else "PDF source docs: none\n")
                + hint_block
            )),
        ]
    )

    if decision.mode == "open_book":
        recency_days = 7
    elif decision.mode == "hybrid":
        recency_days = 45
    else:
        recency_days = 3650

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
        "recency_days": recency_days,
        "rethink_node": "",
        "rethink_feedback": "",
    }

def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"

# -----------------------------
# 4) Research (Tavily)
# -----------------------------
def _tavily_search(query: str, max_results: int = 5) -> List[dict]:
    if not os.getenv("TAVILY_API_KEY"):
        return "Tavily API Key Error"
    try:
        from langchain_community.tools.tavily_search import TavilySearchResults  # type: ignore
        tool = TavilySearchResults(max_results=max_results)
        results = tool.invoke({"query": query})
        out: List[dict] = []
        for r in results or []:
            out.append(
                {
                    "title": r.get("title") or "",
                    "url": r.get("url") or "",
                    "snippet": r.get("content") or r.get("snippet") or "",
                    "published_at": r.get("published_date") or r.get("published_at"),
                    "source": r.get("source"),
                }
            )
        return out
    except Exception:
        return "Tavily Error"

def _iso_to_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except Exception:
        return None

RESEARCH_SYSTEM = """You are a research synthesizer.

Given raw web search results, produce EvidenceItem objects.

Rules:
- Only include items with a non-empty url.
- Prefer relevant + authoritative sources.
- Normalize published_at to ISO YYYY-MM-DD if reliably inferable; else null (do NOT guess).
- Keep snippets short.
- Deduplicate by URL.
"""

def research_node(state: State) -> dict:
    queries = (state.get("queries") or [])[:10]
    raw: List[dict] = []
    for q in queries:
        raw.extend(_tavily_search(q, max_results=6))

    if not raw:
        return {"evidence": []}

    extractor = llm.with_structured_output(EvidencePack)
    pack = extractor.invoke(
        [
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(
                content=(
                    f"As-of date: {state['as_of']}\n"
                    f"Recency days: {state['recency_days']}\n\n"
                    f"Raw results:\n{raw}"
                )
            ),
        ]
    )

    dedup = {}
    for e in pack.evidence:
        if e.url:
            dedup[e.url] = e
    evidence = list(dedup.values())

    if state.get("mode") == "open_book":
        as_of = date.fromisoformat(state["as_of"])
        cutoff = as_of - timedelta(days=int(state["recency_days"]))
        evidence = [e for e in evidence if (d := _iso_to_date(e.published_at)) and d >= cutoff]

    return {"evidence": evidence}

# -----------------------------
# 5) Orchestrator (Plan)
# -----------------------------
ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Produce a highly actionable outline for a technical blog post.

Requirements:
- Set audience in the Plan to exactly match the provided target_audience (do not generalise it).
- If PDF source documents are provided, treat them as the PRIMARY source — base the blog on their content, structure, and key insights rather than general knowledge.
- Tailor vocabulary, depth, and examples to the target_audience.

More requirements:
- 5-9 tasks, each with goal + 3-6 bullets + target_words.
- Tags are flexible; do not force a fixed taxonomy.
- CRITICAL: The SUM of all task target_words MUST NOT exceed the platform_max_words provided.
  Distribute the word budget proportionally. For tight budgets (<= 500 words total), use only 3-4 tasks.

Grounding:
- closed_book: evergreen, no evidence dependence.
- hybrid: use evidence for up-to-date examples; mark those tasks requires_research=True and requires_citations=True.
- open_book: weekly/news roundup:
  - Set blog_kind="news_roundup"
  - No tutorial content unless requested
  - If evidence is weak, plan should explicitly reflect that (don't invent events).

Output must match Plan schema.
"""

def orchestrator_node(state: State) -> dict:
    planner = llm.with_structured_output(Plan)
    mode = state.get("mode", "closed_book")
    evidence = state.get("evidence", [])
    platform = state.get("platform") or DEFAULT_PLATFORM
    pcfg = PLATFORM_CONFIG.get(platform, PLATFORM_CONFIG[DEFAULT_PLATFORM])

    forced_kind = "news_roundup" if mode == "open_book" else None

    rethink_hint = state.get("rethink_feedback") or ""
    hint_block = f"\nUser rethink feedback (incorporate this): {rethink_hint}" if rethink_hint else ""
    plan = planner.invoke(
        [
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Target audience: {state.get('target_audience') or 'general readers'}\n"
                    f"Mode: {mode}\n"
                    f"Platform: {platform}\n"
                    f"Platform description: {pcfg['description']}\n"
                    f"Platform tone hint: {pcfg['tone_hint']}\n"
                    f"platform_max_words: {pcfg['max_words']} "
                    f"(optimal range: {pcfg['optimal_range']})\n"
                    f"As-of: {state['as_of']} (recency_days={state['recency_days']})\n"
                    f"{'Force blog_kind=news_roundup' if forced_kind else ''}\n"
                    f"{hint_block}\n"
                    + (f"PDF SOURCE DOCUMENTS (use as primary material):\n{(state.get('pdf_context') or '')[:6000]}\n\n"
                       if state.get('pdf_context') else "")
                    + f"Web Evidence:\n{[e.model_dump() for e in evidence][:16]}"
                )
            ),
        ]
    )
    if forced_kind:
        plan.blog_kind = "news_roundup"

    # Hard-clamp: ensure tasks never bust the platform word budget
    max_words = pcfg["max_words"]
    total = sum(t.target_words for t in plan.tasks)
    if total > max_words:
        scale = max_words / total
        for t in plan.tasks:
            t.target_words = max(60, int(t.target_words * scale))

    return {"plan": plan, "rethink_node": "", "rethink_feedback": ""}


# -----------------------------
# 6) Fanout
# -----------------------------
def fanout(state: State):
    assert state["plan"] is not None
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "as_of": state["as_of"],
                "recency_days": state["recency_days"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
                "platform": state.get("platform") or DEFAULT_PLATFORM,
                "rethink_feedback": state.get("rethink_feedback") or "",
                "target_audience": state.get("target_audience") or "general readers",
                "pdf_context": state.get("pdf_context") or "",
            },
        )
        for task in state["plan"].tasks
    ]

# -----------------------------
# 7) Worker
# -----------------------------
WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Constraints:
- Cover ALL bullets in order.
- Target words ±15% of the given target_words.
- STRICT WORD LIMIT: Never exceed target_words by more than 15%. The section must fit the platform budget.
- Output only section markdown starting with "## <Section Title>".

Audience awareness:
- Calibrate vocabulary, depth, and examples precisely to the target_audience provided.
- Beginners: define every term, use analogies, avoid jargon.
- Developers/Engineers: prefer precise technical language and code.
- Executives/PMs: lead with business impact, keep technical depth light.
- Students: use examples and step-by-step reasoning.

PDF source documents:
- If PDF_CONTEXT is provided, it is the PRIMARY source. Ground facts, examples, and claims in it.
- Quote or paraphrase the document where relevant; cite it as "(from source doc)".
- Do NOT invent facts not present in the PDF or in the Evidence URLs.

Platform awareness:
- Adapt style/tone to match the target platform provided.
- For Twitter/X threads: use very short paragraphs, numbered points, no code blocks.
- For LinkedIn: professional tone, first-person hook, end with a takeaway.
- For Medium/Substack: narrative flow, subheadings are fine, storytelling encouraged.
- For Dev.to: technical depth, code snippets welcome.

Scope guard:
- If blog_kind=="news_roundup", do NOT drift into tutorials (scraping/RSS/how to fetch).
  Focus on events + implications.

Grounding:
- If mode=="open_book": do not introduce any specific event/company/model/funding/policy claim unless supported by provided Evidence URLs.
  For each supported claim, attach a Markdown link ([Source](URL)).
  If unsupported, write "Not found in provided sources."
- If requires_citations==true (hybrid tasks): cite Evidence URLs for external claims.

Code:
- If requires_code==true, include at least one minimal snippet.
"""

def worker_node(payload: dict) -> dict:
    task = Task(**payload["task"])
    plan = Plan(**payload["plan"])
    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]

    bullets_text = "\n- " + "\n- ".join(task.bullets)
    evidence_text = "\n".join(
        f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}"
        for e in evidence[:20]
    )

    section_md = llm.invoke(
        [
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog title: {plan.blog_title}\n"
                    f"Audience: {plan.audience}\n"
                    f"Target audience (calibrate depth & tone to this): {payload.get('target_audience', 'general readers')}\n"
                    f"Tone: {plan.tone}\n"
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Constraints: {plan.constraints}\n"
                    f"Topic: {payload['topic']}\n"
                    f"Platform: {payload.get('platform', DEFAULT_PLATFORM)}\n"
                    f"Mode: {payload.get('mode')}\n"
                    f"As-of: {payload.get('as_of')} (recency_days={payload.get('recency_days')})\n"
                    f"{('User rethink feedback (rewrite with this in mind): ' + payload['rethink_feedback']) if payload.get('rethink_feedback') else ''}\n"
                    + (f"PDF_CONTEXT (primary source — ground your writing in this):\n{payload.get('pdf_context', '')[:3000]}\n\n"
                       if payload.get('pdf_context') else "\n")
                    + f"Section title: {task.title}\n"
                    f"Goal: {task.goal}\n"
                    f"Target words: {task.target_words}\n"
                    f"Tags: {task.tags}\n"
                    f"requires_research: {task.requires_research}\n"
                    f"requires_citations: {task.requires_citations}\n"
                    f"requires_code: {task.requires_code}\n"
                    f"Bullets:{bullets_text}\n\n"
                    f"Evidence (ONLY cite these URLs):\n{evidence_text}\n"
                )
            ),
        ]
    ).content.strip()

    return {"sections": [(task.id, section_md)]}

# ============================================================
# 8) ReducerWithImages (subgraph)
#    merge_content -> decide_images -> generate_and_place_images
# ============================================================
def merge_content(state: State) -> dict:
    plan = state["plan"]
    if plan is None:
        raise ValueError("merge_content called without plan.")
    # Prefer reviewed_sections (set by HITL edit), else raw accumulated sections
    raw = state.get("reviewed_sections") or state["sections"]
    # Deduplicate by task_id, keeping the LAST (freshest) version — handles rethink re-runs
    seen: dict = {}
    for task_id, md in raw:
        seen[task_id] = md
    ordered_sections = [seen[k] for k in sorted(seen.keys())]
    body = "\n\n".join(ordered_sections).strip()
    merged_md = f"# {plan.blog_title}\n\n{body}\n"
    return {"merged_md": merged_md}


DECIDE_IMAGES_SYSTEM = """You are an expert technical editor.
Decide if images/diagrams are needed for THIS blog.

Rules:
- Max 3 images total.
- Each image must materially improve understanding (diagram/flow/table-like visual).
- Insert placeholders exactly: [[IMAGE_1]], [[IMAGE_2]], [[IMAGE_3]].
- If no images needed: md_with_placeholders must equal input and images=[].
- Avoid decorative images; prefer technical diagrams with short labels.
Return strictly GlobalImagePlan.
"""

def decide_images(state: State) -> dict:
    planner = llm.with_structured_output(GlobalImagePlan)
    merged_md = state["merged_md"]
    plan = state["plan"]
    assert plan is not None

    image_plan = planner.invoke(
        [
            SystemMessage(content=DECIDE_IMAGES_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Topic: {state['topic']}\n\n"
                    "Insert placeholders + propose image prompts.\n\n"
                    f"{merged_md}"
                )
            ),
        ]
    )

    return {
        "md_with_placeholders": image_plan.md_with_placeholders,
        "image_specs": [img.model_dump() for img in image_plan.images],
    }


def _gemini_generate_image_bytes(prompt: str) -> bytes:
    """
    Returns raw image bytes generated by Gemini.
    Requires: pip install google-genai
    Env var: GOOGLE_API_KEY
    """
    import os
    from huggingface_hub import InferenceClient

    api_key = os.environ.get("HF_TOKEN")
    if not api_key:
        raise RuntimeError("HF_TOKEN is not set.")

    client = InferenceClient(
    provider="fal-ai",
    api_key=api_key,
    )

    resp = client.text_to_image(
    prompt,
    model="black-forest-labs/FLUX.1-dev",
    )

    # Depending on SDK version, parts may hang off resp.candidates[0].content.parts
    parts = getattr(resp, "parts", None)
    if not parts and getattr(resp, "candidates", None):
        try:
            parts = resp.candidates[0].content.parts
        except Exception:
            parts = None

    if not parts:
        raise RuntimeError("No image content returned (safety/quota/SDK change).")

    for part in parts:
        inline = getattr(part, "inline_data", None)
        if inline and getattr(inline, "data", None):
            return inline.data

    raise RuntimeError("No inline image bytes found in response.")


def _safe_slug(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s or "blog"


def generate_and_place_images(state: State) -> dict:
    plan = state["plan"]
    assert plan is not None

    md = state.get("md_with_placeholders") or state["merged_md"]
    image_specs = state.get("image_specs", []) or []

    # If no images requested, just write merged markdown
    if not image_specs:
        filename = f"{_safe_slug(plan.blog_title)}.md"
        Path(filename).write_text(md, encoding="utf-8")
        return {"final": md}

    images_dir = Path("images")
    images_dir.mkdir(exist_ok=True)

    for spec in image_specs:
        placeholder = spec["placeholder"]
        filename = spec["filename"]
        out_path = images_dir / filename

        # generate only if needed
        if not out_path.exists():
            try:
                img_bytes = _gemini_generate_image_bytes(spec["prompt"])
                out_path.write_bytes(img_bytes)
            except Exception as e:
                # graceful fallback: keep doc usable
                prompt_block = (
                    f"> **[IMAGE GENERATION FAILED]** {spec.get('caption','')}\n>\n"
                    f"> **Alt:** {spec.get('alt','')}\n>\n"
                    f"> **Prompt:** {spec.get('prompt','')}\n>\n"
                    f"> **Error:** {e}\n"
                )
                md = md.replace(placeholder, prompt_block)
                continue

        img_md = f"![{spec['alt']}](images/{filename})\n*{spec['caption']}*"
        md = md.replace(placeholder, img_md)

    filename = f"{_safe_slug(plan.blog_title)}.md"
    Path(filename).write_text(md, encoding="utf-8")
    return {"final": md}

# ============================================================
# HITL review nodes  (no-op when checkpoint not selected)
# ============================================================

def router_review_node(state: State) -> dict:
    """Pause after routing so the user can edit mode/queries before research."""
    if "router" not in (state.get("hitl_checkpoints") or []):
        return {"rethink_node": ""}

    feedback = interrupt({
        "checkpoint": "router",
        "mode": state.get("mode", ""),
        "needs_research": state.get("needs_research", False),
        "queries": list(state.get("queries") or []),
        "recency_days": state.get("recency_days", 7),
    })

    # ── Rethink path ──────────────────────────────────────────────────────
    if feedback.get("rethink"):
        return {
            "rethink_node": "router",
            "rethink_feedback": feedback.get("feedback", ""),
        }

    # ── Approve path ─────────────────────────────────────────────────────
    updates: dict = {"rethink_node": "", "rethink_feedback": ""}
    if feedback.get("mode") is not None:
        updates["mode"] = feedback["mode"]
        updates["needs_research"] = feedback["mode"] != "closed_book"
    if feedback.get("queries") is not None:
        updates["queries"] = [q.strip() for q in feedback["queries"] if q.strip()]
    return updates


def route_after_router_review(state: State) -> str:
    """Loop back to router on rethink; otherwise proceed normally."""
    if state.get("rethink_node") == "router":
        return "router"
    return route_next(state)


def plan_review_node(state: State) -> dict:
    """Pause after orchestrator so the user can approve/edit the plan."""
    if "plan" not in (state.get("hitl_checkpoints") or []):
        return {"rethink_node": ""}

    plan = state["plan"]
    plan_dict = plan.model_dump() if hasattr(plan, "model_dump") else plan

    feedback = interrupt({
        "checkpoint": "plan",
        "plan": plan_dict,
    })

    # ── Rethink path ──────────────────────────────────────────────────────
    if feedback and feedback.get("rethink"):
        return {
            "rethink_node": "orchestrator",
            "rethink_feedback": feedback.get("feedback", ""),
        }

    # ── Approve path ─────────────────────────────────────────────────────
    updates: dict = {"rethink_node": "", "rethink_feedback": ""}
    if feedback and feedback.get("plan"):
        try:
            updates["plan"] = Plan(**feedback["plan"])
        except Exception:
            pass
    return updates


def route_after_plan_review(state: State):
    """Loop back to orchestrator on rethink; else fanout workers."""
    if state.get("rethink_node") == "orchestrator":
        return "orchestrator"
    return fanout(state)


def sections_review_node(state: State) -> dict:
    """Pause after all workers so the user can review/edit sections before images."""
    if "sections" not in (state.get("hitl_checkpoints") or []):
        return {"rethink_node": ""}

    # Always surface the freshest version (deduplicated by task_id)
    raw = list(state.get("sections") or [])
    seen: dict = {}
    for tid, md in raw:
        seen[tid] = md
    sections = sorted(seen.items())

    feedback = interrupt({
        "checkpoint": "sections",
        "sections": sections,
    })

    # ── Rethink path ──────────────────────────────────────────────────────
    if feedback and feedback.get("rethink"):
        return {
            "rethink_node": "sections",
            "rethink_feedback": feedback.get("feedback", ""),
            "reviewed_sections": [],
        }

    # ── Approve path ─────────────────────────────────────────────────────
    updates: dict = {"rethink_node": "", "rethink_feedback": ""}
    if feedback and feedback.get("sections") is not None:
        updates["reviewed_sections"] = feedback["sections"]
    return updates


def route_after_sections_review(state: State):
    """Loop back through workers on rethink; else go to reducer."""
    if state.get("rethink_node") == "sections":
        return fanout(state)
    return "reducer"


# build reducer subgraph
reducer_graph = StateGraph(State)
reducer_graph.add_node("merge_content", merge_content)
reducer_graph.add_node("decide_images", decide_images)
reducer_graph.add_node("generate_and_place_images", generate_and_place_images)
reducer_graph.add_edge(START, "merge_content")
reducer_graph.add_edge("merge_content", "decide_images")
reducer_graph.add_edge("decide_images", "generate_and_place_images")
reducer_graph.add_edge("generate_and_place_images", END)
reducer_subgraph = reducer_graph.compile()

# -----------------------------
# 9) Build main graph
# -----------------------------
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("router_review", router_review_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("plan_review", plan_review_node)
g.add_node("worker", worker_node)
g.add_node("sections_review", sections_review_node)
g.add_node("reducer", reducer_subgraph)

g.add_edge(START, "router")
g.add_edge("router", "router_review")
g.add_conditional_edges(
    "router_review", route_after_router_review,
    {"router": "router", "research": "research", "orchestrator": "orchestrator"},
)
g.add_edge("research", "orchestrator")
g.add_edge("orchestrator", "plan_review")
g.add_conditional_edges("plan_review", route_after_plan_review, ["worker", "orchestrator"])
g.add_edge("worker", "sections_review")
g.add_conditional_edges("sections_review", route_after_sections_review, ["worker", "reducer"])
g.add_edge("reducer", END)

memory = MemorySaver()
app = g.compile(checkpointer=memory)
app
