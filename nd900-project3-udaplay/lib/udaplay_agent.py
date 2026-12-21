"""
UdaPlay - Part 2: the stateful research agent.

``UdaPlayAgent`` runs an explicit state-machine workflow built with the course
library (``lib.state_machine``), where each tool is a pre-defined node:

    entry -> prepare -> retrieve -> evaluate --+--> answer --------> remember -> end
                                               |                       ^
                                               +--> web_search --------+

* ``prepare``    resolves follow-up questions against the conversation history
                 (short-term memory) and recalls relevant long-term memories.
* ``retrieve``   runs ``retrieve_game`` on the internal vector DB.
* ``evaluate``   runs ``evaluate_retrieval`` (LLM judge, structured report).
* ``web_search`` runs ``game_web_search`` (Tavily) only if retrieval was not useful.
* ``answer``     writes a structured, cited ``ResearchReport``.
* ``remember``   stores the turn in conversation memory and, for web answers,
                 stores the learned facts in persistent long-term memory.

Conversation state is kept per ``session_id`` with ``ShortTermMemory``.
"""
from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List, Literal, Optional, TypedDict

from pydantic import BaseModel, Field

from lib.game_store import normalize_results
from lib.llm import DEFAULT_MODEL, LLM
from lib.memory import ShortTermMemory
from lib.messages import SystemMessage, UserMessage
from lib.state_machine import EntryPoint, Run, StateMachine, Step, Termination
from lib.tools import UdaPlayTools, _doc_to_text


# --------------------------------------------------------------------------- #
# Structured outputs
# --------------------------------------------------------------------------- #
class Citation(BaseModel):
    """A single source backing the answer."""

    title: str = Field(description="Name of the game, page title, or memory label.")
    source_type: Literal["internal_database", "web", "long_term_memory"] = Field(
        description="Where the information came from."
    )
    reference: str = Field(
        description="Dataset record (e.g. 'games/006.json') for internal sources, or the URL for web sources."
    )


class ResearchReport(BaseModel):
    """Structured, cited answer returned by UdaPlay."""

    answer: str = Field(description="Direct, concise answer to the user's question.")
    reasoning: str = Field(
        description="Short explanation of how the answer was derived from the evidence."
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence in the answer given the available evidence."
    )
    citations: List[Citation] = Field(
        default_factory=list, description="Sources that support the answer."
    )


class StandaloneQuestion(BaseModel):
    question: str = Field(
        description="The user's latest question rewritten so it is fully understandable without the conversation history."
    )


# --------------------------------------------------------------------------- #
# Workflow state
# --------------------------------------------------------------------------- #
class UdaPlayState(TypedDict, total=False):
    session_id: str
    user_query: str
    standalone_query: str
    history: List[Dict[str, Any]]
    long_term_hits: List[Dict[str, Any]]
    retrieved_docs: List[Dict[str, Any]]
    evaluation: Dict[str, Any]
    web_results: Dict[str, Any]
    used_web_search: bool
    report: Dict[str, Any]
    answer: str
    trace: List[str]
    workflow_path: List[str]


ANSWER_SYSTEM_PROMPT = (
    "You are UdaPlay, an AI research assistant for the video game industry.\n"
    "Write a structured report answering the user's question using ONLY the evidence provided.\n"
    "- If internal database documents were judged useful, answer from them and cite each used record "
    "as source_type='internal_database' with its reference (e.g. 'games/006.json').\n"
    "- If long-term memory notes are relevant and sufficient, you may use them and cite them as "
    "source_type='long_term_memory'.\n"
    "- If web search results are provided, answer from them and cite the exact page URL(s) you used "
    "as source_type='web'.\n"
    "- Every factual claim must be backed by at least one citation. Never invent URLs or facts.\n"
    "- If the evidence does not answer the question, say so clearly and set confidence='low'.\n"
    "- Use the conversation history to understand references like 'it' or 'that game'.\n"
    "- reasoning should briefly state which evidence was used and why."
)

REWRITE_SYSTEM_PROMPT = (
    "Given a conversation between a user and a video-game research assistant, rewrite the user's "
    "latest question so it is standalone: resolve pronouns and references (e.g. 'it', 'that game', "
    "'its publisher') using the conversation history. If it is already standalone, return it unchanged. "
    "Keep game names and platforms exactly as written."
)


def _history_text(history: List[Dict[str, Any]], max_turns: int = 6) -> str:
    if not history:
        return "(no previous conversation)"
    lines = []
    for turn in history[-max_turns:]:
        lines.append(f"User: {turn.get('user_query', '')}")
        lines.append(f"UdaPlay: {turn.get('answer', '')}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
class UdaPlayAgent:
    """Stateful UdaPlay research agent with an explicit state-machine workflow."""

    def __init__(
        self,
        tools: UdaPlayTools,
        llm: Optional[LLM] = None,
        long_term_collection=None,
        model: str = DEFAULT_MODEL,
        use_long_term_memory: bool = True,
        verbose: bool = True,
    ):
        self.tools = tools
        self.llm = llm or tools.llm or LLM(model=model, temperature=0.0)
        self.long_term_collection = long_term_collection
        self.use_long_term_memory = use_long_term_memory and long_term_collection is not None
        self.verbose = verbose
        self.memory = ShortTermMemory()
        self.workflow = self._create_state_machine()

    # --------------------------------------------------------------- logging
    def _log(self, state: UdaPlayState, message: str) -> List[str]:
        if self.verbose:
            print(message)
        return list(state.get("trace", [])) + [message]

    @staticmethod
    def _path(state: UdaPlayState, node: str) -> List[str]:
        return list(state.get("workflow_path", [])) + [node]

    # ------------------------------------------------------------- nodes
    def _prepare(self, state: UdaPlayState) -> UdaPlayState:
        query = state["user_query"]
        history = state.get("history", []) or []
        standalone = query
        trace = list(state.get("trace", []))

        if history:
            try:
                rewritten = self.llm.invoke_structured(
                    [
                        SystemMessage(content=REWRITE_SYSTEM_PROMPT),
                        UserMessage(
                            content=(
                                f"# Conversation history:\n{_history_text(history)}\n\n"
                                f"# Latest question:\n{query}"
                            )
                        ),
                    ],
                    StandaloneQuestion,
                )
                if rewritten.question and rewritten.question.strip():
                    standalone = rewritten.question.strip()
            except Exception as exc:
                trace.append(f"[prepare] rewrite failed ({exc}); using original question")

        long_term_hits: List[Dict[str, Any]] = []
        if self.use_long_term_memory:
            try:
                count = self.long_term_collection.count()
                if count > 0:
                    raw = self.long_term_collection.query(
                        query_texts=[standalone],
                        n_results=min(2, count),
                        include=["documents", "metadatas", "distances"],
                    )
                    long_term_hits = [
                        h for h in normalize_results(raw)
                        if h.get("similarity") is None or h["similarity"] >= 0.75
                    ]
            except Exception as exc:
                trace.append(f"[prepare] long-term memory lookup failed ({exc})")

        state = {**state, "trace": trace}
        msg = f"[prepare] question: {query!r}"
        if standalone != query:
            msg += f" -> resolved with conversation history: {standalone!r}"
        if long_term_hits:
            msg += f" | long-term memory hits: {len(long_term_hits)}"
        return {
            "standalone_query": standalone,
            "long_term_hits": long_term_hits,
            "trace": self._log(state, msg),
            "workflow_path": self._path(state, "prepare"),
        }

    def _retrieve(self, state: UdaPlayState) -> UdaPlayState:
        docs = self.tools.retrieve_game(state["standalone_query"])
        lines = [f"[retrieve_game] {len(docs)} document(s) from the internal vector DB:"]
        for i, d in enumerate(docs, start=1):
            lines.append(
                f"    {i}. {d.get('Name')} ({d.get('Platform')}, {d.get('YearOfRelease')}) "
                f"similarity={d.get('similarity')} [{d.get('Source')}]"
            )
        return {
            "retrieved_docs": docs,
            "trace": self._log(state, "\n".join(lines)),
            "workflow_path": self._path(state, "retrieve"),
        }

    def _evaluate(self, state: UdaPlayState) -> UdaPlayState:
        docs: List[Any] = list(state.get("retrieved_docs", []))
        memory_docs = [
            {**h, "Source": f"long-term memory ({h.get('Source', 'web')})"}
            for h in state.get("long_term_hits", []) or []
        ]
        evaluation = self.tools.evaluate_retrieval(state["standalone_query"], docs + memory_docs)
        decision = "accept internal knowledge" if evaluation.get("useful") else "fall back to web search"
        msg = (
            f"[evaluate_retrieval] useful={evaluation.get('useful')} "
            f"confidence={evaluation.get('confidence')} -> {decision}\n"
            f"    reasoning: {evaluation.get('description')}"
        )
        return {
            "evaluation": evaluation,
            "trace": self._log(state, msg),
            "workflow_path": self._path(state, "evaluate"),
        }

    def _route_after_evaluation(self, state: UdaPlayState) -> str:
        evaluation = state.get("evaluation") or {}
        return "answer" if evaluation.get("useful") else "web_search"

    def _web_search(self, state: UdaPlayState) -> UdaPlayState:
        results = self.tools.game_web_search(state["standalone_query"])
        lines = [f"[game_web_search] {len(results.get('results', []))} web result(s):"]
        if results.get("error"):
            lines.append(f"    error: {results['error']}")
        if results.get("answer"):
            lines.append(f"    tavily answer: {results['answer']}")
        for i, r in enumerate(results.get("results", []), start=1):
            lines.append(f"    {i}. {r.get('title')} - {r.get('url')}")
        return {
            "web_results": results,
            "used_web_search": True,
            "trace": self._log(state, "\n".join(lines)),
            "workflow_path": self._path(state, "web_search"),
        }

    def _answer(self, state: UdaPlayState) -> UdaPlayState:
        evaluation = state.get("evaluation") or {}
        used_web = bool(state.get("used_web_search"))
        docs = state.get("retrieved_docs", []) or []
        memory_hits = state.get("long_term_hits", []) or []
        web = state.get("web_results") or {}

        evidence = [f"# Conversation history:\n{_history_text(state.get('history', []))}"]
        evidence.append(f"# User question:\n{state['user_query']}")
        if state.get("standalone_query") != state.get("user_query"):
            evidence.append(f"# Question resolved with history:\n{state['standalone_query']}")
        evidence.append(
            "# Retrieval evaluation:\n"
            f"useful={evaluation.get('useful')}; confidence={evaluation.get('confidence')}; "
            f"{evaluation.get('description', '')}"
        )
        evidence.append(
            "# Internal database documents:\n"
            + ("\n".join(
                f"{i}. {_doc_to_text(d)} (reference: games/{d.get('id')}.json)"
                for i, d in enumerate(docs, start=1)
            ) or "(none)")
        )
        if memory_hits:
            evidence.append(
                "# Long-term memory notes (learned earlier):\n"
                + "\n".join(f"{i}. {h.get('document')} [origin: {h.get('Source')}]"
                           for i, h in enumerate(memory_hits, start=1))
            )
        if used_web:
            web_lines = []
            if web.get("answer"):
                web_lines.append(f"Search engine summary: {web['answer']}")
            for i, r in enumerate(web.get("results", []), start=1):
                web_lines.append(f"{i}. {r.get('title')}\n   URL: {r.get('url')}\n   {r.get('content')}")
            if web.get("error"):
                web_lines.append(f"Web search error: {web['error']}")
            evidence.append("# Web search results:\n" + ("\n".join(web_lines) or "(no results)"))

        try:
            report: ResearchReport = self.llm.invoke_structured(
                [
                    SystemMessage(content=ANSWER_SYSTEM_PROMPT),
                    UserMessage(content="\n\n".join(evidence)),
                ],
                ResearchReport,
            )
        except Exception as exc:
            report = ResearchReport(
                answer="I could not generate an answer because the language model call failed.",
                reasoning=f"{type(exc).__name__}: {exc}",
                confidence="low",
                citations=[],
            )

        report = self._ensure_citations(report, state)
        report_dict = report.model_dump()
        report_dict["used_web_search"] = used_web
        report_dict["question"] = state["user_query"]
        return {
            "report": report_dict,
            "answer": report.answer,
            "used_web_search": used_web,
            "trace": self._log(state, f"[answer] {report.answer}"),
            "workflow_path": self._path(state, "answer"),
        }

    def _ensure_citations(self, report: ResearchReport, state: UdaPlayState) -> ResearchReport:
        """Guarantee the answer cites a source, and drop citations with an empty reference."""
        citations = [c for c in report.citations if c.reference and c.reference.strip()]
        if not citations and report.confidence != "low":
            if state.get("used_web_search"):
                for r in (state.get("web_results") or {}).get("results", [])[:2]:
                    if r.get("url"):
                        citations.append(Citation(title=r.get("title") or r["url"], source_type="web", reference=r["url"]))
            else:
                docs = state.get("retrieved_docs") or []
                if docs:
                    d = docs[0]
                    citations.append(Citation(
                        title=f"{d.get('Name')} ({d.get('Platform')})",
                        source_type="internal_database",
                        reference=f"games/{d.get('id')}.json",
                    ))
        report.citations = citations
        return report

    def _remember(self, state: UdaPlayState) -> UdaPlayState:
        """Store web-derived knowledge in persistent long-term memory."""
        notes = []
        report = state.get("report") or {}
        if (
            self.use_long_term_memory
            and state.get("used_web_search")
            and report.get("confidence") in ("high", "medium")
        ):
            web_citations = [c for c in report.get("citations", []) if c.get("source_type") == "web"]
            urls = ", ".join(c["reference"] for c in web_citations)
            content = (
                f"Question: {state.get('standalone_query')}\n"
                f"Answer: {report.get('answer', '')}\n"
                f"Sources: {urls or 'web search'}"
            )
            try:
                self.long_term_collection.upsert(
                    ids=[uuid.uuid5(uuid.NAMESPACE_URL, state.get("standalone_query", "")).hex],
                    documents=[content],
                    metadatas=[{
                        "question": state.get("standalone_query", ""),
                        "Source": urls or "web search",
                        "kind": "web_answer",
                    }],
                )
                notes.append("[remember] stored web findings in persistent long-term memory")
            except Exception as exc:
                notes.append(f"[remember] could not store long-term memory ({exc})")
        trace = list(state.get("trace", []))
        for n in notes:
            trace = self._log({**state, "trace": trace}, n)
        return {"trace": trace, "workflow_path": self._path(state, "remember")}

    # ---------------------------------------------------------- state machine
    def _create_state_machine(self) -> StateMachine:
        machine = StateMachine[UdaPlayState](UdaPlayState)
        entry = EntryPoint[UdaPlayState]()
        prepare = Step[UdaPlayState]("prepare", self._prepare)
        retrieve = Step[UdaPlayState]("retrieve", self._retrieve)
        evaluate = Step[UdaPlayState]("evaluate", self._evaluate)
        web_search = Step[UdaPlayState]("web_search", self._web_search)
        answer = Step[UdaPlayState]("answer", self._answer)
        remember = Step[UdaPlayState]("remember", self._remember)
        termination = Termination[UdaPlayState]()

        machine.add_steps([entry, prepare, retrieve, evaluate, web_search, answer, remember, termination])
        machine.connect(entry, prepare)
        machine.connect(prepare, retrieve)
        machine.connect(retrieve, evaluate)
        machine.connect(evaluate, [answer, web_search], self._route_after_evaluation)
        machine.connect(web_search, answer)
        machine.connect(answer, remember)
        machine.connect(remember, termination)
        return machine

    # -------------------------------------------------------------- public API
    def get_history(self, session_id: str = "default") -> List[Dict[str, Any]]:
        if session_id not in self.memory.get_all_sessions():
            return []
        return self.memory.get_all_objects(session_id)

    def invoke(self, query: str, session_id: str = "default") -> Dict[str, Any]:
        """Answer one question within a conversation session. Returns the final state."""
        if not query or not str(query).strip():
            raise ValueError("query must be a non-empty string")
        self.memory.create_session(session_id)
        history = self.memory.get_all_objects(session_id)

        initial_state: UdaPlayState = {
            "session_id": session_id,
            "user_query": query,
            "history": history,
            "used_web_search": False,
            "trace": [],
            "workflow_path": [],
        }
        run: Run = self.workflow.run(initial_state)
        final_state = dict(run.get_final_state() or {})
        final_state["run"] = run

        report = final_state.get("report") or {}
        self.memory.add(
            {
                "user_query": query,
                "standalone_query": final_state.get("standalone_query", query),
                "answer": final_state.get("answer", ""),
                "citations": report.get("citations", []),
            },
            session_id,
        )
        return final_state

    # alias that reads naturally in notebooks
    chat = invoke

    def reset_session(self, session_id: str = "default") -> None:
        if session_id in self.memory.get_all_sessions():
            self.memory.reset(session_id)


def format_report(state: Dict[str, Any]) -> str:
    """Pretty, readable rendering of the final structured report."""
    report = state.get("report") or {}
    evaluation = state.get("evaluation") or {}
    lines = [
        "=" * 78,
        f"Question : {state.get('user_query')}",
    ]
    if state.get("standalone_query") and state.get("standalone_query") != state.get("user_query"):
        lines.append(f"Resolved : {state.get('standalone_query')}")
    lines += [
        f"Workflow : {' -> '.join(state.get('workflow_path', []))}",
        f"Retrieval: useful={evaluation.get('useful')} (confidence={evaluation.get('confidence')})",
        f"Web search used: {bool(state.get('used_web_search'))}",
        "-" * 78,
        f"Answer   : {report.get('answer', '')}",
        f"Reasoning: {report.get('reasoning', '')}",
        f"Confidence: {report.get('confidence', '')}",
        "Sources:",
    ]
    citations = report.get("citations") or []
    if not citations:
        lines.append("  (none)")
    for c in citations:
        lines.append(f"  - [{c.get('source_type')}] {c.get('title')}: {c.get('reference')}")
    lines.append("=" * 78)
    return "\n".join(lines)


def report_json(state: Dict[str, Any]) -> str:
    """The structured report as pretty JSON (stand-out: JSON structured output)."""
    return json.dumps(state.get("report") or {}, indent=2, ensure_ascii=False)
