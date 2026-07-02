"""An event-driven Corrective RAG (CRAG) workflow.

The pipeline is modeled as small handler steps that consume one event and
emit the next (the same style as LlamaIndex Workflows, without the
framework):

    QueryEvent -> RetrieveEvent -> GradeEvent -> SynthesizeEvent -> StopEvent
                                        \\-> WebSearchEvent -> SynthesizeEvent

The corrective idea: after retrieval, every passage is *graded* for
relevance. Only relevant passages are kept; if none survive, the workflow
routes to a web-search fallback before generating the final answer.
"""

import re
from dataclasses import dataclass, field


# --------------------------------------------------------------------------
# Events
# --------------------------------------------------------------------------
@dataclass
class QueryEvent:
    query: str


@dataclass
class RetrieveEvent:
    query: str
    hits: list  # [(record, score)]


@dataclass
class GradeEvent:
    query: str
    kept: list      # graded-relevant passages
    dropped: list   # graded-irrelevant passages


@dataclass
class WebSearchEvent:
    query: str
    results: list


@dataclass
class SynthesizeEvent:
    query: str
    context: list   # [{"source": ..., "text": ...}]
    used_web: bool


@dataclass
class StopEvent:
    answer: str
    sources: list
    used_web: bool
    trace: list = field(default_factory=list)


# --------------------------------------------------------------------------
# Workflow
# --------------------------------------------------------------------------
class CorrectiveRagWorkflow:
    def __init__(self, vector_index, web_search, grader, top_k=3, verbose=True):
        self.vector_index = vector_index
        self.web_search = web_search
        self.grader = grader
        self.top_k = top_k
        self.verbose = verbose
        self.trace = []

    # -- step handlers ------------------------------------------------------
    def retrieve(self, ev: QueryEvent) -> RetrieveEvent:
        hits = self.vector_index.search(ev.query, k=self.top_k)
        self._log(f"[retrieve] top-{self.top_k} from vector index: "
                  + ", ".join(f"{r['id']} ({s:.2f})" for r, s in hits))
        return RetrieveEvent(query=ev.query, hits=hits)

    def grade(self, ev: RetrieveEvent) -> GradeEvent:
        kept, dropped = [], []
        for record, score in ev.hits:
            verdict = self.grader(ev.query, record["text"], score)
            (kept if verdict == "relevant" else dropped).append(record)
            self._log(f"[grade]    {record['id']}: {verdict}")
        return GradeEvent(query=ev.query, kept=kept, dropped=dropped)

    def route(self, ev: GradeEvent):
        """Decide whether the kept context is enough or a correction is
        needed via web search."""
        if ev.kept:
            self._log(f"[route]    {len(ev.kept)} relevant passage(s) kept "
                      "-> synthesize from local knowledge")
            context = [{"source": r["id"], "text": r["text"]} for r in ev.kept]
            return SynthesizeEvent(query=ev.query, context=context, used_web=False)
        self._log("[route]    no relevant local context -> corrective web search")
        results = self.web_search.search(ev.query)
        for r in results:
            self._log(f"[web]      {r['title']} ({r['url']})")
        return WebSearchEvent(query=ev.query, results=results)

    def absorb_web(self, ev: WebSearchEvent) -> SynthesizeEvent:
        context = [{"source": r["url"], "text": r["content"]} for r in ev.results]
        return SynthesizeEvent(query=ev.query, context=context, used_web=True)

    def synthesize(self, ev: SynthesizeEvent) -> StopEvent:
        if not ev.context:
            answer = ("I could not find relevant context in the documents "
                      "or via web search.")
            return StopEvent(answer=answer, sources=[], used_web=ev.used_web,
                             trace=self.trace)
        parts, sources = [], []
        for item in ev.context[:2]:
            parts.append(self._best_sentence(item["text"], ev.query))
            sources.append(item["source"])
        answer = " ".join(parts)
        self._log("[answer]   " + answer)
        return StopEvent(answer=answer, sources=sources, used_web=ev.used_web,
                         trace=self.trace)

    # -- engine ---------------------------------------------------------
    def run(self, query) -> StopEvent:
        """Drive events through the handlers until a StopEvent."""
        self.trace = []
        ev = QueryEvent(query=query)
        while not isinstance(ev, StopEvent):
            if isinstance(ev, QueryEvent):
                ev = self.retrieve(ev)
            elif isinstance(ev, RetrieveEvent):
                ev = self.grade(ev)
            elif isinstance(ev, GradeEvent):
                ev = self.route(ev)
            elif isinstance(ev, WebSearchEvent):
                ev = self.absorb_web(ev)
            elif isinstance(ev, SynthesizeEvent):
                ev = self.synthesize(ev)
            else:  # pragma: no cover
                raise RuntimeError(f"unhandled event {type(ev).__name__}")
        return ev

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _best_sentence(text, query):
        """Extractive 'generation': quote the sentence that best matches the
        query. Swap in an LLM call here for abstractive answers."""
        qwords = set(re.findall(r"[a-z0-9]+", query.lower()))
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        return max(
            sentences,
            key=lambda s: len(qwords & set(re.findall(r"[a-z0-9]+", s.lower()))),
        )

    def _log(self, msg):
        self.trace.append(msg)
        if self.verbose:
            print(msg)
