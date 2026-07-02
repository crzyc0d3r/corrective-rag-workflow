"""Run the Corrective RAG workflow.

Usage:
    python main.py --demo
    python main.py "Why use a reranker on retrieved passages?"
    python main.py --live "Who won the 2022 FIFA World Cup?"
"""

import argparse

from docs import LOCAL_DOCS
from grader import heuristic_grade
from index import VectorIndex
from websearch import DuckDuckGoSearch, MockWebSearch
from workflow import CorrectiveRagWorkflow


def build_workflow(live=False, grader_name="heuristic"):
    if grader_name == "llm":
        from grader import llm_grade

        grader = llm_grade
    else:
        grader = heuristic_grade
    web = DuckDuckGoSearch() if live else MockWebSearch()
    return CorrectiveRagWorkflow(
        vector_index=VectorIndex(LOCAL_DOCS),
        web_search=web,
        grader=grader,
    )


def run_query(wf, query):
    print(f"\n=== Query: {query}")
    result = wf.run(query)
    print("\n--- Final answer " + ("(via corrective web search)" if result.used_web else "(from local knowledge)"))
    print(result.answer)
    print("sources:", ", ".join(str(s) for s in result.sources) or "none")


def main():
    ap = argparse.ArgumentParser(description="Corrective RAG workflow demo")
    ap.add_argument("query", nargs="*", help="question to answer")
    ap.add_argument("--demo", action="store_true", help="run two canned queries")
    ap.add_argument("--live", action="store_true",
                    help="use DuckDuckGo instead of the offline web-search mock")
    ap.add_argument("--grader", choices=["heuristic", "llm"], default="heuristic",
                    help="'llm' requires the OPENAI_API_KEY env var")
    args = ap.parse_args()

    wf = build_workflow(live=args.live, grader_name=args.grader)

    if args.demo or not args.query:
        # 1) answerable from the indexed documents
        run_query(wf, "Why use a reranker on retrieved passages?")
        # 2) unrelated to the documents -> grading rejects everything and
        #    the workflow corrects itself with web search
        run_query(wf, "Who won the 2022 FIFA World Cup?")
    else:
        run_query(wf, " ".join(args.query))


if __name__ == "__main__":
    main()
