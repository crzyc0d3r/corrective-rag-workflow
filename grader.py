"""The corrective step: grade each retrieved passage for relevance.

The default grader is a deterministic heuristic (cosine score + term
overlap), so the demo runs offline. `llm_grade` shows how to swap in an
LLM-as-judge grader via any OpenAI-compatible API; it is only used if you
pass --grader llm and export OPENAI_API_KEY (never hardcode keys).
"""

import json
import os
import re

STOPWORDS = {
    "a", "an", "the", "is", "are", "do", "does", "how", "what", "why",
    "which", "who", "when", "where", "can", "i", "in", "on", "of", "to",
    "for", "with", "and", "or", "my", "it", "this", "that", "you", "your",
}


def _tokens(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower())} - STOPWORDS


def heuristic_grade(query, passage, score, min_score=0.12, min_overlap=1):
    """Return 'relevant' or 'irrelevant' for one retrieved passage."""
    overlap = len(_tokens(query) & _tokens(passage))
    if score >= min_score and overlap >= min_overlap:
        return "relevant"
    return "irrelevant"


def llm_grade(query, passage, score=None, model="gpt-4o-mini"):
    """Optional LLM grader against an OpenAI-compatible chat endpoint.

    Requires the OPENAI_API_KEY environment variable (placeholder only --
    do not commit real keys). Falls back to raising if unset.
    """
    import requests  # local import: only needed for this optional path

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY to use the LLM grader.")
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    prompt = (
        "You are a strict relevance grader for a RAG system. Reply with a "
        'JSON object {"grade": "relevant"} or {"grade": "irrelevant"}.\n\n'
        f"Question: {query}\n\nRetrieved passage: {passage}"
    )
    resp = requests.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        },
        timeout=30,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    try:
        return json.loads(content).get("grade", "irrelevant")
    except json.JSONDecodeError:
        return "relevant" if "irrelevant" not in content.lower() else "irrelevant"


GRADERS = {"heuristic": heuristic_grade, "llm": llm_grade}
