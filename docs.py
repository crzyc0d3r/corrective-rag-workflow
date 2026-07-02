"""Data for the demo.

LOCAL_DOCS is the primary knowledge base (what you would index into a vector
database). WEB_SNIPPETS is a tiny offline stand-in for a web-search API, so
the corrective fallback path is reproducible without network access or keys.
"""

LOCAL_DOCS = [
    {
        "id": "doc-1",
        "title": "Embeddings",
        "text": (
            "An embedding model maps text into a dense vector so that "
            "semantically similar passages land close together. "
            "Retrieval quality depends heavily on choosing an embedding "
            "model that matches your domain and language. "
            "Embeddings are computed once at indexing time and again for "
            "each incoming query."
        ),
    },
    {
        "id": "doc-2",
        "title": "Chunking",
        "text": (
            "Chunking splits long documents into smaller passages before "
            "indexing them. "
            "Chunks that are too large dilute the signal, while chunks that "
            "are too small lose surrounding context. "
            "Overlapping chunk boundaries and preserving section metadata "
            "usually improve retrieval quality more than changing models."
        ),
    },
    {
        "id": "doc-3",
        "title": "Vector databases",
        "text": (
            "A vector database stores embeddings and answers nearest "
            "neighbor queries at scale. "
            "Approximate nearest neighbor indexes such as HNSW trade a tiny "
            "amount of recall for large speed gains. "
            "Vector databases typically store the original text and metadata "
            "alongside each embedding for filtering."
        ),
    },
    {
        "id": "doc-4",
        "title": "Reranking",
        "text": (
            "A reranker scores each retrieved passage against the query with "
            "a cross-encoder, which reads the query and passage together. "
            "Reranking the top candidates fixes many cases where vector "
            "similarity alone ranks a marginally related passage first. "
            "Because rerankers are slow, they are applied only to a short "
            "candidate list, not the whole corpus."
        ),
    },
    {
        "id": "doc-5",
        "title": "Hybrid search",
        "text": (
            "Hybrid search combines dense vector similarity with sparse "
            "keyword scoring such as BM25. "
            "Keyword scoring rescues queries with rare terms, product codes, "
            "or exact names that embeddings represent poorly. "
            "The two result lists are merged with reciprocal rank fusion or "
            "a weighted score."
        ),
    },
]

WEB_SNIPPETS = [
    {
        "url": "https://example.com/worldcup-2022",
        "title": "2022 FIFA World Cup final",
        "content": (
            "Argentina won the 2022 FIFA World Cup, defeating France on "
            "penalties after a 3-3 draw in the final in Qatar."
        ),
    },
    {
        "url": "https://example.com/eiffel-tower",
        "title": "Eiffel Tower facts",
        "content": (
            "The Eiffel Tower in Paris is about 330 meters tall and was "
            "completed in 1889 for the World's Fair."
        ),
    },
    {
        "url": "https://example.com/everest",
        "title": "Mount Everest height",
        "content": (
            "Mount Everest is the tallest mountain above sea level at "
            "8,849 meters, on the border of Nepal and China."
        ),
    },
    {
        "url": "https://example.com/python-history",
        "title": "History of the Python language",
        "content": (
            "Python was created by Guido van Rossum and first released in "
            "1991, with Python 3 arriving in 2008."
        ),
    },
    {
        "url": "https://example.com/coffee",
        "title": "Where coffee is grown",
        "content": (
            "Coffee is grown in the tropical belt; Brazil, Vietnam, and "
            "Colombia are the largest producers of coffee beans."
        ),
    },
]
