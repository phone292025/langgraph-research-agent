"""Measure local retrieval separately from the planner, responder and judge."""

import json
from statistics import median
from time import perf_counter

from eval.run_eval import CASES, index_errors
from research_agent.config import load_settings
from research_agent.tools import ToolRegistry


def main() -> None:
    settings = load_settings(offline=True)
    cases = json.loads(CASES.read_text(encoding="utf-8"))["retrieval"]
    start = perf_counter()
    registry = ToolRegistry(settings)
    if errors := index_errors(registry):
        raise RuntimeError("; ".join(errors))
    print(f"{registry.docs_summary}, {registry.retrieval_note}, index built in {perf_counter() - start:.2f} s")
    has_book = registry.has_pdf_pages
    queries = [c["query"] for c in cases if has_book or not c.get("needs_book")]

    def run() -> float:
        start = perf_counter()
        for query in queries:
            result = registry.run("doc_search", query)
            if not result.ok or registry.retrieval_warning:
                raise RuntimeError(result.error or registry.retrieval_warning)
        return 1000 * (perf_counter() - start) / len(queries)

    print(f"First pass over {len(queries)} queries including embedding time: {run():.2f} ms/query")
    print(f"Warm search, median of 7 passes: {median(run() for _ in range(7)):.2f} ms/query")


if __name__ == "__main__":
    main()
