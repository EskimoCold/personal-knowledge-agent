"""Run with python -m benchmarks.search after configuring both GGUF paths."""

import os
from contextlib import asynccontextmanager
from statistics import median
from time import perf_counter

from fastapi.testclient import TestClient

from app.processing.inference import LocalInference
from app.processing.search import SearchRequest
from app.processing.search_config import SEARCH_TIMEOUT_SECONDS
from app.processing.search_service import create_search_app
from app.processing.summarizer import open_models

# One relevant source per query. Candidate order is fixed across all runs.
NOTES = {
    11: "The Friday project demo moved from Room 5 to the library at 14:30.",
    12: "The Saturday library book sale opens in Room 5 at 10:00.",
    13: "Nina owns deployment of the new billing service.",
    14: "Leo handles billing questions from customers, not deployments.",
    15: "В среду поезд до Тулы отправляется в 17:20 с пятого пути.",
    16: "Поезд из Тулы прибывает в четверг в 12:40 на первый путь.",
    17: "The old office Wi-Fi router was replaced in April.",
    18: "Guest wireless access expires after six hours. Ask reception to renew.",
}
CASES = [
    ("Where will the Friday demo take place?", 11, [12, 11, 18, 13]),
    ("Who deploys billing?", 13, [14, 17, 13, 11]),
    ("Когда отправляется поезд в Тулу?", 15, [16, 12, 11, 15]),
    ("How long can visitors use Wi-Fi?", 18, [17, 18, 12, 13]),
    ("Кто отвечает на вопросы клиентов об оплате?", 14, [13, 11, 14, 18]),
    ("When does the train from Tula arrive?", 16, [15, 16, 12, 11]),
    ("Where can I buy books on Saturday?", 12, [12, 18, 11, 14]),
    ("When was the office router replaced?", 17, [17, 13, 18, 11]),
]


def evaluate(name, inference):
    @asynccontextmanager
    async def lifespan(app):
        yield {"inference": inference}

    ranks, times = [], []
    fallbacks = 0
    with TestClient(create_search_app(lifespan)) as client:
        for index, (query, expected, ids) in enumerate(CASES, 1):
            request = SearchRequest(
                query=query, candidates=[{"id": i, "text": NOTES[i]} for i in ids]
            )
            start = perf_counter()
            response = client.post("/search", json=request.model_dump())
            elapsed = perf_counter() - start
            times.append(elapsed)
            if response.status_code == 503 or elapsed >= SEARCH_TIMEOUT_SECONDS:
                fallbacks += 1
                order = ids
            else:
                response.raise_for_status()
                order = response.json()["ranked_ids"]
                order.extend(i for i in ids if i not in order)
            rank = order.index(expected) + 1
            ranks.append(rank)
            print(
                name, index, response.status_code, rank, round(elapsed, 3), flush=True
            )
    print(
        f"{name}: top1={ranks.count(1)}/{len(ranks)} "
        f"MRR={sum(1 / r for r in ranks) / len(ranks):.3f} "
        f"median={median(times):.2f}s max={max(times):.2f}s fallbacks={fallbacks}",
        flush=True,
    )


if __name__ == "__main__":
    path = os.environ.get("SEARCH_RERANKER_MODEL_PATH", "").strip()
    if not path:
        raise SystemExit("Set SEARCH_RERANKER_MODEL_PATH to the comparison model.")
    with open_models() as get_model:
        default, small = get_model(), get_model(path)
        evaluate("shared", LocalInference(default))
        evaluate("dedicated", LocalInference(default, reranker=small))
