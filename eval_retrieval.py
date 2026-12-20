"""Precision@k / Recall@k evaluation over a golden question set.

Relevance = retrieved chunk belongs to the expected book (coarse label).
Run: python eval_retrieval.py
"""

from retrieval import HybridRetriever

K_VALUES = (1, 3, 5)

# (question, expected_book_substring)
GOLDEN = [
    ("Who killed Dumbledore?", "Half-Blood Prince"),
    ("What is the Elder Wand?", "Deathly Hallows"),
    ("Who is Tom Riddle's mother?", "Half-Blood Prince"),
    ("What does the Mirror of Erised show?", "Philosopher's Stone"),
    ("Who betrayed the Potters to Voldemort?", "Prisoner of Azkaban"),
    ("What is Hermione's cat's name?", "Chamber of Secrets"),
    ("Who was the true heir of Slytherin?", "Chamber of Secrets"),
    ("What is the Prophecy about Harry and Voldemort?", "Order of the Phoenix"),
    ("How does Cedric Diggory die?", "Goblet of Fire"),
    ("Who does Harry marry?", "Deathly Hallows"),
    ("What are the Deathly Hallows?", "Deathly Hallows"),
    ("Who is Rubeus Hagrid?", "Philosopher's Stone"),
]


def precision_at_k(hits: list[dict], expected: str, k: int) -> float:
    top = hits[:k]
    if not top:
        return 0.0
    hits_ok = sum(
        1
        for h in top
        if expected.lower() in (h["payload"].get("book") or "").lower()
    )
    return hits_ok / k


def recall_at_k(hits: list[dict], expected: str, k: int) -> float:
    # With book-level labels: relevant set = any chunk of that book in corpus.
    # We approximate recall as: did top-k contain ≥1 relevant chunk?
    top = hits[:k]
    for h in top:
        if expected.lower() in (h["payload"].get("book") or "").lower():
            return 1.0
    return 0.0


def main() -> None:
    retriever = HybridRetriever()
    totals = {k: {"p": 0.0, "r": 0.0} for k in K_VALUES}
    rows = []

    for q, expected in GOLDEN:
        hits = retriever.search(q, k=max(K_VALUES), mode="hybrid", rerank=True)
        row = {"q": q, "expected": expected}
        for k in K_VALUES:
            p = precision_at_k(hits, expected, k)
            r = recall_at_k(hits, expected, k)
            totals[k]["p"] += p
            totals[k]["r"] += r
            row[f"P@{k}"] = p
            row[f"R@{k}"] = r
        rows.append(row)
        print(
            f"  {q[:50]:50s} | "
            + " | ".join(
                f"P@{k}={row[f'P@{k}']:.2f} R@{k}={row[f'R@{k}']:.2f}"
                for k in K_VALUES
            )
        )

    n = len(GOLDEN)
    print("\n=== Macro averages ===")
    for k in K_VALUES:
        mp = totals[k]["p"] / n
        mr = totals[k]["r"] / n
        print(f"  P@{k} = {mp:.3f}    R@{k} = {mr:.3f}")


if __name__ == "__main__":
    main()
