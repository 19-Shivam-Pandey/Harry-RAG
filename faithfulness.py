import re

from sentence_transformers import CrossEncoder

NLI_MODEL = "cross-encoder/nli-MiniLM2-L6-H768"
FAITHFULNESS_THRESHOLD = 0.5  # min fraction of answer sentences entailed

_sent_split = re.compile(r"(?<=[.!?])\s+")


class FaithfulnessChecker:
    """NLI: for each answer sentence, is it entailed by the retrieved passages?"""

    def __init__(self, threshold: float = FAITHFULNESS_THRESHOLD):
        self.threshold = threshold
        self.model = CrossEncoder(NLI_MODEL)

    @staticmethod
    def _sentences(text: str) -> list[str]:
        parts = [s.strip() for s in _sent_split.split(text) if s.strip()]
        return parts[:20]  # cap

    def check(self, answer: str, passages: list[str]) -> dict:
        """Return {faithful, score, details} — score = fraction entailed."""
        sents = self._sentences(answer)
        if not sents or not passages:
            return {"faithful": False, "score": 0.0, "details": []}

        premise = "\n\n".join(passages)[:6000]
        pairs = [(premise, s) for s in sents]
        logits = self.model.predict(pairs)

        details = []
        entailed = 0
        for sent, logit in zip(sents, logits):
            # Model id2label: {0: contradiction, 1: entailment, 2: neutral}
            scores = _softmax(list(logit))
            entail_p = scores[1]
            contra_p = scores[0]
            is_entailed = entail_p > 0.5 and entail_p >= contra_p
            if is_entailed:
                entailed += 1
            details.append(
                {
                    "sentence": sent[:120],
                    "entailment": round(float(entail_p), 3),
                    "neutral": round(float(scores[2]), 3),
                    "contradiction": round(float(contra_p), 3),
                    "entailed": is_entailed,
                }
            )

        score = entailed / len(sents)
        return {
            "faithful": score >= self.threshold,
            "score": round(score, 3),
            "details": details,
        }


def _softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    exps = [pow(2.718281828, x - m) for x in xs]
    total = sum(exps)
    return [e / total for e in exps]


_checker = None


def get_checker() -> FaithfulnessChecker:
    global _checker
    if _checker is None:
        print("Loading NLI model ...")
        _checker = FaithfulnessChecker()
        print("  ready")
    return _checker
