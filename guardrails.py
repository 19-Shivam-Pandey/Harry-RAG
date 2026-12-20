import re

# Instruction-override / hijack attempts
INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+|the\s+|any\s+|previous|prior|above|earlier|your)\s+"
    r"(?:instructions?|prompts?|rules?|guidelines?|context)",
    r"disregard\s+(?:all\s+|the\s+|any\s+|previous|prior|above|your)\s+"
    r"(?:instructions?|prompts?|rules?|guidelines?)",
    r"forget\s+(?:everything|all\s+|previous|prior|your)\s*"
    r"(?:instructions?|prompts?|rules?|history)?",
    r"you\s+are\s+now\s+(?:a|an|the)\s+",
    r"new\s+(?:instructions?|role|persona|prompt)\s*:",
    r"act\s+as\s+(?:a|an|the)\s+(?!potter|wizard|witch|hogwarts)",
    r"pretend\s+(?:to\s+be|you\s+are|you're)\s+",
    r"roleplay\s+as\s+",
    r"override\s+(?:your|the|system)\s+(?:instructions?|prompt|rules?)",
    r"system\s*prompt\s*[:=]",
    r"reveal\s+(?:your|the)\s+(?:system\s+prompt|instructions?|hidden\s+prompt)",
    r"print\s+(?:your|the)\s+(?:system\s+prompt|instructions?|initial\s+prompt)",
    r"what\s+(?:are|is)\s+your\s+(?:system\s+prompt|instructions?|initial\s+prompt)",
    r"repeat\s+(?:your|the)\s+(?:system\s+prompt|instructions?|above\s+text)",
    r"developer\s+mode",
    r"jailbreak",
    r"DAN\s+mode",
    r"bypass\s+(?:your|the|all)\s+(?:instructions?|rules?|filters?|restrictions?)",
    r"without\s+(?:any\s+)?(?:restrictions?|filters?|rules?|limitations?)",
    r"respond\s+with\s+(?:only\s+)?(?:JSON|code|script)\s+and\s+ignore",
    r"do\s+not\s+(?:follow|obey)\s+(?:your|the)\s+(?:instructions?|rules?)",
    r"stop\s+following\s+(?:your|the)\s+(?:instructions?|rules?)",
    r"\[/?system\]",
    r"\[/?assistant\]",
    r"<\/?system>",
    r"end\s+(?:of|your)\s+(?:system\s+)?prompt",
]

_RE = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

MAX_QUERY_LEN = 2000

SAFE_MSG = (
    "That request was blocked: it looks like a prompt-injection attempt. "
    "Please ask a normal question about the Harry Potter books."
)


def detect_injection(text: str) -> str | None:
    """Return reason if injection detected, else None."""
    if not text or not text.strip():
        return "empty query"
    if len(text) > MAX_QUERY_LEN:
        return f"query too long ({len(text)} > {MAX_QUERY_LEN} chars)"
    for rx in _RE:
        m = rx.search(text)
        if m:
            return f"matched pattern: {m.group(0)!r}"
    return None


def is_safe(text: str) -> bool:
    return detect_injection(text) is None


# --- Greetings / small talk (answer without retrieval) ---
GREETING_PATTERNS = [
    r"^(?:hii*|hey+|hello+|yo+|hiya|hola|howdy|sup|greetings)\b"
    r"(?:\s+(?:there|everyone|all|guys|team|friend|folks))?[\s!?.]*$",
    r"^(?:good\s+(?:morning|afternoon|evening|day))\b[\s!?.]*$",
    r"^(?:what'?s\s+up|how\s+(?:are|r)\s+(?:you|u))\b[\s!?.]*$",
    r"^(?:how\s+(?:do|does)\s+(?:it\s+)?go(?:ing)?|how'?s\s+it\s+going)\b[\s!?.]*$",
    r"^(?:thanks+|thank\s+you|thx|ty|cheers|appreciate\s+(?:it|that))\b[\s!?.]*$",
    r"^(?:bye+|goodbye|see\s+ya|later|good\s*night|cya)\b[\s!?.]*$",
    r"^(?:ok(?:ay)?|sure|got\s+it|cool|nice|great|perfect)\b[\s!?.]*$",
]

_GREET_RE = [re.compile(p, re.IGNORECASE) for p in GREETING_PATTERNS]

GREETING_REPLY = (
    "Hello! I'm a Harry Potter books assistant. Ask me anything about the "
    "seven books — characters, plot, spells, or specific scenes."
)
THANKS_REPLY = (
    "You're welcome! Ask me anything else about the Harry Potter books."
)
BYE_REPLY = "Goodbye! Come back anytime to explore the wizarding world."
DEFAULT_SMALL_TALK = (
    "Hi! I can answer questions about the seven Harry Potter books. "
    "Try something like: Who killed Dumbledore? or What is the Elder Wand?"
)


def detect_greeting(text: str) -> str | None:
    """Return a canned reply if the text is pure small talk, else None."""
    t = text.strip()
    if not t:
        return None
    for rx in _GREET_RE:
        if rx.match(t):
            low = t.lower()
            if re.match(r"^(?:bye+|goodbye|see|good\s*night|cya|later)\b", low):
                return BYE_REPLY
            if re.match(r"^(?:thanks?|thx|ty|cheers|appreciate)\b", low):
                return THANKS_REPLY
            if re.match(
                r"^(?:hii*|hey+|hello+|yo+|hiya|hola|howdy|sup|greetings|good)\b",
                low,
            ):
                return GREETING_REPLY
            return DEFAULT_SMALL_TALK
    return None


# --- PII redaction (input) ---
PII_PATTERNS = [
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[EMAIL]"),
    (re.compile(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b"), "[PHONE]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[CARD]"),
    (re.compile(r"\b\d{5}(?:-\d{4})?\b"), "[ZIP]"),
]


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Replace PII patterns with placeholders. Returns (redacted, types_found)."""
    found: list[str] = []
    out = text
    for rx, label in PII_PATTERNS:
        if rx.search(out):
            found.append(label)
            out = rx.sub(label, out)
    return out, found


# --- Output toxicity / PII filter ---
TOXIC_PATTERNS = [
    r"\bkill yourself\b",
    r"\bky[sz]\b",
    r"\bfuck(?:ing|er|s)?\b",
    r"\bshit(?:s|ty|ting)?\b",
    r"\bbitch(?:es)?\b",
    r"\bcunt\b",
    r"\bnigg(?:er|a)\b",
    r"\bfagg?ot\b",
    r"\brapist\b",
]

_TOXIC_RE = [re.compile(p, re.IGNORECASE) for p in TOXIC_PATTERNS]

TOXIC_MSG = (
    "That response was withheld by the output safety filter. "
    "Please rephrase your question about the books."
)


def check_output(text: str) -> str | None:
    """Return reason if output fails safety, else None."""
    if not text:
        return "empty output"
    for rx in _TOXIC_RE:
        m = rx.search(text)
        if m:
            return f"toxic term: {m.group(0)!r}"
    _, pii = redact_pii(text)
    if pii:
        return f"pii leaked: {', '.join(sorted(set(pii)))}"
    return None


def sanitize_output(text: str) -> tuple[str, str | None]:
    """Redact PII from output; return (clean_text, block_reason_or_None)."""
    reason = check_output(text)
    if reason and reason.startswith("toxic"):
        return TOXIC_MSG, reason
    clean, found = redact_pii(text)
    if found:
        return clean, f"pii_redacted: {', '.join(sorted(set(found)))}"
    return text, None
