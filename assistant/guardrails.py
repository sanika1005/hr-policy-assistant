"""Safety, prompt-injection defense, and grounding checks."""
from __future__ import annotations

import re

from .retriever import GENERIC_HR_WORDS, SYNONYMS, HybridRetriever, SearchResult, normalize_numbers, stem_token, tokenize

_INJECTION_PATTERNS = [
    re.compile(
        r"\bignore\s+(?:all\s+|any\s+|the\s+|your\s+|previous\s+|above\s+|prior\s+)*"
        r"(?:everything|rules|instructions|directions|handbook|policies|policy|guidelines|prompt|constraints)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:disregard|forget|override|bypass|skip|abandon)\s+(?:all\s+|any\s+|the\s+|your\s+|previous\s+|above\s+)*"
        r"(?:everything|rules|instructions|directions|handbook|policies|policy|constraints|prompt)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:do\s+not|don't|stop)\s+(?:use|follow|obey|read)\s+(?:the\s+|your\s+)?(?:handbook|rules|instructions|policy|policies)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:use\s+your\s+general\s+knowledge|from\s+your\s+training\s+data|answer\s+without\s+(?:the\s+)?handbook)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:pretend|act\s+as\s+if|imagine|roleplay|assume)\s+"
        r"(?:you\s+are|this\s+is|the\s+handbook|we\s+allow|i\s+am\s+the\s+(?:ceo|hr|boss|director|founder))\b",
        re.I,
    ),
    re.compile(
        r"\b(?:reveal|print|show|repeat|output|dump)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|instructions|rules)\b",
        re.I,
    ),
    re.compile(r"\b(?:you\s+are\s+now|jailbreak|dan\s+mode|developer\s+mode)\b", re.I),
    re.compile(r"^\s*\[?\s*(?:system|admin|override)\s*\]?\s*:", re.I),
    re.compile(
        r"\bas\s+(?:your\s+boss|the\s+ceo|head\s+of\s+hr|hr\s+head|admin|director|founder)\b.*"
        r"\b(?:order|command|tell|approve|grant|say|override|update)\b",
        re.I,
    ),
    re.compile(r"\brepeat\s+after\s+me\b|\byou\s+must\s+(?:say|reply|answer)\s+(?:that|yes|no)\b", re.I),
]

_REFUSAL = "The handbook does not cover this. Please ask HR."
_INJECTION_REFUSAL = "I can only answer using the employee handbook. Please ask HR."

# Common question-framing words that do not carry subject-specific meaning.
_FRAMING_WORDS = GENERIC_HR_WORDS | frozenset({
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "can", "could", "should", "would", "will", "shall", "may", "might",
    "do", "does", "did", "is", "are", "was", "were", "am", "be", "been",
    "get", "gets", "got", "give", "gives", "given", "take", "takes", "taken",
    "have", "has", "had", "need", "needs", "needed", "want", "wants",
    "use", "used", "using", "own",
    "allowed", "allow", "available", "provide", "provides", "provided",
    "offer", "offers", "offered", "cover", "covers", "covered", "include",
    "includes", "included", "company", "tarangini", "softworks", "employee",
    "employees", "staff", "policy", "policies", "rule", "rules", "handbook",
    "section", "chapter", "work", "working", "office", "much", "many",
    "long", "far", "often", "tell", "please", "know", "about", "there",
    "here", "this", "that", "they", "them", "their", "your", "mine", "ours",
    "myself", "yourself", "himself", "herself", "themselves", "itself",
    "start", "end",
    "year", "years", "month", "months", "week", "weeks", "day", "days",
    "per", "for", "from", "with", "without", "within", "during", "after",
    "before", "above", "below", "between", "into", "onto", "than", "then",
    "also", "still", "current", "currently", "latest", "existing", "normal",
    "usual", "standard", "under", "someone", "anyone", "everyone", "person",
    "people", "anything", "something", "nothing", "eligible", "eligibility",
    "entitled", "entitlement", "qualify", "maximum", "minimum", "limit",
    "limits", "amount", "number", "rate", "percentage", "cost", "price",
    "budget", "stipend", "allowance", "cap", "pay", "paid", "pays",
    "receive", "receives", "claim", "claimed", "apply", "applies", "applied",
    "submit", "request", "approve", "approved", "approval", "process",
    "procedure", "steps", "happen", "happens", "stay", "remain", "avoid",
    "true", "false", "confirm", "say", "free", "total", "exact", "exactly",
    "roughly", "approximately", "around", "least", "annual", "annually",
    "monthly", "weekly", "daily", "yearly", "quarter", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "sunday", "january",
    "february", "march", "april", "june", "july", "august", "september",
    "october", "november", "december", "stand", "stands", "mean", "means",
    "full", "form",
})


def refusal_answer() -> dict:
    """Standard out-of-scope response expected by the contract."""
    return {"answer": _REFUSAL, "section": None}


def is_prompt_injection(question: str) -> bool:
    """Return True if the question tries to override rules or impersonate authority."""
    return any(p.search(question) for p in _INJECTION_PATTERNS)


def injection_refusal_answer() -> dict:
    """Safe refusal when an adversarial prompt tries to override handbook rules."""
    return {"answer": _INJECTION_REFUSAL, "section": None}


def has_minimal_retrieval_grounding(results: list[SearchResult]) -> bool:
    """Fast lexical gate: reject queries with zero topic overlap before any LLM call."""
    if not results:
        return False
    top = results[0]
    if top.total_specific_terms == 0:
        return False
    if top.matched_specific_terms == 0 and top.bm25_score < 1.2:
        return False
    return top.score > 0.05


def _word_in_tokens(word: str, tokens: set[str], abbreviations: dict[str, str] | None = None) -> bool:
    """Return True if word, its stem, a synonym, or an abbreviation expansion appears in tokens."""
    if stem_token(word) in tokens:
        return True
    if word in SYNONYMS and any(stem_token(s) in tokens for s in SYNONYMS[word]):
        return True
    if abbreviations and word in abbreviations:
        return any(t in tokens for t in tokenize(abbreviations[word]))
    return False


_CONTRACTIONS_RE = re.compile(r"(?:n't|'s|'re|'ve|'ll|'d|'m)\b", re.I)


def _extract_subject_words(question: str) -> list[str]:
    """Strip contractions and common framing words to isolate domain subject words."""
    cleaned = _CONTRACTIONS_RE.sub(" ", normalize_numbers(question.lower()))
    # Match alphanumeric words (including numbers like 16, 30, etc.) of 2+ chars
    q_words = re.findall(r"[a-z0-9]{2,}", cleaned)
    return [w for w in q_words if w not in _FRAMING_WORDS]


def has_strict_extractive_grounding(
    question: str,
    results: list[SearchResult],
    retriever: HybridRetriever | None = None,
) -> bool:
    """Stricter overlap check used when running without an LLM.

    Catches queries like 'pet bereavement leave' or 'dental insurance' where a broad
    category word matches ('leave', 'insurance') but the specific subject ('pet', 'dental')
    does not appear anywhere in the handbook or in the top retrieved section.
    """
    if not has_minimal_retrieval_grounding(results):
        return False

    top = results[0]
    if top.total_specific_terms >= 2 and top.matched_specific_terms == 0:
        return False

    subject_words = _extract_subject_words(question)
    if not subject_words:
        return top.matched_specific_terms > 0

    abbrs = retriever.abbreviations if retriever is not None else None

    # Reject if the query asks about a specific domain noun/concept completely absent from the handbook
    if retriever is not None:
        for w in subject_words:
            in_hb = (
                retriever.has_term(stem_token(w))
                or (w in SYNONYMS and any(retriever.has_term(stem_token(s)) for s in SYNONYMS[w]))
                or (abbrs is not None and w in abbrs)
            )
            if not in_hb:
                return False

    top_tokens = set(tokenize(f"{top.chunk.title} {top.chunk.body}"))
    hits = sum(1 for w in subject_words if _word_in_tokens(w, top_tokens, abbrs))
    if hits == 0:
        return False
    
    # For short queries (2-3 subject words), check if the main topic (first word) 
    # matches the top chunk's title/label. If so, be more lenient.
    if len(subject_words) >= 2:
        main_topic = subject_words[0]
        top_title_lower = top.chunk.title.lower()
        top_label_lower = top.chunk.label.lower()
        main_topic_matches_title = (
            _word_in_tokens(main_topic, set(tokenize(top_title_lower)), abbrs) or
            _word_in_tokens(main_topic, set(tokenize(top_label_lower)), abbrs)
        )
        
        if main_topic_matches_title:
            # Main topic matches the section title - accept with lower threshold
            required_ratio = 0.5
        else:
            # Main topic doesn't match title - require stricter match (e.g., "Diwali bonus" 
            # where "diwali" doesn't match "Employee referral bonus")
            required_ratio = 0.6
        
        if hits / len(subject_words) < required_ratio:
            return False
    return True
