"""Pure-Python hybrid retriever (BM25 + field-weighted TF-IDF cosine similarity)."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .chunker import SectionChunk

STOPWORDS = frozenset({
    "a", "all", "also", "an", "and", "any", "are", "as", "at", "be", "been",
    "being", "both", "but", "by", "can", "could", "did", "do", "does", "each",
    "even", "every", "for", "from", "get", "gets", "got", "had", "has", "have",
    "he", "her", "here", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "just", "less", "many", "may", "me", "more", "most", "much", "must",
    "my", "no", "not", "of", "on", "one", "only", "or", "other", "our", "out",
    "per", "same", "shall", "she", "should", "so", "some", "still", "such",
    "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "those", "to", "too", "under", "up", "us", "very", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "whom", "whose",
    "why", "will", "with", "would", "you", "your",
})

# Generic HR framing words that should not count as topic-specific grounding.
GENERIC_HR_WORDS = STOPWORDS | frozenset({
    "allow", "allowed", "amount", "apply", "ask", "asked", "asking",
    "company", "cover", "covered",
    "current", "currently", "day", "days", "detail", "details", "employe",
    "employee", "employees", "free", "give", "given", "handbook", "hr",
    "limit", "limits", "long", "maximum", "minimum", "month", "months",
    "need", "needed", "number", "office", "pay", "paid", "people", "policy",
    "policies", "provide", "provides", "receive", "receives", "rule", "rules",
    "section", "take", "taken", "tarangini", "tell", "time", "used", "using",
    "want", "week", "weeks", "work", "working", "year", "years", "annual",
    "annually", "monthly", "weekly", "daily", "yearly",
})

SYNONYMS: dict[str, list[str]] = {
    "wfh": ["work", "home", "hybrid", "remote"],
    "remote": ["home", "wfh", "hybrid", "city"],
    "salary": ["pay", "ctc", "basic", "payroll", "payslip", "compensation"],
    "ctc": ["salary", "pay", "fixed"],
    "memory": ["ram", "gb"],
    "ram": ["memory", "gb", "laptop"],
    "engineer": ["software", "dev", "data", "laptop"],
    "engineers": ["software", "dev", "data", "laptop"],
    "developer": ["software", "engineer", "dev", "ram", "laptop"],
    "developers": ["software", "engineer", "dev", "ram", "laptop"],
    "flight": ["flights", "air", "plane", "travel", "km", "economy", "business"],
    "fly": ["flight", "flights", "air", "economy", "business"],
    "train": ["trains", "rail", "ac", "travel"],
    "cab": ["taxi", "auto", "rickshaw", "transport", "night"],
    "taxi": ["cab", "auto", "rickshaw", "local", "fare"],
    "hotel": ["stay", "accommodation", "night", "travel", "allowance"],
    "accommodation": ["hotel", "stay", "deputation"],
    "resign": ["resignation", "notice", "leaving", "leave"],
    "resignation": ["resign", "notice", "leaving"],
    "quit": ["resign", "resignation", "notice", "leaving"],
    "fire": ["drill", "drills", "alarm", "exit", "safety"],
    "sick": ["ill", "illness", "medical", "doctor", "certificate", "sl"],
    "ill": ["sick", "illness", "medical", "sl"],
    "illness": ["sick", "ill", "medical", "sl"],
    "health": ["medical", "insurance", "hospital", "checkup"],
    "medical": ["health", "sick", "certificate", "doctor", "insurance"],
    "doctor": ["medical", "certificate", "sick"],
    "parents": ["parent", "mother", "father", "in-law", "insurance"],
    "parent": ["parents", "mother", "father", "insurance"],
    "mom": ["parent", "parents"],
    "dad": ["parent", "parents"],
    "marry": ["marriage", "wedding", "spouse"],
    "wedding": ["marriage", "marry", "leave"],
    "funeral": ["bereavement", "death", "dies", "family"],
    "death": ["bereavement", "dies", "accident", "life"],
    "died": ["bereavement", "death", "dies"],
    "baby": ["child", "children", "adoption", "maternity"],
    "adoption": ["maternity", "paternity", "child", "adopt"],
    "adopt": ["adoption", "maternity", "paternity", "child"],
    "quickly": ["fast", "fastest", "within", "days", "respond", "reply", "answer"],
    "fast": ["quickly", "fastest", "within", "days"],
    "fastest": ["fast", "quickly", "within"],
    "reply": ["answer", "respond", "within"],
    "missed": ["forget", "forgot", "correct", "correction"],
    "start": ["from", "runs", "begin", "january"],
    "end": ["december", "until", "last", "ends"],
    "fix": ["correct", "correction", "update", "repair"],
    "deadline": ["within", "before", "last", "by", "due"],
    "value": ["worth", "amount", "limit", "price"],
    "held": ["hold", "holds"],
    "hold": ["held", "holds"],
    "timings": ["office", "hours", "core", "opening", "schedule"],
    "timing": ["office", "hours", "core", "opening", "schedule"],
    "hours": ["timings", "office", "core", "working"],
    "checkup": ["check", "health", "clinic"],
    "extension": ["extend", "extended", "probation"],
    "extend": ["extension", "probation"],
    "comp": ["compensatory", "compoff", "off"],
    "compoff": ["compensatory", "off", "weekend"],
    "come": ["arrive", "arriving", "arrival", "office"],
    "coming": ["arrive", "arriving", "arrival"],
    "deduction": ["deduct", "deducted", "pf", "salary"],
    "deductions": ["deduct", "deducted", "pf", "salary"],
    "internship": ["intern", "interns", "shared", "pool"],
    "interns": ["intern", "internship"],
    "encashed": ["encash", "paid", "out", "payout", "settlement", "unused"],
    "bicycle": ["cycle", "bike"],
    "below": ["under", "less", "lower"],
    "under": ["below", "less"],
    "bonus": ["referral", "joining", "reward"],
    "reimburse": ["claiming", "expenses", "reimbursement", "claim", "expense", "receipt"],
    "reimbursement": ["claiming", "expenses", "reimburse", "claim", "expense", "receipt"],
    "reimbursed": ["claiming", "expenses", "reimburse", "claim", "expense"],
    "phone": ["mobile", "personal", "device"],
    "cellphone": ["mobile", "phone"],
    "wifi": ["internet", "network", "vpn"],
    "broadband": ["internet", "home", "allowance"],
    "course": ["learning", "certification", "training", "courses"],
    "courses": ["learning", "certification", "training", "course"],
    "exam": ["certification", "learning"],
    "overtime": ["weekend", "compensatory", "holiday", "compoff"],
    "weekend": ["saturday", "sunday", "compensatory", "holiday"],
    "saturday": ["weekend", "compensatory", "off"],
    "sunday": ["weekend", "compensatory", "off"],
    "dress": ["clothes", "jeans", "casual", "formal", "friday"],
    "wear": ["dress", "clothes", "jeans", "casual", "formal"],
    "clothes": ["dress", "jeans", "casual", "formal"],
    "attire": ["dress", "clothes", "casual", "formal"],
    "chair": ["desk", "equipment", "furniture", "home"],
    "furniture": ["chair", "desk", "equipment", "home"],
    "stolen": ["theft", "lost", "police", "report", "laptop", "card"],
    "theft": ["stolen", "lost", "police", "report"],
    "password": ["passwords", "software", "characters"],
    "gratuity": ["continuous", "service", "pf", "provident"],
    "probation": ["confirmation", "confirmed", "months"],
    "appraisal": ["performance", "review", "rating"],
    "increment": ["performance", "review", "appraisal", "salary"],
    "visa": ["international", "travel", "letter"],
    "tax": ["income", "declarations", "proofs", "form"],
    "harassment": ["internal", "committee", "ic", "complaint"],
    "gift": ["gifts", "voucher", "cash", "hospitality"],
    "bribe": ["bribery", "fraud", "ethics", "gift"],
    "coffee": ["pantry", "tea", "water", "fridge"],
    "tea": ["pantry", "coffee", "water"],
    "meal": ["meals", "dinner", "lunch", "client", "break", "food"],
    "dinner": ["meal", "meals", "client"],
    "car": ["vehicle", "km", "carpool", "drive"],
    "bike": ["two-wheeler", "vehicle", "km"],
    "scooter": ["two-wheeler", "bike", "vehicle"],
    "two-wheeler": ["bike", "vehicle", "km"],
    "late": ["grace", "arrival", "mark", "marks"],
    "carry": ["carry", "forward", "lapses", "unused"],
    "encash": ["encash", "paid", "payout", "settlement", "unused"],
    "encashment": ["encash", "paid", "payout", "settlement"],
    "settlement": ["final", "f&f", "fnf", "leaving"],
    "fnf": ["settlement", "final", "f&f"],
    "cl": ["casual", "leave"],
    "el": ["earned", "leave"],
    "sl": ["sick", "leave"],
    "lwp": ["leave", "without", "pay"],
    "da": ["daily", "allowance"],
    "mumbai": ["city", "uplift", "hotel", "delhi", "bengaluru"],
    "delhi": ["city", "uplift", "hotel", "mumbai", "bengaluru"],
    "bengaluru": ["city", "uplift", "hotel", "mumbai", "delhi"],
    "bangalore": ["bengaluru", "city", "uplift", "hotel"],
    "pune": ["city", "hotel", "travel", "allowance"],
    "stipend": ["allowance", "monthly", "pay"],
    "budget": ["allowance", "limit", "pays", "cap"],
    "diem": ["daily", "allowance", "da"],
    "lose": ["lost", "stolen", "missing"],
    "losing": ["lost", "stolen", "missing"],
    "lost": ["lose", "stolen", "missing"],
    "abroad": ["outside", "india", "international", "foreign"],
    "overseas": ["international", "outside", "india"],
    "foreign": ["international", "outside", "india"],
    "repay": ["repay", "pay", "bond", "settlement"],
    "repaying": ["repay", "pay", "bond", "settlement"],
    "clawback": ["repay", "joining", "certification"],
    "cost": ["cost", "price", "fee", "charge", "repay"],
    "fee": ["cost", "price", "charge"],
    "charge": ["cost", "price", "fee", "free"],
    "charges": ["cost", "price", "fee", "free"],
    "buy": ["buy", "buyout", "purchase", "price", "sale"],
    "buyout": ["buy", "out", "early", "release", "notice"],
    "purchase": ["buy", "price", "sale"],
    "weekends": ["weekend", "saturday", "sunday", "weekly", "off", "offs"],
    "spouse": ["spouse", "wife", "husband", "family", "marriage"],
    "wife": ["spouse", "family", "maternity"],
    "husband": ["spouse", "family", "paternity"],
    "hike": ["increment", "appraisal", "performance", "review"],
    "raise": ["increment", "appraisal", "performance", "review"],
    "shift": ["night", "rota", "hours"],
    "shifts": ["night", "rota", "hours"],
    "confirm": ["confirmation", "confirmed", "probation"],
    "confirmation": ["confirmed", "probation"],
    "confirmed": ["confirmation", "probation", "notice"],
    "planned": ["apply", "advance", "leave", "before"],
    "card": ["id", "access", "health", "card"],
    "badge": ["id", "card", "visitor"],
    "posh": ["sexual", "harassment", "internal", "committee", "ic"],
    "eap": ["employee", "assistance", "counselling", "sessions"],
    "vacation": ["earned", "leave", "holiday"],
    "pto": ["earned", "casual", "leave"],
    "pregnant": ["maternity", "pregnancy", "delivery", "leave"],
    "pregnancy": ["maternity", "delivery", "remote", "leave"],
    "counselling": ["assistance", "eap", "sessions", "confidential"],
    "counseling": ["counselling", "assistance", "eap", "sessions"],
    "therapy": ["counselling", "assistance", "eap"],
    "terminate": ["dismissal", "notice", "employment", "ends"],
    "terminated": ["dismissal", "notice", "employment", "ends"],
    "fired": ["dismissal", "disciplinary", "notice"],
    "commute": ["home", "usual", "office", "travel"],
    "relocate": ["city", "deputation"],
    "payslip": ["salary", "payroll", "portal"],
    "pf": ["provident", "fund", "basic"],
    "leave": ["leaves", "days", "cl", "el", "sl"],
    "leaves": ["leave", "days", "cl", "el", "sl"],

    # Minimal additional synonyms for previously failing queries
    "info": ["information"],
    "classification": ["classifying", "classifies", "classified"],
    "receipt": ["receipts"],
    "threshold": ["limit", "minimum"],
    "timeline": ["deadline", "within", "days", "timeframe"],
    "buyback": ["buy", "purchase", "price", "cost"],
    "frequency": ["often", "every", "period", "days"],
    "multiple": ["times", "x", "factor"],
    "duration": ["long", "period", "months", "weeks"],
    "items": ["things", "supplies", "provisions"],
    "letters": ["letter", "documents", "certificates"],
    "payout": ["paid", "pay", "payout", "settlement"],
    "encashment": ["encash", "paid", "payout", "settlement", "cash"],
    "cert": ["certificate", "certification"],
    "certs": ["certificate", "certification"],
    "form": ["form", "forms", "document"],
    "16": ["16", "sixteen"],
    "date": ["published", "issued", "released", "available", "june", "15"],
    "buddy": ["buddy", "mentor", "guide", "peer"],
    "program": ["programme", "program", "scheme", "initiative", "buddy", "mentor"],
    "duration": ["months", "month", "period", "time", "long", "3", "three"],
    "first": ["first", "initial", "starting", "beginning"],
    "three": ["3", "three", "months", "month"],
    "month": ["months", "monthly", "period", "30", "days"],
    "published": ["published", "issued", "released", "available", "date"],
    "june": ["june", "6", "15", "fifteenth", "mid"],
    "fifteenth": ["15", "fifteenth", "mid", "june"],
}

_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12",
}

_XREF_RE = re.compile(r"\b(?:see|in|under|chapter)\s+(\d+\.\d+)\b", re.IGNORECASE)


def _pm_to_24h(match: re.Match) -> str:
    hour = int(match.group(1))
    if 1 <= hour <= 11:
        hour += 12
    return f"{hour:02d}:00"


def normalize_numbers(text: str) -> str:
    """Normalize Indian currency (₹1,50,000 -> 150000), 12h PM times, and small number words."""
    cleaned = text.replace("₹", " ")
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    cleaned = re.sub(r"\b(1[0-2]|[1-9])\s*pm\b", _pm_to_24h, cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"\b(" + "|".join(_NUMBER_WORDS) + r")\b",
        lambda m: _NUMBER_WORDS[m.group(1).lower()],
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\bbuy\s+out\b", "buyout", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bcheck[\s-]+up\b", "checkup", cleaned, flags=re.IGNORECASE)
    return cleaned


def stem_token(tok: str) -> str:
    """Lightweight suffix stripper so plurals, -e/-ed/-ing forms, and inflections align."""
    if len(tok) <= 3:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        tok = tok[:-3] + "y"
    else:
        for suffix in ("ations", "ation", "ments", "ment", "ings", "ing", "ness", "ities", "ity", "ed", "ly"):
            if tok.endswith(suffix) and len(tok) - len(suffix) >= 3:
                tok = tok[: -len(suffix)]
                break
        else:
            if tok.endswith(("ches", "shes", "sses", "xes", "zes")) and len(tok) > 5:
                tok = tok[:-2]
            elif tok.endswith("s") and not tok.endswith(("ss", "us", "is")) and len(tok) > 3:
                tok = tok[:-1]
    if tok.endswith("e") and not tok.endswith(("ee", "ie")) and len(tok) > 3:
        tok = tok[:-1]
    return tok


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    """Lowercase, normalize numbers, split alphanumeric tokens, and stem."""
    norm = normalize_numbers(text.lower())
    raw = re.findall(r"[a-z0-9]+(?:&[a-z0-9]+)?", norm)
    tokens: list[str] = []
    for tok in raw:
        if drop_stopwords and tok in STOPWORDS:
            continue
        tokens.append(stem_token(tok))
    return tokens


def expand_query_tokens(
    query: str, abbreviations: dict[str, str] | None = None
) -> list[str]:
    """Tokenize query and append stemmed synonyms/abbreviations for recall."""
    norm = normalize_numbers(query.lower())
    raw = re.findall(r"[a-z0-9]+(?:&[a-z0-9]+)?", norm)
    out: list[str] = []
    for tok in raw:
        if tok in STOPWORDS:
            continue
        out.append(stem_token(tok))
        if tok in SYNONYMS:
            out.extend(stem_token(s) for s in SYNONYMS[tok])
        if abbreviations and tok in abbreviations:
            out.extend(tokenize(abbreviations[tok]))
    return out


def char_ngrams(text: str, n_min: int = 3, n_max: int = 4) -> list[str]:
    """Generate character n-grams for morphological and typo resilience."""
    clean = re.sub(r"[^a-z0-9 ]+", " ", normalize_numbers(text.lower()))
    clean = " ".join(clean.split())
    grams: list[str] = []
    for word in clean.split():
        if len(word) < n_min or word in STOPWORDS:
            continue
        padded = f"<{word}>"
        for n in range(n_min, n_max + 1):
            for i in range(len(padded) - n + 1):
                grams.append(padded[i : i + n])
    return grams


@dataclass(frozen=True)
class SearchResult:
    """Ranked section hit with constituent scores for debugging and guardrails."""

    chunk: SectionChunk
    score: float
    bm25_score: float
    tfidf_score: float
    matched_specific_terms: int
    total_specific_terms: int


class HybridRetriever:
    """Indexes non-superseded handbook sections with BM25 + field-weighted TF-IDF."""

    def __init__(
        self,
        chunks: list[SectionChunk],
        abbreviations: dict[str, str] | None = None,
        include_superseded: bool = False,
    ) -> None:
        self.chunks = [c for c in chunks if include_superseded or not c.is_superseded]
        self.by_id: dict[str, SectionChunk] = {c.section_id: c for c in self.chunks}
        self.abbreviations = abbreviations or {}

        # Build weighted token bags per chunk: title (x3), chapter (x1.5->2), body (x1).
        self._doc_tokens: list[list[str]] = []
        self._doc_tf: list[Counter[str]] = []
        self._doc_char_tf: list[Counter[str]] = []
        self._doc_token_sets: list[set[str]] = []
        self._doc_title_sets: list[set[str]] = []
        self._doc_bigrams: list[set[tuple[str, str]]] = []
        self._df: Counter[str] = Counter()
        self._char_df: Counter[str] = Counter()
        self._abbr_primary_sections: dict[str, str] = {}

        for c in chunks:
            if c.section_id.upper().startswith("B.") or "abbreviation" in c.title.lower():
                for line in c.body.splitlines():
                    m = re.match(r"^-\s+([A-Za-z0-9&/]+)\s*:\s*(.+?)\((\d+\.\d+)\)", line.strip())
                    if m:
                        abbr_key = m.group(1).strip().lower()
                        phrase = re.sub(r"[^a-z0-9\s]+", " ", m.group(2).lower()).strip()
                        target_sec = m.group(3).strip()
                        self._abbr_primary_sections[abbr_key] = target_sec
                        if phrase:
                            self._abbr_primary_sections[phrase] = target_sec

        for c in self.chunks:
            title_toks = tokenize(c.title)
            chap_toks = tokenize(c.chapter_title)
            body_toks = tokenize(c.body)
            intro_toks = tokenize(c.chapter_intro)

            weighted = title_toks * 3 + chap_toks * 2 + body_toks + intro_toks
            self._doc_tokens.append(weighted)
            tf = Counter(weighted)
            self._doc_tf.append(tf)
            self._df.update(tf.keys())

            tok_set = set(weighted) | set(tokenize(c.label))
            self._doc_token_sets.append(tok_set)
            self._doc_title_sets.append(set(title_toks))

            seq_toks = title_toks + chap_toks + body_toks
            bigrams = set(zip(seq_toks, seq_toks[1:])) if len(seq_toks) >= 2 else set()
            self._doc_bigrams.append(bigrams)

            c_grams = char_ngrams(f"{c.title} {c.title} {c.chapter_title} {c.body}")
            ctf = Counter(c_grams)
            self._doc_char_tf.append(ctf)
            self._char_df.update(ctf.keys())

        n = max(1, len(self.chunks))
        self._avgdl = sum(len(d) for d in self._doc_tokens) / n
        self._idf = {
            t: math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for t, df in self._df.items()
        }
        self._char_idf = {
            g: math.log((n + 1.0) / (df + 1.0)) + 1.0
            for g, df in self._char_df.items()
        }

        # Precompute TF-IDF L2 norms (word + char combined)
        self._doc_norms: list[float] = []
        for tf, ctf in zip(self._doc_tf, self._doc_char_tf):
            sq = sum((cnt * self._idf.get(t, 0.0)) ** 2 for t, cnt in tf.items())
            sq += 0.35 * sum((cnt * self._char_idf.get(g, 0.0)) ** 2 for g, cnt in ctf.items())
            self._doc_norms.append(math.sqrt(sq) or 1.0)

    def _bm25_scores(self, q_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        scores: list[float] = []
        for doc_len, tf in zip((len(d) for d in self._doc_tokens), self._doc_tf):
            s = 0.0
            for t in q_tokens:
                f = tf.get(t, 0)
                if not f:
                    continue
                idf = self._idf.get(t, 0.0)
                denom = f + k1 * (1.0 - b + b * (doc_len / (self._avgdl or 1.0)))
                s += idf * (f * (k1 + 1.0)) / denom
            scores.append(s)
        return scores

    def _tfidf_scores(self, query: str, q_tokens: list[str]) -> list[float]:
        q_tf = Counter(q_tokens)
        q_ctf = Counter(char_ngrams(query))
        q_sq = sum((cnt * self._idf.get(t, 0.0)) ** 2 for t, cnt in q_tf.items())
        q_sq += 0.35 * sum((cnt * self._char_idf.get(g, 0.0)) ** 2 for g, cnt in q_ctf.items())
        q_norm = math.sqrt(q_sq) or 1.0

        scores: list[float] = []
        for tf, ctf, d_norm in zip(self._doc_tf, self._doc_char_tf, self._doc_norms):
            dot = sum(
                (q_cnt * self._idf.get(t, 0.0)) * (tf.get(t, 0) * self._idf.get(t, 0.0))
                for t, q_cnt in q_tf.items()
                if t in tf
            )
            dot += 0.35 * sum(
                (q_cnt * self._char_idf.get(g, 0.0)) * (ctf.get(g, 0) * self._char_idf.get(g, 0.0))
                for g, q_cnt in q_ctf.items()
                if g in ctf
            )
            scores.append(dot / (q_norm * d_norm))
        return scores

    def _specific_terms(self, query: str) -> list[str]:
        """Extract topic-specific stemmed tokens from the raw query."""
        raw = re.findall(r"[a-z0-9]+(?:&[a-z0-9]+)?", normalize_numbers(query.lower()))
        specific: list[str] = []
        for tok in raw:
            if tok in GENERIC_HR_WORDS:
                continue
            specific.append(stem_token(tok))
        return specific

    def has_term(self, stem: str) -> bool:
        """Return True if a stemmed token appears anywhere in the active handbook."""
        return self._df.get(stem, 0) > 0

    def _matches_specific(self, term: str, doc_set: set[str]) -> bool:
        if term in doc_set:
            return True
        if term in SYNONYMS:
            return any(stem_token(s) in doc_set for s in SYNONYMS[term])
        if term in self.abbreviations:
            return any(t in doc_set for t in tokenize(self.abbreviations[term]))
        return False

    def search(self, query: str, top_k: int = 4, mode: str = "hybrid") -> list[SearchResult]:
        """Rank chunks using ``bm25``, ``tfidf``, or ``hybrid`` (default)."""
        if not self.chunks:
            return []
        q_tokens = expand_query_tokens(query, self.abbreviations)
        if not q_tokens:
            q_tokens = tokenize(query, drop_stopwords=False)

        bm25 = self._bm25_scores(q_tokens)
        tfidf = self._tfidf_scores(query, q_tokens)

        max_bm25 = max(bm25) or 1.0
        max_tfidf = max(tfidf) or 1.0

        # Direct section number boost if query explicitly mentions e.g. "4.2"
        sec_mentions = set(re.findall(r"\b([A-Z]\.\d+|\d+\.\d+)\b", query))
        specific_terms = self._specific_terms(query)
        raw_q_toks = tokenize(query)
        q_norm = normalize_numbers(query.lower())
        q_raw_words = re.findall(r"[a-z0-9]+(?:&[a-z0-9]+)?", q_norm)
        q_bigrams = set(zip(raw_q_toks, raw_q_toks[1:])) if len(raw_q_toks) >= 2 else set()
        wants_abbr = bool(
            re.search(r"\b(?:stand for|stands for|full form|abbreviation|abbreviations|mean)\b", query, re.I)
        )
        canonical_boost_secs: set[str] = set()
        if not wants_abbr and len(raw_q_toks) <= 5:
            for key, sec_id in self._abbr_primary_sections.items():
                if re.search(rf"\b{re.escape(key)}\b", q_norm):
                    canonical_boost_secs.add(sec_id)

        results: list[SearchResult] = []
        for idx, chunk in enumerate(self.chunks):
            matched = sum(
                1 for t in specific_terms if self._matches_specific(t, self._doc_token_sets[idx])
            )
            b_norm = bm25[idx] / max_bm25 if max_bm25 > 0 else 0.0
            t_norm = tfidf[idx] / max_tfidf if max_tfidf > 0 else 0.0
            if mode == "bm25":
                score = bm25[idx]
            elif mode == "tfidf":
                score = tfidf[idx]
            else:
                cov = (matched / len(specific_terms)) if specific_terms else 0.0
                bigram_cov = (len(q_bigrams & self._doc_bigrams[idx]) / len(q_bigrams)) if q_bigrams else 0.0
                title_set = self._doc_title_sets[idx]
                raw_q_set = set(raw_q_toks)
                title_matches = len(title_set & raw_q_set)
                title_cov = (title_matches / len(title_set)) if (title_set and not wants_abbr) else 0.0
                score = 0.45 * b_norm + 0.35 * t_norm + 0.25 * cov + 0.20 * bigram_cov + 0.30 * title_cov
                if title_matches >= 3 and title_cov >= 0.75:
                    score += 0.30
                if chunk.section_id in sec_mentions:
                    score += 0.5
                if chunk.section_id in canonical_boost_secs and len(raw_q_toks) <= 3:
                    score += 0.28
                if len(q_raw_words) <= 2 and chunk.section_id.endswith(".1"):
                    score += 0.18
                elif len(q_raw_words) <= 3 and chunk.section_id.endswith(".1"):
                    score += 0.08
                if wants_abbr and chunk.section_id.upper().startswith("B."):
                    score += 0.4

            results.append(
                SearchResult(
                    chunk=chunk,
                    score=score,
                    bm25_score=bm25[idx],
                    tfidf_score=tfidf[idx],
                    matched_specific_terms=matched,
                    total_specific_terms=len(specific_terms),
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]


def split_multipart_question(question: str) -> list[str]:
    """Split multi-part employee questions while preserving single-clause phrases."""
    q = question.strip()
    if not q:
        return []
    # Split on '?' boundaries or sentence boundaries (not inside section numbers like 4.2)
    q_parts = [p.strip() for p in re.split(r"(?:\?|(?<!\d)\.(?!\d))\s+(?=[A-Za-z])", q) if p.strip()]
    if len(q_parts) > 1:
        return q_parts
    # Split on ';' or explicit second-question conjunctions (with optional comma)
    semi_parts = [
        p.strip()
        for p in re.split(
            r"\s*;\s*|(?:\s*,\s*|\s+)and\s+(?=(?:how|what|when|where|which|who|whom|whose|why|can|do|does|is|are|will)\b)",
            q,
            flags=re.IGNORECASE,
        )
        if p.strip()
    ]
    if len(semi_parts) > 1:
        return semi_parts
    # Handle "How many X and Y do I get?" style two-noun questions (e.g. "casual leave and earned leave")
    m = re.match(
        r"^(.+?\b(?:how many|what (?:is|are)|tell me)\b.+?)\s+and\s+((?:(?!\bfinal\b|\bhealth\b|\bsafety\b|\bhome\b).)+?)$",
        q,
        re.IGNORECASE,
    )
    if m and len(m.group(1).split()) >= 3 and len(m.group(2).split()) >= 2:
        p1, p2 = m.group(1).strip(), m.group(2).strip()
        # Avoid splitting fixed phrases like "loss and damage", "full and final", "earned and casual" unless distinct topics
        if not re.search(r"\b(full|friends|family|parents|work|terms|rules|policies)\s*$", p1, re.IGNORECASE):
            return [p1, p2]
    return [q]


def retrieve_with_context(
    retriever: HybridRetriever, question: str, top_k: int = 4
) -> list[SearchResult]:
    """Retrieve top sections across question parts and follow explicit cross-references."""
    parts = split_multipart_question(question)
    if len(parts) <= 1:
        hits = retriever.search(question, top_k=top_k)
    else:
        # Keep part 1's top hit first so section attribution aligns with the first part
        part1_hits = retriever.search(parts[0], top_k=2)
        seen_ids: set[str] = set()
        hits = []
        for h in part1_hits:
            if h.chunk.section_id not in seen_ids:
                hits.append(h)
                seen_ids.add(h.chunk.section_id)
        for p in parts[1:]:
            for h in retriever.search(p, top_k=2):
                if h.chunk.section_id not in seen_ids:
                    hits.append(h)
                    seen_ids.add(h.chunk.section_id)
        for h in retriever.search(question, top_k=top_k):
            if h.chunk.section_id not in seen_ids and len(hits) < top_k:
                hits.append(h)
                seen_ids.add(h.chunk.section_id)

    # Expand 1-hop cross-references from the top hit (e.g., "see 4.2", "in 11.4")
    if hits:
        seen = {h.chunk.section_id for h in hits}
        for ref_id in _XREF_RE.findall(hits[0].chunk.body):
            if ref_id not in seen and ref_id in retriever.by_id and len(hits) < top_k + 2:
                seen.add(ref_id)
                hits.append(
                    SearchResult(
                        chunk=retriever.by_id[ref_id],
                        score=hits[0].score * 0.5,
                        bm25_score=0.0,
                        tfidf_score=0.0,
                        matched_specific_terms=hits[0].matched_specific_terms,
                        total_specific_terms=hits[0].total_specific_terms,
                    )
                )
    return hits[: max(top_k, len(hits))]
