"""Pre-retrieval query processing (multi-query expansion).

With an LLM available, the question is rewritten into a few alternative search
queries (RAG-Fusion style). Without one, two rule-based variants are made: a
keyword-only version of the question and a version expanded with domain
synonyms (for example "fine" also searches "penalty", "late fee").
"""
from . import llm
from .text_utils import tokenize

SYNONYMS = {
    "fee": ["tuition", "charges"],
    "fees": ["tuition", "charges"],
    "cost": ["fee", "charges"],
    "fine": ["penalty", "late fee"],
    "penalty": ["fine"],
    "gpa": ["cgpa", "grade"],
    "cgpa": ["gpa"],
    "fail": ["probation", "dismissed", "f grade"],
    "kicked": ["dismissed", "expulsion"],
    "absent": ["attendance", "absence"],
    "absence": ["attendance"],
    "missed": ["make-up", "medical certificate"],
    "scholarship": ["waiver", "financial aid"],
    "dorm": ["hostel"],
    "accommodation": ["hostel", "room"],
    "bus": ["transport", "route"],
    "internet": ["wi-fi", "network"],
    "wifi": ["wi-fi", "network"],
    "password": ["login", "help desk"],
    "copying": ["plagiarism", "cheating"],
    "cheat": ["cheating", "plagiarism"],
    "drop": ["withdraw", "freeze"],
    "quit": ["withdraw", "freeze"],
    "books": ["borrow", "library"],
    "deadline": ["dates", "close"],
    "money": ["refund", "fee"],
    "leave": ["withdraw", "leave"],
    "percentage": ["percent", "marks"],
    "worth": ["marks", "assessment"],
    "exam": ["examination"],
    "marks": ["grade", "assessment"],
    "requirements": ["eligibility"],
}

REWRITE_PROMPT = (
    "You rewrite a student's question into search queries for a university handbook. "
    "Write 3 different short search queries that use the formal terms a handbook would use. "
    "Return only the queries, one per line, without numbering."
)


def rule_based_variants(question):
    tokens = tokenize(question)
    variants = []
    keyword_q = " ".join(tokens)
    if keyword_q and keyword_q != question.lower():
        variants.append(keyword_q)
    extra = []
    for t in tokens:
        extra.extend(SYNONYMS.get(t, []))
    if extra:
        variants.append(keyword_q + " " + " ".join(extra))
    return variants


def expand_query(question, use_llm=True):
    queries = [question]
    rewrites = llm.complete(REWRITE_PROMPT, question, max_tokens=300) if use_llm else None
    if rewrites:
        for line in rewrites.splitlines():
            line = line.strip(" -*0123456789.").strip()
            if line and line.lower() != question.lower():
                queries.append(line)
        queries = queries[:4]
    else:
        queries.extend(rule_based_variants(question))
    return queries
