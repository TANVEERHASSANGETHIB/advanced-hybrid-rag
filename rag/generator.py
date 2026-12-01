"""Answer generation from the final re-ranked chunks."""
from . import llm
from .text_utils import tokenize, split_sentences

SYSTEM_PROMPT = (
    "You are a helpful assistant for students of Northfield Institute of Technology. "
    "Answer the question using only the numbered handbook passages given to you. "
    "Include exact numbers, fees and deadlines when they are relevant and cite passages like [1] or [2]. "
    "If the passages do not contain the answer, say that the handbook does not cover it."
)


def build_prompt(question, chunks):
    ctx = "\n\n".join(f"[{i}] ({c['title']} - {c['section']})\n{c['text']}" for i, c in enumerate(chunks, 1))
    return f"Handbook passages:\n\n{ctx}\n\nQuestion: {question}"


def extractive_answer(question, chunks, max_sentences=3):
    q_terms = set(tokenize(question))
    scored = []
    for rank, c in enumerate(chunks, 1):
        for sent in split_sentences(c["text"]):
            overlap = len(q_terms & set(tokenize(sent)))
            if overlap:
                scored.append((overlap + 1.0 / rank, sent, rank))
    if not scored:
        return "The handbook does not seem to cover this question."
    scored.sort(key=lambda x: x[0], reverse=True)
    return " ".join(f"{s} [{r}]" for _, s, r in scored[:max_sentences])


def generate(question, chunks, mode="auto"):
    if mode in ("auto", "llm"):
        answer = llm.complete(SYSTEM_PROMPT, build_prompt(question, chunks))
        if answer:
            return answer, "claude"
        if mode == "llm":
            raise RuntimeError("LLM not available. Set ANTHROPIC_API_KEY and install anthropic.")
    return extractive_answer(question, chunks), "extractive"
