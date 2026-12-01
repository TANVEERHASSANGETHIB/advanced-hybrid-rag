import re

STOPWORDS = set("""
a an and are as at be been being but by can could did do does doing for from had has have having he her
here hers him his how i if in into is it its itself just me more most my no nor not of off on once only or
other our ours out over own same she should so some such than that the their theirs them then there these
they this those through to too under until up very was we were what when where which while who whom why
will with would you your yours about above after again against all am any because before below between
both during each few further also per may might must
""".split())

_token_re = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")


def tokenize(text, remove_stopwords=True):
    tokens = _token_re.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]
