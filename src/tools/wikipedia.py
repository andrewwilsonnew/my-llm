import re, sqlite3
from wikiclean import is_prose, strip_tail

# Wikipedia lookup over a local full-text index (SQLite's FTS5, in the standard library): get_wiki_index.py builds it
# from the Wikipedia text the models were trained on, and mcp_tools/wikipedia_server.py serves lookup() to serve.py.
# A query that names an article (any case) gets the start of that article; anything else gets the paragraph that best
# matches its words. Either way at most MAX_CHARS characters (~250 tokens): the result shares a 2,048-token context
# with the conversation.
MAX_CHARS = 1000
LEAD_CHARS = 600  # an article's opening paragraphs are joined up to about this length

# The dataset leaves gaps where it removed a pronunciation ("Albedo (; ) is", "Alan Mathison Turing  (; 23 June 1912
# – 7 June 1954)"). Square brackets become round ones: the web page marks a tool's result with square brackets.
def clean(text):
    text = re.sub(r"\(\s*[;,]\s*", "(", text)
    text = re.sub(r"\s*\(\s*\)", "", text)
    return re.sub(r"  +", " ", text).replace("[", "(").replace("]", ")")

# text cut to at most n characters, at the end of a sentence if there is one in the second half, else at a word.
def cut(text, n=None):
    n = n or MAX_CHARS
    if len(text) <= n:
        return text
    end = text[:n].rfind(". ")
    return text[:end + 1] if end > n // 2 else text[:text[:n - 1].rfind(" ")] + "…"

def paragraphs(text):  # the prose paragraphs of an article: no headings, lists or back matter
    return [p for p in (clean(p.strip()) for p in strip_tail(text).split("\n\n")) if is_prose(p) and "\n" not in p]

def lead(paras):  # the opening paragraphs, up to about LEAD_CHARS
    out = paras[:1]
    for p in paras[1:]:
        if len("\n\n".join(out + [p])) > LEAD_CHARS:
            break
        out.append(p)
    return "\n\n".join(out)

# Builds the index at path from (title, text) pairs: each article's lead, and every prose paragraph for searching.
def build(articles, path):
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE articles(title TEXT PRIMARY KEY COLLATE NOCASE, lead TEXT);
        CREATE VIRTUAL TABLE paragraphs USING fts5(title, text, tokenize='porter unicode61');""")
    n = 0
    for title, text in articles:
        paras = paragraphs(text)
        if paras and db.execute("INSERT OR IGNORE INTO articles VALUES (?, ?)", (title, lead(paras))).rowcount:
            db.executemany("INSERT INTO paragraphs VALUES (?, ?)", [(title, p) for p in paras])
            n += 1
    db.commit()
    db.execute("INSERT INTO paragraphs(paragraphs) VALUES ('optimize')")  # merge the index segments: faster lookups
    db.close()
    return n

def connect(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)

# The answer to a query, as "Title: text". The words are quoted for FTS5, so the query can't use its syntax; all of
# them must match, or failing that any, and a match in the title counts ten times one in the text.
def lookup(db, query):
    query = query.strip().strip("\"'").strip()
    if row := db.execute("SELECT title, lead FROM articles WHERE title = ?", (query,)).fetchone():
        return cut(f"{row[0]}: {row[1]}")
    words = re.findall(r"\w+", query)
    for op in (" AND ", " OR "):
        if words and (row := db.execute("SELECT title, text FROM paragraphs WHERE paragraphs MATCH ? "
                                        "ORDER BY bm25(paragraphs, 10.0, 1.0) LIMIT 1",
                                        (op.join(f'"{w}"' for w in words),)).fetchone()):
            return cut(f"{row[0]}: {row[1]}")
    return f"no Wikipedia article found for {query}"
