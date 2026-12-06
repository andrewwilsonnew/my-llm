import re
from tokenizer import EOT

# The dataset strips citations and reference lists but keeps the back matter around them: section headings with
# nothing under them ("References", "External links"), the titles of external links, and the article's category tags
# ("1923 births", "British businesspeople", "Living people"). Over 90% of articles end this way, ~4-5% of all text.
# Left in, the model learns to write a block of headings and categories before every EOT. strip_tail cuts from the
# first back-matter heading whose section has no prose after it, then drops trailing lines that are clearly
# category tags, and up to two empty headings (a table section, whose table was stripped). Real end-of-article lists
# (a disambiguation page's entries, a list of office-holders) are kept, and list-only articles are left whole.
# Not "Bibliography" or "Literature": in an author's or a name's article those sections are the content (the works,
# the people with that name).
BACK_MATTER = {"see also", "notes", "references", "external links", "further reading", "sources", "citations",
               "footnotes", "works cited", "notes and references", "references and notes", "explanatory notes",
               "general references", "cited sources"}
CATEGORY = re.compile(r"^(living people|\d{1,4}s?( bc| bce)? (births|deaths)|.*\b(dis)?establishments in\b.*|"
                      r"\d+(st|nd|rd|th)-century\b.*|.*\bpeople from\b.*|.*\balumni\b.*|.*\bstubs?)$", re.I)
HEADING = re.compile(r"^([A-Z][A-Za-z&'-]*( [A-Za-z&'-]+){0,3}|\|[}-]?)$")  # "Charts", "Release history", "|}"
# A category tag is a short label: never a sentence. CATEGORY alone also matches prose that happens to mention
# "alumni" or "people from", and stripping those would cut an article's real closing paragraph.
is_category = lambda line: (bool(CATEGORY.match(line)) and len(line) < 100
                            and not line.rstrip().endswith((".", "!", "?", ":", ";", ",")))  # "(state)" tags end in ")"
is_prose = lambda line: len(line) >= 150 or (len(line) >= 60 and line.rstrip().endswith((".", "!", "?")))

def strip_tail(text):
    lines = text.rstrip().split("\n")
    for i, line in enumerate(lines):
        if line.strip().lower() in BACK_MATTER and not any(is_prose(l) for l in lines[i + 1:]):
            lines = lines[:i]
            break
    while lines and (not lines[-1].strip() or is_category(lines[-1].strip())):
        lines.pop()
    for _ in range(2):  # an emptied table section leaves one or two headings ("Charts", "Certifications")
        while lines and not lines[-1].strip():  # blank lines between headings don't count toward the two
            lines.pop()
        if lines and HEADING.match(lines[-1].strip()):
            lines.pop()
    # A list article (places, companies, acronyms) can be all short lines; if nothing prose-like survives, the rules
    # above were cutting content, not back matter, so keep the article as it was.
    return "\n".join(lines).rstrip() if any(is_prose(l) for l in lines) else text.strip()

# One article as the training text holds it: the title as a heading, the body without its back matter, and EOT on its
# own line. get_wikipedia.py writes articles this way, and evaluate.py rebuilds them the same way from the shards.
def format_article(title, text):
    return f"{title}\n\n{strip_tail(text)}\n{EOT}\n"
