from tools.wikipedia import cut

# How retrieved passages reach the model, shared by serve.py (which shows them) and get_rag_data.py (which trains on
# them), so a fine-tuned model sees at inference exactly the text it learned from: the model "calls" search with the
# question, and the result is "source: passage" blocks, at most RAG_CHARS (~375 tokens) in all.
RAG_CHARS = 1500

# The question as the search call's argument: one line, at most 200 characters, and nothing the page would take for
# the end of a call ("] " or ") = ").
def query(question):
    return " ".join(question.split())[:200].replace("[", "(").replace("]", ")").replace(") = ", ") - ")

# (source, passage) pairs as the tool result, cut to RAG_CHARS. Square brackets become round ones: the page marks a
# tool's result with square brackets.
def passages(found):
    return cut("\n\n".join(f"{source}: {text}" for source, text in found), RAG_CHARS).replace("[", "(").replace("]", ")")
