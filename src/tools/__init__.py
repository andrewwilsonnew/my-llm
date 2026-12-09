import re
from tools import calculator

# Tools a chat model can call (see chat.py for the call format and serve.py for the loop that runs them). A call is
# one line, name(argument), and a tool returns a short string: its result, or "error: ..." for the model to read.

TOOLS = {"calculator": calculator.calculator}

# Runs one call, "name(argument)", and returns the tool's result.
def run_tool(call):
    m = re.fullmatch(r"\s*(\w+)\((.*)\)\s*", call, re.S)
    if not m:
        return "error: a call is name(argument)"
    if m[1] not in TOOLS:
        return f"error: no tool called {m[1]}; the tools are {', '.join(TOOLS)}"
    return TOOLS[m[1]](m[2])
