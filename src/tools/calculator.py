import ast, math, operator, re

# Arithmetic on numbers only: the expression is parsed into a syntax tree and only numbers, + - * / // % **, brackets,
# sqrt() and round() are evaluated. Never Python's eval(): the text comes from the model, and eval would run anything.
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}

def sqrt(x):
    if x < 0:
        raise ValueError("no real answer")
    return math.sqrt(x)

def round_to(x, places=0):
    if places != int(places) or not 0 <= places <= 10:
        raise ValueError("round() takes 0 to 10 decimal places")
    return round(x, int(places))

FUNCS = {"sqrt": sqrt, "round": round_to}
LIMIT = 1e100  # larger numbers are refused: 9 ** 9 ** 9 would otherwise take minutes and gigabytes to compute

def evaluate(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        a, b = evaluate(node.left), evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(b) > 1000:  # before computing it: a big power is the slow case
            raise ValueError("number too large")
        value = OPS[type(node.op)](a, b)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        value = UNARY[type(node.op)](evaluate(node.operand))
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCS
          and 1 <= len(node.args) <= (2 if node.func.id == "round" else 1) and not node.keywords):
        value = FUNCS[node.func.id](*map(evaluate, node.args))
    else:
        raise ValueError("only numbers, + - * / // % ** ( ), sqrt(x) and round(x, places) are allowed")
    if isinstance(value, complex) or abs(value) > LIMIT:  # (-8) ** 0.5 is complex
        raise ValueError("number too large" if not isinstance(value, complex) else "no real answer")
    return value

# Integers exactly; other numbers to 10 significant figures, so 0.1 + 0.2 is 0.3 and 10 / 4 is 2.5. A whole expression
# that is round(x, places) shows exactly that many places, so round(30 * 38.22, 2) is 1146.60, as money is written:
# the model then copies the result instead of having to rewrite its digits, which a small model gets wrong.
def format_number(x, places=None):
    if places:
        return f"{x:.{places}f}"
    if isinstance(x, float) and x.is_integer() and abs(x) < 1e15:
        x = int(x)
    return str(x) if isinstance(x, int) else f"{x:.10g}"

# Also takes what people (and models) write for arithmetic: × ÷ ^ and thousands separators (1,234).
def calculator(expression):
    text = expression.replace("×", "*").replace("÷", "/").replace("^", "**")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    if len(text) > 200:
        return "error: expression too long"
    try:
        tree = ast.parse(text.strip(), mode="eval").body
        rounded = isinstance(tree, ast.Call) and getattr(tree.func, "id", None) == "round" and len(tree.args) == 2
        return format_number(evaluate(tree), int(evaluate(tree.args[1])) if rounded else None)
    except ZeroDivisionError:
        return "error: division by zero"
    except (ValueError, OverflowError) as e:
        return f"error: {e}"
    except (SyntaxError, RecursionError):  # RecursionError: thousands of nested brackets
        return "error: not an arithmetic expression"
