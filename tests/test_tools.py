import pytest
from tools import run_tool
from tools.calculator import calculator

# 9. The calculator tool: exact arithmetic, and nothing but arithmetic.

@pytest.mark.parametrize("expression, result", [
    ("17 * 23", "391"), ("2 + 3 * 4", "14"), ("(2 + 3) * 4", "20"), ("10 / 4", "2.5"), ("10 / 2", "5"),
    ("0.1 + 0.2", "0.3"), ("7 // 2", "3"), ("7 % 3", "1"), ("2 ** 10", "1024"), ("-5 + +2", "-3"),
    ("sqrt(5184)", "72"), ("15 / 100 * 240", "36"), ("1,234 + 1", "1235"), ("6 × 7", "42"), ("9 ÷ 3", "3"),
    ("2^8", "256"), ("65752 * 87774", "5771316048"), ("1 / 3", "0.3333333333"), (" 4 ", "4"),
    ("round(30 * 38.22, 2)", "1146.60"), ("round(63.29 / 4, 2)", "15.82"), ("round(2.5)", "2"), ("round(7.6)", "8"),
    ("round(10 / 3, 2) * 3", "9.99"), ("round(1 / 3, 0)", "0")])
def test_arithmetic(expression, result):
    assert calculator(expression) == result

@pytest.mark.parametrize("expression, error", [
    ("1 / 0", "division by zero"), ("5 % 0", "division by zero"), ("9 ** 9 ** 9", "number too large"),
    ("10 ** 200", "number too large"), ("10.0 ** 400", "error: (34"), ("(-8) ** 0.5", "no real answer"),
    ("sqrt(-1)", "no real answer"), ("__import__('os').system('ls')", "only numbers"), ("x + 1", "only numbers"),
    ("'a' * 3", "only numbers"), ("True + 1", "only numbers"), ("sqrt(4, 5)", "only numbers"), ("round(1, 2, 3)", "only numbers"),
    ("round(1.5, 11)", "0 to 10 decimal places"), ("round(1.5, 0.5)", "0 to 10 decimal places"), ("1 +", "not an arithmetic"),
    ("(" * 5000 + "1" + ")" * 5000, "too long"), ("1" + " + 1" * 100, "too long")])
def test_refuses_what_is_not_arithmetic_or_too_big(expression, error):
    assert calculator(expression).startswith("error") and error in calculator(expression)

def test_deeply_nested_brackets_are_refused(monkeypatch):
    from tools import calculator as module
    monkeypatch.setattr(module.ast, "parse", lambda *a, **k: (_ for _ in ()).throw(RecursionError()))
    assert calculator("((1))") == "error: not an arithmetic expression"

def test_run_tool():
    assert run_tool("calculator(17 * 23)") == "391"
    assert run_tool(" calculator((1 + 2) * 3) ") == "9"
    assert run_tool("search(cats)").startswith("error: no tool called search; the tools are calculator")
    assert run_tool("17 * 23") == "error: a call is name(argument)"
