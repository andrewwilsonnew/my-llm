# Builds data/python_train.jsonl and data/python_val.jsonl for finetune.py: get_wiki_data.py's mix (lookups,
# calculator, ordinary chats) plus conversations that teach a model to answer with the python tool (tools/python.py):
# a question a few lines of code answer exactly (the 30th Fibonacci number, primes below 10,000, the weekday of a
# date), the call with that code, what it printed, and a reply that copies the output, as the calculator ones do.
# A tenth first forget to print, get "(no output)" back, and call again with the print: the commonest slip, and the
# tool's use, checking work and correcting it. The code is ours, not a model's, so it is run here to get its output,
# and the result is exactly what the sandbox returns (test_python_data checks some against it).
# Usage: python src/get_python_data.py [--train 8000] [--val 400] [--forgot 0.1]   (after get_wiki_data.py)
import argparse, contextlib, datetime, io, random
from get_wiki_data import add_to_mix

LEAD_INS = ["", "", "", "Let me run some code.", "I'll work that out in Python.", "Let me check with Python."]
WORDS = "river window garden silver planet orange bridge castle forest dragon lantern rocket pepper marble".split()
MONTHS = "January February March April May June July August September October November December".split()

def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"

def phrase(r, k=3):
    return " ".join(r.sample(WORDS, k))

def a_date(r):
    return datetime.date(r.randint(1900, 2030), r.randint(1, 12), r.randint(1, 28))

def spoken(d):
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"

# Each kind gives (question, code, reply from the output).
def fibonacci(r):
    n = r.randint(10, 90)
    return (f"What is the {ordinal(n)} Fibonacci number?", f"a, b = 0, 1\nfor _ in range({n}):\n    a, b = b, a + b\nprint(a)",
            lambda out: f"The {ordinal(n)} Fibonacci number is {out}.")

def primes_below(r):
    n = r.choice([100, 500, 1000, 5000, 10000, 20000, r.randint(100, 30000)])
    return (f"How many prime numbers are there below {n:,}?",
            f"print(sum(all(k % d for d in range(2, int(k ** 0.5) + 1)) for k in range(2, {n})))",
            lambda out: f"There are {out} primes below {n:,}.")

def is_prime(r):
    n = r.randint(2, 10**6) | 1
    return (f"Is {n} a prime number?", f"n = {n}\nprint(all(n % d for d in range(2, int(n ** 0.5) + 1)))",
            lambda out: f"Yes, {n} is prime." if out == "True" else f"No, {n} is not prime.")

def factorial(r):
    n = r.randint(10, 40)
    return f"What is {n} factorial?", f"import math\nprint(math.factorial({n}))", lambda out: f"{n}! = {out}."

def digit_sum(r):
    k = r.randint(10, 300)
    return (f"What is the sum of the digits of 2 to the power {k}?", f"print(sum(int(d) for d in str(2 ** {k})))",
            lambda out: f"The digits of 2^{k} add up to {out}.")

def reverse(r):
    p = phrase(r, r.randint(1, 3))
    return f"Reverse the string '{p}'.", f"print('{p}'[::-1])", lambda out: f"Reversed, it is '{out}'."

def vowels(r):
    p = phrase(r)
    return (f"How many vowels are in '{p}'?", f"print(sum(c in 'aeiou' for c in '{p}'))",
            lambda out: f"'{p}' has {out} vowels.")

def letter_count(r):
    p = phrase(r)
    c = r.choice(sorted(set(p.replace(" ", ""))))
    return (f"How many times does the letter '{c}' appear in '{p}'?", f"print('{p}'.count('{c}'))",
            lambda out: f"The letter '{c}' appears {out} times.")

def sort_numbers(r):
    nums = ", ".join(str(r.randint(-99, 999)) for _ in range(r.randint(4, 9)))
    return f"Sort these numbers from smallest to largest: {nums}.", f"print(sorted([{nums}]))", lambda out: f"Sorted: {out}."

def days_between(r):
    a, b = sorted([a_date(r), a_date(r)])
    return (f"How many days are there between {spoken(a)} and {spoken(b)}?",
            f"from datetime import date\nprint((date({b.year}, {b.month}, {b.day}) - date({a.year}, {a.month}, {a.day})).days)",
            lambda out: f"There are {out} days between them.")

def weekday(r):
    d = a_date(r)
    return (f"What day of the week was {spoken(d)}?",
            f"from datetime import date\nprint(date({d.year}, {d.month}, {d.day}).strftime('%A'))",
            lambda out: f"{spoken(d)} was a {out}.")

def gcd(r):
    a, b = r.randint(12, 99999), r.randint(12, 99999)
    return (f"What is the greatest common divisor of {a} and {b}?", f"import math\nprint(math.gcd({a}, {b}))",
            lambda out: f"The greatest common divisor of {a} and {b} is {out}.")

def binary(r):
    n = r.randint(2, 10**6)
    return f"What is {n} in binary?", f"print(bin({n})[2:])", lambda out: f"{n} in binary is {out}."

def collatz(r):
    n = r.randint(3, 10**5)
    return (f"How many steps does the Collatz sequence starting at {n} take to reach 1?",
            f"n, steps = {n}, 0\nwhile n != 1:\n    n = n // 2 if n % 2 == 0 else 3 * n + 1\n    steps += 1\nprint(steps)",
            lambda out: f"Starting at {n}, it takes {out} steps to reach 1.")

def sum_squares(r):
    n = r.randint(10, 5000)
    return (f"What is the sum of the squares of the numbers from 1 to {n}?", f"print(sum(i * i for i in range(1, {n} + 1)))",
            lambda out: f"The sum of the squares from 1 to {n} is {out}.")

KINDS = [fibonacci, primes_below, is_prime, factorial, digit_sum, reverse, vowels, letter_count, sort_numbers,
         days_between, weekday, gcd, binary, collatz, sum_squares]

# What the sandbox would return for code we wrote: stdout and stderr, stripped, or "(no output)". Run in this
# process, since the code is ours: test_python_data compares a sample with the real sandbox.
def output(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().strip() or "(no output)"

def as_call(code):  # a call is one line: the code's newlines are written as \n (tools/python.py undoes them)
    return f"python({code.replace(chr(10), chr(92) + 'n')})"

def python_conversation(r, forgot=False):
    question, code, reply = r.choice(KINDS)(r)
    out = output(code)
    convo = [{"role": "user", "content": question}]
    if forgot:  # the last line without its print: the value is computed and thrown away
        lines = code.split("\n")
        lines[-1] = lines[-1].removeprefix("print(").removesuffix(")")
        convo += [{"role": "assistant", "content": r.choice(LEAD_INS), "tool_call": as_call("\n".join(lines))},
                  {"role": "tool", "content": output("\n".join(lines))},
                  {"role": "assistant", "content": "That printed nothing; I need to print the result.", "tool_call": as_call(code)}]
    else:
        convo += [{"role": "assistant", "content": r.choice(LEAD_INS), "tool_call": as_call(code)}]
    return convo + [{"role": "tool", "content": out}, {"role": "assistant", "content": reply(out)}]

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=8000, help="python conversations to generate for training")
    p.add_argument("--val", type=int, default=400, help="and for validation")
    p.add_argument("--forgot", type=float, default=0.1, help="share whose first call forgets to print")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    for name, n, seed in (("val", args.val, args.seed + 1), ("train", args.train, args.seed)):
        r = random.Random(seed)
        new = [python_conversation(r, r.random() < args.forgot) for _ in range(n)]
        out, mixed = add_to_mix(name, new, "python", seed)
        print(f"{out}: {len(new):,} python conversations and {mixed:,} from wiki_{name}.jsonl")

if __name__ == "__main__":
    main()
