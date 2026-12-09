# Builds data/calc_train.jsonl and data/calc_val.jsonl for finetune.py: conversations that teach a chat model to call
# the calculator (tools/calculator.py) for arithmetic, mixed with a quarter as many short ordinary smoltalk
# conversations (from get_chat_data.py) so it keeps chatting as before. Short ones because they are most of the tokens
# even so: a calculator conversation is ~65 tokens, a smoltalk one ~830 on average, and the long ones also set the
# memory needed. Smoltalk conversations that ask for arithmetic are left out: their replies do it unaided, which is
# what the calculator replaces.
# The calculator conversations are generated from templates: questions with random numbers, the call that answers
# them, the calculator's result, and a reply that uses it. Replies quote the result as the calculator gave it, never
# reworked (rounded, or with thousands commas): a model copies digits from its context far more reliably than it
# reworks them. Sums of money round in the call instead, as round(x, 2).
# Usage: python src/get_calc_data.py [--train 8000] [--val 400] [--chat-share 0.25] [--chat-chars 2000]   (after get_chat_data.py)
import argparse, json, os, random, re
from common import data_path
from tools.calculator import calculator

LEAD_INS = ["", "", "", "Let me work that out.", "I'll use the calculator.", "Let me calculate that.", "Sure."]
SYSTEMS = ["You are a helpful assistant.", "You are a friendly assistant. Keep answers short.",
           "You are an assistant that answers questions accurately."]
ARITHMETIC = re.compile(r"\d\s*[-+*/×÷^]\s*\d|\d\s*%|square root|squared|percent|\btimes\b|\bdivided\b")

def num(r, small=False):
    return r.randint(2, 99) if small or r.random() < 0.3 else r.randint(100, 99999)

def call_and_reply(r, question, expression, reply):
    result = calculator(expression)
    return [{"role": "user", "content": question},
            {"role": "assistant", "content": r.choice(LEAD_INS), "tool_call": f"calculator({expression})"},
            {"role": "tool", "content": result},
            {"role": "assistant", "content": reply(result)}]

def plain(r):
    a, b = num(r), num(r)
    sym, word = r.choice([("+", "plus"), ("-", "minus"), ("*", "times"), ("/", "divided by")])
    q = r.choice([f"What is {a} {sym} {b}?", f"What's {a} {word} {b}?", f"Calculate {a} {sym} {b}.",
                  f"How much is {a} {word} {b}?", f"{a} {sym} {b} = ?", f"Can you work out {a} {sym} {b}?"])
    return call_and_reply(r, q, f"{a} {sym} {b}", lambda x: r.choice([f"{a} {sym} {b} = {x}.", f"The answer is {x}.",
                                                                       f"{a} {word} {b} is {x}."]))

def bracketed(r):
    a, b, c = num(r, True), num(r), num(r, True)
    s1, s2 = r.choice("+-"), r.choice("*/")
    e = r.choice([f"({a} {s1} {b}) {s2} {c}", f"{a} {s2} ({b} {s1} {c})", f"{a} * {b} {s1} {c}"])
    return call_and_reply(r, r.choice([f"What is {e}?", f"Work out {e}.", f"Evaluate {e}."]), e,
                          lambda x: r.choice([f"{e} = {x}.", f"It comes to {x}."]))

def percent(r):
    p, b = r.choice([5, 10, 12.5, 15, 17.5, 20, 25, 30, 40, 75, r.randint(1, 99)]), num(r)
    return call_and_reply(r, r.choice([f"What is {p}% of {b}?", f"Calculate {p} percent of {b}.",
                                       f"How much is {p}% of {b}?"]), f"{p} / 100 * {b}", lambda x: f"{p}% of {b} is {x}.")

def power(r):
    if r.random() < 0.5:
        a = r.randint(2, 999)
        return call_and_reply(r, r.choice([f"What is the square root of {a * a}?", f"What's sqrt({a * a})?"]),
                              f"sqrt({a * a})", lambda x: f"The square root of {a * a} is {x}.")
    a, k = r.randint(2, 99), r.randint(2, 6)
    q = f"What is {a} squared?" if k == 2 else r.choice([f"What is {a} to the power of {k}?", f"What is {a}^{k}?"])
    return call_and_reply(r, q, f"{a} ** {k}", lambda x: f"{a} to the power of {k} is {x}.")

def shopping(r):
    n, price, item = r.randint(2, 48), r.randint(50, 9999) / 100, r.choice(["pens", "books", "tickets", "mugs", "shirts"])
    return call_and_reply(r, f"{item.capitalize()} cost £{price:.2f} each. How much do {n} {item} cost?",
                          f"round({n} * {price}, 2)", lambda x: f"{n} {item} at £{price:.2f} each cost £{x}.")

def split_bill(r):
    total, people = r.randint(2000, 99999) / 100, r.randint(2, 12)
    return call_and_reply(r, f"A meal costs £{total:.2f} and {people} of us are splitting it equally. What does each "
                             f"person pay?", f"round({total} / {people}, 2)", lambda x: f"Each person pays £{x}.")

def change(r):
    cost, paid = r.randint(100, 4999) / 100, r.choice([20, 50, 100])
    return call_and_reply(r, f"I paid £{paid} for something that cost £{cost:.2f}. How much change should I get?",
                          f"round({paid} - {cost}, 2)", lambda x: f"Your change is £{x}.")

def distance(r):
    speed, hours = r.randint(3, 120), r.choice([0.5, 1.5, 2, 2.5, 3, 4, 6, r.randint(1, 12)])
    return call_and_reply(r, f"If I travel at {speed} km/h for {hours} hours, how far do I go?", f"{speed} * {hours}",
                          lambda x: f"At {speed} km/h for {hours} hours you travel {x} km.")

def average(r):
    xs = [r.randint(1, 100) for _ in range(r.randint(3, 6))]
    listed = ", ".join(map(str, xs[:-1])) + f" and {xs[-1]}"
    return call_and_reply(r, f"What is the average of {listed}?", f"({' + '.join(map(str, xs))}) / {len(xs)}",
                          lambda x: f"The average is {x}.")

def area(r):
    w, h = r.randint(2, 500) / r.choice([1, 10]), r.randint(2, 500) / r.choice([1, 10])
    return call_and_reply(r, f"A room is {w:g} m by {h:g} m. What is its area?", f"{w:g} * {h:g}",
                          lambda x: f"The area is {x} square metres.")

def follow_up(r):  # a second question on the first answer: the model must call again with the new numbers
    convo = shopping(r) if r.random() < 0.5 else plain(r)
    k = r.randint(2, 12)
    previous = calculator(convo[1]["tool_call"][len("calculator("):-1])
    return convo + call_and_reply(r, r.choice([f"And {k} times that?", f"What about {k} times as much?"]),
                                  f"{previous} * {k}", lambda x: f"{k} times that is {x}.")

KINDS = [plain, plain, bracketed, percent, power, shopping, split_bill, change, distance, average, area, follow_up]

def calc_conversation(r):
    messages = r.choice(KINDS)(r)
    return ([{"role": "system", "content": r.choice(SYSTEMS)}] if r.random() < 0.3 else []) + messages

# The first n smoltalk conversations of path of at most max_chars characters (~4 a token) in which no user message asks
# for arithmetic, and that skip(messages), if given, doesn't rule out.
def chats(path, n, max_chars, skip=None):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            messages = json.loads(line)["messages"]
            if (sum(len(m["content"]) for m in messages) <= max_chars
                    and not any(m["role"] == "user" and ARITHMETIC.search(m["content"]) for m in messages)
                    and not (skip and skip(messages))):
                out.append(messages)
                if len(out) == n:
                    break
    return out

def write(out, generated, chat_file, n_chats, max_chars, seed, what=None, skip=None):
    rows = generated + chats(chat_file, n_chats, max_chars, skip)
    random.Random(seed).shuffle(rows)
    with open(out + ".part", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"messages": m}, ensure_ascii=False) + "\n" for m in rows)
    os.rename(out + ".part", out)
    print(f"{out}: {what or f'{len(generated):,} calculator conversations'} and {len(rows) - len(generated):,} from {chat_file}")

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=8000, help="calculator conversations to generate for training")
    p.add_argument("--val", type=int, default=400, help="and for validation")
    p.add_argument("--chat-share", type=float, default=0.25, help="smoltalk conversations per calculator one")
    p.add_argument("--chat-chars", type=int, default=2000, help="longest smoltalk conversation to take, in characters")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    for name, n, seed in (("val", args.val, args.seed + 1), ("train", args.train, args.seed)):
        chat_file = data_path(f"chat_{name}.jsonl")
        if not os.path.exists(chat_file):
            raise SystemExit(f"{chat_file} not found: run get_chat_data.py first")
        r = random.Random(seed)
        write(data_path(f"calc_{name}.jsonl"), [calc_conversation(r) for _ in range(n)], chat_file,
              round(n * args.chat_share), args.chat_chars, seed)

if __name__ == "__main__":
    main()
