import shutil, subprocess
import pytest
import serve
from tools import TOOLS, python as py
from tools.python import available, command, run_python, source

# 16. The python tool: model-written code in a locked-down Docker container. Docker is faked here (FakeDocker), apart
# from test_in_a_real_container, which runs only where Docker is up.

def test_the_container_is_locked_down():
    cmd = command("box", "img", 7)
    for flag in (["--network", "none"], ["--read-only"], ["--user", "65534:65534"], ["--cap-drop", "ALL"],
                 ["--security-opt", "no-new-privileges"], ["--memory", "256m"], ["--memory-swap", "256m"],
                 ["--pids-limit", "64"], ["--init"], ["--rm"], ["--name", "box"], ["--pull", "never"]):
        assert any(cmd[i:i + len(flag)] == flag for i in range(len(cmd))), flag
    assert cmd[cmd.index("img"):] == ["img", "timeout", "-s", "KILL", "7", "python", "-I", "-"]
    assert "/tmp:rw,size=16m,noexec" in cmd

def test_source_undoes_escaped_newlines_only_when_needed():
    assert source(" print(1) ") == "print(1)"
    assert source(r"for i in range(2):\n    print(i)") == "for i in range(2):\n    print(i)"
    assert source(r'print("a\nb")') == r'print("a\nb")'  # parses as written: a string's \n is left alone
    assert source("print(") == "print("  # broken either way: left for Python to report

class FakeDocker:  # subprocess.run for docker, answering with what the test set
    def __init__(self, monkeypatch, **answers):
        self.calls, self.answers = [], answers
        monkeypatch.setattr(py.subprocess, "run", self)

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        answer = self.answers.get(cmd[1], (0, "", ""))
        if isinstance(answer, BaseException):
            raise answer
        code, out, err = answer
        return subprocess.CompletedProcess(cmd, code, out, err)

def test_run_python_returns_the_output_or_the_error(monkeypatch):
    fake = FakeDocker(monkeypatch, run=(0, "5050\n", ""))
    assert run_python("print(sum(range(101)))") == "5050"
    assert fake.calls[0][:2] == ["docker", "run"]
    FakeDocker(monkeypatch, run=(1, "", "Traceback ...\nZeroDivisionError: division by zero\n"))
    assert run_python("1/0").endswith("ZeroDivisionError: division by zero")
    FakeDocker(monkeypatch, run=(137, "partial\n", ""))
    assert run_python("x", timeout=3) == "partial\nerror: stopped after 3 seconds or for using too much memory"
    FakeDocker(monkeypatch, run=(125, "", "Cannot connect to the Docker daemon\n"))
    assert run_python("x") == "error: the sandbox didn't start: Cannot connect to the Docker daemon"
    FakeDocker(monkeypatch, run=(0, "", ""))
    assert run_python("x = 1") == "(no output)"
    FakeDocker(monkeypatch, run=(0, "a" * 600 + "b" * 600, ""))
    long = run_python("x")
    assert len(long) <= py.MAX_OUTPUT + 5 and long.startswith("a") and long.endswith("b") and "\n...\n" in long

def test_run_python_kills_a_container_that_overruns(monkeypatch):
    fake = FakeDocker(monkeypatch, run=subprocess.TimeoutExpired("docker", 30))
    assert run_python("while True: pass", timeout=4) == "error: no result in 4 seconds"
    assert fake.calls[1][:2] == ["docker", "kill"] and fake.calls[1][2] == fake.calls[0][fake.calls[0].index("--name") + 1]
    FakeDocker(monkeypatch, run=FileNotFoundError())
    assert "Docker isn't installed" in run_python("x")

def test_available(monkeypatch):
    FakeDocker(monkeypatch)
    assert available() == (True, "")
    FakeDocker(monkeypatch, info=(1, "", ""))
    assert available() == (False, "Docker isn't running")
    FakeDocker(monkeypatch, info=FileNotFoundError())
    assert available() == (False, "Docker isn't installed")
    fake = FakeDocker(monkeypatch, image=(1, "", ""))
    assert available() == (True, "") and fake.calls[-1][:3] == ["docker", "pull", "-q"]  # missing: pulled
    FakeDocker(monkeypatch, image=(1, "", ""), pull=(1, "", ""))
    assert available("img") == (False, "can't pull img")

def test_serve_allow_python(no_server, monkeypatch, capsys):
    monkeypatch.setattr("tools.TOOLS", dict(TOOLS))
    monkeypatch.setattr(serve, "TOOLS", __import__("tools").TOOLS)
    monkeypatch.setattr(py, "available", lambda: (False, "Docker isn't running"))
    with pytest.raises(SystemExit, match="--allow-python needs Docker: Docker isn't running"):
        serve.main(["c.pt", "--allow-python"])
    monkeypatch.setattr(py, "available", lambda: (True, ""))
    serve.main(["c.pt", "--allow-python"])
    assert "tools: calculator, python" in capsys.readouterr().out and serve.TOOLS["python"] is run_python
    serve.TOOLS.pop("python")
    serve.main(["c.pt"])
    assert "python" not in serve.TOOLS  # off by default

docker_up = shutil.which("docker") is not None and subprocess.run(["docker", "info"], capture_output=True).returncode == 0

@pytest.mark.skipif(not docker_up, reason="needs a running Docker")
def test_in_a_real_container():
    assert available() == (True, "")
    assert run_python(r"for i in range(3):\n    print(i * i)") == "0\n1\n4"
    assert "Read-only file system" in run_python("open('/etc/x', 'w')")
    assert run_python("import os; print(os.getuid())") == "65534"
    assert "error" in run_python("import socket; socket.create_connection(('1.1.1.1', 53), timeout=2)").lower()
    assert run_python("while True: pass", timeout=2).endswith("stopped after 2 seconds or for using too much memory")

def test_a_result_with_brackets_is_shown_with_round_ones_but_given_exactly(chat_tok, monkeypatch):
    from test_serve import Calls, call_ids
    monkeypatch.setattr("tools.TOOLS", {"python": lambda code: "[1, 4, 9]"})
    prompts = []
    real = serve.chat_prompt
    monkeypatch.setattr(serve, "chat_prompt", lambda tok, convo, room: prompts.append(list(convo)) or real(tok, convo, room))
    model = Calls([call_ids(chat_tok, "", "python(print([i * i for i in (1, 2, 3)]))"), chat_tok.encode("Done.") + [chat_tok.eot]])
    reply = "".join(serve.chat_reply(model, chat_tok, [{"role": "user", "content": "squares"}], 200, 80, 0.8, 50, 1.0))
    assert reply == " [python(print([i * i for i in (1, 2, 3)])) = (1, 4, 9)] Done."
    assert prompts[1][-1] == {"role": "tool", "content": "[1, 4, 9]"}
