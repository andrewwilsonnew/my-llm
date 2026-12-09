import subprocess, sys, uuid

# Runs Python the model wrote, in a throwaway Docker container, and returns what it printed or the error, for the
# model to read. The code comes from a model, so it is treated as hostile: no network, a read-only filesystem but
# for a small /tmp, an unprivileged user with no capabilities and no way to gain any, and caps on memory, CPU,
# processes and time. Off unless serve.py is started with --allow-python (and Docker is running).
IMAGE = "python:3.13-alpine"
TIMEOUT = 10  # seconds of running, inside the container
MAX_OUTPUT = 1000  # characters (~250 tokens): the result shares the context with the conversation

def command(name, image=IMAGE, timeout=TIMEOUT):
    return ["docker", "run", "--rm", "-i", "--name", name,
            "--init",  # a real process 1: busybox's timeout kills its own pid, and process 1 would ignore the kill
            "--network", "none",  # no internet, no local services
            "--read-only", "--tmpfs", "/tmp:rw,size=16m,noexec",  # nothing outside /tmp is writable, nothing there runs
            "--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",  # nobody, no privileges
            "--memory", "256m", "--memory-swap", "256m", "--cpus", "1", "--pids-limit", "64",
            "--pull", "never",  # available() pulls it: a pull here would print its progress into the output
            "--workdir", "/tmp", image,
            "timeout", "-s", "KILL", str(timeout), "python", "-I", "-"]  # killed inside, whatever the host does

# The call is one line, so code with newlines comes with them escaped ("for i in range(3):\n    print(i)"). The
# escapes are undone only when the code doesn't parse as written, so "\n" inside a string literal stays as it was.
# compile() only parses: nothing runs on this side.
def source(code):
    code = code.strip()
    try:
        compile(code, "<model>", "exec")
        return code
    except SyntaxError:
        unescaped = code.replace("\\n", "\n").replace("\\t", "\t")
        return unescaped if unescaped != code else code

def run_python(code, image=IMAGE, timeout=TIMEOUT):
    name = f"my-llm-python-{uuid.uuid4().hex[:12]}"
    try:
        r = subprocess.run(command(name, image, timeout), input=source(code), capture_output=True, text=True,
                           timeout=timeout + 20)  # time to start the container, beyond the run's own limit
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        return f"error: no result in {timeout} seconds"
    except FileNotFoundError:
        return "error: Docker isn't installed, so Python can't run"
    if r.returncode == 125:  # Docker's own failure: not running, image missing
        return f"error: the sandbox didn't start: {r.stderr.strip()}"
    return result(r.stdout + r.stderr, r.returncode in (137, -9), timeout)

def result(out, killed, timeout):  # what the model is given: the output, why it stopped if killed, at most MAX_OUTPUT
    out = out.strip()
    if killed:  # SIGKILL: the time limit, or memory
        out = f"{out}\nerror: stopped after {timeout} seconds or for using too much memory".strip()
    out = out or "(no output)"
    return out if len(out) <= MAX_OUTPUT else out[:MAX_OUTPUT // 2] + "\n...\n" + out[-MAX_OUTPUT // 2:]

# For evaluate.py on a rented GPU, which has no Docker: the code in a plain subprocess, with the same time limit and
# a memory one, giving the same results as run_python. Not a sandbox: only for a throwaway machine. Never serve.py.
def run_unsandboxed(code, timeout=TIMEOUT):
    def limits():  # pragma: no cover (runs in the child, after the fork)
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    try:
        r = subprocess.run([sys.executable, "-I", "-"], input=source(code), capture_output=True, text=True,
                           timeout=timeout, cwd="/tmp", preexec_fn=limits if sys.platform == "linux" else None)
    except subprocess.TimeoutExpired as e:
        out = e.stdout or ""
        return result(out.decode(errors="replace") if isinstance(out, bytes) else out, True, timeout)
    return result(r.stdout + r.stderr, False, timeout)

def available(image=IMAGE):  # Docker running and the image present (pulled if missing): (ok, why not)
    try:
        if subprocess.run(["docker", "info"], capture_output=True).returncode:
            return False, "Docker isn't running"
    except FileNotFoundError:
        return False, "Docker isn't installed"
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode:
        if subprocess.run(["docker", "pull", "-q", image], capture_output=True).returncode:
            return False, f"can't pull {image}"
    return True, ""
