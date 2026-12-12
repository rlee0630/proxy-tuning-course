"""Run the official DS-1000 tests inside the disposable CPU container."""
import os
import signal
import sys
import traceback


class EvaluationTimeout(BaseException):
    pass


def deadline(*_):
    raise EvaluationTimeout()


def evaluate(program):
    # test_program appends a one-line repr of the completion at this boundary.
    context, separator, submission = program.rpartition("\ncode = ")
    if not separator:
        raise ValueError("Missing grading harness")
    env = {"__name__": "__main__"}
    exec(compile(context, "<ds1000-harness>", "exec"), env)
    # The official harness executes an input preamble, the submitted code and,
    # for some tasks, postprocessing. Track where the submission starts for
    # dependency errors raised while running a trusted preamble.
    prefix = env.get("exec_context", "").partition("[insert]")[0]
    first_submission_line = prefix.count("\n") + 1
    try:
        exec(compile("code = " + submission, "<ds1000-driver>", "exec"), env)
    except EvaluationTimeout:
        raise
    except BaseException as exc:
        frames = [(f.f_code.co_filename, f.f_code.co_name, line)
                  for f, line in traceback.walk_tb(exc.__traceback__)]
        fixture = any(file == "<ds1000-harness>" and name == "generate_test_case"
                      for file, name, _ in frames)
        preamble = any(file == "<string>" and name == "<module>" and line < first_submission_line
                       for file, name, line in frames)
        if fixture or (preamble and isinstance(exc, (ImportError, OSError))):
            raise
        return "failed"
    return "passed"


def main():
    program = sys.stdin.read()
    out, err = os.dup(1), os.dup(2)
    with open(os.devnull, "r+b", buffering=0) as sink:
        for fd in (0, 1, 2):
            os.dup2(sink.fileno(), fd)
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(120)
    try:
        verdict = evaluate(program)
    except EvaluationTimeout:
        verdict = "timeout"
    except BaseException as exc:
        diagnostic = f"DS1000_ENVIRONMENT {type(exc).__name__}: {str(exc)[:350]}\n"
        os.write(err, diagnostic.encode(errors="replace"))
        return 2
    finally:
        signal.alarm(0)
    os.write(out, (verdict + "\n").encode())
    return 0


if __name__ == "__main__":
    sys.exit(main())
