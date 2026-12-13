"""Run the official DS-1000 tests inside the disposable CPU container."""
import faulthandler
import os
import signal
import sys
import traceback


class EvaluationTimeout(BaseException):
    pass


def deadline(*_):
    raise EvaluationTimeout()


def evaluate(program, diagnostic_fd):
    # test_program appends a one-line repr of the completion at this boundary.
    context, separator, submission = program.rpartition("\ncode = ")
    if not separator:
        raise ValueError("Missing grading harness")
    env = {"__name__": "__main__"}
    exec(compile(context, "<ds1000-harness>", "exec"), env)
    # The official harness executes an input preamble, the submitted code and,
    # for some tasks, postprocessing. Track where the submission starts for
    # dependency errors raised while running a trusted preamble.
    prefix, _, suffix = env["exec_context"].partition("[insert]")
    first_submission_line = prefix.count("\n") + 1
    def execute_answer(source, namespace):
        # Preserve official exec semantics and identify the submitted lines in
        # a native-library traceback if Python cannot return a verdict.
        if not source.startswith(prefix) or not source.endswith(suffix):
            raise RuntimeError("DS-1000 exec_context changed")
        end = len(source) - len(suffix)
        inserted = source[len(prefix):end]
        last = first_submission_line + len(inserted.splitlines()) - 1
        label = f"<ds1000-answer:{first_submission_line}:{last}>"
        compiled = compile(source, label, "exec")
        def at_submission(frame, event, _):
            if frame.f_code is not compiled:
                return None
            if event == "line" and first_submission_line <= frame.f_lineno <= last:
                os.write(diagnostic_fd, b"DS1000_ANSWER_BEGIN\n")
                # After entry the submitted code runs without tracing.
                sys.settrace(None)
                return None
            return at_submission
        sys.settrace(at_submission)
        try:
            exec(compiled, namespace)
        finally:
            sys.settrace(None)
            os.write(diagnostic_fd, b"DS1000_ANSWER_END\n")
    env["exec"] = execute_answer
    try:
        exec(compile("code = " + submission, "<ds1000-driver>", "exec"), env)
    except EvaluationTimeout:
        raise
    except BaseException as exc:
        frames = [(f.f_code.co_filename, f.f_code.co_name, line)
                  for f, line in traceback.walk_tb(exc.__traceback__)]
        fixture = any(file == "<ds1000-harness>" and name == "generate_test_case"
                      for file, name, _ in frames)
        preamble = any(file.startswith("<ds1000-answer:") and name == "<module>" and line < first_submission_line
                       for file, name, line in frames)
        if fixture or (preamble and isinstance(exc, (ImportError, OSError))):
            raise
        return "failed"
    return "passed"


def main():
    program = sys.stdin.read()
    out, err = os.dup(1), os.dup(2)
    faulthandler.enable(file=err, all_threads=False)
    with open(os.devnull, "r+b", buffering=0) as sink:
        for fd in (0, 1, 2):
            os.dup2(sink.fileno(), fd)
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(120)
    try:
        verdict = evaluate(program, err)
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
