"""Entrypoint inside a disposable grader container. Receives one program on stdin."""
import os
import sys


def main():
    program = sys.stdin.buffer.read()
    # Only the worker announces completion. Do not relay generated program output.
    verdict_fd = os.dup(1)
    with open(os.devnull, "r+b", buffering=0) as sink:
        for fd in (0, 1, 2):
            os.dup2(sink.fileno(), fd)
    try:
        exec(compile(program, "<completion>", "exec"), {"__name__": "__main__"})
    except BaseException:
        verdict = b"failed\n"
    else:
        verdict = b"passed\n"
    os.write(verdict_fd, verdict)


if __name__ == "__main__":
    main()
