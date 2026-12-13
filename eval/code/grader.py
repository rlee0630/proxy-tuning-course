"""Host adapter. Generated code only executes inside a fresh CPU-only container."""
import re
import subprocess
import time
import uuid

from .protocol import test_program


class Grader:
    def __init__(self, dataset):
        self.dataset = dataset
        tag = "proxy-grade-" + dataset
        r = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", tag],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"Grader unavailable. Build {tag} as described in README. {r.stderr.strip()}")
        self.image = r.stdout.strip()

    def grade(self, task, code):
        name = "proxy-grade-" + uuid.uuid4().hex
        cmd = ["docker", "run", "--rm", "-i", "--name", name, "--network=none", "--read-only",
               "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=128",
               "--user=65534:65534", "--memory=3g", "--cpus=1", "--tmpfs=/work:rw,nosuid,nodev,size=512m,mode=1777",
               "--tmpfs=/tmp:rw,nosuid,nodev,size=256m,mode=1777",
               "--workdir=/work", self.image]
        started_at = int(time.time()) - 2
        try:
            r = subprocess.run(cmd, input=test_program(self.dataset, task, code), capture_output=True,
                               text=True, timeout=130 if self.dataset == "ds1000" else 12)
        except subprocess.TimeoutExpired:
            started = subprocess.run(["docker", "inspect", "-f", "{{.State.StartedAt}}", name],
                                     capture_output=True, text=True)
            cleanup = subprocess.run(["docker", "rm", "-f", name], capture_output=True, text=True)
            if started.returncode or not started.stdout.strip() or started.stdout.startswith("0001-") or cleanup.returncode:
                raise RuntimeError(f"Docker timeout without confirmed container execution/cleanup: "
                                   f"{started.stderr.strip()} {cleanup.stderr.strip()}")
            return "timeout"
        verdict = r.stdout.strip()
        if r.returncode == 0 and (verdict in ("passed", "failed")
                                  or self.dataset == "ds1000" and verdict == "timeout"):
            return verdict
        if r.returncode == 2 and "DS1000_ENVIRONMENT " in r.stderr:
            raise GradingEnvironmentError(r.stderr.split("DS1000_ENVIRONMENT ")[-1].strip()[:500])
        if (self.dataset == "ds1000" and r.returncode == 137
                and r.stderr.rstrip().endswith("DS1000_ANSWER_BEGIN")):
            # Keep --rm. Consult the daemon event of this one named container
            # to distinguish an answer exceeding the memory limit from host termination.
            events = subprocess.run(["docker", "events", "--since", str(started_at), "--until", str(int(time.time())+1),
                                     "--filter", f"container={name}", "--filter", "event=oom", "--format", "{{.Action}}"],
                                    capture_output=True, text=True, timeout=10)
            if events.returncode == 0 and "oom" in events.stdout.splitlines():
                return "failed"
        if self.dataset == "ds1000" and r.returncode in (134, 136, 139):
            # Native faults are wrong answers only if the official runner's
            # traceback places the triggering call inside this submission.
            frame = re.search(r'File "<ds1000-answer:(\d+):(\d+)>", line (\d+)', r.stderr)
            if frame:
                first, last, line = map(int, frame.groups())
                if first <= line <= last:
                    return "failed"
        raise RuntimeError(f"Docker/worker returned no valid verdict (exit {r.returncode}): {r.stderr[:500]}")


class GradingEnvironmentError(RuntimeError):
    """A trusted DS-1000 fixture or dependency failed before it could grade the answer."""
