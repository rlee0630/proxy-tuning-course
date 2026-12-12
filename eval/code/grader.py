"""Host adapter. Generated code only executes inside a fresh CPU-only container."""
import subprocess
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
        if r.returncode == 2 and r.stderr.startswith("DS1000_ENVIRONMENT "):
            raise GradingEnvironmentError(r.stderr.strip()[:500])
        raise RuntimeError(f"Docker/worker returned no valid verdict (exit {r.returncode}): {r.stderr[:500]}")


class GradingEnvironmentError(RuntimeError):
    """A trusted DS-1000 fixture or dependency failed before it could grade the answer."""
