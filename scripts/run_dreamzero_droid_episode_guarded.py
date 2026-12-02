"""Run the qualified DreamZero episode process with bounded failure cleanup.

The simulator can retain its Kit context after an uncaught Python exception.
This parent watches the captured log and owns only the child session it starts.
It does not change episode inputs, numerics, or the frozen sensor map.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def start_ticks(pid):
    return Path(f'/proc/{pid}/stat').read_text().rsplit(') ', 1)[1].split()[19]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--timeout-seconds', type=float, default=3600.)
    parser.add_argument('episode_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    assert args.timeout_seconds > 0
    episode_args = args.episode_args
    if episode_args[:1] == ['--']:
        episode_args = episode_args[1:]
    assert episode_args
    args.log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-m', 'scripts.run_dreamzero_droid_episode', *episode_args]
    receipt_path = args.log.with_suffix(args.log.suffix + '.guard.json')
    assert not receipt_path.exists()
    with args.log.open('x') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        ticks = start_ticks(child.pid)
        receipt = {'pid': child.pid, 'start_ticks': ticks, 'command': command,
                   'guard_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   'episode_source_sha256': hashlib.sha256(Path(__file__).with_name('run_dreamzero_droid_episode.py').read_bytes()).hexdigest(),
                   'timeout_seconds': args.timeout_seconds}
        receipt_path.write_text(json.dumps(receipt, indent=2)+'\n')
        deadline = time.monotonic() + args.timeout_seconds
        reason = None
        try:
            while child.poll() is None:
                with args.log.open('rb') as stream:
                    stream.seek(max(0, args.log.stat().st_size - 32768))
                    tail = stream.read()
                if b'Traceback (most recent call last):' in tail:
                    reason = 'Python traceback in episode process'
                    break
                if time.monotonic() > deadline:
                    reason = 'Episode wall-clock limit exceeded'
                    break
                time.sleep(1)
        finally:
            if child.poll() is None:
                assert start_ticks(child.pid) == ticks, 'Child PID identity changed'
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    assert start_ticks(child.pid) == ticks, 'Child PID identity changed'
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=30)
            receipt.update(exit_code=child.returncode, failure_reason=reason,
                           child_reaped=True, successful=child.returncode == 0 and reason is None)
            receipt_path.write_text(json.dumps(receipt, indent=2)+'\n')
    return 0 if receipt['successful'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
