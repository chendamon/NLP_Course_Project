"""Wait for an existing evaluation, then audit and write its report."""
import json
from pathlib import Path
import subprocess
import sys
import time

out = Path(sys.argv[1]).resolve()
started = time.monotonic()
while time.monotonic() - started < 24 * 3600:
    state = json.loads((out / 'status.json').read_text())
    if state['status'] == 'complete':
        subprocess.run([sys.executable, str(Path(__file__).with_name('report_four_groups.py')), str(out)], check=True)
        break
    if state['status'] != 'running':
        raise RuntimeError(f'Evaluation stopped: {state}')
    time.sleep(30)
else:
    raise TimeoutError('Evaluation did not finish within 24 hours')
