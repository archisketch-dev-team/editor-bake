"""Hold a GPU bake call while another job keeps the same GPU busy.

2026-11-23, local office bake (5 M faces): the furniture pages ran at 1.5 s per sample instead of 0.28 s.
Page 1006 took 87 s; rebaked alone it took 36 s with the same pixels. Page 9 took 9.9 min. Something else
was using the GPU at the time. Before each bake call this process is idle on the GPU, so a GPU that stays
above BUSY_UTIL % for SAMPLES seconds is busy with another job: wait, at most LM_GPU_WAIT_MAX seconds
(default 1800, 0 = no check), then bake anyway. No nvidia-smi or no reading: no wait.
"""
import os
import re
import shutil
import subprocess
import time

BUSY_UTIL = 60      # %
SAMPLES = 3         # one per second
POLL = 10           # s between checks while busy
WSL_SMI = '/usr/lib/wsl/lib/nvidia-smi'   # WSL keeps it off PATH


def _tool():
    return shutil.which('nvidia-smi') or (WSL_SMI if os.path.exists(WSL_SMI) else None)


def _bus(text):
    """'00000000:2B:00.0' (nvidia-smi) or 'CUDA_..._0000:2b:00' (Cycles device id) -> ('2b', '00')."""
    m = re.search(r'([0-9a-fA-F]{2}):([0-9a-fA-F]{2})(?:\.\d)?$', text.strip())
    return (m.group(1).lower(), m.group(2).lower()) if m else None


def _utilisation(tool, buses):
    r = subprocess.run([tool, '--query-gpu=pci.bus_id,utilization.gpu', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True, timeout=30, check=True)
    values = []
    for line in r.stdout.splitlines():
        bus, util = (x.strip() for x in line.split(','))
        if not buses or _bus(bus) in buses:
            values.append(int(util))
    return max(values) if values else None


def wait_idle(device_ids, label):
    """device_ids: Cycles device ids of the bake (their PCI bus picks the GPU). Returns the seconds waited."""
    limit = float(os.environ.get('LM_GPU_WAIT_MAX', '1800'))
    tool = _tool()
    if limit <= 0 or tool is None:
        return 0.0
    buses = {b for b in map(_bus, device_ids) if b}
    t0 = time.monotonic()
    told = None
    while True:
        try:
            readings = [_utilisation(tool, buses)]
            while len(readings) < SAMPLES and readings[-1] is not None and readings[-1] >= BUSY_UTIL:
                time.sleep(1)             # confirm: a short spike is not another job
                readings.append(_utilisation(tool, buses))
        except (OSError, subprocess.SubprocessError, ValueError):
            return 0.0
        waited = time.monotonic() - t0
        if None in readings or min(readings) < BUSY_UTIL:
            if waited >= POLL:
                print('GPU_WAIT', label, 'free after', round(waited), 's', flush=True)
            return waited
        if waited >= limit:
            print('GPU_WAIT', label, 'still busy after', round(waited), 's: baking anyway', flush=True)
            return waited
        if told is None or waited - told >= 60:
            print('GPU_WAIT', label, f'another job keeps the GPU at {min(readings)}-{max(readings)} %, waiting',
                  flush=True)
            told = waited
        time.sleep(POLL)
