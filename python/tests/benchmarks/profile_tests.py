#!/usr/bin/env python3
"""Profile test files by runtime. Outputs a sorted table.

Usage:
    python3.12 tests/profile_tests.py [--timeout 60]
"""
import subprocess, sys, time, glob, os, signal

TIMEOUT = 60
if '--timeout' in sys.argv:
    TIMEOUT = int(sys.argv[sys.argv.index('--timeout') + 1])

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) or '.')

test_files = sorted(
    glob.glob('tests/level*_*/test_*.py') +
    glob.glob('tests/level*_*/statistical/test_*.py') +
    glob.glob('tests/benchmarks/test_*.py')
)

results = []
for f in test_files:
    start = time.time()
    try:
        proc = subprocess.Popen(
            [sys.executable, '-m', 'pytest', f, '-x', '-q', '--tb=no'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            preexec_fn=os.setsid  # new process group for clean kill
        )
        stdout, stderr = proc.communicate(timeout=TIMEOUT)
        elapsed = time.time() - start
        last = stdout.strip().split('\n')[-1] if stdout.strip() else '???'
        status = 'PASS' if proc.returncode == 0 else 'FAIL'
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.wait()
        last = f'TIMEOUT after {TIMEOUT}s'
        status = 'SLOW'
    results.append((elapsed, f, status, last))

results.sort(reverse=True)
print(f'{"Time":>8s}  {"Status":6s}  {"File":<50s}  Result')
print('-' * 110)

tiers = {'fast': 0, 'medium': 0, 'slow': 0, 'glacial': 0}
for elapsed, f, status, last in results:
    if elapsed < 5:
        tier = 'fast'
    elif elapsed < 30:
        tier = 'medium'
    elif elapsed < 120:
        tier = 'slow'
    else:
        tier = 'glacial'
    tiers[tier] += 1
    print(f'{elapsed:7.1f}s  {status:6s}  {f:<50s}  [{tier:7s}] {last}')

total = sum(r[0] for r in results)
print(f'\nTotal: {total:.0f}s ({total/60:.1f} min) for {len(results)} files')
print(f'Tiers: {tiers}')
print(f'\nSuggested pytest marks:')
print(f'  fast (<5s):     routine CI   — {tiers["fast"]} files')
print(f'  medium (<30s):  per-commit   — {tiers["medium"]} files')
print(f'  slow (<120s):   per-PR       — {tiers["slow"]} files')
print(f'  glacial (120s+): nightly     — {tiers["glacial"]} files')
