import subprocess
import sys

HEAVY_MODULES = {'numpy', 'matplotlib', 'zstandard'}


def test_plugin_does_not_load_heavy_modules_in_the_host():
    code = 'import sys, shaketune; print(*sys.modules)'
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, check=True, text=True)
    assert HEAVY_MODULES.isdisjoint(result.stdout.split())
