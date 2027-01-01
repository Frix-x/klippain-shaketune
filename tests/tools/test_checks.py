import re
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[2] / '.github/workflows/checks.yml'


def test_the_last_job_waits_for_all_the_others():
    jobs = WORKFLOW.read_text().split('\njobs:\n')[1]
    names = re.findall(r'^  (\w+):$', jobs, flags=re.MULTILINE)
    waited = re.search(r'^  done:\n.*?needs: \[(.*?)\]', jobs, flags=re.MULTILINE | re.DOTALL)[1].split(', ')
    assert sorted([*waited, 'done']) == sorted(names)
