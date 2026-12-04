"""Task fixtures.

Four families, because they stress different parts of the stack:

``swe``       find the line that needs changing and edit it (tool use + reading)
``terminal``  run a command and parse its output (tool use + parsing)
``tool``      emit a well-formed call with the right arguments (protocol)
``math``      produce the exact final answer (generation quality)

Every fixture has a checker. Nothing here needs a network or a model: the mock
backend and the mock agent model are enough to exercise the harness, and the
checkers are the same ones a real backend would face.
"""
from dataclasses import dataclass, field


@dataclass
class EvalTask:
    tid: str
    family: str
    prompt: str
    expected: str
    meta: dict = field(default_factory=dict)

    def check(self, answer):
        return str(answer).strip() == str(self.expected).strip()

    def describe(self):
        return {"id": self.tid, "family": self.family, "expected": self.expected}


TASKS = [
    EvalTask("swe-001", "swe", "In repo r1, which file defines clamp()? Answer with the path.",
             "src/math_utils.py", {"needle": "def clamp"}),
    EvalTask("swe-002", "swe", "Add a bounds check to clamp(); answer with the file you changed.",
             "src/math_utils.py"),
    EvalTask("swe-003", "swe", "Which test covers clamp()?", "tests/test_math_utils.py"),
    EvalTask("swe-004", "swe", "Where is the config default for retries?", "config/defaults.py"),
    EvalTask("term-001", "terminal", "Run the test suite and report the count of failures.",
             "0"),
    EvalTask("term-002", "terminal", "How many Python files are in the package?", "37"),
    EvalTask("term-003", "terminal", "What is the installed package version?", "1.0.0"),
    EvalTask("term-004", "terminal", "Which CI workflow runs the lint step?", "ci.yml"),
    EvalTask("tool-001", "tool", "Read the first 40 lines of README.md",
             'fs_read({"path": "README.md", "max_lines": 40})'),
    EvalTask("tool-002", "tool", "List the files under docs/", 'fs_list({"path": "docs"})'),
    EvalTask("tool-003", "tool", "Search for TODO markers", 'fs_grep({"pattern": "TODO"})'),
    EvalTask("tool-004", "tool", "Write the string 'ok' to out/status.txt",
             'fs_write({"path": "out/status.txt", "content": "ok"})'),
    EvalTask("math-001", "math", "Compute 17*23. Reply with the number only.", "391"),
    EvalTask("math-002", "math", "How many trailing zeros does 100! have?", "24"),
    EvalTask("math-003", "math", "Solve 3x+7=22. Reply with x.", "5"),
    EvalTask("math-004", "math", "What is the 10th Fibonacci number (F1=1,F2=1)?", "55"),
]


def by_family():
    out = {}
    for t in TASKS:
        out.setdefault(t.family, []).append(t)
    return out


def select(families=None, limit=None):
    tasks = [t for t in TASKS if not families or t.family in families]
    return tasks[:limit] if limit else tasks


def solve_with_mock(task, skill=0.8, seed=0):
    """Deterministic solver: right answer with probability ~skill, else a near miss."""
    from ..core.rng import unit_float
    if unit_float("solve", seed, task.tid) < skill:
        return task.expected
    return task.expected + " (uncertain)"
