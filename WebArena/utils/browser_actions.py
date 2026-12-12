"""Versioned execution fixes; leave BrowserGym's model-visible actions unchanged."""

import ast
import hashlib
from pathlib import Path

from browsergym.core.action.highlevel import HighLevelActionSet

ACTION_TIMEOUT_MS = 5000
PROFILE = "shopping-focus-fill-timeout-v1"


def execution_profile() -> dict:
    return {"id": PROFILE, "action_timeout_ms": ACTION_TIMEOUT_MS,
            "fill_focus_before_replace": True, "clear_focus_before_replace": True,
            "action_replay": False,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


class ShoppingActionSet(HighLevelActionSet):
    """Focus before filling; allow navigation time without replaying actions.

    Magento's first focus handler can cancel the selection made by Playwright
    fill/clear. A separate focus completes that handler before text replacement.
    Patching generated execution code preserves the original action descriptions
    and leaves the installed dependency untouched.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tree = ast.parse(self.python_includes)
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "timeout" and isinstance(node.value, ast.Constant) and node.value.value == 500:
                node.value = ast.Constant(ACTION_TIMEOUT_MS)
        for name in ["fill", "clear"]:
            if name not in self.action_set:
                continue
            function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
            if name == "fill":
                index = next(i for i, node in enumerate(function.body) if isinstance(node, ast.FunctionDef) and node.name == "do")
            else:
                index = next(i for i, node in enumerate(function.body) if isinstance(node, ast.Expr)
                             and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                             and node.value.func.attr == "clear")
            function.body.insert(index, ast.parse(f"elem.focus(timeout={ACTION_TIMEOUT_MS})").body[0])
        self.python_includes = ast.unparse(ast.fix_missing_locations(tree)) + "\n\n"
