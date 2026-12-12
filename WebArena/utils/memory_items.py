"""Paper Appendix A.2: structured storage, title/content injection only."""

import re


def parse_memory_items(markdown: str) -> list[dict[str, str]]:
    # Accept the requested Markdown with or without an enclosing code fence.
    text = re.sub(r"(?m)^\s*```[^\n]*\n?", "", markdown).strip()
    blocks = re.split(r"(?m)^# Memory Item\s+\d+\s*$", text)[1:]
    if not 1 <= len(blocks) <= 3:
        raise ValueError("Memory extraction must contain 1-3 formatted items")
    items = []
    for block in blocks:
        fields = re.split(r"(?m)^## (Title|Description|Content)\b[ \t]*", block)
        if fields[1::2] != ["Title", "Description", "Content"]:
            raise ValueError("Memory item must contain Title, Description and Content in order")
        item = {key.lower(): value.strip() for key, value in zip(fields[1::2], fields[2::2])}
        if not all(item.values()):
            raise ValueError("Memory item contains an empty field")
        items.append(item)
    return items


def render_memory_items(items: list[dict[str, str]]) -> str:
    """Descriptions are stored, but are not injected into the actor prompt."""
    if any(not isinstance(item, dict) or set(item) != {"title", "description", "content"}
           for item in items):
        raise ValueError("Memory bank uses a different schema; use a fresh run")
    return "\n\n".join(
        f"# Memory Item {i}\n## Title {item['title']}\n## Content {item['content']}"
        for i, item in enumerate(items, 1)
    )
