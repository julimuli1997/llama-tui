"""models.ini line-preserving parser."""

from __future__ import annotations

from .helpers import split_value_comment

class IniDoc:
    """Line-oriented INI model that preserves comments, blanks, and order."""

    def __init__(self, text: str = ""):
        self.lines: list[dict] = []
        self.parse(text)

    def parse(self, text: str) -> None:
        self.lines = []
        section = ""
        for raw in text.splitlines():
            stripped = raw.strip()
            if not stripped or stripped.startswith(("#", ";")):
                self.lines.append({"kind": "line", "text": raw})
            elif stripped.startswith("[") and stripped.endswith("]"):
                section = stripped[1:-1].strip()
                self.lines.append({"kind": "section", "name": section, "text": raw})
            elif "=" in stripped:
                key, _, rest = stripped.partition("=")
                value, comment = split_value_comment(rest)
                self.lines.append({
                    "kind": "kv", "section": section,
                    "key": key.strip(), "value": value, "comment": comment,
                    "text": raw,
                })
            else:
                self.lines.append({"kind": "line", "text": raw})

    @property
    def sections(self) -> list[str]:
        seen: list[str] = []
        for ln in self.lines:
            if ln["kind"] == "section" and ln["name"] not in seen:
                seen.append(ln["name"])
        return seen

    def kv_items(self, section: str) -> list[tuple[int, str, str]]:
        """[(line_index, key, value)] for a section."""
        return [(i, ln["key"], ln["value"]) for i, ln in enumerate(self.lines)
                if ln["kind"] == "kv" and ln["section"] == section]

    def section_values(self, section: str) -> dict[str, str]:
        return {key: value for _, key, value in self.kv_items(section)}

    def set_value(self, line_index: int, value: str) -> None:
        ln = self.lines[line_index]
        ln["value"] = value
        comment = ln.get("comment", "")
        ln["text"] = f"{ln['key']} = {value}{comment}"

    def remove(self, line_index: int) -> None:
        del self.lines[line_index]

    def remove_section(self, name: str) -> bool:
        start = None
        for i, ln in enumerate(self.lines):
            if ln["kind"] == "section" and ln["name"] == name:
                start = i
                break
        if start is None:
            return False
        end = len(self.lines)
        for j in range(start + 1, len(self.lines)):
            if self.lines[j]["kind"] == "section":
                end = j
                break
        del self.lines[start:end]
        return True

    def add_section(self, name: str) -> None:
        while self.lines and self.lines[-1]["kind"] == "line" and not self.lines[-1]["text"].strip():
            self.lines.pop()
        if self.lines:
            self.lines.append({"kind": "line", "text": ""})
        self.lines.append({"kind": "section", "name": name, "text": f"[{name}]"})

    def add_kv(self, section: str, key: str, value: str) -> None:
        insert_at = None
        for i, ln in enumerate(self.lines):
            if ln["kind"] == "section" and ln["name"] == section:
                insert_at = i + 1
            if ln["kind"] == "kv" and ln["section"] == section:
                insert_at = i + 1
        if insert_at is None:
            self.add_section(section)
            insert_at = len(self.lines)
        self.lines.insert(insert_at, {
            "kind": "kv", "section": section, "key": key,
            "value": value, "comment": "", "text": f"{key} = {value}",
        })

    def render(self) -> str:
        return "\n".join(ln["text"] for ln in self.lines) + "\n"
