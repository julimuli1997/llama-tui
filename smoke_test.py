#!/usr/bin/env python3
"""Headless smoke test: INI parser round-trip + app boots without backend."""
import asyncio
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from llama_tui import IniDoc, LlamaTUI, PickerScreen, THEMES
from textual.widgets import Input

SAMPLE = """version = 1

[*]
# global defaults
flash-attn = on
cache-type-k = q8_0

[mistral-small-3.1-24b]
model = /var/home/user/models/Mistral.gguf
; semicolon comment too
ctx-size = 131072
temp = 0.15  # sampling temperature
"""


def test_parser():
    doc = IniDoc(SAMPLE)
    assert doc.sections == ["*", "mistral-small-3.1-24b"], doc.sections
    items = doc.kv_items("mistral-small-3.1-24b")
    keys = [k for _, k, _ in items]
    assert keys == ["model", "ctx-size", "temp"], keys
    # comment lines preserved
    text = doc.render()
    assert "# global defaults" in text and "; semicolon" in text
    # edit keeps the inline comment
    idx = [i for i, k, _ in items if k == "temp"][0]
    doc.set_value(idx, "0.7")
    assert "temp = 0.7  # sampling temperature" in doc.render()
    # add key to section with existing comments (insert after last kv)
    doc.add_kv("mistral-small-3.1-24b", "top-p", "0.9")
    doc2 = IniDoc(doc.render())
    assert [k for _, k, _ in doc2.kv_items("mistral-small-3.1-24b")] == \
        ["model", "ctx-size", "temp", "top-p"]
    assert doc2.kv_items("mistral-small-3.1-24b")[2][2] == "0.7"
    assert doc2.kv_items("mistral-small-3.1-24b")[2][2] == "0.7"
    # add section
    doc2.add_section("new-model")
    doc2.add_kv("new-model", "model", "/x/y.gguf")
    doc3 = IniDoc(doc2.render())
    assert doc3.sections == ["*", "mistral-small-3.1-24b", "new-model"], doc3.sections
    # delete one key and one section
    items = doc3.kv_items("new-model")
    doc3.remove(items[0][0])
    assert doc3.kv_items("new-model") == []
    assert doc3.remove_section("new-model")
    assert "new-model" not in doc3.sections
    print("parser: OK")


async def test_boot():
    app = LlamaTUI()
    async with app.run_test(size=(140, 45)) as pilot:
        for wid in ("#backendurl", "#connect", "#restart", "#sshuser", "#sshhost",
                    "#models-table", "#logarea", "#hfsearch", "#repos-table",
                    "#files-table", "#dlbar", "#sectionselect", "#keys",
                    "#newkey", "#newsection", "#testmodel", "#testprompt", "#statusbar",
                    "#quantfilter", "#insttype", "#recipe", "#loadmodel", "#unloadmodel",
                    "#testmaxtokens", "#testtemp", "#teststream"):
            app.query_one(wid)
        # no backend reachable in CI: app must survive, status shows failure or connects
        for _ in range(30):
            await pilot.pause(0.2)
            if "backend" in getattr(app, "_status_text", "").lower():
                break
        print("boot: OK, status:", getattr(app, "_status_text", "")[:80])

        # every embedded opencode palette applies
        for name in THEMES:
            for mode in ("dark", "light"):
                app.cfg["theme"] = name
                app.cfg["theme_mode"] = mode
                app._apply_theme()
                assert app.theme in app.available_themes, (name, mode)
        app.cfg["theme"] = "opencode"
        app.cfg["theme_mode"] = "dark"
        app._apply_theme()
        print("themes: OK", len(THEMES))

        # shard expansion
        files = [
            {"path": "repo/UD-Q4/M-00001-of-00002.gguf", "size": 10},
            {"path": "repo/UD-Q4/M-00002-of-00002.gguf", "size": 20},
            {"path": "repo/other.gguf", "size": 5},
        ]
        shards = app._file_shards(files, files[0])
        assert [f["path"] for f in shards] == [files[0]["path"], files[1]["path"]]
        print("shards: OK")

        # every tab composes and resizes; table model has no hidden overflow crash
        for tab in ("status", "download", "install", "config", "test"):
            app.query_one("#mainpane").active = f"tab-{tab}"
            await pilot.pause(0.1)
        for width, height in ((160, 50), (110, 32), (90, 26), (62, 20), (38, 12)):
            await pilot.resize_terminal(width, height)
            await pilot.pause(0.1)
            sidebar = app.query_one("#sidebar")
            hidden = sidebar.has_class("sidebar-hidden")
            assert hidden == (width < 104), (width, hidden)
            assert app.query_one("#mainpane").size.width > 0
        print("resize: OK")

        # picker renders and dismisses; its internal method must not override Widget._render
        app.push_screen(PickerScreen("test", [("a", "A", "aa"), ("b", "B", "bb")]))
        await pilot.pause(0.2)
        picker = app.screen
        assert isinstance(picker, PickerScreen)
        picker.query_one("#picker-filter", Input).value = "b"
        await pilot.pause(0.1)
        assert picker.query_one("#picker-list").option_count == 1
        picker.dismiss("b")
        await pilot.pause(0.1)
        print("picker: OK")


if __name__ == "__main__":
    test_parser()
    asyncio.run(test_boot())
    print("SMOKE PASS")
