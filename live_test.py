#!/usr/bin/env python3
"""Live test against the real backend + remote box. READ-ONLY: no saves,
no restarts, no downloads."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llama_tui import LlamaTUI


async def run():
    app = LlamaTUI()
    async with app.run_test(size=(150, 50)) as pilot:
        for _ in range(60):
            await pilot.pause(0.5)
            if app.backend_up and app.ssh_ok:
                break
        print("backend_up:", app.backend_up, "ssh_ok:", app.ssh_ok)
        assert app.backend_up, "backend unreachable"
        assert app.ssh_ok, "ssh failed"

        # models registered via API
        table = app.query_one("#models-table")
        rows = table.row_count
        print("registered models:", rows)
        assert rows >= 1

        # ini loaded from remote
        print("ini sections:", app.ini.sections)
        assert "*" in app.ini.sections
        assert "qwen4-35b-a3b" in app.ini.sections
        q4 = dict((k, v) for _, k, v in app.ini.kv_items("qwen4-35b-a3b"))
        print("qwen4 ctx-size:", q4.get("ctx-size"))
        assert q4.get("ctx-size") == "262144"

        # test prompt round trip (small max tokens, cheap)
        app.query_one("#testmodel").value = "qwen4-35b-a3b"
        app.query_one("#testprompt").load_text("Reply with exactly one word: ok")
        app.send_test()
        for _ in range(240):
            await pilot.pause(0.5)
            if getattr(app, "_test_done", False):
                break
        assert getattr(app, "_test_done", False), "test prompt timed out"
        # default download list pre-filled on startup
        rt = app.query_one("#repos-table")
        print("default hf repos listed:", rt.row_count)
        assert rt.row_count > 0, "download tab list empty"

        # install tab: pick qwen4, features listed
        inst = app.query_one("#instmodel")
        inst.value = "qwen4-35b-a3b"
        await pilot.pause(1.0)
        for _ in range(40):
            await pilot.pause(0.5)
            if "qwen4" in getattr(app, "_features_text", ""):
                break
        feats = getattr(app, "_features_text", "")
        print("features preview:", feats[:300].replace("\n", " | "))
        assert "qwen4-35b-a3b" in feats
        assert "mmproj" in feats
        assert "MISSING" not in feats or "model:" in feats

        # config recipe (memory only, never saved to disk)
        app.query_one("#sectionselect").value = "qwen4-35b-a3b"
        await pilot.pause(0.3)
        app.query_one("#recipe").value = "auto"
        await pilot.pause(0.2)
        app.apply_recipe()
        for _ in range(60):
            await pilot.pause(0.5)
            if "applied" in getattr(app, "_status_text", ""):
                break
        kvs = dict((k, v) for _, k, v in app.ini.kv_items("qwen4-35b-a3b"))
        print("recipe result:", app._status_text[:100])
        print("  cache-type-k:", kvs.get("cache-type-k"), "ubatch:", kvs.get("ubatch-size"))
        assert kvs.get("flash-attn") == "on"
        assert kvs.get("cache-type-k") in ("q4_0", "q8_0")
        print("LIVE PASS (read-only)")


asyncio.run(run())