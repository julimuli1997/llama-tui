"""HuggingFace search, file picking, downloads, installs, local models."""

from __future__ import annotations

import asyncio
import hashlib
import re
import shlex
import time
from pathlib import Path

import httpx
from rich.markup import escape
from textual import work
from textual.widgets import (
    DataTable,
    Input,
    ProgressBar,
    Select,
    Static,
    TabbedContent,
)

from .constants import HF_API
from .helpers import (
    human_size,
    looks_non_chat,
    normalize_alias,
    repo_is_llama_compatible,
    select_value,
    short,
    task_warning,
)
from .screens import ConfirmScreen, PickerScreen, PromptScreen

class DownloadMixin:

    # ---------------- huggingface ----------------

    @work(exclusive=True, group="hf")
    async def hf_search(self) -> None:
        try:
            query = self.query_one("#hfsearch", Input).value.strip()
        except Exception:
            query = ""
        if not query:
            self.notify("type a search query first", severity="error")
            return
        sort = select_value(self.query_one("#hfsort", Select)) or "downloads"
        try:
            limit = int(select_value(self.query_one("#hflimit", Select)) or 25)
        except ValueError:
            limit = 25
        self.cfg["hf_query"] = query
        self.cfg["hf_sort"] = sort
        self.cfg["hf_limit"] = limit
        self._persist()
        self._set_status(f"searching HuggingFace for {query!r} …")
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                resp = await client.get(
                    f"{HF_API}/models",
                    params={"search": query, "sort": sort, "direction": -1,
                            "limit": 100, "filter": "gguf"})
                resp.raise_for_status()
                payload = resp.json()
                raw = payload if isinstance(payload, list) else []
        except Exception as exc:
            self._set_status(f"hf search failed: {short(str(exc), 140)}")
            self.notify(str(exc), severity="error")
            return
        compatible = [repo for repo in raw if repo_is_llama_compatible(repo)]
        skipped = len(raw) - len(compatible)
        self._hf_repos = compatible[:limit]
        table = self.query_one("#repos-table", DataTable)
        table.clear()
        if not self._hf_repos:
            table.add_row("(no compatible repos)", "")
        for repo in self._hf_repos:
            table.add_row(str(repo.get("id", "?")),
                          f"{int(repo.get('downloads') or 0):,}",
                          str(repo.get("pipeline_tag") or "text-generation"))
        self.query_one("#files-table", DataTable).clear()
        self._hf_files = []
        self._hf_repo = ""
        suffix = f" · hid {skipped} non-chat repo(s)" if skipped else ""
        self._set_status(
            f"{len(self._hf_repos)} llama.cpp-compatible repos — pick one to list GGUF files{suffix}")

    @work(exclusive=True, group="hf")
    async def hf_files(self) -> None:
        if not self._hf_repo:
            return
        self._set_status(f"listing files in {self._hf_repo} …")
        try:
            async with httpx.AsyncClient(timeout=25) as client:
                resp = await client.get(
                    f"{HF_API}/models/{self._hf_repo}/tree/main",
                    params={"recursive": "true"})
                resp.raise_for_status()
                entries = resp.json()
        except Exception as exc:
            self._set_status(f"file listing failed: {short(str(exc), 140)}")
            return
        files = [e for e in entries
                 if isinstance(e, dict) and e.get("path", "").endswith(".gguf")
                 and "mmproj" not in e.get("path", "").lower()
                 and e.get("size")]
        files.sort(key=lambda f: (f["path"].lower(), f["path"]))
        self._hf_files = files
        self._render_hf_files()
        task = str(self._repo_meta(self._hf_repo).get("pipeline_tag") or "")
        warning = task_warning(task)
        suffix = f" · {warning}" if warning else (f" · {task}" if task else "")
        self._set_status(
            f"{len(files)} GGUF files — pick one, press Download{suffix}")
        if warning:
            self.notify(warning, severity="warning")

    def _repo_meta(self, repo_id: str) -> dict:
        for repo in self._hf_repos + self._inst_repos:
            if str(repo.get("id", "")) == repo_id:
                return repo
        return {}

    async def _confirm_task_compatible(self, repo_id: str) -> bool:
        task = str(self._repo_meta(repo_id).get("pipeline_tag") or "")
        if not task_warning(task):
            return True
        return await self.push_screen_wait(ConfirmScreen(
            "Not a llama.cpp chat model",
            f"[b]{escape(repo_id)}[/b] is tagged [b]{escape(task)}[/b].\n\n"
            "llama serve only loads chat/text-generation GGUF models. A diffusion, "
            "video or audio model will download but cannot be registered as a preset.\n\n"
            "Download anyway for use with another tool?",
            danger=False, yes="Download anyway"))

    def _visible_hf_files(self) -> list[dict]:
        try:
            mode = select_value(self.query_one("#quantfilter", Select)) or "all"
        except Exception:
            mode = "all"
        if mode == "all":
            return list(self._hf_files)
        if mode == "mmproj":
            return [f for f in self._hf_files if "mmproj" in f["path"].lower()]
        return [f for f in self._hf_files if mode in f["path"].upper()]

    def _render_hf_files(self) -> None:
        try:
            table = self.query_one("#files-table", DataTable)
        except Exception:
            return
        table.clear()
        files = self._visible_hf_files()
        if not files:
            table.add_row("(no matching files)", "")
        for f in files:
            table.add_row(str(f.get("path", "?")), human_size(f.get("size")))
        if self._hf_files:
            self._set_status(f"{len(files)} shown of {len(self._hf_files)} GGUF files")

    @work(exclusive=True, group="inst")
    async def inst_search(self) -> None:
        query = self.query_one("#instsearch", Input).value.strip()
        if not query:
            self.notify("type a search query first", severity="error")
            return
        self._set_status(f"searching HuggingFace for {query!r} …")
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                resp = await client.get(
                    f"{HF_API}/models",
                    params={"search": query, "sort": "downloads",
                            "direction": -1, "limit": 100, "filter": "gguf"})
                resp.raise_for_status()
                payload = resp.json()
                raw = payload if isinstance(payload, list) else []
        except Exception as exc:
            self._set_status(f"hf search failed: {short(str(exc), 140)}")
            self.notify(str(exc), severity="error")
            return
        compatible = [repo for repo in raw if repo_is_llama_compatible(repo)]
        skipped = len(raw) - len(compatible)
        self._inst_repos = compatible[:50]
        table = self.query_one("#instrepos", DataTable)
        table.clear()
        if not self._inst_repos:
            table.add_row("(no compatible repos)", "")
        for repo in self._inst_repos:
            table.add_row(str(repo.get("id", "?")),
                          f"{int(repo.get('downloads') or 0):,}",
                          str(repo.get("pipeline_tag") or "text-generation"))
        self.query_one("#instfiles", DataTable).clear()
        self._inst_files = []
        self._inst_repo = ""
        suffix = f" · hid {skipped} non-chat repo(s)" if skipped else ""
        self._set_status(
            f"{len(self._inst_repos)} llama.cpp-compatible repos — pick one to list files{suffix}")

    @work(exclusive=True, group="inst")
    async def inst_files(self) -> None:
        if not self._inst_repo:
            return
        self._set_status(f"listing files in {self._inst_repo} …")
        try:
            async with httpx.AsyncClient(timeout=25) as client:
                resp = await client.get(
                    f"{HF_API}/models/{self._inst_repo}/tree/main",
                    params={"recursive": "true"})
                resp.raise_for_status()
                entries = resp.json()
        except Exception as exc:
            self._set_status(f"file listing failed: {short(str(exc), 140)}")
            return
        files = [e for e in entries
                 if isinstance(e, dict) and e.get("size")
                 and e.get("path", "").endswith((".gguf", ".jinja"))]
        files.sort(key=lambda f: (f["path"].lower(), f["path"]))
        self._inst_files = files
        self._render_inst_files()
        self._set_status(f"{len(files)} installable files — pick one, press Install")

    def _visible_inst_files(self) -> list[dict]:
        try:
            mode = select_value(self.query_one("#insttype", Select)) or "all"
        except Exception:
            mode = "all"
        if mode == "gguf":
            return [f for f in self._inst_files if f["path"].endswith(".gguf")]
        if mode == "jinja":
            return [f for f in self._inst_files if f["path"].endswith(".jinja")]
        return list(self._inst_files)

    def _render_inst_files(self) -> None:
        try:
            table = self.query_one("#instfiles", DataTable)
        except Exception:
            pass
        else:
            table.clear()
            files = self._visible_inst_files()
            if not files:
                table.add_row("(no matching files)", "")
            for f in files:
                table.add_row(str(f.get("path", "?")), human_size(f.get("size")))
            if self._inst_files:
                self._set_status(f"{len(files)} shown of {len(self._inst_files)} installable files")

    def inst_current_model(self) -> str:
        try:
            return select_value(self.query_one("#instmodel", Select))
        except Exception:
            return ""

    def _inst_guess_search(self) -> None:
        section = self.inst_current_model()
        if not section:
            return
        path = self.ini.section_values(section).get("model", "")
        name = Path(path).name if path else section
        clean = re.split(r"[-_.](?:UD[-_.])?Q\d", name)[0]
        clean = clean.removesuffix(".gguf").replace("_", " ").strip()
        self.query_one("#instsearch", Input).value = clean

    @work(group="inst")
    async def inst_guess(self) -> None:
        if not self.is_ini_engine():
            self.notify("install presets are llama.cpp only — edit the JSON config in the "
                        "Config tab", severity="warning")
            return
        self._inst_guess_search()
        self.inst_search()

    # ---------------- downloads ----------------

    def _download_dest(self, filename: str, prefer_templates: bool = False) -> str:
        name = Path(filename).name
        folder = self.models_dir
        if prefer_templates:
            folder = str(Path(self.models_dir) / "templates")
        return str(Path(folder) / name)

    async def _prepare_destination(self, dest: str, size: int,
                                   session: int | None = None,
                                   target: tuple[str, str, int] | None = None) -> str:
        """Return fresh/resume/restart/skip/cancel for an existing destination."""
        rc, out, _ = await self._ssh(
            f"stat -c %s {shlex.quote(dest)} 2>/dev/null || echo 0",
            session=session, target=target)
        if rc == 130:
            return "cancel"
        try:
            existing = int((out.strip().splitlines() or ["0"])[0] or 0)
        except ValueError:
            existing = 0
        if existing <= 0:
            return "fresh"
        complete = abs(existing - size) <= max(1, size * 0.01) if size else False
        oversize = size > 0 and existing > size * 1.01
        if oversize:
            options = [
                ("restart", "Delete and re-download",
                 f"got {human_size(existing)}, expected {human_size(size)}"),
                ("cancel", "Cancel", "leave the file alone"),
            ]
            title = "File size mismatch — likely corrupt"
        elif complete:
            options = [
                ("skip", "Keep existing", f"{human_size(existing)} — already complete"),
                ("restart", "Overwrite", "delete it and download again"),
                ("cancel", "Cancel", "change nothing"),
            ]
            title = "File already complete"
        else:
            options = [
                ("resume", "Resume download", f"{human_size(existing)} of {human_size(size)}"),
                ("restart", "Restart download", "delete the partial file"),
                ("cancel", "Cancel", "keep the partial file"),
            ]
            title = "Partial download found"
        choice = await self.push_screen_wait(PickerScreen(
            title, [(value, label, desc) for value, label, desc in options],
            subtitle=dest))
        if choice == "restart":
            rc, _out, _err = await self._ssh(
                f"rm -f {shlex.quote(dest)}", session=session, target=target)
            if rc == 130:
                return "cancel"
            return "restart"
        if choice in ("resume", "skip"):
            return choice
        return "cancel"

    def _file_shards(self, files: list[dict], selected: dict) -> list[dict]:
        """Expand "name-00001-of-00002.gguf" into every sibling shard."""
        path = str(selected.get("path", ""))
        name = Path(path).name
        match = re.search(r"-\d{5}-of-\d{5}\.gguf$", name)
        if not match:
            return [selected]
        directory = str(Path(path).parent)
        base = name[:match.start()]
        shards = [
            f for f in files
            if str(Path(str(f.get("path", ""))).parent) == directory
            and Path(str(f.get("path", ""))).name.startswith(base + "-")
            and re.search(r"-\d{5}-of-\d{5}\.gguf$", Path(str(f.get("path", ""))).name)
        ]
        def part(f: dict) -> int:
            found = re.search(r"-(\d{5})-of-\d{5}\.gguf$", Path(str(f.get("path", ""))).name)
            return int(found.group(1)) if found else 0
        shards.sort(key=part)
        return shards or [selected]

    @staticmethod
    def _pending_download_marker() -> dict:
        """Placeholder reserving a download slot before the first await."""
        return {"dest": "", "pid": "", "log": "", "pidfile": "",
                "t0": time.time(), "last_t": time.time(), "last_done": 0}

    def _reserve_download(self, key: str) -> bool:
        """Claim a download slot. False when one is already active or pending."""
        if key in self._active_downloads:
            return False
        self._active_downloads[key] = self._pending_download_marker()
        return True

    @work(group="dl")
    async def start_download(self) -> None:
        session = self._session
        target = (self.ssh_user, self.ssh_host, self.ssh_port)
        if not str(self.models_dir or "").strip():
            self.notify("set models dir in settings first", severity="error")
            return
        if not self._reserve_download("dl"):
            self.notify("a download is already running", severity="warning")
            return
        try:
            files = self._visible_hf_files()
            try:
                row = self.query_one("#files-table", DataTable).cursor_row
            except Exception:
                row = -1
            if not (0 <= row < len(files)):
                self.notify("pick a file first", severity="error")
                return
            if not self.ssh_ok:
                self.notify("ssh not verified — press Test SSH", severity="error")
                return
            self._download_cancelled.discard("dl")
            selected = files[row]
            shards = self._file_shards(self._hf_files or files, selected)
            total_size = sum(int(f.get("size") or 0) for f in shards)
            overall_base = 0
            first_dest = ""
            for index, f in enumerate(shards):
                fname = Path(str(f["path"])).name
                dest = self._download_dest(fname)
                if index == 0:
                    first_dest = dest
                size = int(f.get("size") or 0)
                plan = await self._prepare_destination(
                    dest, size, session=session, target=target)
                if session != self._session:
                    self._set_status("stale session — download aborted")
                    return
                if "dl" in self._download_cancelled:
                    self._set_status("download cancelled")
                    return
                if plan == "cancel":
                    self._set_status("download cancelled")
                    return
                if plan == "skip":
                    overall_base += size
                    continue
                url = f"https://huggingface.co/{self._hf_repo}/resolve/main/{f['path']}"
                label = fname if len(shards) == 1 else f"{fname} ({index + 1}/{len(shards)})"
                ok = await self._run_download(
                    "dl", url, dest, size, "#dlbar", "#dlstatus", label,
                    overall_total=total_size, overall_base=overall_base,
                    session=session, target=target)
                if not ok:
                    if session != self._session:
                        self._set_status("stale session — download aborted")
                        return
                    if "dl" in self._download_cancelled:
                        self._set_status("download cancelled (partial file kept for resume)")
                        self.query_one("#dlstatus", Static).update(
                            "cancelled — partial file kept for resume")
                    else:
                        self._set_status("download incomplete — check the remote wget log")
                        self.query_one("#dlstatus", Static).update(
                            "INCOMPLETE — see /tmp/llamatui-wget-*.log on the server")
                    return
                overall_base += size
            self._set_status(f"downloaded {first_dest}")
            self.notify(f"done: {first_dest}")
            suffix = f" (+{len(shards) - 1} shards)" if len(shards) > 1 else ""
            self.query_one("#dlstatus", Static).update(f"complete: {first_dest}{suffix}")
            if self.is_ini_engine():
                self.query_one("#newmodel", Input).value = first_dest
                self.query_one("#newsection", Input).value = self._default_preset_name(first_dest)
                task = str(self._repo_meta(self._hf_repo).get("pipeline_tag") or "")
                if task_warning(task):
                    self.notify(f"saved {first_dest}; {task_warning(task)} — no preset offered",
                                severity="warning")
                else:
                    await self._offer_add_preset(first_dest)
            else:
                self.notify(f"saved {first_dest}; add it to {self.engine_label()} "
                            "config in the Config tab")
        finally:
            self._active_downloads.pop("dl", None)

    @work(group="inst")
    async def inst_install(self) -> None:
        session = self._session
        target = (self.ssh_user, self.ssh_host, self.ssh_port)
        if not self.is_ini_engine():
            self.notify("install presets are llama.cpp only — edit the JSON config in the "
                        "Config tab", severity="warning")
            return
        if not str(self.models_dir or "").strip():
            self.notify("set models dir in settings first", severity="error")
            return
        if not self._reserve_download("inst"):
            self.notify("an install download is already running", severity="warning")
            return
        try:
            files = self._visible_inst_files()
            try:
                row = self.query_one("#instfiles", DataTable).cursor_row
            except Exception:
                row = -1
            if not (0 <= row < len(files)):
                self.notify("pick a file first", severity="error")
                return
            if not self.ssh_ok:
                self.notify("ssh not verified — press Test SSH", severity="error")
                return
            if not await self._confirm_task_compatible(self._inst_repo):
                return
            f = files[row]
            fname = Path(str(f["path"])).name
            lower = fname.lower()
            is_template = lower.endswith(".jinja")
            dest = self._download_dest(fname, prefer_templates=is_template)
            url = f"https://huggingface.co/{self._inst_repo}/resolve/main/{f['path']}"
            self._download_cancelled.discard("inst")
            plan = await self._prepare_destination(
                dest, int(f["size"]), session=session, target=target)
            if session != self._session:
                self._set_status("stale session — install aborted")
                return
            if "inst" in self._download_cancelled:
                self._set_status("install download cancelled")
                return
            if plan == "cancel":
                return
            if plan == "skip":
                self.query_one("#inststatus", Static).update(f"already complete: {dest}")
                return
            self.query_one("#instbar", ProgressBar).update(progress=0)
            ok = await self._run_download("inst", url, dest, int(f["size"]),
                                          "#instbar", "#inststatus", fname,
                                          session=session, target=target)
            if not ok:
                if session != self._session:
                    self._set_status("stale session — install aborted")
                    return
                self._set_status("install download incomplete")
                self.query_one("#inststatus", Static).update(
                    "INCOMPLETE — see /tmp/llamatui-wget-*.log on the server")
                return

            section = self.inst_current_model()
            if not section:
                self.query_one("#inststatus", Static).update(
                    f"complete: {dest} (no model selected — file not wired up)")
                self.notify(f"downloaded to {dest} (nothing wired up)", severity="warning")
                return

            if "mmproj" in lower and lower.endswith(".gguf"):
                options = [("mmproj", "Set as mmproj", "attach vision projector to this preset"),
                           ("skip", "Skip", "keep the file, change nothing")]
                title = "Attach vision projector?"
                body = f"Set mmproj = {dest} on [{section}]?"
            elif is_template:
                options = [("template", "Use chat template", "set chat-template-file and enable jinja"),
                           ("skip", "Skip", "keep the file, change nothing")]
                title = "Use as chat template?"
                body = f"Set chat-template-file = {dest} on [{section}]?"
            else:
                options = [("replace", "Replace model", "quant swap: point the preset at this file"),
                           ("draft", "Draft model", "use for speculative decoding"),
                           ("skip", "Skip", "keep the file, change nothing")]
                title = "What is this model file for?"
                body = f"{dest}\n\nChoose how to wire it into [{section}]."
            choice = await self.push_screen_wait(PickerScreen(
                title, [(value, label, desc) for value, label, desc in options], subtitle=body))
            if not choice or choice == "skip":
                self.query_one("#inststatus", Static).update(
                    f"complete: {dest} (not wired up)")
                return
            if choice == "mmproj":
                self._set_ini_kv(section, "mmproj", dest)
            elif choice == "template":
                self._set_ini_kv(section, "chat-template-file", dest)
                self._set_ini_kv(section, "jinja", "true")
            elif choice == "replace":
                self._set_ini_kv(section, "model", dest)
            elif choice == "draft":
                self._set_ini_kv(section, "model-draft", dest)
            self._mark_dirty()
            if self.current_section() == section:
                self.render_keys()
            self.inst_features()
            self._set_status(f"[{section}] updated — press Save, then Restart to apply")
            self.notify("wired into models.ini — Save + Restart to apply")
        finally:
            self._active_downloads.pop("inst", None)

    async def _run_download(self, key: str, url: str, dest: str, size: int,
                            bar_id: str, status_id: str, label: str,
                            overall_total: int | None = None,
                            overall_base: int = 0,
                            session: int | None = None,
                            target: tuple[str, str, int] | None = None) -> bool:
        """wget -c on the remote box with progress polling. True when complete."""
        # A cancel landing while the destination was being prepared may have
        # cleared the reservation; never spawn wget after that.
        if key in self._download_cancelled:
            return False
        parent = shlex.quote(str(Path(dest).parent))
        quoted_dest = shlex.quote(dest)
        tag = hashlib.sha1(dest.encode()).hexdigest()[:10]
        log = f"/tmp/llamatui-wget-{tag}.log"
        pidfile = f"/tmp/llamatui-wget-{tag}.pid"
        # Refuse to start a second writer for the same destination. Two wget
        # processes appending to one -O file produce a corrupt oversized file.
        rc, running, _ = await self._ssh(
            "ps -eo pid=,comm=,args= | awk '$2 == \"wget\"' | "
            f"grep -F -- {shlex.quote(dest)} | head -1",
            session=session, target=target)
        if rc == 130:
            return False
        if running.strip():
            self._set_status(f"already downloading {Path(dest).name} — wait or cancel first")
            self.notify(f"{Path(dest).name} is already downloading", severity="warning")
            return False
        rc, out, err = await self._ssh(
            f"mkdir -p {parent}; "
            f"rm -f {shlex.quote(log)} {shlex.quote(pidfile)}; "
            f"nohup setsid wget -c --progress=dot:mega {shlex.quote(url)} "
            f"-O {quoted_dest} > {shlex.quote(log)} 2>&1 < /dev/null & "
            f"echo $! > {shlex.quote(pidfile)}; cat {shlex.quote(pidfile)}",
            session=session, target=target)
        if rc == 130:
            return False
        pid = out.strip().splitlines()[-1] if out.strip() else ""
        if not pid.isdigit():
            self._set_status(f"download failed to start: {short(err, 160)}")
            return False
        self._active_downloads[key] = {
            "dest": dest, "pid": pid, "log": log, "pidfile": pidfile,
            "t0": time.time(), "last_t": time.time(), "last_done": 0,
        }
        bar = self.query_one(bar_id, ProgressBar)
        status = self.query_one(status_id, Static)
        start_pct = (overall_base / overall_total * 100) if overall_total else 0
        bar.update(progress=start_pct)
        status.update(f"downloading {label} — {human_size(size)}")
        last_status = 0.0
        while True:
            if key in self._download_cancelled:
                break
            await asyncio.sleep(1.5)
            rc, out, err = await self._ssh(
                f"S=$(stat -c %s {quoted_dest} 2>/dev/null || echo 0); "
                f"P=$(cat {shlex.quote(pidfile)} 2>/dev/null || echo 0); "
                f"if kill -0 \"$P\" 2>/dev/null; then echo \"RUN $S\"; "
                f"else echo \"DONE $S\"; fi",
                session=session, target=target)
            if rc == 130:
                self._active_downloads.pop(key, None)
                return False
            parts = out.strip().split()
            running = "RUN" in parts
            try:
                done = int(parts[-1])
            except (ValueError, IndexError):
                done = 0
            info = self._active_downloads.get(key)
            if info is None:
                return False
            now = time.time()
            speed = (done - info["last_done"]) / max(0.1, now - info["last_t"])
            info.update(last_done=done, last_t=now)
            if overall_total:
                pct = min(100.0, (overall_base + done) / max(1, overall_total) * 100)
            else:
                pct = min(100.0, done / max(1, size) * 100)
            bar.update(progress=pct)
            if now - last_status > 1.5:
                last_status = now
                if speed > 0:
                    eta = (size - done) / speed
                    status.update(
                        f"{human_size(done)} / {human_size(size)}  "
                        f"({human_size(speed)}/s, eta {eta / 60:.1f} min)")
                else:
                    status.update(f"{human_size(done)} / {human_size(size)}")
            if not running:
                break
        rc, out, _ = await self._ssh(
            f"stat -c %s {quoted_dest} 2>/dev/null || echo 0",
            session=session, target=target)
        if rc == 130:
            self._active_downloads.pop(key, None)
            return False
        try:
            final = int((out.strip() or "0").splitlines()[0] or 0)
        except ValueError:
            final = 0
        self._active_downloads.pop(key, None)
        rc, _out, _err = await self._ssh(
            f"rm -f {shlex.quote(pidfile)}", timeout=10,
            session=session, target=target)
        if rc == 130:
            return False
        if key in self._download_cancelled:
            return False
        if final < max(1, size) * 0.999:
            return False
        if size > 0 and final > size * 1.01:
            self._set_status(
                f"size mismatch: expected {human_size(size)}, got {human_size(final)} "
                f"— file may be corrupt")
            return False
        return True

    @work(group="dl-cancel")
    async def cancel_download(self) -> None:
        await self._cancel_download("dl")

    @work(group="inst-cancel")
    async def cancel_install(self) -> None:
        await self._cancel_download("inst")

    async def _cancel_download(self, key: str) -> None:
        info = self._active_downloads.get(key)
        if not info:
            self.notify("no active download", severity="warning")
            return
        await self._ssh(
            f"P=$(cat {shlex.quote(info['pidfile'])} 2>/dev/null || echo {shlex.quote(info['pid'])}); "
            f"kill \"$P\" 2>/dev/null; rm -f {shlex.quote(info['pidfile'])}")
        self._download_cancelled.add(key)
        self._active_downloads.pop(key, None)
        self._set_status("download cancelled (partial file kept for resume)")
        try:
            self.query_one("#dlstatus", Static).update("cancelled — partial file kept")
            self.query_one("#inststatus", Static).update("cancelled — partial file kept")
        except Exception:
            pass

    # ---------------- install features ----------------

    @staticmethod
    def _sibling_find_command(models_dir: str, stem: str) -> str:
        """Shell command listing sibling files; the stem glob is quoted."""
        return (f"find {shlex.quote(models_dir)} -maxdepth 3 "
                f"-iname {shlex.quote('*' + stem + '*')} 2>/dev/null | head -20")

    @work(exclusive=True, group="inst")
    async def inst_features(self) -> None:
        if not self.is_ini_engine():
            self.notify("install presets are llama.cpp only — edit the JSON config in the "
                        "Config tab", severity="warning")
            return
        section = self.inst_current_model()
        try:
            widget = self.query_one("#features", Static)
        except Exception:
            return
        if not section:
            widget.update("[dim](pick a model)[/dim]")
            return
        widget.update("checking …")
        kvs = self.ini.section_values(section)
        model_path = kvs.get("model", "")
        stem = re.split(r"[-_.](?:UD[-_.])?Q\d", Path(model_path).name)[0] if model_path else section
        keys = [k for k in ("model", "mmproj", "chat-template-file", "model-draft") if kvs.get(k)]
        if not keys:
            widget.update(f"[b][{escape(section)}][/b]\n"
                          "[dim]- model: no model path set[/dim]")
            self._features_text = ""
            return
        script = (
            "for p in " + " ".join(shlex.quote(kvs[k]) for k in keys)
            + "; do if test -e \"$p\"; then stat -c %s \"$p\"; else echo MISSING; fi; done;"
        )
        models_dir = str(self.models_dir or "").strip()
        if models_dir:
            script += " echo ---SIBLINGS---; " + self._sibling_find_command(
                models_dir, stem)
        rc, out, err = await self._ssh(script, timeout=30)
        if rc != 0:
            widget.update(f"[red]ssh failed:[/red] {escape(short(err, 150))}")
            return
        head, _, siblings = out.partition("---SIBLINGS---")
        sizes = [line.strip() for line in head.strip().splitlines() if line.strip()]
        lines = [f"[b][{escape(section)}][/b]"]
        for key, size in zip(keys, sizes):
            value = kvs[key]
            if size == "MISSING":
                lines.append(
                    f"[red]x[/red] {key}: [dim]{escape(value)}[/dim] "
                    f"[red](file missing on server)[/red]")
            else:
                try:
                    size_text = human_size(int(size))
                except ValueError:
                    size_text = "?"
                lines.append(
                    f"[green]+[/green] {key}: [dim]{escape(value)}[/dim] ({size_text})")
        for key in ("mmproj", "chat-template-file", "model-draft"):
            if key not in keys:
                note = {
                    "mmproj": "no vision — install mmproj for image input",
                    "chat-template-file": "using model built-in template",
                    "model-draft": "no speculative draft model",
                }[key]
                lines.append(f"[dim]- {key}: {note}[/dim]")
        related = [s for s in siblings.strip().splitlines()
                   if s.strip() and s.strip() != model_path]
        if related:
            lines.append("[b]related files on server:[/b]")
            for path in related[:10]:
                lines.append(f"  [dim]{escape(path)}[/dim]")
        lines.append("[dim]search HuggingFace below to add quants, mmproj or templates[/dim]")
        self._features_text = "\n".join(lines)
        widget.update(self._features_text)

    # ---------------- local model files ----------------

    def _default_preset_name(self, path: str) -> str:
        stem = Path(path).name.removesuffix(".gguf")
        stem = re.sub(r"-\d{5}-of-\d{5}$", "", stem)
        stem = re.split(r"[-_.](?:UD[-_.])?(?:Q\d|IQ\d|BF16|F16|F32)", stem)[0]
        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-").lower()
        return stem[:48] or "new-model"

    async def _create_preset(self, path: str) -> bool:
        if not self.is_ini_engine():
            self.notify("install presets are llama.cpp only — edit the JSON config in the "
                        "Config tab", severity="warning")
            return False
        if looks_non_chat(path):
            ok = await self.push_screen_wait(ConfirmScreen(
                "This looks like a non-chat model",
                f"[b]{escape(Path(path).name)}[/b]\n\n"
                "The filename looks like a diffusion / video / encoder component, "
                "not a llama.cpp chat model. llama serve will probably fail to load "
                "it and can fail to restart.\n\nAdd a preset anyway?",
                danger=True, yes="Add anyway"))
            if not ok:
                return False
        name = await self.push_screen_wait(PromptScreen(
            "New preset",
            f"models.ini alias for\n{path}",
            value=self._default_preset_name(path),
            placeholder="letters, digits, . _ -"))
        if not name:
            return False
        name = normalize_alias(name)
        if not name:
            self.notify("alias cannot be empty", severity="error")
            return False
        if name in self.ini.sections:
            self.notify(f"[{name}] already exists", severity="warning")
            return False
        self._collect_keys()
        self.ini.add_section(name)
        self.ini.add_kv(name, "model", path)
        self.ini.add_kv(name, "n-gpu-layers", "99")
        self._refresh_ini_selects(name)
        self._mark_dirty()
        self.render_keys()
        self.query_one("#mainpane", TabbedContent).active = "tab-config"
        self._set_status(f"created [{name}] — review settings, then Save + Restart")
        self.notify(f"created [{name}] — Save + Restart to make it visible to opencode")
        return True

    async def _offer_add_preset(self, path: str) -> None:
        if not self.is_ini_engine():
            self.notify("install presets are llama.cpp only — edit the JSON config in the "
                        "Config tab", severity="warning")
            return
        choice = await self.push_screen_wait(PickerScreen(
            "Register this model?",
            [("add", "Add to models.ini", "create a preset now"),
             ("later", "Not now", "keep the file, add it later from Disk")],
            subtitle=path))
        if choice == "add":
            await self._create_preset(path)

    @work(exclusive=True, group="local")
    async def scan_local_models(self) -> None:
        """List .gguf files on the server that are not in models.ini."""
        if not str(self.models_dir or "").strip():
            self.notify("set models dir in settings first", severity="error")
            return
        self._set_status("scanning server for model files …")
        registered = set()
        shard_prefixes = set()
        for section in self.ini.sections:
            for _idx, key, value in self.ini.kv_items(section):
                if key in ("model", "model-draft", "mmproj") and value:
                    normalized = str(Path(value))
                    if normalized.startswith("/var/home/"):
                        normalized = "/home/" + normalized[len("/var/home/"):]
                    registered.add(normalized)
                    match = re.search(r"-\d{5}-of-\d{5}\.gguf$", normalized)
                    if match:
                        shard_prefixes.add(normalized[: match.start()])
        rc, out, err = await self._ssh(
            f"find {shlex.quote(self.models_dir)} -maxdepth 4 -type f -name '*.gguf' "
            f"-printf '%s\\t%p\\n' 2>/dev/null | sort -k2", timeout=40)
        if rc != 0:
            self.notify(f"ssh failed: {short(err, 120)}", severity="error")
            return
        files: list[tuple[int, str]] = []
        for line in out.splitlines():
            if "\t" not in line:
                continue
            size_text, path = line.split("\t", 1)
            try:
                size = int(size_text)
            except ValueError:
                continue
            normalized = str(Path(path))
            if normalized.startswith("/var/home/"):
                normalized = "/home/" + normalized[len("/var/home/"):]
            match = re.search(r"-\d{5}-of-\d{5}\.gguf$", normalized)
            shard_known = bool(match and normalized[: match.start()] in shard_prefixes)
            if normalized not in registered and not shard_known:
                files.append((size, path))
        compatible_files = [(size, path) for size, path in files if not looks_non_chat(path)]
        hidden = len(files) - len(compatible_files)
        if not compatible_files:
            message = "no unregistered llama.cpp-compatible .gguf files found"
            if hidden:
                message += f" ({hidden} non-chat file(s) hidden)"
            self.notify(message, severity="warning")
            self._set_status("disk scan: every compatible .gguf is in models.ini")
            return
        options = [
            (path, Path(path).name, f"{human_size(size)} · not in models.ini")
            for size, path in compatible_files
        ]
        subtitle = f"{len(options)} .gguf file(s) not referenced by {self.ini_path}"
        if hidden:
            subtitle += f" · {hidden} non-chat file(s) hidden"
        path = await self.push_screen_wait(PickerScreen(
            "Model files on the server", options, subtitle=subtitle))
        if not path:
            return
        size = next((size for size, candidate in compatible_files if candidate == path), 0)
        action = await self.push_screen_wait(PickerScreen(
            "Model file action",
            [("add", "Add as preset", "create a models.ini section for this file"),
             ("delete", "Delete file", "remove it from the server"),
             ("cancel", "Cancel", "change nothing")],
            subtitle=f"{path}\n{human_size(size)}"))
        if action == "add":
            await self._create_preset(path)
        elif action == "delete":
            ok = await self.push_screen_wait(ConfirmScreen(
                "Delete model file?",
                f"[b]{escape(Path(path).name)}[/b]\n{human_size(size)}\n\n"
                "This permanently deletes the file from the server.\n"
                "It is not referenced by models.ini.",
                danger=True, yes="Delete file"))
            if not ok:
                return
            rc, out, err = await self._ssh(f"rm -f {shlex.quote(path)}")
            if rc != 0:
                self.notify(f"delete failed: {short(err, 120)}", severity="error")
                return
            self._set_status(f"deleted {path}")
            self.notify(f"deleted {Path(path).name}")

