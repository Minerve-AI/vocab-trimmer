#!/usr/bin/env python3
"""
GUI interface for Vocabulary Trimmer
Uses tkinter (built-in) + ttk for a clean rendering.
"""
from __future__ import annotations

import datetime
import json
import logging
import os
import re
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

try:
    from config import VERSION
    from core.trimmer import DEFAULT_KEEP, DEFAULT_REMOVE, VocabAnalyser
    from core.utils import SCRIPT_LABELS, detect_scripts, setup_logging, log
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent))
    from config import VERSION
    from core.trimmer import DEFAULT_KEEP, DEFAULT_REMOVE, VocabAnalyser
    from core.utils import SCRIPT_LABELS, detect_scripts, setup_logging, log


class _GuiLogHandler(logging.Handler):
    """Handler that redirects logs to the GUI."""
    def __init__(self, app):
        super().__init__(level=logging.INFO)
        self.app = app

    def emit(self, record):
        msg = self.format(record)
        try:
            self.app.root.after(0, self.app._log, msg)
        except Exception:
            pass


class App:
    def __init__(self, root):
        self.root = root
        self.root.title(f"Vocabulary Trimmer v{VERSION}")
        self.root.geometry("950x750")
        self.root.minsize(750, 550)
        self.root.configure(padx=10, pady=10)

        # Variables
        self.model_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.format = tk.StringVar(value="safetensors")
        self.engram_path = tk.StringVar()
        self.hf_url = tk.StringVar()
        self.device = tk.StringVar(value="auto")
        self.dtype = tk.StringVar(value="auto")
        self.trust_remote = tk.BooleanVar(value=True)
        self.load_4bit = tk.BooleanVar(value=False)
        self.pad_to = tk.IntVar(value=0)
        self.no_id_remap = tk.BooleanVar(value=False)
        self.console_level = tk.StringVar(value="INFO")

        # Checkboxes for the scripts
        self.script_vars: dict[str, tk.BooleanVar] = {}
        for script, label in sorted(SCRIPT_LABELS.items()):
            var = tk.BooleanVar(value=script in DEFAULT_KEEP)
            self.script_vars[script] = var

        # GUI handler (added AFTER the build, to avoid conflicts)
        self._gui_handler = None

        self._build()
        self._load_config()
        self._log("Vocabulary Trimmer GUI v%s loaded." % VERSION)
        self._log("Select a model and configure the settings.")

    # ── Layout ────────────────────────────────────────────────────────────
    def _build(self):
        # ── Title ──
        ttk.Label(self.root, text="🔤 Vocabulary Trimmer",
                  font=("Segoe UI", 16, "bold")).pack(anchor="w", pady=(0, 5))

        # Main frame with scrollbar
        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True)

        canvas = tk.Canvas(main, highlightthickness=0)
        scrollbar = ttk.Scrollbar(main, orient="vertical", command=canvas.yview)
        scrollable = ttk.Frame(canvas)

        scrollable.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scrollable, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(int(-1*(e.delta/120)), "units"))

        canvas.pack(side="right", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # ── 1. Hugging Face URL (optional) ──
        self._section(scrollable, "1. Hugging Face URL (optional — extracts the repo name)")
        row = ttk.Frame(scrollable)
        row.pack(fill="x", padx=10)
        ttk.Entry(row, textvariable=self.hf_url, width=55).pack(side="left", expand=True, fill="x", padx=(0, 5))
        ttk.Button(row, text="🔗 Extract", command=self._extract_hf).pack(side="left")
        ttk.Label(row, text="Ex: https://huggingface.co/Qwen/Qwen3.6-35B-A3B",
                  font=("", 8), foreground="gray").pack(side="left", padx=(5, 0))

        # ── 2. Source model ──
        self._section(scrollable, "2. Source model")
        row = ttk.Frame(scrollable)
        row.pack(fill="x", padx=10)
        ttk.Entry(row, textvariable=self.model_path, width=55).pack(side="left", expand=True, fill="x", padx=(0, 5))
        ttk.Button(row, text="Browse", command=self._browse_model).pack(side="left")
        ttk.Label(row, text="Local path or HF name (e.g. Qwen/Qwen3-0.6B)",
                  font=("", 8), foreground="gray").pack(side="left", padx=(5, 0))

        # Format + engram part (GGUF split sets: model + engram)
        gg_row = ttk.Frame(scrollable)
        gg_row.pack(fill="x", padx=10, pady=(4, 0))
        ttk.Label(gg_row, text="Format:").pack(side="left")
        fmt_cb = ttk.Combobox(gg_row, textvariable=self.format,
                              values=["safetensors", "gguf"], width=12, state="readonly")
        fmt_cb.pack(side="left", padx=(4, 10))
        fmt_cb.bind("<<ComboboxSelected>>", lambda e: self._on_format_change())
        ttk.Label(gg_row, text="Engram .gguf (optional):").pack(side="left")
        ttk.Entry(gg_row, textvariable=self.engram_path, width=30).pack(side="left", padx=(4, 5))
        ttk.Button(gg_row, text="Browse", command=self._browse_engram).pack(side="left")
        self.engram_hint = ttk.Label(gg_row, text="(GGUF only)", font=("", 8), foreground="gray")
        self.engram_hint.pack(side="left", padx=(5, 0))

        # ── 3. Output folder ──
        self._section(scrollable, "3. Output folder")
        row = ttk.Frame(scrollable)
        row.pack(fill="x", padx=10)
        ttk.Entry(row, textvariable=self.output_path, width=55).pack(side="left", expand=True, fill="x", padx=(0, 5))
        ttk.Button(row, text="Browse", command=self._browse_output).pack(side="left")
        ttk.Button(row, text="↩ models/<name>/trimmed", command=self._auto_output).pack(side="left", padx=(5, 0))
        ttk.Label(row, text="Auto-filled if a HF URL is provided",
                  font=("", 8), foreground="gray").pack(side="left", padx=(5, 0))

        # ── 4. Scripts to keep ──
        self._section(scrollable, "4. Unicode scripts to keep")
        frame = ttk.Frame(scrollable, padding=5)
        frame.pack(fill="x", padx=10)

        # Boutons select all / none
        btn_frame = ttk.Frame(frame)
        btn_frame.pack(anchor="w", pady=(0, 5))
        ttk.Button(btn_frame, text="✓ Keep all", command=self._select_all).pack(side="left", padx=(0, 3))
        ttk.Button(btn_frame, text="✗ Remove all", command=self._select_none).pack(side="left", padx=(0, 3))
        ttk.Button(btn_frame, text="↩ European", command=self._select_european).pack(side="left", padx=(0, 3))
        ttk.Button(btn_frame, text="↩ Default", command=self._select_default).pack(side="left")

        # Checkboxes in a grid
        grid = ttk.Frame(frame)
        grid.pack(fill="x")
        col = 0
        for script, label in sorted(SCRIPT_LABELS.items()):
            chk = ttk.Checkbutton(grid, text=label, variable=self.script_vars[script])
            chk.grid(row=col // 2, column=col % 2, sticky="w", padx=5, pady=1)
            col += 1

        # ── 5. Run settings ──
        self._section(scrollable, "5. Run settings")
        row = ttk.Frame(scrollable, padding=5)
        row.pack(fill="x", padx=10)

        ttk.Label(row, text="Device:", width=12, anchor="e").grid(row=0, column=0, sticky="e", pady=3)
        ttk.Combobox(row, textvariable=self.device, values=["cpu", "cuda", "auto"],
                     width=15, state="readonly").grid(row=0, column=1, sticky="w", pady=3)

        ttk.Label(row, text="Precision:", width=12, anchor="e").grid(row=1, column=0, sticky="e", pady=3)
        ttk.Combobox(row, textvariable=self.dtype, values=["auto", "fp16", "bf16", "fp32"],
                     width=15, state="readonly").grid(row=1, column=1, sticky="w", pady=3)

        ttk.Label(row, text="Console log:", width=12, anchor="e").grid(row=2, column=0, sticky="e", pady=3)
        ttk.Combobox(row, textvariable=self.console_level, values=["DEBUG", "INFO", "WARNING", "ERROR"],
                     width=15, state="readonly").grid(row=2, column=1, sticky="w", pady=3)

        ttk.Checkbutton(row, text="trust_remote_code (required for Qwen3)",
                        variable=self.trust_remote).grid(row=3, column=0, columnspan=2, sticky="w", pady=3)

        ttk.Checkbutton(row, text="⚠ 4-bit (INCOMPATIBLE — disabled)",
                        variable=self.load_4bit, state="disabled").grid(row=4, column=0, columnspan=2, sticky="w", pady=3)

        ttk.Label(row, text="Padding:", width=12, anchor="e").grid(row=5, column=0, sticky="e", pady=3)
        ttk.Combobox(row, textvariable=self.pad_to, values=[0, 8, 16, 32, 64],
                     width=15, state="readonly").grid(row=5, column=1, sticky="w", pady=3)
        ttk.Label(row, text="(0=off, 64=optimal Tensor Cores)",
                  font=("", 8), foreground="gray").grid(row=5, column=2, sticky="w", pady=3)

        ttk.Checkbutton(
            row, text="Keep original token IDs (no remap) — required for PLE/n-gram models (Qwen4)",
            variable=self.no_id_remap).grid(row=6, column=0, columnspan=3, sticky="w", pady=3)
        ttk.Label(row, text="IDs, vocab_size and tensor rows stay untouched; removed tokens are flagged CONTROL.",
                  font=("", 8), foreground="gray").grid(row=7, column=0, columnspan=3, sticky="w")

        # ── 6. Configuration (models folder) ──
        self._section(scrollable, "6. Models folder (shared path)")
        cfg_frame = ttk.Frame(scrollable, padding=5)
        cfg_frame.pack(fill="x", padx=10)

        ttk.Label(cfg_frame,
                  text="Path of the shared 'models' root folder used by vocab-trimmer and minerve-quantifier.\n"
                       "If empty, ../models/ is used by default (one level above the tools).",
                  font=("", 8), foreground="gray", wraplength=850,
                  justify="left").pack(anchor="w", pady=(0, 5))

        cfg_row = ttk.Frame(cfg_frame)
        cfg_row.pack(fill="x")
        ttk.Label(cfg_row, text="Models path :", width=14, anchor="e").grid(row=0, column=0, sticky="e", padx=(0, 5))
        self.models_path_var = tk.StringVar(value="")
        ttk.Entry(cfg_row, textvariable=self.models_path_var, width=50).grid(row=0, column=1, sticky="ew", padx=(0, 5))
        ttk.Button(cfg_row, text="Browse", command=self._browse_models_path).grid(row=0, column=2, padx=(0, 3))
        ttk.Button(cfg_row, text="Default", command=self._reset_models_path).grid(row=0, column=3, padx=(0, 3))
        ttk.Button(cfg_row, text="💾 Save", command=self._save_config).grid(row=0, column=4)

        self.config_status = ttk.Label(cfg_row, text="", foreground="gray", font=("", 8))
        self.config_status.grid(row=1, column=0, columnspan=5, sticky="w", pady=(3, 0))

        # ── 7. Actions ──
        self._section(scrollable, "7. Actions")
        btn_row = ttk.Frame(scrollable, padding=5)
        btn_row.pack(fill="x", padx=10)
        self.btn_run = ttk.Button(btn_row, text="▶ Run trimming", command=self._run)
        self.btn_run.pack(side="left", padx=(0, 5))
        self.btn_analyze = ttk.Button(btn_row, text="🔍 Analyze only", command=self._analyze)
        self.btn_analyze.pack(side="left")

        # ── 8. Progress ──
        self._section(scrollable, "8. Progress")
        prog_frame = ttk.Frame(scrollable, padding=5)
        prog_frame.pack(fill="x", padx=10)
        self.progress = ttk.Progressbar(prog_frame, mode="indeterminate")
        self.progress.pack(fill="x", pady=(0, 5))
        self.status_label = ttk.Label(prog_frame, text="Ready", foreground="gray")
        self.status_label.pack(anchor="w")

        # ── 9. Log ──
        self._section(scrollable, "9. Log")
        log_frame = ttk.Frame(scrollable, padding=5)
        log_frame.pack(fill="both", expand=True, padx=10)
        self.log_text = tk.Text(log_frame, height=15, wrap="word", font=("Consolas", 9),
                                state="disabled", bg="#1e1e1e", fg="#d4d4d4", insertbackground="white")
        log_bar = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_bar.set)
        log_bar.pack(side="right", fill="y")
        self.log_text.pack(side="left", fill="both", expand=True)

        # GUI handler — added here, AFTER the build
        self._gui_handler = _GuiLogHandler(self)
        self._gui_handler.setFormatter(logging.Formatter("%(levelname)-7s %(message)s"))
        log.addHandler(self._gui_handler)

        # Padding bottom
        ttk.Label(scrollable, text="").pack(pady=20)

    def _section(self, parent, title):
        ttk.Separator(parent, orient="horizontal").pack(fill="x", padx=10, pady=(10, 2))
        ttk.Label(parent, text=title, font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=10, pady=(0, 3))

    # ── Browse ────────────────────────────────────────────────────────────
    def _on_format_change(self):
        """Toggle GGUF-only widgets (engram) visibility hint."""
        is_gguf = self.format.get() == "gguf"
        self.engram_hint.config(
            text="(GGUF split set: model + engram)" if is_gguf else "(GGUF only)"
        )

    def _browse_model(self):
        if self.format.get() == "gguf":
            p = filedialog.askopenfilename(
                title="Select the model .gguf",
                filetypes=[("GGUF files", "*.gguf"), ("All files", "*.*")],
            )
        else:
            p = filedialog.askdirectory(title="Select the model folder")
        if p:
            self.model_path.set(p)

    def _browse_engram(self):
        p = filedialog.askopenfilename(
            title="Select the engram .gguf part",
            filetypes=[("GGUF files", "*.gguf"), ("All files", "*.*")],
        )
        if p:
            self.engram_path.set(p)

    def _browse_output(self):
        p = filedialog.askdirectory(title="Select the output folder")
        if p:
            self.output_path.set(p)

    # ── HF URL extraction ───────────────────────────────────────────────
    def _extract_hf(self):
        url = self.hf_url.get().strip()
        if not url:
            messagebox.showwarning("Warning", "Paste a Hugging Face URL first.")
            return

        repo_id = self._parse_hf_url(url)
        if repo_id:
            self.model_path.set(repo_id)
            self._auto_output()
            self._log(f"✓ URL extracted: {repo_id}")
            self._log(f"  Output: models/{repo_id.replace('/', '_')}/trimmed/")
        else:
            messagebox.showerror("Error", f"Unrecognized URL:\n{url}")

    def _parse_hf_url(self, url: str) -> str:
        """Extract the repo_id from a HF URL."""
        patterns = [
            r"huggingface\.co/([^/]+/[^/?#]+)",
            r"(?:https?://)?(?:www\.)?huggingface\.co/([^/]+/[^/?#]+)",
        ]
        for pat in patterns:
            m = re.search(pat, url)
            if m:
                return m.group(1).rstrip("/")
        return ""

    def _auto_output(self):
        """Generate the output path: <models_path>/<repo>/trimmed/"""
        model = self.model_path.get().strip()
        if not model:
            return
        safe_name = model.replace("/", "_")
        models_base = self._get_models_base()
        out = str(models_base / safe_name / "trimmed")
        self.output_path.set(out)

    # ── Select helpers ────────────────────────────────────────────────────
    # ── Config ────────────────────────────────────────────────────────────
    def _get_models_base(self):
        """Return the base path for the models."""
        from app_config import resolve_models_path
        return Path(resolve_models_path())

    def _load_config(self):
        """Load the configuration at startup."""
        from app_config import load_config
        config = load_config()
        models_path = config.get("models_path", "").strip()
        self.models_path_var.set(models_path)
        if models_path:
            self.config_status.config(
                text=f"Configured: {models_path}",
                foreground="green"
            )
        else:
            default = str(Path(__file__).resolve().parent.parent / "models")
            self.config_status.config(
                text=f"Default: {default}",
                foreground="gray"
            )

    def _browse_models_path(self):
        """Browse to select the models folder."""
        p = filedialog.askdirectory(title="Select the models root folder")
        if p:
            self.models_path_var.set(p)

    def _reset_models_path(self):
        """Reset the path to the default (empty = ../models/)."""
        self.models_path_var.set("")
        default = str(Path(__file__).resolve().parent.parent / "models")
        self.config_status.config(
            text=f"Default: {default}",
            foreground="gray"
        )

    def _save_config(self):
        """Save the configuration."""
        from app_config import save_config
        config = {
            "models_path": self.models_path_var.get().strip(),
        }
        if save_config(config):
            self.config_status.config(
                text="Configuration saved!",
                foreground="green"
            )
            self._log("Configuration saved to trimmer_config.json.")
        else:
            self.config_status.config(
                text="Save error",
                foreground="red"
            )

    def _select_all(self):
        for v in self.script_vars.values():
            v.set(True)

    def _select_none(self):
        for v in self.script_vars.values():
            v.set(False)

    def _select_european(self):
        for s, v in self.script_vars.items():
            v.set(s in {"Latin", "Greek"})

    def _select_default(self):
        for s, v in self.script_vars.items():
            v.set(s in DEFAULT_KEEP)

    # ── Logging ───────────────────────────────────────────────────────────
    def _log(self, msg):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _status(self, msg, color="gray"):
        self.status_label.config(text=msg, foreground=color)

    # ── Analyze only ──────────────────────────────────────────────────────
    def _analyze(self):
        model = self.model_path.get().strip()
        if not model:
            messagebox.showwarning("Error", "Specify a source model.")
            return
        self._status("Analysis in progress…", "orange")
        self.progress.start()
        threading.Thread(target=self._do_analyze, args=(model,), daemon=True).start()

    def _do_analyze(self, model):
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True, legacy=False)
            keep = {s for s, v in self.script_vars.items() if v.get()}
            remove = set(SCRIPT_LABELS.keys()) - keep
            ana = VocabAnalyser(tok, keep, remove)
            ana.analyse()
            mapping = ana.id_mapping()
            self._log(f"\n{'='*50}")
            self._log(f"Analysis done: {len(tok)} → {len(mapping)} tokens")
            self._log(f"Reduction: {(1-len(mapping)/len(tok))*100:.1f}%")
            self._status("Analysis done ✓", "green")
        except Exception as e:
            self._log(f"ERROR: {e}")
            self._status("Error", "red")
        finally:
            self.progress.stop()

    # ── Run ───────────────────────────────────────────────────────────────
    def _run(self):
        model = self.model_path.get().strip()
        output = self.output_path.get().strip()
        if not model or not output:
            messagebox.showwarning("Error", "Specify the source model and the output folder.")
            return
        keep = {s for s, v in self.script_vars.items() if v.get()}
        remove = set(SCRIPT_LABELS.keys()) - keep
        if not keep:
            messagebox.showwarning("Error", "Select at least one script to keep.")
            return

        self.btn_run.config(state="disabled")
        self.btn_analyze.config(state="disabled")
        self._status("Trimming in progress…", "blue")
        self.progress.start()
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

        threading.Thread(
            target=self._do_run,
            args=(model, output, keep, remove),
            daemon=True,
        ).start()

    def _do_run(self, model, output, keep, remove):
        import subprocess
        import sys
        from pathlib import Path
        # Absolute path of the Python script
        python_exe = sys.executable
        runner = str(Path(__file__).parent / "vocab_runner.py")
        # Absolute path for the output
        output_abs = str(Path(output).resolve())

        # -u: child stdout unbuffered. Over a pipe Python block-buffers stdout,
        # so the log pane would stay empty until the runner exits.
        cmd = [
            python_exe, "-u", runner,
            "--model", model,
            "--output", output_abs,
            "--keep"] + list(keep) + ["--remove"] + list(remove) + [
            "--device", self.device.get(),
            "--dtype", self.dtype.get(),
            "--pad-to", str(self.pad_to.get()),
            "--console-level", self.console_level.get(),
            "--format", self.format.get(),
            *( ["--no-id-remap"] if self.no_id_remap.get() else [] ),
        ]
        if self.format.get() == "gguf" and self.engram_path.get().strip():
            cmd += ["--engram", self.engram_path.get().strip()]

        self._log(f"\nCommand: {' '.join(cmd[:4])} ...")
        self._log("Launching trimming (separate process)…")

        try:
            import os
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"  # Force UTF-8 in the subprocess
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            # Output polling
            def _read_output():
                lines = []
                try:
                    for line in proc.stdout:
                        lines.append(line)
                        self.root.after(0, self._log, line.rstrip())
                except Exception:
                    pass
                proc.wait()
                return proc.returncode, lines

            thread = threading.Thread(target=lambda: self._on_run_done(_read_output()), daemon=True)
            thread.start()

        except Exception as e:
            import traceback
            self._log(f"✗ Launch failed: {e}")
            self._log(traceback.format_exc())
            self._status("Error ✗", "red")
            self.progress.stop()
            self.btn_run.config(state="normal")
            self.btn_analyze.config(state="normal")

    def _on_run_done(self, result):
        returncode, lines = result
        self.progress.stop()
        self.btn_run.config(state="normal")
        self.btn_analyze.config(state="normal")

        if returncode == 0:
            self._log("\n" + "="*50)
            self._log("✓ TRIMMING COMPLETED SUCCESSFULLY")
            self._status("Done ✓", "green")
            # Read the report
            try:
                import json
                from pathlib import Path
                status_file = Path("models") / ".trim_status"
                if status_file.exists():
                    data = json.loads(status_file.read_text())
                    r = data.get("report", {})
                    self._log(f"Vocabulary: {r.get('old_vocab','?')} → {r.get('new_vocab','?')}")
                    self._log(f"Output: {r.get('output','?')}")
            except Exception:
                pass
            messagebox.showinfo("Success", "Trimming completed successfully!")
        else:
            self._log("\n" + "="*50)
            self._log("✗ TRIMMING FAILED — see the log above")
            self._status("Error ✗", "red")
            messagebox.showerror("Error", "Trimming failed. See the log for details.")


def _clear_pycache():
    """Remove all __pycache__ folders to avoid cached code."""
    import shutil
    base = Path(__file__).parent
    for pyc in base.rglob("__pycache__"):
        shutil.rmtree(pyc, ignore_errors=True)
    # Also in the user's current folder
    for pyc in Path.cwd().rglob("__pycache__"):
        shutil.rmtree(pyc, ignore_errors=True)


def launch_gui():
    # Clean the __pycache__ folders to avoid cached code
    _clear_pycache()

    import sys
    # Global catch — prevents silent crashes
    def _global_excepthook(exc_type, exc_value, exc_tb):
        import traceback
        msg = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        print(f"\n✗ UNCAUGHT CRASH:\n{msg}", file=sys.stderr)
        # Log to a file
        try:
            with open("crash.log", "a", encoding="utf-8") as f:
                f.write(f"{datetime.datetime.now()}\n{msg}\n\n")
        except Exception:
            pass
    sys.excepthook = _global_excepthook

    root = tk.Tk()
    try:
        root.tk.call("source", "/usr/share/tcltk/ttk/themes/aqua.tcl")
        root.tk.call("ttk::setTheme", "aqua")
    except Exception:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    launch_gui()
