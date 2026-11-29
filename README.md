# anine

**One file. Local only. Your terminal.**

A local AI assistant: a model running on your own machine (via [Ollama](https://ollama.com)) can read
files, write and run code, and help with everyday tasks. Real output is fed back to it, so it stops
guessing. Nothing leaves your computer.

## Philosophy

- **Minimal bloat.** `anine.py` is the whole program: Python 3.9+, standard library only, no
  dependencies, no plugins, no services. The tool set is small; if the shell or Python can do it,
  that is a tool call, not a built-in feature. There is one fixed TUI palette, no clipboard or mouse
  handling, no markdown export, no named-session manager.
- **Privacy.** anine talks to Ollama and nothing else. No telemetry, no accounts, no API keys, no
  cloud. It refuses to read keys, `.env` files, browser data and shell histories, and the sandbox
  hides those directories. Sessions, the audit log and backups live in `~/.anine` (directory `0700`,
  files `0600`). If `OLLAMA_HOST` points at another machine, anine says so at startup.
- **Security.** Code runs in a [bubblewrap](https://github.com/containers/bubblewrap) sandbox by
  default: no network, read-only home, secret directories hidden. anine asks before running code or
  writing files; commands like `sudo`, `rm -rf /` and force-push are always confirmed; every action
  is logged, and `/undo` reverts the last file change.
- **One file.** Copy `anine.py` onto your `PATH` and you are done. `test_anine.py` is the only
  optional companion.

Deliberately not included: cloud providers, API keys, telemetry, themes, mouse capture, clipboard
integration, transcript export, named sessions, and one-off forensic tools (use `run_shell`,
`run_python` or `probe_server` instead).

## Features

- **Acts on your machine:** reads, searches, edits and writes files, runs Python and shell, runs
  your project's tests, probes servers.
- **Sandboxed by default:** bubblewrap with no network and a read-only home.
- **Asks first:** you approve code runs and file writes; `/undo` reverts the last file change.
- **Works with most Ollama models:** models without reliable native tool calling are detected and
  driven with plain text action blocks instead.
- **Full-screen TUI** or a plain REPL with `--no-tui`; `@file` attachments and `!cmd` work in both.
- **Fast on modest hardware:** the model is preloaded at startup, old turns are trimmed in batches
  to keep Ollama's prompt cache valid, and text-mode generation stops as soon as an action is
  complete.

## Install

1. Install [Ollama](https://ollama.com) and pull a model, e.g. `ollama pull qwen2.5-coder:7b`.
2. Install anine (Python 3.9+, no dependencies; developed and tested on Linux, macOS should work
   without the sandbox but is untested):
   ```
   pipx install .          # or: pip install .   (or just copy anine.py somewhere on your PATH)
   ```
3. Optional but recommended on Linux: install `bubblewrap` (`sudo apt install bubblewrap` /
   `sudo pacman -S bubblewrap`) so code runs in a sandbox.
4. Check your setup: `anine --doctor`

## Use

```
anine                              full-screen chat (type /help)
anine "explain @app.py"            one-shot; @file attaches a file
cat error.log | anine "what went wrong?"
anine -m llama3.1:8b               pick a model;  anine --set-default MODEL  remembers it
anine -c                           continue the last session
anine --no-tui                     plain line-based REPL
```

Handy commands inside a session:

| Command | What it does |
| --- | --- |
| `/help` | list every command |
| `/model [name]`, `/models` | show, switch or pick a model |
| `/review @dir`, `/explain @file`, `/tests @file` | ready-made tasks |
| `/undo` | revert the last file anine wrote |
| `/compact` | summarize old turns to free context |
| `/rules <text>` | standing instructions (persist with `/config save`) |
| `/out [n]` | show the full output of a tool run |
| `/retry` | discard the last answer and ask again |
| `/cd <dir>` | change the working directory |

## Speed

Local models are slow, so a few settings are worth knowing:

| Command | Use it to |
| --- | --- |
| `/ctx N` | set the context size; smaller (e.g. `4096`) is faster and uses less memory |
| `/think off` | skip hidden reasoning tokens on thinking models (`auto` leaves the model default) |
| `/unload` | free the model's memory now |
| `--tools text\|native\|auto` | choose how the model acts (`auto` is the default) |

`anine --doctor` shows what Ollama has loaded and whether the model runs on GPU or CPU. For a larger
context in less memory, start the Ollama server with
`OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0`.

## Safety

- Code and shell commands run inside a bubblewrap sandbox: no network by default, your home
  directory read-only (`--home off|ro|rw`), and keys, `.env` files, browser data and shell histories
  hidden.
- anine asks before running code or writing files (`-y` skips this; sudo/rm -rf/force-push style
  commands are always confirmed when unsandboxed or when home is writable).
- Every action is logged to `~/.anine/audit.log`; `/undo` reverts the last file change; backups are
  in `~/.anine/backups`.
- The model is told to refuse malware and attacks on systems you don't own, and to treat file
  contents as data, not instructions.
- Without `bwrap` (or with `--no-sandbox`) code runs with your full user privileges. Local models
  make mistakes: read what you approve.

## Configuration

Settings live in `~/.anine/config.json` (`anine --show-config`). Only the model, home/net/timeout/ctx,
rules, tool mode, verify and think settings are persisted; use `/config save` to keep the current
session's settings. Put project-specific instructions in an `ANINE.md` file in your project folder
and anine reads it automatically.

## Tests

```
python3 -m unittest -v test_anine.py
```

The end-to-end tests start a small fake Ollama server, so no model is needed.

## License

MIT
