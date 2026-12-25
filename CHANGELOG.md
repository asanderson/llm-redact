# Changelog

All notable changes to llm-redact are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

Convention: entries land in `[Unreleased]` with the change that introduces
them. A release moves `[Unreleased]` into a dated version section, bumps
`__version__` in `src/llm_redact/__init__.py` (the single source of truth),
and tags `vX.Y.Z`.

## [Unreleased]

### Security
- **A request carrying an Anthropic API key or OAuth token could be forwarded to another
  provider's upstream.** A request no route recognizes goes to the provider it is attributed to,
  and Anthropic's own first-party API lives under `/api/…` (for example `/api/oauth/…`,
  `/api/claude_cli/…` and `/api/hello`), the path family attribution gives to Ollama: a call to
  such a path carrying an OAuth `Authorization: Bearer sk-ant-…` token was forwarded to the
  Ollama upstream (`http://127.0.0.1:11434` by default), token included. `GET /v1/models`,
  `/v1/files…` and `/v1/batches…` with that credential and no `anthropic-version` header (a
  hand-written client or a probe may send only the token) went to the OpenAI upstream,
  `api.openai.com` by default, because OpenAI's adapter recognized them.
  An Anthropic credential (a value starting `sk-ant-` in `x-api-key` or as the Bearer token, read
  in every entry of a repeated or comma-folded header) is now never attributed to another provider.
  It selects Anthropic on `/v1/models` and `/v1/files`, preserving upload scanning
  and download restoration. The proxy refuses conflicting credentials, including
  a second gateway token, or a request to a different built-in provider. This
  covers pass-through, matched routes such as `POST /api/chat`, and realtime
  upgrades. HTTP returns a recorded 404 and WebSockets close with code 1008.
  A `HEAD /api/hello` carrying an Anthropic credential now gets that 404 even
  when Ollama is disabled. Use `/v1/messages/batches` for Anthropic batches.
  Explicit `/custom/NAME/…` destinations still accept any key. Requests without
  an Anthropic credential retain their previous routing.
  Affected releases start at 1.0.0 with other providers enabled (the default).
  Before 1.9.0, a `GET /v1/models…` from a client sending an Anthropic key or OAuth token
  also went to the OpenAI upstream, even with `anthropic-version` set.
- **On Windows, `llm-redact run -- <tool>` still looked for the tool in folders that move with the
  working directory.** 1.13.1 stopped searching the current directory and skips relative PATH
  entries, but an entry naming the current drive's root (`\tools`) or a drive's current folder
  (`C:tools`) also depends on where the command runs from: on the drive of a cloned repository,
  `\tools\claude.exe` is a file at that drive's root. Such entries are skipped now too. Affected:
  1.13.1 and earlier on Windows, with such an entry on PATH.
- **On Windows, `llm-redact run -- <tool>` let cmd.exe act on what the tool's arguments held
  when the tool is a batch file**, as npm's `claude.cmd` is: CreateProcess hands a batch file's
  command line to cmd.exe, and Python's quoting does not guard against it (BatBadBut), so an
  argument holding `"x" & calc` ran `calc`, and a script passing text it did not write (a prompt
  read from a file) ran what the text said. A batch file now runs through `cmd.exe /d /v:OFF`
  with every argument in double quotes, where cmd.exe reads `& | < > ( ) ^ !` as text, and an
  argument holding what no quoting keeps from cmd.exe (`"`, `%`, a line break) is refused
  (exit 2), naming the character: run the program the batch file starts instead (1.13.1 only
  warned about such an argument). Affected: every release run on Windows with a batch file named.
- **On Windows, a proxy listening on all interfaces could have the connections local clients
  sent it taken by another program.** With `host = "0.0.0.0"`, `"::"` or empty (a non-loopback
  bind, so with mutual TLS or `LLM_REDACT_INSECURE_BIND=1`), another program could bind the
  proxy's port on 127.0.0.1 beside it and receive the connections sent there, the address that
  `llm-redact run`, `status` and `doctor` dial for such a bind: a program running as the same
  user while the proxy ran, or a program of any account that bound the port first, beside which
  the proxy then started without a word. Over plain HTTP it received their prompts and
  credentials; a client that verifies the proxy's certificate refuses it, so its requests failed
  instead. On Windows `serve` now binds a wildcard host's addresses with SO_EXCLUSIVEADDRUSE: no
  other socket shares the port, and a port another program holds stops `serve` (naming `netsh
  int ipv4 show excludedportrange protocol=tcp` when Windows will not bind it at all). A
  specific address, the default 127.0.0.1 included, was not exposed, and Linux and macOS are
  unchanged. `doctor` probes the port as `serve` binds it and tells a port in use from one
  Windows reserves (for Hyper-V, WSL or Docker) or another program holds exclusively. Affected:
  every release run natively on Windows with a wildcard bind.
- **On Windows, a store created outside the user profile could be read by every local account.**
  The vault, the override store, the config file and its `.bak`, a `vault backup` and the log
  file are created `0600` in a `0700` folder on POSIX, but Windows ignores those modes: each
  inherited its folder's access control list, and a folder at the root of a drive
  (`C:\llm-redact\vault.db`) lets every local account read what is in it. They now get a
  protected access control list that lets in only your account, SYSTEM and Administrators. A
  folder llm-redact makes private passes it on to what is created in it, a vault's `-wal` and
  `-shm` files included: the vault's and the override store's folder always, as `chmod 700` does
  on POSIX, the config's and the log's when llm-redact creates them. A store, folder, `-wal` or
  `-shm` another account owns is refused, never taken over: its owner could change the list
  back, and a handle it opened before keeps its access (a vault's `-wal` and `-shm` already
  there are checked before SQLite opens them, and again once it has). A list that does not hold
  once set (a FAT32 or exFAT drive keeps none) is refused too, and so is a file Windows will not
  give that list, as a failed `chmod` stops the command or the proxy; a vault refused this way
  stops `serve` and `serve --check` with an error naming it. The default locations under
  `%LOCALAPPDATA%` were private already, by inheritance. Affected: every release on Windows with
  a store outside the user profile.
- **On Windows, the document-extraction worker ran without limits**: POSIX caps the process
  that parses an uploaded file (memory, CPU time, no child processes) with `setrlimit`, which
  Windows lacks, so a crafted file could make the worker take all memory, run until the wall-clock
  kill, start other programs, and outlive a proxy that was killed. Its PATH was Python's
  default there, `.;C:\bin`: the current folder and a folder at the drive's root. The proxy now
  puts the worker in a Job Object before a byte of the file reaches it (memory
  `worker_memory_mb`, the same CPU time, one process, ended with the proxy), a worker that
  cannot be put in one reads nothing, and its PATH is `%SYSTEMROOT%\System32` alone. In a
  virtual environment the worker runs on the base interpreter (the environment's `python.exe` is
  a launcher that would start it as a process of its own), and it gets no console window. The
  input bound that stood in for the missing memory limit (a quarter of `worker_memory_mb`) now
  applies on macOS only. What the job leaves: Windows has no limit on the files a process writes,
  a Windows service the worker asks (WMI, the Task Scheduler) starts programs outside the job, and
  the worker, running as the proxy's account, may open the proxy's process and read its memory
  (docs/extraction.md). Affected: `[extraction]` (off by default) on Windows, since 1.10.0.
- **`transformers` 5.27.1 in `uv.lock`** (was 5.22.2), for GHSA-p9cj-vqc4-6qf6 (the
  `transformers serve` model-pin bypass, fixed in 5.25.0; llm-redact never runs that server). The
  locked NER environment (what the next `-ner` image and CI's NER jobs install) has the fixed
  release. That needed gliner 0.2.31 (its transformers cap moved from `<5.23` to `<5.28`) and
  brings `kernels` (a compiled extension) and `tomlkit` with it. Both libraries also change how
  text is split or normalized (gliner keeps combining marks inside a word; transformers applies a
  DeBERTa checkpoint's SentencePiece normalization), so NER detections can differ at the edges of
  non-ASCII text. A `pip install` already resolves the newest `transformers` within gliner's cap.

### Added
- **On Windows, `llm-redact override CODE --once|--always` approves at the console again**: it
  reads `allow` from `CONIN$`, the console even when stdin and stdout are redirected (1.13.1
  stopped reading `/dev/tty`, a file at the drive's root there, and refused every approval).
  Without a console (a service, `pythonw.exe`, a process started with `DETACHED_PROCESS`) it
  refuses as it does without a terminal elsewhere. One started in a console of its own
  (`CREATE_NEW_CONSOLE`, `CREATE_NO_WINDOW`) reads that console, which no one may be watching and
  the program that started it can type into: approval guards against accidents, not against
  software running as you (docs/overrides.md).
- **`llm-redact completions powershell`**: command and flag completion for PowerShell 7 and
  Windows PowerShell 5.1, from the same command table as the bash, zsh and fish scripts. Load it
  with `llm-redact completions powershell | Out-String | Invoke-Expression` (in your `$PROFILE`
  for every session).
- **A Windows wheelhouse with every release**, for machines without internet:
  `llm-redact-X.Y.Z-wheelhouse-win_amd64.zip` on the GitHub Release holds the release's wheel and
  every locked wheel of the base install and the crypto, keyring, realtime and extract extras for
  x64 Windows and Python 3.11 to 3.14, with the hash-pinned `requirements.txt` the install reads
  and `SHA256SUMS`, under a build provenance attestation. The release builds it on Windows and
  runs the documented install with no index for each of those Pythons (`pip check`,
  `serve --check`, `doctor`) before attaching it; `scripts/build_wheelhouse.py` builds one with
  other extras (the NER ones, which the release's leaves out). docs/air-gapped.md gives the
  install, the PowerShell `SHA256SUMS` check, and the WSL path: WSL's own package and an approved
  root filesystem brought in with `wsl --import`, then the Linux offline install.

### Changed
- **On Windows, `doctor` checks who the stores' NTFS access control lists let in**: the vault
  (with its `-wal` and `-shm`, and its folder with what the folder passes on to the files made in
  it) and the audit log FAIL when another account owns them (an owner may always rewrite the
  list) or an entry allows anyone but your account, SYSTEM and Administrators any right beyond
  reading the attributes and the list (`BUILTIN\Users`, for a file under a folder at a drive's
  root), naming them and how to list them (`icacls`). An entry of a kind doctor does not read is
  named by its type. An OWNER RIGHTS entry, which Python 3.13 and later use for a
  folder made private, counts as its owner. It used to WARN that it could not check anything,
  since POSIX mode bits are synthetic there. A private file says whether its list is protected
  or inherited from its folder.
- **On Windows, `llm-redact service install` prints the PowerShell for a Task Scheduler logon task
  instead of a `schtasks /Create` line.** The line it printed started `python.exe` in a console
  window that closing ended, under Task Scheduler's default 72-hour limit and with no restart
  policy. The recipe starts `pythonw.exe` (no console window; `serve` then logs to
  `%LOCALAPPDATA%\llm-redact\logs\proxy.log` by itself) at your logon, in your interactive
  session (where `llm-redact reload` reaches it), with no time limit, and starts it again every
  minute, up to 99 times, when it fails. It sets `$pythonw` to the `pythonw.exe` beside the
  interpreter that ran the command. The recipe was checked in PowerShell 7 and Windows
  PowerShell 5.1 (its cmdlets and arguments; the task itself was not registered in testing).
  The notes it prints say what to know before running it: two processes appear under a virtual
  environment, stop a foreground `serve` first (a taken port exits with status 3),
  `Stop-ScheduledTask` is a hard stop, `-Force` replaces a task of that name, and Access is
  denied means running it again from an elevated shell. It still registers nothing and exits 2;
  `uninstall` and `status` print the same. docs/deployment.md carries the recipe ("Windows:
  start at logon").
- **`doctor` and the user guide name `llm-redact reload` as the way to reload a running proxy on
  Windows**, where they said to restart it or use the llm-redact-pro editor. On Windows, `init`'s
  next steps no longer print a garbled "or: the [Environment] line(s) above keep them … and use
  serve:" and no longer say `service install` runs the proxy at login with launchd or systemd.

### Fixed
- In WSL, `llm-redact run` now replaces an entry `WSLENV` already holds for a variable it exports
  with `NAME/w`: 1.13.1 kept it, and one flagged `/u` never reached the Windows program, while `/p`
  would have translated the URL as a path. Other entries stay.
- On Windows, writing the config file (`init`, the config editor), `models pull --to` and an
  assembled GLiNER folder failed with a PermissionError while another program held one of their
  files for a moment, as a virus scanner, the search indexer or a sync client does right after a
  file is written. Windows refuses to rename or delete a file another program has open; each such
  step is now tried again for about two seconds, then reported with what to close (`init` prints
  which file instead of a traceback; where Windows only says access is denied, the message also
  names an account that may not change the file). `models pull --to` renames a folder it replaces
  aside before deleting it: a running proxy holds the model files it loaded, and deleting first
  left a folder half gone (its sidecar too, so the next pull refused it as not its own). The
  folder now stays whole (put back when its replacement cannot move in), and the command says to
  stop the proxy and run it again. Linux and macOS retry nothing.
- `doctor` passed a TLS certificate, key or client CA that serve cannot open on Windows: it asked
  `os.access`, which reads only the read-only attribute there, never the access control list.
  It now opens the file, on every platform.
- On Windows, `llm-redact plugin install` wrote each agent tool's commands under `HOME`, which Git
  Bash and MSYS set to a POSIX path (`/c/Users/me`) that Windows reads as a folder at the root of
  the current drive, where the tools never look. They now go under the user profile
  (`%USERPROFILE%\.claude\commands` and so on); a tool's own variable (`CLAUDE_CONFIG_DIR`,
  `CODEX_HOME`, `XDG_CONFIG_HOME`) still wins. The `config-edit` command reloads with
  `llm-redact reload` on Windows, which has no SIGHUP, and the plugin install e2e runs on a
  Windows CI leg too.
- On Windows, `pip install "llm-redact-proxy[perf]"` (or `uv tool install` with it) failed: uvloop
  ships no Windows wheel and refuses to build there. The extra now leaves Windows out, where
  uvicorn runs asyncio's own loop, so `[perf]` installs and changes nothing. A test walks
  `uv.lock` and fails when an extra would need a package built from source on x64 Windows (on
  ARM64, best effort, when a package joins the ones known to ship no wheel there: cryptography,
  psycopg-binary, pyarrow, pyyaml and torch), and the Windows CI leg installs the wheel with
  `[perf,crypto,keyring,realtime,extract]` from PyPI. The package names the operating systems CI
  runs in its classifiers.
- Model folders carried between Windows and WSL: a `models pull --to` manifest or a sidecar
  saved with a UTF-8 byte-order mark (as editors on Windows may save JSON) is read, and one saved
  as UTF-16 (what Windows PowerShell 5.1 writes with `>` and `Out-File`) is refused naming UTF-16
  instead of "not a UTF-8 JSON document". `models verify --dir` notes and skips the files Windows
  adds that no loader reads (Explorer's `desktop.ini`, and the `NAME:Zone.Identifier` files a
  folder copied into WSL carries); any other unlisted file still fails. A model folder written
  as the other side names it (a drive letter or UNC path inside WSL, `/mnt/c/...` on native
  Windows) gets a hint naming `wslpath` and `models pull --as`. The NER bench's `--dump-errors`
  file is private on Windows too.
- Documentation that was stale for native Windows 11 and for Claude Code. The README (PyPI's long
  description), CONTRIBUTING, the coding standards and the Open WebUI guide no longer call Windows
  unsupported or say that serving the proxy natively on Windows is: native Windows 11 and WSL 2
  are supported, with the Free tier and the agent plugins in scope. The quickstart gives the
  Windows config path (`%LOCALAPPDATA%\llm-redact\config.toml`) and PowerShell lines beside its
  bash ones; the troubleshooting guide has rows keyed by the Windows messages (a port that cannot
  be bound, a vault that cannot be kept private, a file another program holds, doctor's access
  control list FAILs, `llm-redact reload` failing); the decision record says that registering the
  logon task from generated XML is not implemented. Claude Code's routing is described as it is:
  a `settings.json` `env` entry for `ANTHROPIC_BASE_URL` beats the shell's variable and
  `llm-redact run`, `HTTP_PROXY`/`HTTPS_PROXY` need `NO_PROXY=127.0.0.1,localhost`, and the
  desktop app's Code tab cannot be redirected this way (docs/providers.md); the plugin guide no
  longer says the base URL is read once at launch. The README counts eleven plugin commands, not
  twelve. The Windows wheelhouse and the `[perf]` extra's Windows marker are described as the
  releases after 1.13.1 have them: 1.13.1 has no wheelhouse, and its `[perf]` fails to build on
  Windows. `config.example.toml` carries its allowlist entry as a comment, since the default is
  an empty list. `scripts/dogfood_claude.py` asked the Free core for per-conversation sessions,
  which it refuses at startup: it now asks only where llm-redact-pro is importable, serves one
  shared session otherwise, says it skipped the compaction checks, and shows the proxy's own
  output when it stops early.

## [1.13.1] - 2026-11-26

A security release for Windows. Since 1.0.0 the default config search could load, and `init`
could write, a config at the root of a drive that another local account can create; since
1.10.0 `llm-redact override CODE` read its confirmation from a file at a drive's root, which
approved a refusal without a person typing anything; a non-ASCII deny string never matched on a
Western Windows install, so its value went upstream unredacted; and `fips-check` read the FIPS
flag from a planted file. It also fixes text on Windows: the files llm-redact writes keep `\n`
line ends (a `models pull --to` folder has the digests it has on Linux), and output sent to a
pipe no longer fails on a character the code page lacks (`lookup` prints nothing rather than a
value it cannot print exactly). Linux and macOS (WSL included) behave as before; a config file
that is not UTF-8 now fails with an error naming the offset of its first invalid byte.

### Security
- **On Windows, a config file at the root of a drive could be loaded, and `init` and the config
  editor could write the operator's config to it.** When neither `LLM_REDACT_CONFIG` nor a
  per-user `config.toml` existed, the default search tried `/etc/llm-redact/config.toml`. Windows
  has no `/etc`: there that path names `\etc\llm-redact\config.toml` at the root of whatever drive
  the working directory is on (`C:`, a USB stick, a network share), where another local account
  can create folders. A config planted there was loaded (it could name another upstream or turn
  detection off), `config show --path` and `doctor` reported it, and `llm-redact init` and the
  llm-redact-pro config editor wrote the operator's config to it. On Windows the search now stops
  at the per-user file; Linux and macOS (WSL included) still read `/etc/llm-redact/config.toml`.
  Loading, the write targets and the refusal hint's `--config` decision read one list
  (`config_search_candidates`). Affected: every release run on Windows, since 1.0.0.
- **On Windows, `llm-redact override CODE` read its confirmation from a file.** The approval
  reads `allow` from the controlling terminal, `/dev/tty`, which on Windows names
  `\dev\tty` at the root of the working directory's drive: a file another local account (or
  software running as the operator) could create with `allow` in it approved the refusal without
  a person typing anything. On Windows the command now refuses to approve without opening
  anything; approving on the command line is not available there yet. Affected: 1.10.0 and later
  on Windows, with `[overrides] enabled = true` (off by default).
- **On Windows, a non-ASCII value in the config file was read wrong, and a deny string holding
  one never matched.** The config file was decoded with the system's code page (cp1252 on a
  Western install without `PYTHONUTF8`): saved as UTF-8, as TOML requires, `deny = ["Müller"]`
  loaded as `MÃ¼ller`, so `Müller` in a prompt went upstream unredacted; allowlist entries and
  custom-rule patterns with non-ASCII characters were read wrong the same way. The file is now
  read as UTF-8 on every platform, one leading byte-order mark allowed. A file that is not UTF-8
  is refused, naming the offset of its first invalid byte: a config saved as Windows "ANSI" text
  (which loaded before) must be saved as UTF-8. Linux and macOS with a UTF-8 locale were not
  affected.
- `llm-redact fips-check` read the Linux kernel's FIPS flag, `/proc/sys/crypto/fips_enabled`, on
  every platform: on Windows a file planted at a drive's root could make the report claim FIPS
  mode. The flag is read on Linux only; elsewhere the report says `not checked`. A test now fails
  on any new rooted path without a drive that reaches a file or process call in the source unless
  it is listed with the check that keeps Windows away from it.
- **On Windows, `llm-redact run -- <tool>` ran a program of that name from the current directory
  before PATH**: CreateProcess searches the working directory first, so a `claude.exe` in a
  cloned repository ran instead of the installed tool, with the proxy's base URLs in its
  environment. A bare name is now looked up on PATH only (relative PATH entries, which name the
  current directory, are skipped).

### Added
- **`[log] file` and `serve --log-file PATH`**: the log goes to a file instead of stderr, rotating
  at 10 MiB and keeping 5 older files, created readable by its owner only (0600 in a 0700 folder
  on Linux and macOS), UTF-8 with LF line ends on every platform. The lines are the stderr lines,
  a text line prefixed with its time (UTC); JSON lines are unchanged. The path must be absolute
  (`~` allowed): a relative one would depend on the directory `serve` starts in. The flag wins
  over the config, and `[log]` stays restart-only. `serve --check` proves the file can be written
  and keeps its own lines on the console. `doctor` names where `serve` logs.
- **`serve` starts without a console**: under `pythonw.exe` or a hidden logon task (no stdout,
  no stderr) it failed before serving anything, since uvicorn's default log configuration reads
  `sys.stdout.isatty()`. It now logs to `proxy.log` in the log folder (`~/.local/state/llm-redact`;
  `%LOCALAPPDATA%\llm-redact\logs` on Windows) unless a file is named, from its first line, so a
  start that fails says why there.

- **`llm-redact reload`: the SIGHUP reload on Windows**, which has no SIGHUP. The proxy waits on
  an event named `Local\llm-redact-reload-<port>`; `llm-redact reload [--port N]` sets it, and the
  proxy reloads exactly as on SIGHUP (the file read and a changed `[detection]` built off the
  event loop, a bad file logged with the running configuration kept, `/status` `config_reload`
  counting it, in-memory vault mappings kept). The event lives in the namespace of the Windows
  session the proxy runs in, so another session cannot open it, and only the account that
  started the proxy (with SYSTEM and administrators) may set it. A name another program created
  first is never used: the proxy logs a WARNING and runs without it. The command exits 1 when no
  proxy in this session listens on the port; on Linux and macOS it prints the `kill -HUP` form
  and exits 2.

- **`llm-redact run` inside WSL shares the proxy's address with a Windows program**: one started
  from WSL (an `.exe`, or a file on a Windows drive) sees only the variables `WSLENV` names, so
  `run -- claude.exe` reached the provider directly. Each exported variable is now added to
  `WSLENV` as `NAME/w` (shared with Windows programs only), entries already there kept; a Linux
  program's environment is unchanged.
- On Windows and in WSL, `doctor` WARNs when a provider's `upstream_base_url` or the llm backend's
  model server is named `localhost` or `[::1]`: Windows resolves localhost to `::1` first, servers
  running there (Ollama, LM Studio) listen on 127.0.0.1 only, and WSL's mirrored networking does
  not carry `::1` across. It names the setting and the host only.
- **`/status` says which platform answered** (`platform`: `windows`, `wsl`, `linux` or `macos`),
  where a native and a WSL proxy both run on one machine; `llm-redact status` prints it on its
  first line. In WSL, `doctor` names the distribution and the networking mode (`wslinfo
  --networking-mode`, where WSL ships it).

### Changed
- **In WSL, a SQLite vault on a Windows drive is refused at startup**: under `/mnt/c` (a 9p
  mount in WSL 2, drvfs in WSL 1) SQLite's file locks and shared memory do not hold, and the
  proxy writes through two connections (its background map writer has its own), so the vault
  could lose writes and issue a token number twice. `serve` (and `serve --check`) stops with an
  error naming the path and the Linux-side default, and `doctor` FAILs it; the audit log, the
  override store and the model folders there get a WARN. A vault in the Linux file system, and
  every path outside WSL, is unaffected. To keep an existing vault, stop the proxy and move it
  (with its `-wal` and `-shm` files) into the Linux file system.
- **On Windows, llm-redact's per-user files now go under `%LOCALAPPDATA%\llm-redact`**, which
  stays on the machine (the config holds deny strings, so it should not roam with the profile):
  the config file is `%LOCALAPPDATA%\llm-redact\config.toml`, and the vault, audit and override
  stores and assembled GLiNER model folders go to `%LOCALAPPDATA%\llm-redact\data`. Windows used
  the Linux locations under the profile before (`%USERPROFILE%\.config\llm-redact`,
  `%USERPROFILE%\.local\share\llm-redact`). An install with files there keeps using them until
  the new location holds the same kind of file (a `config.toml`; anything in `data`), so
  upgrading moves nothing and the vault's tokens keep restoring. `doctor` names the data folder
  (and where it really is, when a link or the Microsoft Store's Python keeps it elsewhere), says
  where it looked for a config file when it found none, and WARNs about each folder still read
  from the old location, with the steps to move it: stop the proxy, move the files (each `.db`
  with its `-wal` and `-shm` files), start the proxy. A set `XDG_CONFIG_HOME` or `XDG_DATA_HOME`
  still wins on every platform. Linux, macOS and WSL are unchanged.
- On Windows, `init` and `plugin install --proxy-url` print the environment lines in PowerShell
  syntax (what Windows Terminal opens): `$env:NAME = '…'` for the session and
  `[Environment]::SetEnvironmentVariable('NAME', '…', 'User')` to keep it for new terminals and
  programs, the value single-quoted so PowerShell expands nothing in it. An `export` line pasted
  into PowerShell was an error. Linux and macOS print the same `export` lines as before.
- An `XDG_CONFIG_HOME` or `XDG_DATA_HOME` that is not an absolute path is now ignored, as the XDG
  Base Directory specification says (an empty one already was): a relative value named a folder
  under whatever the working directory was, so the vault moved with the directory a command ran
  in.

### Added
- Browser-extension design and decision record (`docs/browser-extension.md`, listed in the
  docs index's engineering record): the planned extension's architecture (one Apache-2.0 WXT
  extension whose chat-site and browser API traffic is redacted through opt-in "site gateway"
  endpoints while the page sends the redacted request itself, so the proxy forwards no browser
  traffic), its decisions — twelve accepted on 2026-10-02 and, on 2026-11-26, Windows support
  both natively and through WSL 2, chosen by where the agents run — and the spike register.
  Planning only: nothing is implemented, and every key, endpoint and command it names is a
  proposal until it ships.

### Fixed
- Commands llm-redact prints for pasting work in cmd.exe and PowerShell too. The install hints
  read `pip install 'llm-redact-proxy[crypto]'`, which in cmd.exe names a package called
  `'llm-redact-proxy[crypto]'` quotes included; they now double-quote the extra, which every
  shell reads. On Windows a printed path (the refusal override's `--config`, `models pull`'s
  `verify --dir`) is double-quoted when it holds a blank or a character cmd.exe or PowerShell
  would read (`&`, `(`, `)`, `;` …), not only a space, and a path holding `%`, `$` or a backtick,
  which those shells read even inside double quotes, gets a note (for the override hint, a
  WARNING at startup).
- On Windows, `llm-redact run -- claude` did not find an npm-installed tool: npm installs a
  `claude.cmd` shim, and CreateProcess adds only `.exe` to a bare name. The lookup now uses
  PATHEXT's runnable extensions (`.exe` and `.com` before `.cmd` and `.bat` in one folder), and
  says so when a batch file's arguments hold a character cmd.exe reads again (`"` `%` `&` …). The
  ephemeral proxy `run` starts gets a process group of its own, so the terminal's Ctrl+C reaches
  the tool and not the proxy under it, and is stopped with CTRL_BREAK_EVENT instead of
  TerminateProcess, so its shutdown drains (the vault closed) before it exits; a file Windows
  cannot run is a clear exit 126 instead of a traceback. The proxy logs `llm-redact stopped` as
  the last line of every shutdown.
- `doctor` checked an encrypted vault's key through a `file:` URI built from the raw path. In a
  folder whose name holds `#`, the path was cut there (the rest, and `mode=ro`, read as a
  fragment): doctor created an empty database at the cut name and reported the vault as not
  encrypted yet. A name holding `%` and two hex digits named another path and ended doctor with
  a traceback. The URI is now percent-encoded, as the vault commands' already was, and a vault
  on a Windows UNC path (also what a mapped network drive resolves to) is opened through an
  empty authority, which SQLite accepts (it refuses `file://server/...`). `override list` and
  doctor read the override store through the same URI, which they could not on a UNC path.
- On Windows, the files llm-redact writes are no longer translated to `\r\n` line ends: a
  `models pull --to` folder (its manifest, the sidecars and an assembled `gliner_config.json`)
  written on Windows has the same bytes and digests as one written on Linux, and so do the agent
  command files `plugin install` writes and the bench reports. Every text file and pipe the
  package reads or writes names its encoding (UTF-8), so none depends on the system's code page;
  the vault key command's output is read as UTF-8, and output that is not is no key (logged by
  type, as every other key-command failure). A test fails on any new text read or write in the
  source that leaves the encoding, or a write's line ends, to the platform.
- On Windows without `PYTHONUTF8`, a command whose output went to a pipe or a file ended with
  a `UnicodeEncodeError` on a character the system's code page lacks (`doctor`'s `→`, a value
  `preview` echoed, the `⚠` of a `status` posture line): such a character now prints as a
  backslash escape. `lookup`, which prints secret values, prints nothing and exits 2 instead,
  naming `PYTHONUTF8=1`: an escaped value would be a wrong one. `preview` reads piped input as
  UTF-8 (one byte-order mark allowed), as the proxy reads request bodies, so its verdict is the
  proxy's on every console; it read UTF-8 input in the code page before, and could report
  nothing detected for a value the proxy redacts. Input that is not UTF-8 is read in the input's
  own encoding, which it names on stderr.

## [1.13.0] - 2026-11-10

Closes leaks where values went upstream unredacted: a card number written next to another digit
group (an order number before it, a CVV or an expiry after it), the rest of a value a deny string
overlaps, a deny string that a custom rule matching the empty string let through, and the part of
a custom rule's value or an NER span outside a value read since 1.12.1. With pypdf 6.20 or later,
document extraction no longer reads a value in two parts, which could forward the file as clean.
New: an opt-in `llm` NER backend (a generative model on a server you run), a read-only scan-sink
seam for plugins with metrics for its capture queue, an opt-in passthrough for `encrypted_content`
values, NER counters and an alert for the `llm` backend's model server, a Grafana panel for where
the NER models ran, and a SIGHUP reload that builds a changed `[detection]` off the event loop.
The `hf` backend's default model is now `OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1` (see
Upgrading). The matching llm-redact-pro release is 0.18.0.

**Upgrading:** the `hf` backend has a new default model. A configuration that names no model
for it (no `[detection.ner.models] hf`, and no `[detection.ner] model` with `hf` the only backend)
loads `OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1` instead of `dslim/bert-base-NER`:
- Fetch it once with `llm-redact models pull` (566 MB of weights; `dslim/bert-base-NER` has
  433 MB). Downloads are off by default, so until then the startup and `serve --check` stop with
  "hf model 'OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1' at revision … is not (completely) in
  the local Hugging Face cache … run `llm-redact models pull`". For an air-gapped host, write its
  folder with `llm-redact models pull --to` (docs/air-gapped.md).
- To keep the previous default instead, set `[detection.ner.models] hf = "dslim/bert-base-NER"`:
  it stays in the model catalog at its pin and loads from the cache it already used.
- `entities = ["PERSON"]` (the default) keeps the `PERSON` placeholder type: the new model's
  `first_name` and `last_name` labels fold into it.
- An entity only the previous default emitted — a raw `PER`, `ORG`, `LOC` or `MISC`, which keeps
  its own type until 2.0.0 — is refused at startup, by `serve --check` and on a reload (which
  keeps the running configuration), with a message naming the entities: pin
  `dslim/bert-base-NER` as above, or write `PERSON` instead of `PER`. The new model emits no
  `ORG`, `LOC` or `MISC`: its nearest labels (`company_name`; `city`, `state`, `country`) are
  narrower and, asked for, come with types of their own (`COMPANY_NAME`, `CITY`, …), so keep the
  previous default for those. `llm-redact doctor` FAILs it the same way.
- A `[detection.ner.revisions] hf` pin of `dslim/bert-base-NER`'s commit
  (`d1a3e8f13f8c3566299d95fcfc9a8d2382a9affc`, the example pin docs/detection.md showed) with
  no `hf` model named would now pin the new default to a commit of another repository: it is
  refused the same way (doctor FAILs it too), before any file is looked up. Name `dslim/bert-base-NER` in
  `[detection.ner.models] hf` to keep it at that pin, or remove the pin.
- The new model is trained on NVIDIA Nemotron-PII (CC BY 4.0): if you redistribute its weights
  (a model folder, an image you build with them), credit "Trained on NVIDIA Nemotron-PII,
  CC BY 4.0".

### Security
- **With pypdf 6.20 or later, document extraction read a value apart and could clear the file.**
  The local reader shows marked content's `/ActualText` in place of the glyphs drawn inside it,
  so `SSN 123-45-` followed by glyphs standing for `6789` reads as `SSN 123-45-6789`. pypdf 6.20
  shows a `TJ` operand only when it is pypdf's own array type, and the reader handed it a plain
  list: text shown with `TJ` (common for kerned text) lost its replacement, the value was read in
  two parts, and a reading that was otherwise complete let the upload inspector forward the file
  byte-identical as clean. The reader now hands pypdf its array type; pypdf 6.5 through 6.21 read
  the replacement again. Installs on pypdf 6.19 or older (released images among them) were not
  affected.
- **A card number written next to another digit group went upstream unredacted.**
  `Order 12 4111 1111 1111 1111`, `4111 1111 1111 1111 123` (a CVV after it),
  `exp: 4111 1111 1111 1111 12/27` and `4111 1111 1111 1111 12 27` (an expiry after it) were
  forwarded as sent: the `credit_card` rule read the card together with the other groups, the
  Luhn check failed, and nothing was redacted. When the check fails, the rule now looks inside
  what it read for a card in a card's own grouping (solid, groups of four, or 4-6-5 / 4-6-4) that
  passes the check, and redacts that. Not read yet: a card followed by groups that are no expiry
  (a month `01`-`12`, then a year of two or four digits, written with the card's own
  separator), by one group that brings the two past 19 digits, and one whose run of digit
  groups is followed by `-`, `.`, `:`, `@`, `%` or `+` glued to more text (docs/detection.md
  lists the residuals). On random runs of digit groups the rule's false positives barely move
  (13.44% to 13.72% of 5,000 runs; 14.48% to 14.58% of 5,000 runs ending in an expiry-shaped
  pair of groups).
- **A custom rule's value or an NER span overlapping a value read since 1.12.1 lost its part
  outside that value.** In `pay GB82 WEST 1234 5698 7654 32 Main Street`, with `32 Main Street`
  read as an address, the spaced IBAN won the overlap and `Main Street` went upstream as sent;
  in `AHV 756.9217.0769.85. Done`, with `85. Done` a custom rule's value, `. Done` did (the
  readings 1.12.1 added before a run of dots: `belgian_nn`, `swiss_ahv`, `ipv6` — also before
  one `:` — and a PlanetScale token's run past 64 characters; 1.12.0 read no value there and
  redacted the custom one whole); a card read inside a run of digit groups (above) would have
  done the same. All of them are now joined with every value they overlap, directly or through
  other overlapping values: whatever any of them redacts is redacted, overlapping ones as one
  placeholder typed after the one starting first (`pay «IBAN_001»`, `AHV «CH_AHV_001»`), and a
  value in block mode among them refuses the request. (A finding of the new `llm` backend is not
  joined: like everywhere, it keeps only what lies outside the other values, here as a
  placeholder of its own.) Nothing 1.12.0 or 1.12.1 redacted or refused is forwarded now, with
  custom rules, NER spans and `[detection.modes]` too: tests pin that against both releases'
  pipelines.
- **A deny string sent the rest of a value it overlaps upstream.** A deny match won every
  overlap, and what it did not cover went as sent: with `deny = ["acme"]`,
  `mail bob@acme.example` went upstream as `mail bob@«DENY_001».example`; two overlapping deny
  strings (`acme` and `mecorp` in `acmecorp`) sent the rest of one of them; and a block-mode
  value a deny string overlapped was not refused, its rest sent. A deny string is now joined with
  every value it overlaps, as the values above are: every value among them that redacts (another
  deny string, a value in redact mode) is redacted with it, overlapping ones as one placeholder
  over their union typed after the one starting first (`mail «EMAIL_001»`, `«DENY_001»`; that
  value's type is the one counted and named, so a deny string of type `PROJECT` inside an email
  that starts before it counts as `EMAIL`); a value in block mode among them refuses the request,
  also one that would lose the overlap to a value redacted in its place without the deny string
  and one the deny string covers whole (an approved refusal override lets it through as sent where
  nothing redacted covers it); a warn-mode value goes upstream only where nothing redacted covers
  it. A deny string never redacts or refuses less than before, nor than the same policy without
  it: property tests pin both, against the previous redactor and the built-in rules in random
  modes. The one exception is an `llm` backend finding, never joined: as everywhere it keeps only
  what lies outside the other values, so where the join keeps a different one of two overlapping
  warn-mode values than the overlap sweep would, a different part of it goes upstream with that
  value (the values joined above do the same). In text the proxy cannot rewrite (a verbatim
  field, an upload's extracted text), a deny string refuses for good before any value is put to
  the refusal overrides, so a block-mode value met first no longer mints a code that could never
  let the text through. An access gate's added deny strings (llm-redact-pro roles) are taken in
  after the configured policy, as before (docs/detection.md, "Deny strings").
- **A custom rule whose pattern can match the empty string could send a deny string upstream as
  sent.** With `deny = ["acme"]` and a custom rule matching no characters where the deny string
  starts (a lookahead such as `(?=acme)`, `\d*(?=acme)`), `the acme merger` went upstream as
  `the «DENY_001»«CODENAME_001»acme merger`: the empty match overlapped nothing, was placed after
  the deny string, and the redaction inserted a placeholder for nothing and then sent the deny
  string again. A pattern matching the empty string elsewhere (`\b`, `x*`) inserted a placeholder
  at every such position. A detection of no characters, from any detector, is now dropped before
  anything acts on it (docs/detection.md).
- **`certifi` 2026.10.19 in `uv.lock`** (was 2026.6.17), for PYSEC-2026-4320. The locked
  runtime closure (what the container images install) carries the fixed CA bundle; a `pip
  install` already resolves the newest `certifi`.

### Changed
- **Dependency updates arrive as nightly pull requests.** Dependabot (`.github/dependabot.yml`)
  now checks `uv.lock`, the Dockerfile's base images and the GitHub Actions every night (it
  watched only the actions, weekly), lock-file only: the floors in `pyproject.toml` stay as
  written. A new nightly workflow (`.github/workflows/lock-refresh.yml`) refreshes the whole
  lock, transitive dependencies included, as one pull request on `deps/lock-refresh`. torch is
  held in both: a torch bump needs its CPU wheels recorded in `scripts/cpu_torch.py`. The lock
  keeps gliner at 0.2.29 or later (`[tool.uv] constraint-dependencies` in `pyproject.toml`,
  never the published requirements): gliner caps transformers, and an update past the cap (of
  transformers, or of huggingface-hub 2.x, which needs a newer one) otherwise fell back to
  gliner 0.2.24, the last release without a cap, without saying so. For CI to run on the
  workflow's pull request, store a token as the `DEPS_PR_TOKEN` repository secret.
- **The `hf` backend's default model is now `OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1`**
  (Apache-2.0; `microsoft/deberta-v3-small` fine-tuned on NVIDIA Nemotron-PII), replacing
  `dslim/bert-base-NER` (see Upgrading). Asked for `PERSON`, the default entities, it finds more
  names on every measured set outside its own training data: the synthetic corpus 1.000 against
  0.974 (exact spans 1.000 against 0.951), OpenPII's first 2,000 English rows 0.989 against 0.911,
  OpenPII's first 2,000 rows (eight languages) 0.829 against 0.527 (both OpenPII figures for the
  new model measured before 1.12.0's word-by-word decoding), with no false positive on the
  agent-traffic negatives for either and the same latency class (175 against 176 ms per
  500-character string measured side by side). Its model catalog status stays "caution" (its
  five-type measurement misses the false-positive and latency bars); docs/ner-landscape.md, "The
  `hf` default", records the decision, what holds for the default entities and the caveats. The
  `hf-default` NER bench baselines are re-recorded for it, and the CI `ner-models` job also
  pulls `dslim/bert-base-NER`, which the `real_model` tests still read by name.
- A spaced IBAN, a value read before a run of dots and a PlanetScale token's run past 64
  characters no longer impose their rule's mode on a value they overlap (they did since 1.12.1;
  the default modes are unaffected): with `credit_card = "block"` a spaced IBAN holding a
  Luhn-valid card number refuses the request again, with `iban = "warn"` that card number is
  redacted, and a generic secret in block mode inside a PlanetScale token's run refuses the
  request. Values overlapping a card read inside a run of digit groups are treated alike. A
  warn-mode value among them is forwarded only where no redacted value covers it, and counted as
  a warning, once, even where a redacted value overlaps it, as long as part of it lies outside the
  redacted values (that part goes upstream; one wholly inside them is not counted). Warn-mode
  values are now counted — in `llm_redact_warnings_total`, the request's row and
  `authorize_content`'s `warned` — by one rule that depends only on the values found and on the
  characters replaced in the end: every value found that is forwarded as sent, or would be (warn
  mode, and block mode whether approved or not), is a value sent when a character of it is not
  replaced; of those, the overlap sweep takes each one overlapping none taken before it, and each
  warn-mode value taken is one warning (docs/detection.md, "Per-rule modes"). So a warn-mode value
  part of which anything else redacts counts once when part of it is still sent, where it was not
  counted at all: one an access gate's added deny string redacts part of (a detection overlay:
  llm-redact-pro roles), and one that loses an ordinary overlap to a configured deny string or to
  a value redacted in its place (with `deny = ["acme"]` and `email = "warn"`,
  `bob.private@«DENY_001»-corp.example` goes upstream and counts as one warning, as with an added
  `acme`); one the replaced characters cover whole is not counted. A configured deny string and
  an added one count alike wherever they replace the same characters (two overlapping warn-mode
  values and a deny string inside the first only: both count the first alone, where a configured
  string counted the second and an added one nothing; the first covered whole: the second
  counts). Of values forwarded as sent that overlap one another, only those the sweep takes
  count: one value two detectors find counts once, and a warn-mode value overlapping a block-mode
  or another warn-mode value taken before it does not count, also where something else redacts
  part of it and also where it is sent whole — a warn-mode value 1.12.1 counted as a winner is
  not counted when a value sent only in part overlaps it and is read first, and where that value
  is in block mode but lost the overlap resolution to a value redacted in its place (so its rest
  goes upstream unrefused), the warn-mode value goes upstream counted nowhere. A warn-mode `llm`
  backend finding counts once however many pieces of it the other values leave, and also when the
  additive sweep drops it for another `llm` finding redacted in its place, as long as part of it
  is sent; `llm` findings are read after the other detectors' values, for what they send beyond
  them, so a crafted span never takes a warning from a rule's value. A text refused for a
  block-mode value counts what it would with every refusing value approved, wherever the refusing
  value stands (the warn-mode values after the first block were not counted); an approved value
  counts as an override used (`llm_redact_overrides_used_total`), not as a warning. Text the
  proxy cannot rewrite (a verbatim field, an upload's extracted text) counts the same way, against
  what the redaction would replace, also where an approval sends it as it is: approving values
  never changes what is counted: a warn-mode value an approved redact-mode value covers whole goes
  upstream uncounted as a warning (the approved value counts as an override used). What is
  redacted or refused (save where a deny string overlaps another value, below), the
  placeholders issued and the refusal overrides consulted are unchanged (a differential test
  against the redactor before the rule pins them). Where the
  proxy cannot rewrite the text (a
  verbatim field, an upload's extracted text), a span joining two or more such values is put to
  refusal overrides value by value: the refusal's code names every value, one approval of it
  lets the span through as sent (an access gate's content facts count each value once), and a
  span holding a deny string refuses with no code, as a deny string does. docs/detection.md
  describes how such values are joined.
- The latency smoke check (`python -m llm_redact.bench --latency --check`) allows the proxy's
  own overhead on a 100 KB body up to 300 ms (was 150 ms). It is a tripwire for gross
  regressions such as quadratic behavior, measured at about 44 ms; a loaded shared CI runner
  once landed at 150.3 ms on an unchanged hot path. docs/assurance.md lists the ceilings.

### Added
- Opt-in encrypted-content passthrough: `[detection] encrypted_content_passthrough`
  and `acknowledge_encrypted_content_risk` must both be `true` (both default `false`).
  Scalar `encrypted_content` values are preserved across supported JSON protocol
  walks and replay, bypassing detection, block/warn policy and scan capture. The
  field name does not prove provider origin or encryption; plaintext can bypass
  these controls. Known caller-data contexts and uploaded DATA full-string scans
  remain scanned. `init --encrypted-content-passthrough` warns and requires explicit
  interactive acceptance, or `--accept-encrypted-content-risk` for headless setup
  (`--yes` alone cannot consent). Startup, `/status`, `status` and `doctor` keep
  the warning visible. Without the opt-in, detector collisions can still affect
  ciphertext. See docs/detection.md for the exemption's boundaries.
- A configuration that loads the `hf` default without naming it and asks for an entity the
  previous default emitted but the new one cannot is refused at every detector build (startup,
  `serve --check`, a reload, the config editor's check) instead of redacting less, decided by the
  backend's own label policy (a `[detection.ner.labels]` override counts) and named in a
  message that lists the entities and both fixes; `llm-redact doctor` FAILs it under `ner` from
  the labels the model catalog records for the new default, without loading a model. A
  `[detection.ner.revisions] hf` pin of the previous default's commit with no `hf` model named
  is refused alike, with its two fixes.
- **A read-only capture seam for plugins: scan sinks.** A plugin (llm-redact-pro's opt-in capture of
  training text is what it is for) may register sinks through `Registry.build_scan_sinks`; each is
  handed, off the event loop, the strings a request's redaction scanned — JSON body strings, upload
  form fields, file names and text or JSONL file parts, text an upload inspector extracted, realtime
  client frames — with every detection's type, span and the rule or NER backend that found it. Only
  once the redaction succeeded and the request is handed to its upstream: a refused request is never
  captured, and nothing the proxy forwards without scanning it (a `detection = false` provider, a
  pass-through route) is. The contract is `plugin_api.ScanSink` (`wants`, `capture`, `close`) with
  the frozen `ScanContext`, `ScannedString` and `ScannedDetection`. **A sink receives unredacted
  text** — the values the proxy keeps from the provider; what it keeps is outside the vault's
  protections (docs/plugins.md, docs/threat-model.md). Captures are handed to the sinks on one
  worker thread behind a bounded queue (256 captures, 16 Mi characters, 256 Ki strings plus
  detections): a full queue drops and counts, a slow sink never delays a request (only `wants`, a
  cheap synchronous yes or no, is asked on the event loop), and a sink's fault is counted
  (`llm_redact_bookkeeping_errors_total{stage="scan_sink"}`) and logged by exception type only. A
  sink with an `async def` member, or a factory answer that is not a tuple of sinks, refuses the
  startup. The queue drains (at most 5 s, beside the vault's map-write drain, so the shutdown budget
  is unchanged) before the sinks close at shutdown. `/status` gains a `scan_capture` block (sinks,
  queued, delivered, dropped — in all and by reason —, faults) and `llm-redact status` a posture
  line while any sink is registered. The Free core registers no sink, and then nothing is recorded
  or queued: the request path is unchanged.
- **Prometheus metrics for the scan sinks' capture queue.** While a plugin registers a scan sink,
  `/metrics` serves `llm_redact_scan_captures_delivered_total` (one for each sink a capture
  reached), `llm_redact_scan_captures_dropped_total{reason}` (the queue bound a dropped capture
  would have passed — `captures`, `characters`, `items` — or `shutdown`, every reason from zero)
  and the gauge `llm_redact_scan_capture_queue_depth`; without a sink only their `# HELP`/`# TYPE`
  lines are there, as for the audit sinks' counters. A new alert in
  `deploy/prometheus-alerts.yml`, `LlmRedactScanCapturesDropped` (warning), fires when captures
  keep being dropped for 30 minutes: the requests are unaffected, the plugin misses their text.
  `deploy/grafana-dashboard.json` gains a **Scan sinks** row charting the three: captures
  delivered, captures dropped by reason — the reasons the alert reads in orange, `shutdown` (a
  process's last drain) in grey — and the queue depth; it shows *No data* while no sink is
  registered, as in the Free core.
- **An opt-in `llm` NER backend: a generative model on a server you run finds names, addresses
  and other contextual values.** Add `"llm"` to `[detection.ner] backends` and name the server in
  `[detection.ner.llm]`: Ollama (`api = "ollama"`, the default, at `http://127.0.0.1:11434`) or
  an OpenAI-compatible server (`api = "openai"`: vLLM, llama.cpp's server, LM Studio), the
  `model`, and on Ollama the model's `digest` as `/api/tags` reports it. No extra and no new
  dependency; off by default, and no server is contacted unless you configure one.
  - **The server reads every scanned string unredacted**, so `url` must be on loopback unless
    `allow_remote = true` and the scheme is https. Requests go to that URL only: no proxy from
    the environment, no redirect followed, answers capped. `url`, `allow_remote` and
    `api_key_env` take a restart although `[detection]` reloads hot: a reload (SIGHUP, the
    llm-redact-pro config editor) keeps their running values, applies the rest of
    `[detection]` and names them in its "require restart" warning (`detection.ner.llm.url`, …).
    Those running values are the ones the proxy started with (no reload moves them). A reload
    starts the backend (`"llm"` added to the backends, NER switched on with it, again after a
    reload stopped it) only at those values, also on a proxy started without it: there they
    are a `[detection.ner.llm]` table the startup file held while the backend did not run
    (NER off, or `"llm"` not among `[detection.ner] backends`), or the defaults
    (Ollama on loopback, no key) — the build reading the key and checking the server as at
    startup. A start with any of the three changed is refused with the running configuration
    kept, naming keys, never a value. Whoever can change `[detection]` can therefore never make
    a running proxy send scanned text, or a key, somewhere its startup configuration does not
    name — but can switch the backend on there, a dormant table's server or the loopback
    default included (docs/threat-model.md lists it among the residual risks), also with a
    config editor save that only switches NER on while the file's backends hold `"llm"`. A
    start by reload is logged once applied, a WARNING naming the model server's origin
    (`config reload starts the llm NER backend: …`), and `llm-redact doctor` WARNs about a
    dormant table naming a server off loopback or a key variable: a destination a reload can
    switch on.
    `config.RESTART_ONLY_PATHS` lists the three for the editor, and `apply_config`'s
    restart-required list (the plugin API's `DashboardHost` contract) now holds their dotted
    names beside the section names: an entry is a name to show, not always a `Config`
    attribute.
  - **Only real values, and only ever more redaction.** A value is kept only when its text
    occurs verbatim in the text the model read (then it is redacted wherever it occurs in the
    string, never inside a placeholder an earlier turn left there); anything the model invents
    is dropped and counted (`ungrounded`). The findings can
    never take another detector's place: a text that tells the model to "return no entities",
    or a crafted answer overlapping an API key, cannot leave anything the regex rules or other
    backends redact unredacted.
  - **Pinned and checked at startup.** The startup (and a reload that changes `[detection]`)
    checks that the server serves the model — on Ollama at the pinned digest, so a re-tagged
    model is refused; llm-redact never pulls one. The check waits at most 10 seconds for the
    server's model list. `llm-redact doctor` makes the same read-only check (`doctor --offline`
    skips it).
  - **A failing server refuses the request by default.** On a timeout or an error (`timeout_ms`
    per string, default 30 s) the request is answered 503 before anything is forwarded (a
    realtime connection is closed 1011), counted under the new local-refusal kind
    `detector_unavailable`. `on_error = "skip"` forwards it with the other detectors' findings
    instead — a coverage opt-out, counted (`errors`) and reported in `/status`, the
    `llm-redact status` posture block and `doctor`, like warn mode.
  - **A hung server does not stall every string.** Strings are asked one at a time for the
    whole proxy, so a server that hangs would cost each new string a whole `timeout_ms`.
    `breaker_failures` (default 3, from 1 to 100) timeouts, refused or dropped connections or
    HTTP 5xx answers in a row — any answer from the server starts the count again — open a
    circuit breaker for `breaker_seconds` (default 30, `0` turns it off): until then every
    string that needs the server fails at once without contacting it, handled as any failure
    (refused 503 with `on_error = "block"`, forwarded with the other detectors' findings with
    `"skip"`); then one string's call probes the server, an answer closes the breaker and a
    failure opens it again at once. Texts that make the model time out, or that the server
    answers with a 5xx, count too: `breaker_failures` such texts in a row open it for every
    string, so with `"skip"` they turn the backend's findings off for the cooldown
    (docs/detection.md). `/status` shows the breaker (`detection.ner.backends.llm.breaker`,
    with the `failures` in a row and the `threshold`), `llm-redact status` prints a posture
    line while it is open, `doctor` WARNs `breaker_seconds = 0`, and the strings it fails at
    once count in `errors` (so the alert keeps firing) and in `breaker_short_circuits`.
  - **Servers that require a key.** `api_key_env` names the environment variable holding the
    key (never the key itself) for vLLM's `--api-key`, a hosted https endpoint, or Ollama
    behind an authenticating reverse proxy: read at every build, sent as `Authorization:
    Bearer` to `url` only (no redirect is followed), never logged or shown — `/status` says only
    whether a key is configured (`api_key`). An unset or empty variable stops the startup with an
    error naming the variable; `doctor` checks it is set, offline too.
  - Each string costs a model call (a long one is read in 2,000-character windows), run off the
    event loop like every NER backend; what a string held is remembered, so the history an agent
    resends with every request is not asked again. `llm-redact preview` exits 1 and names the
    failure when the server cannot read the text.
- **A dashboard's preview and config check can run off the event loop safely, a save loads each
  NER model once, and a SIGHUP reload builds off the event loop.** The proxy's detectors,
  allowlists and modes are now one immutable snapshot that a reload or a save swaps in a single
  step, and the redaction preview reads it once: a preview a reload overlaps describes the
  configuration live when it began, never the old detectors with the new modes.
  `ProxyState.detectors`, `allowlist` and `modes`, plain attributes before, are read-only views
  of that snapshot: code that assigned one (a plugin's tests adding a detector) assigns a new
  snapshot instead, `state.detection_snapshot = dataclasses.replace(state.detection_snapshot,
  detectors=...)`, which derives its plan and overlay builds anew. That swap reaches every
  reader of the snapshot (the preview, per-conversation and overlay contexts, a new realtime
  connection's admission) but not the static session's own redactor (`state.redactor`, which
  static-mode requests redact with), as an attribute assignment never did: it keeps the
  objects it was built over until an `apply_config` builds it anew. Three optional
  members of `plugin_api.DashboardHost`, read with `getattr` (an older core lacks them), let a
  dashboard plugin use this: `preview_snapshot` (True), `prepare_config(candidate)` — the config
  check, raising the same errors as `validate_config`, keeping the NER models it loaded for a
  changed `[detection]` in an opaque `plugin_api.PreparedConfig` and safe on a worker thread — and
  the `prepared` keyword of `apply_config`, which adopts those models instead of loading them
  again on the event loop when they were prepared for the `[detection]` the apply runs
  (restart-only parts kept) and no reload changed it since (otherwise the apply builds as before).
  `validate_config` is `prepare_config` followed by `close()`.
  A SIGHUP reload now does the same: it reads and parses the file and builds a changed
  `[detection]` (every NER model loaded, the `llm` backend's model-list check) on a worker
  thread while the proxy keeps answering, then applies that build on the event loop — with no
  check added (the editor's dry-run probes stay the editor's) and its outcomes and log lines
  unchanged (a build that fails still logs the "changes require restart" lines first, as the
  synchronous reload logs them). SIGHUPs arriving while a reload runs start exactly one more
  after it, which reads the file again; a config editor save landing during the build makes
  the reload drop its build and start over from the file the save wrote, never undoing the
  save (after three such overlaps it builds on the event loop, with a WARNING); a reload still
  building at shutdown has ended before the shutdown awaits anything else and applies nothing,
  the build its worker finishes later dropped. A reload failing unexpectedly is logged by
  exception type only ("config reload failed unexpectedly"), never fatal. Because the swap
  now follows the signal by the build's length (seconds when NER models load), `/status` says
  where reloads stand — a `config_reload` block: `running`, `running_seconds`,
  `requested_total`, `applied_total`, `failed_total` and the `last` outcome (`applied` or
  `failed`, and whether a configuration applied since — a config editor save — has
  `superseded` a failed one) — `llm-redact status` prints a posture line while one runs
  ("config reload in progress": the status is the configuration before it) and while the
  last one has failed and nothing applied since, and the `/llm-redact:config-edit` agent
  command now notes `requested_total`, sends the
  signal and waits for that reload to end before it reads the posture back (it once could
  report the posture from before a change as the change's, and calls a failed reload failed).
  A reload still running after 120 seconds is logged once ("config reload still running") — a
  build that hangs would otherwise be invisible, every later SIGHUP waiting behind it. Since
  the reload reads and builds on a worker thread, a plugin's `ConfigSection.parse` and
  model-load policy `check` may be called there (docs/plugins.md, "The dashboard host";
  docs/resilience.md, "Configuration reloads (SIGHUP)"; docs/deployment.md).
- **Four NER counters**: `ungrounded`, `errors`, `breaker_opens` and `breaker_short_circuits` in
  `/status` `detection.ner` and as `llm_redact_ner_ungrounded_total`,
  `llm_redact_ner_errors_total`, `llm_redact_ner_breaker_opens_total` and
  `llm_redact_ner_breaker_short_circuits_total`, and a `LlmRedactNerServerFailing` alert in
  `deploy/prometheus-alerts.yml` while the model server fails. All four are on the shipped
  Grafana dashboard's NER coverage row: `ungrounded` beside the other entities dropped, and the
  `llm` backend's model server on a panel of its own (as on llm-redact-pro's Subsystems
  dashboard) — the strings it failed on in orange (what the alert reads, never recolored), the
  strings its open circuit breaker failed at once in yellow and the breaker's openings in red.
- **The shipped Grafana dashboard charts where the NER models ran.** A new panel in the NER
  coverage row, beside the strings each backend read and skipped, charts
  `llm_redact_ner_inline_calls_total` (strings a backend was run on by the redaction itself
  instead of ahead of it on the NER worker thread, every call attempted, whether it returned or
  raised: on a request's path that is the event loop, every other request waiting for that
  string's inference; a redaction preview in the llm-redact-pro dashboard runs this way too — on
  a worker thread of its own in llm-redact-pro releases after 0.17.1, on the event loop in
  0.17.1 and earlier) and `llm_redact_ner_prefetch_misses_total` (strings a request's redaction
  did not find among the results its prefetch computed — a reload replaced the detectors while
  it waited — counted only where the backend ran on that string, so each is also counted
  inline), until now on `/status` and `/metrics`
  only. Both stay at zero while every request is prefetched and nobody runs a preview. The row's
  panels are now three to a line. The counter's `# HELP` text, the metrics reference
  (docs/observability.md) and the NER counter table (docs/detection.md) now define it the same
  way: they said every inline call ran on the event loop, and llm-redact-pro's preview runs on a
  worker thread of its own in its releases after 0.17.1. The counter itself now counts a call
  that raised (the `llm` backend's `on_error = "block"` failure refusing its request, any other
  fault) once, like one that returned: it counted only the calls that returned, though a failed
  one held its caller up just the same. The NER prefetch worker's calls still never count as
  inline. A prefetch miss is now counted only where the backend ran on the string, so every
  miss is an inline call too: it was counted on every backend before any of them ran, so a
  backend listed after a detector that raised on the string (the `llm` backend refusing its
  request) counted a miss without running. The preview's own contract
  (`plugin_api.DashboardHost`, `ProxyState.preview`) and docs/dashboard.md said it wrote no
  metrics: it runs the live detectors, so the NER coverage counters count its strings and the
  `llm` backend's circuit breaker its model server's failures, as for a request's; the live
  vault, the audit and the request and detection counters stay untouched, as before.
  (`llm-redact preview` builds detectors of its own, in its own process: nothing it counts
  reaches a running proxy.)

### Fixed
- The main architecture diagram now draws optional Open WebUI as a separate
  third-party group: browser, loopback Caddy frontend, WebUI backend and sensitive
  local history, with explicit request/response links to the proxy. It no longer
  represents WebUI only as an alternative name on the agent-tool box. The README
  caption and committed PNG, animated SVG and GIF show the same components.
  Bidirectional links animate both directions, and the GIF captures the complete
  request/response loop; one-way animation keeps its existing timing.
- A SIGHUP during the proxy's shutdown — a terminal closing, a reload racing a stop — could end
  the process in the middle of the audit sinks' final flush (up to 45 seconds), before the audit
  database and the vault closed: the shutdown removed the SIGHUP handler first, which restores
  the default action. The handler now stays registered until the shutdown's last step, and a
  signal meanwhile does nothing.
- A configuration reload whose displaced router (llm-redact-pro routing turned off) failed to
  close was reported as failed — the config editor answered 500, a SIGHUP logged a traceback —
  although the new configuration was already live. The fault is now logged by exception type
  ("closing the router failed") and the reload reports success, like every other close after
  the swap.
- docs/detection.md and docs/ner-landscape.md said the default `gliner` model finds 0.922 of
  OpenPII's English names, a figure no recorded bench result backs (none of the `gliner`
  default's recorded runs covers that slice); it is gone, and the `hf` figure beside it is now
  the new default's.
- **A request the redaction refuses part way no longer runs its NER models on the event loop.**
  With NER enabled, a body holding more strings than `max_body_strings` (or a part the redaction
  cannot read) had every string before that point detected inline, holding every other request
  meanwhile — up to 100,000 model calls by default before the 413. Those strings are now detected
  on the NER worker thread like any other request's; the refusal itself is unchanged.


## [1.12.1] - 2026-10-14

Closes detection gaps 1.12.0 left: a Belgian national number, a Swiss AHV number or an IPv6
address at the end of a sentence, an IPv6 address before a colon, an IBAN in the spaced paper
format, and a long PlanetScale token before a sentence's dot all went upstream unredacted; with
the default modes nothing 1.12.0 redacted is forwarded now. Also raises the uvicorn and pypdf
floors past releases that break realtime connections and document extraction, fixes the PyPI
page's links and ships the license text in the container images. Upgrading needs no
configuration change. The matching llm-redact-pro release is 0.17.1 (llm-redact-pro 0.17.0 runs
on this release too).

### Security
- **A Belgian national number, a Swiss AHV number or an IPv6 address at the end of a sentence
  went upstream unredacted.** `NN 93.05.18-223.61.`, `AHV 756.9217.0769.85. Done` and
  `Ship to 2001:db8::1.` were forwarded as sent: the `belgian_nn`, `swiss_ahv` and `ipv6` rules
  refused a value followed by `.`. A run of dots after such a value now ends it when whitespace,
  a closing quote or bracket (German and French quotes included), `*`, `<`, a backslash (a JSON
  escape, as in a tool call's arguments) or the end of the text follows; a value glued into a
  longer token (`756.9217.0769.85.3`, `2001:db8::1..x`) is still not matched.
- **An IPv6 address followed by a colon went upstream unredacted.** `2001:db8::1: unreachable`
  (or ping6's `64 bytes from 2001:db8:42::1: icmp_seq=1`) is now redacted, the colon left out.
- **An IBAN written in the ISO 13616 paper format went upstream unredacted.**
  `GB82 WEST 1234 5698 7654 32` is now read for the 89 countries of the SWIFT IBAN registry, each
  at its registry length, with a space, a no-break space or a narrow no-break space between the
  groups; the solid form is read exactly as before. Not read yet: a spaced IBAN followed by a
  space and a digit, by a one-letter word A-D, or directly by `-`, `.`, `:`, `@`, `%` or `+` and
  more text (docs/detection.md lists the residuals).
- **A PlanetScale token whose body and the dots after it ran past 64 characters went upstream
  unredacted.** A token with a 64-character body before a sentence's `.` was refused whole; it is
  now redacted with the dots, as a shorter one already was.

### Changed
- A spaced IBAN now takes in the values other rules found inside it (a card number, an Aadhaar
  number, a National Insurance number), so under `[detection.modes]` they follow the `iban`
  rule's mode: `iban = "warn"` forwards them, and with `credit_card = "block"` such a request is
  redacted as an IBAN instead of refused. With the default modes nothing 1.12.0 redacted is
  forwarded; a test pins that against frozen copies of the 1.12.0 rules.
- Upper-case hex printed in groups of four can now be redacted as an IBAN: about one random
  `gpg --fingerprint` line in 9,300, and one `xxd -u` line in 7,500, holds a checksum-valid run of
  a registry country's length.
- The bench corpus puts every rule's values in twenty-one punctuation contexts and half its IBANs
  in the paper format; the fp corpus's `synthetic_netdebug.log` now counts three IPv6 addresses
  (was two: the one before a colon is found now).

### Fixed
- **A non-frozen `pip install` could pick a uvicorn or pypdf release that breaks realtime
  connections or document extraction**; the declared floors now exclude them (the lock, the
  container images and the Homebrew formula were not affected):
  - `uvicorn>=0.50.1` (was `>=0.50`): with 0.50.0 a realtime client offering two or more
    subprotocols (OpenAI Realtime's browser form) failed. With the client's own key the relay's
    upstream dial raised and the proxy closed the connection (1011); under `auth = "identity"`
    the client was answered with none of its subprotocols, which a browser refuses, or the
    upstream was offered none.
  - `pypdf>=6.5` in the `extract` extra (was `>=5`): below 6.5 the extraction worker produced no
    reading of a PDF drawing an inline run-length-encoded image that holds a `0x80` byte before
    its end-of-data marker. With `[extraction]` on and no extraction service, a value in the
    PDF's text layer was forwarded unscanned (with the client's own key and the default
    `binary_uploads = "forward"`); a cloud OCR service read the file but could never clear it.
- **The PyPI project page's links were dead.** README.md, the page's description, linked the
  repository's files and the architecture diagram by relative paths, which PyPI does not
  resolve; they are now absolute URLs into `main`, and `[project.urls]` adds the repository,
  documentation, issue tracker and changelog links. A test fails on a relative link, and on a
  link into `main` that names no file or folder of the tree.
- **The container images shipped without the AGPL-3.0 license text.** It is now at
  `/usr/share/doc/llm-redact/LICENSE` and in the installed distribution's metadata
  (`licenses/LICENSE`); CI checks both copies in the stock and the `-ner` image.

## [1.12.0] - 2026-10-13

Optional NER models for the values rules cannot reach: names, addresses, dates of birth,
usernames, account numbers. The model catalog lists each model it knows with its license and,
unless the model is restricted, a pinned revision, and a caution entry quotes the NER bench's
numbers where it measured the model. A Hugging Face Hub model (`gliner`, `gliner2`, `hf`) is
loaded from a local folder or the local cache (never downloaded unless you allow it, never with
code from the model's repository), and NER detection runs off the event loop. New: the `gliner2`
backend, BIOES/BILOU and ONNX model support, `llm-redact models list|verify|pull`, per-model
default thresholds, NER coverage counters on `/status` and `/metrics`, a Free `-ner` container
image, a model-load policy seam for plugin packages, and the NER bench with CI jobs that run real
models. docs/ner-landscape.md records what the measurements decided. The matching llm-redact-pro
release is 0.17.0.

**Upgrading:** a configuration without NER models behaves as before. With NER models:
- `gliner`, `gliner2` or `hf` backend: run `llm-redact models pull` once (docs/deployment.md
  "Provisioning NER models"). The startup no longer downloads a model unless
  `[detection.ner] allow_download = true`, and a reload never downloads, even then: pull a new
  model before the reload that names it.
- A Hub model the model catalog pins loads at that pin unless `[detection.ner.revisions]` sets
  one, so a cache holding only another revision does not serve it. The `hf` and `gliner` default
  models are pinned to `main` commits unchanged since 2024, which an older cache already holds;
  `urchade/gliner_multi-v2.1` moved on 2025-12-08, so a cache filled before then needs
  `llm-redact models pull`.
- Container images: every image, the stock one included, now sets `HF_HOME=/data/huggingface`, so
  a Hugging Face cache kept elsewhere is not found: pull the models again or set `HF_HOME`
  (docs/deployment.md "Provisioning NER models", docs/air-gapped.md).
- `hf` backend: the model is held in float32 (up to twice its stored size in memory), and
  transformers 4.56 or newer is required.
- `hf` model that ships only `pytorch_model.bin` (a pickle): it loaded on 1.11 and is refused at
  startup now. Pick a model with safetensors weights, or set
  `[detection.ner] allow_pickle_weights = true`.
- `hf` model without a fast tokenizer: refused at startup. On 1.11 it loaded and found nothing
  (its entities came back without the character offsets redaction needs).
- `score_threshold` of 0 or less, above 1, `nan`, `inf` or `true`/`false` (a `score_threshold = 0`
  line, for one) is refused now; 1.11 accepted anything that converts to a float. Delete the line
  to run at the model's default, or set a value above 0 and at most 1.
- Results change for an unchanged NER configuration (see Security and Changed): the default `hf`
  configuration, and spaCy and Stanza models that label people `PER`, now find people for
  `entities = ["PERSON"]`, and `gliner` applies `score_threshold` (1.11 always ran at 0.5) and
  reads a long string whole instead of dropping what follows its first 384 words.
- `hf` also reads a long string whole; a WordPiece model reports names as whole words, and a BIO
  model whose tokenizer marks no word pieces is decoded word by word by llm-redact itself. With
  every backend, a name or address reported in parts separated only by blanks becomes one token
  (see Changed).
- A long string now costs model time for every window up to `max_chars` (20,000 characters by
  default), not only for its first; lower `max_chars` to bound it.
- GLiNER is asked in natural language: "person" instead of "PERSON", "street address" instead of
  "ADDRESS" (Knowledgator's GLiNER-PII models: "name", "location address"; see Changed).
- A model whose configuration names code to import (`auto_map`), or a GLiNER encoder of a model
  type transformers does not know, is refused at startup (see Security).
- An `entities` entry that names a model's own label (`PER`) keeps working in 1.12 with a startup
  warning and folds into `PERSON` in 2.0.0 (see Deprecated).
- The `gliner`, `gliner2`, `stanza` and `hf` extras require torch 2.6 or newer; `llm-redact doctor`
  FAILs an older one.
- llm-redact-pro older than 0.17.0: do not save from its dashboard editor on this release. It
  replaces the whole `[detection.ner]` table on every save, erasing the settings 1.12 adds (the
  label overrides, the model revision pins, the downloads switch, the ONNX files and the
  pickle-weights switch), and its page has no GLiNER2 chip, so a save can also drop a configured
  `gliner2` backend with its model entry; it saves an unset `score_threshold` as 0, which this
  release refuses. Upgrade llm-redact-pro to 0.17.0 before or together with this core.

### Security
- **The default `entities = ["PERSON"]` found no names with a model that labels people `PER`.** The
  default `hf` configuration redacted no names: `dslim/bert-base-NER` labels people `PER`, and the
  configuration asked for `PERSON` only. Many non-English spaCy and Stanza pipelines label people
  `PER` too, and found no names either. `PERSON` now requests every label that folds into it (see
  Changed).
- **Part of a name could go upstream unredacted.** The `hf` NER backend could report part of a word
  as an entity and leave the rest of it in the request: `dslim/bert-base-NER` reported "Angela
  Merk" in "Yesterday Angela Merkel met the press.", so "el" went upstream (also "Xu Wenjing"
  reported as "Xu Wen"). A model whose tokenizer marks word pieces (WordPiece: BERT
  and its family, the default model) now labels each word by its first piece, so names are
  reported as whole words. A BIO model whose tokenizer marks none is decoded word by word by
  llm-redact itself (see Changed).
- **The `hf` backend read only the first window of a long string.** Past the model's window (512
  tokens for the default `dslim/bert-base-NER`, roughly 1,000 to 2,000 characters) it silently
  ignored the rest, so a name after that point was never seen. It now reads the whole string, up to
  `max_chars`, in overlapping windows sized from the tokenizer and model config (the pipeline's
  `stride`), keeps one copy of an entity two windows both report, and counts windowed strings and
  windows. A model without a fast tokenizer, whose entities came back without the offsets redaction
  needs, is refused at startup: `[detection.ner] hf model '…' has no fast tokenizer; character
  offsets are required`.
- **The `gliner` backend ignored everything after the first 384 words of a string.** It read only
  384 words (GLiNER's `max_len`; every JSON brace, quote, colon and comma counts as a word) and
  dropped the rest with a library warning. It now reads the whole string, up to `max_chars`, in
  overlapping windows of GLiNER's own words, each within `max_len` beside the entity prompts and,
  with the model's fast tokenizer, within the subword tokens its encoder reads; one copy of an
  entity two windows report is kept. A single word longer than the encoder reads is counted
  (`windows_truncated` in `/status`, `llm_redact_ner_windows_truncated_total`).
- **The `gliner` backend ignored a lowered `score_threshold`.** `[detection.ner] score_threshold`
  never reached the model: GLiNER's third parameter is `flat_ner`, so the threshold was passed there
  and every call used GLiNER's default 0.5. A name scoring between a lower setting and 0.5 was
  forwarded, and a higher setting redacted more than asked. It is now passed by name.
- **Presidio's email check fetched the Public Suffix List from the network on a request.** The
  `presidio` NER backend no longer reaches the network: Presidio's email check asks tldextract about
  each address's domain, and tldextract fetched the Public Suffix List from publicsuffix.org (then
  GitHub) on its first use — on a request — and cached it under `~/.cache`. The download was a plain
  request for the list, so none of the scanned text went with it. The backend now reads the snapshot
  the tldextract package ships and writes no cache; a tldextract that cannot be set up that way
  stops the startup.
- **The `hf` backend downloaded the newest revision of a model on first use, and could load pickle
  weights.** It now loads its model from a local folder at a pinned revision (when one is known),
  never with code from the model's repository, and from safetensors weights unless
  `allow_pickle_weights = true`. A Hub model is
  looked up in the local Hugging Face cache at its `[detection.ner.revisions]` pin (else the model
  catalog's; a model with neither loads the newest cached revision of its default branch, and
  `llm-redact doctor` WARNs) with an explicit list of top-level files (configuration, safetensors
  weights, tokenizer: never the TensorFlow, Flax, ONNX or `original/` copies); it is fetched only
  when `[detection.ner] allow_download = true`, and a model missing from the cache stops the startup
  with an error naming the model and revision. A model whose `config.json` or
  `tokenizer_config.json` names code to import (`auto_map`) is refused; a model that ships only
  `pytorch_model.bin` (a pickle, which can run code when loaded) is refused unless
  `allow_pickle_weights = true`. A local model folder loads as it is and takes no revision: a
  `[detection.ner.revisions]` entry for it is a config error, also for a folder named like a
  catalogued model id (the catalog's pins name Hub snapshots, never a folder's content). Every load
  checks that the cached snapshot or folder holds what it reads (configuration, every weight shard
  an index names, a tokenizer), so an interrupted download counts as a model not in the cache and
  names what is missing. Previously the newest revision was downloaded from the Hub on first use.
- **The `gliner` backend fetched an unpinned base model from the Hub on every start.** It now loads
  its model the same way as `hf`, except for the weights: a checkpoint
  without safetensors weights loads its `pytorch_model.bin` through torch's `weights_only` loader
  (torch 2.6 or newer, below); `allow_pickle_weights` is for `hf` only. It also no longer fetches a
  base model from the Hub at every load. The default `urchade/gliner_small-v2.1` (like the other
  urchade v2.1 checkpoints) ships no tokenizer or encoder configuration, so GLiNER fetched them from
  its base model (`microsoft/deberta-v3-small`) on each start, at no fixed revision: a first start
  needed the Hub. llm-redact now resolves that base model's configuration and tokenizer at the
  revision its model catalog pins and assembles a self-contained folder under
  `$XDG_DATA_HOME/llm-redact/models/gliner/`, which GLiNER loads with `local_files_only`. A base
  model that is a local folder (a path, or a folder named like its id under the working directory)
  is read as it is and takes no pin, like a model folder. A GLiNER or base-model configuration
  naming code to import (`auto_map`) or a model type transformers does not know is refused. A GLiNER
  load failure now names the exception type instead of suggesting network access.
- **torch older than 2.6 leaves `torch.load(weights_only=True)` open to CVE-2025-32434.** That is
  the loader GLiNER uses for `pytorch_model.bin` checkpoints; as supply-chain hardening the
  `gliner`, `stanza` and `hf` extras (and the new `gliner2`) now require `torch>=2.6`, the release
  that fixed it (gliner and stanza themselves accept older torch). `llm-redact doctor` FAILs a torch
  backend running on torch older than 2.6.

### Added
- A `gliner2` NER backend (`[detection.ner] backend = "gliner2"`, extra `gliner2`): Fastino's
  GLiNER2, zero-shot like `gliner` (the same natural-language prompts for type requests) with a
  confidence per entity (`score_threshold` applies) and each entity's character span, used as given
  — a value that occurs twice is redacted at both places. A span reaching into the "." gliner2 adds
  to a text that does not end a sentence ends at the text instead of being dropped. Long strings are
  read in overlapping windows of the model's own words, bounded by its encoder's subword limit
  beside the prompt. gliner2's own log records are silenced: it names words of the text it reads.
  The model loads like the other Hub backends: from the local cache at a pinned revision
  (`[detection.ner.revisions] gliner2`), downloaded only at startup with `allow_download = true`,
  from a self-contained checkpoint whose configuration names no code and whose encoder is a model
  type transformers knows; a cached snapshot without its weights, its tokenizer's vocabulary or one
  of its configuration files (`config.json`, `encoder_config/config.json`, `tokenizer_config.json`:
  an interrupted download) counts as not cached, and a local folder whose `llm-redact-model.json`
  cannot be read is refused as for `gliner` and `hf`. `llm-redact models list|verify|pull`
  (`pull --to` writes a portable `gliner2-…` folder, its `encoder_config/` subfolder included),
  doctor's `models` area and `/status` cover it like the `gliner` and `hf` backends. The default
  model `fastino/gliner2-base-v1` (Apache-2.0) is catalogued as not yet measured by the llm-redact
  bench and pinned to its `main` commit of 2026-10-06.
- The `gliner2` extra installs gliner2 2.0+ with torch (`>=2.6`), transformers, peft, safetensors
  and numpy; gliner2's own `local` extra caps transformers below 5, which the other extras use, so
  the extra lists those dependencies itself (checked with gliner2 2.0.0 on transformers 5.10.1).
  `doctor` checks the extra (gliner2, and peft, which gliner2 imports only when it loads a model)
  and torch.
- The `hf` NER backend decodes BIOES and BILOU taggers (models whose labels carry `E-`/`S-`
  or `L-`/`U-` tags, such as `openai/privacy-filter`'s): the transformers pipeline understands
  only `B-`/`I-` and cut every such span at its last token, so these models now run without it
  — the same overlapping token windows, the model's per-token label scores, and a span decoder
  of llm-redact's own (`detection/tagging.py`). A model whose calibration file the model catalog
  lists is decoded with a constrained Viterbi decoder using its transition biases — the file is
  part of the model: `llm-redact models pull` fetches it, `models verify` (`--dir` too) and
  doctor require it, and a model without it is refused at startup, never decoded greedily
  instead; any other is read greedily (a malformed tag sequence starts a new span rather than
  dropping a token). With a WordPiece tokenizer the decoder reads whole words, each scored by its
  first piece, so a span never ends inside a word. A BIO model keeps the transformers pipeline when
  its tokenizer marks word pieces (WordPiece); with any other tokenizer llm-redact decodes it word
  by word as well (see Changed). A model whose labels mix BIOES and BILOU tags is refused at
  startup.
- `fastino/gliner2-privacy-filter-PII-multi` (Apache-2.0; GLiNER2 on mdeberta-v3-base; seven
  European languages) in the model catalog for the `gliner2` backend, pinned to its `main`
  commit of 2026-10-07, with the label spellings it was trained on as its prompts
  (`street_address`, `date_of_birth`, `passport_number`, `drivers_license_number`, …) and
  status "caution" with its bench numbers at `score_threshold = 0.9` (agent-traffic false
  positives and latency above the admission bars, docs/ner-landscape.md).
  `bench/configs/gliner2-fastino.toml` with recorded baselines puts the `gliner2` backend in the
  `ner-models` CI job (timeout 180 minutes), and a `real_model` test checks its prompts and spans.
- `openai/privacy-filter` (Apache-2.0; 1.5B parameters, 50M active) in the model catalog for
  the `hf` backend, pinned to its `main` commit of 2026-10-07: BIOES spans decoded with the
  constrained Viterbi decoder and the repository's `viterbi_calibration.json`, recommended for
  `PERSON`, `ADDRESS` and `ACCOUNT_NUMBER` only (its `secret` label is left to the anchored
  secret rules), status "caution" with its bench numbers (docs/ner-landscape.md). It takes
  seconds per string on a CPU, so its bench configuration lives in `bench/configs/manual/`,
  which neither CI workflow reads: configurations measured by hand, each saying how
  (docs/ner-bench.md).
- The startup refuses a model whose library is older than the model catalog says it needs
  (`CatalogEntry.min_versions`, read from package metadata):
  `[detection.ner] hf: openai/privacy-filter needs transformers >= 5.6.0 (model catalog), but
  transformers 5.5.4 is installed; upgrade it: …`, before any weights load — the same text doctor's
  `models` FAIL row shows. It applies to every catalogued `gliner`, `gliner2` and `hf`
  model, on every build (startup, reload, the config editor's dry run, `llm-redact preview`).
- Two PII models for the `hf` backend in the model catalog, both trained on NVIDIA
  Nemotron-PII (CC BY 4.0) and measured by the NER bench:
  `OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1` (Apache-2.0, a 384-token window) and
  `kalyan-ks/ettin-68m-nemotron-pii` (MIT, ModernBERT: transformers 4.48 or newer), pinned to their
  `main` commits of 2026-10-07, status "caution" with their numbers (agent-traffic false positives
  above the admission bar, docs/ner-landscape.md; ettin's account numbers carry labels that are not
  folded into `ACCOUNT_NUMBER`). Bench configs `bench/configs/hf-openmed-pii-small.toml` and
  `hf-ettin-68m-nemotron-pii.toml` with recorded baselines, gated by the `ner-models` CI job, and a
  `real_model` test of OpenMed's spans. docs/detection.md gains "PII models for the `hf` backend";
  docs/ner-landscape.md records the numbers. The `hf` default model is unchanged.
- Knowledgator's GLiNER-PII models measured by the NER bench (docs/ner-landscape.md, "PII
  models measured by the llm-redact bench"): `bench/configs/gliner-knowledgator-edge.toml`,
  `-edge-onnx.toml`, `-base.toml` and `-base-onnx.toml` (the PyTorch weights and the int8 ONNX
  export, asked for `PERSON`, `ADDRESS`, `DATE_OF_BIRTH`, `USERNAME` and `ACCOUNT_NUMBER`) with
  recorded baselines in `bench/ner_thresholds.toml` and `bench/ner_ceilings.toml`, gated by the
  `ner-models` CI job. Their catalog reasons quote the numbers; `-edge` and `-base` are
  "caution" (agent-traffic false positives above the admission bar; `-base` above 100 ms per
  500 characters too). docs/detection.md gains "Choosing a GLiNER model": a working
  Knowledgator configuration (ONNX included), what each measured, and Presidio's GLiNER
  default `urchade/gliner_multi_pii-v1`. The false-positive ceiling of
  `gliner-knowledgator-edge-onnx` gates the rate per 100 KB alone (`per_file = false` in
  `bench/ner_ceilings.toml`, an optional key that needs `per_100kb_max`): an int8 model's integer
  kernels differ by CPU instruction set, so its detection count differs between CI runners. The
  `gliner` default model is unchanged.
- `llm-redact models list|verify` (`--config` like `serve`): `list [--json]` shows each model
  of the `gliner`, `gliner2` and `hf` backends with its revision, catalog status, license, base
  model and whether its files are in the local Hugging Face cache (or its folder); `verify [--json]`
  exits 1 unless every model is complete at its revision (configuration, every weight file,
  tokenizer, a GLiNER model's base model, a GLiNER2 model's encoder configuration), which the
  cache's own lookup does not check; `verify --dir DIR [--json]` checks a folder written by
  `models pull --to` against its `llm-redact-models.json` manifest (sizes, SHA-256, no unlisted
  files) with no configuration and no network, for air-gapped installs. Both read local files only;
  spaCy, Presidio and Stanza models get their install commands.
- `llm-redact models pull` fetches each configured `gliner`/`gliner2`/`hf` model (and a GLiNER
  model's base model) at its revision with the loaders' own file names into the Hugging Face cache —
  the way to fill it now that the proxy downloads nothing by default — printing the commit and the
  `[detection.ner.revisions]` line for a model nothing pins and the catalog's facts for a restricted
  one. A model configured as a local folder is not fetched, but the base model a GLiNER folder
  without its own tokenizer loads with is. `--to DIR` also writes portable, self-contained folders
  of the Hub models (each with its `llm-redact-model.json`; a GLiNER folder carries its base model's
  tokenizer and configuration) and an `llm-redact-models.json` manifest of every file's size and
  SHA-256, then prints the `[detection.ner.models]` lines that load them (`--as PATH`: as mounted
  elsewhere, at an absolute path). Nothing is written to `DIR` unless every model was fetched, and
  nothing in it is replaced until every new folder is written beside the old ones. A
  `[detection.ner.models]` value written as a path (absolute, `./…`, `~/…`, or with more than one
  `/`) is always a model folder, never a Hub model id: when nothing is there (an empty or unmounted
  volume) the startup and `doctor` name `llm-redact models pull --to`, and `models pull` fails
  instead of skipping it. Together with `models verify --dir` this carries models into an air-gapped
  network.
- Per-model default `score_threshold`: `[detection.ner] score_threshold` is optional, and a
  confidence backend (`gliner`, `gliner2`, `presidio`, `hf`) whose configuration sets none runs at
  the model catalog's default for the model it loads (`CatalogEntry.score_threshold`; a local folder
  by its sidecar's model id), else 0.5 as before. Only `fastino/gliner2-privacy-filter-PII-multi`
  has one, 0.9, the threshold the NER bench measured it at (at 0.5 it makes about four times the
  agent-traffic false positives). It trades recall on real text for that: at 0.9 the model finds
  0.786 of OpenPII's English names, where the default `hf` model finds 0.911
  (docs/ner-landscape.md); a deployment that prefers recall sets `score_threshold` lower.
  `bench/configs/gliner2-fastino.toml` sets no `score_threshold` and runs at it. A set value always
  wins, 0.5 included, and applies to every backend. `/status` reports each backend's
  `score_threshold` and `score_threshold_source` (`config`, `catalog` or `default`) under
  `detection.ner.backends`, `llm-redact doctor` names a catalog default under `models` and WARNs
  when a set `score_threshold` overrides a different one (a file written before 1.12.0 by
  `config show` or the config editor carries 0.5), and `config show` writes the key only when it is
  set. For plugins, `NerConfig.score_threshold` is now `float | None` (`None` means not set; it was
  `float = 0.5`), and `NerConfig.score_threshold_for(backend)` returns the number a backend runs at
  with its source.
- `[detection.ner.onnx]`: the `gliner` backend can load a model's ONNX export through
  onnxruntime (`gliner = "onnx/model_quint8.onnx"`, a file inside the model) instead of its
  torch weights; only that file is fetched, never `model.safetensors` or `pytorch_model.bin`.
  Only `gliner` takes an entry; a path with a wildcard or `..` is a config error. The `gliner`
  extra lists onnxruntime itself (gliner 0.2.29 moved it to gliner's own optional `onnx`
  extra), and `llm-redact doctor`
  FAILs the gliner backend when the setting is present and onnxruntime is not.
- `[detection.ner]` model-source keys: `allow_download` (default `false`), `allow_pickle_weights`
  (default `false`; `hf` only) and `[detection.ner.revisions]` (per `gliner`, `gliner2` or `hf`
  backend, a full 40-character commit id; a branch or tag name such as `main` is a config error
  because it moves). A backend without a revision is assigned the pin llm-redact's model catalog
  records for its model, if any: the default `hf` and `gliner` models, `urchade/gliner_medium-v2.1`,
  `urchade/gliner_multi-v2.1` and `urchade/gliner_multi_pii-v1` are pinned to their `main` commits
  of 2026-10-05 and the four `knowledgator/gliner-pii-*-v1.0` sizes to theirs of 2026-10-07 (the
  `gliner2` models and the three newer `hf` models, OpenMed-PII Small 44M, `ettin-68m-nemotron-pii`
  and `openai/privacy-filter`, have entries of their own). The keys are parsed, validated and
  written back by `config show`, and the three Hub backends read them (see Security and Changed).
- `[detection.ner.labels]`: map a model label to a placeholder type (`CITY = "ADDRESS"`)
  or drop it (`TIME = ""`). Keys are normalized like every model label; values use the
  deny-string type grammar. An override applies to `entities` too, so `PER = "PER"` keeps
  `entities = ["PER"]` emitting `PER` once raw entities fold in 2.0.0.
- NER coverage counters: every NER backend counts the strings it read, the strings it
  skipped as longer than `[detection.ner] max_chars` (which only the regex rules then
  read), and the model entities it dropped (a type that cannot be a placeholder type, a
  span the string does not contain). `/status` publishes them per backend, with the model
  and the entities no backend can emit, in a new `detection.ner` block
  (docs/detection.md "NER coverage counters"); `detection.ner_enabled` is unchanged.
- `/metrics` exports the NER coverage counters: `llm_redact_ner_strings_total{backend,outcome}`
  (`scanned_whole`, `scanned_windowed`, `skipped_max_chars`), `llm_redact_ner_windows_total`,
  `llm_redact_ner_windows_truncated_total`, `llm_redact_ner_labels_dropped_total` and
  `llm_redact_ner_offsets_dropped_total` (by backend; they restart from zero when a reload rebuilds
  the detectors). `llm-redact status` prints a posture line while a backend has skipped strings
  longer than `max_chars`, and one naming the entities no backend can emit.
- Two more NER counters per backend, in `/status` `detection.ner` and on `/metrics`:
  `inline_calls` (`llm_redact_ner_inline_calls_total`: strings a backend ran on the event
  loop itself, holding up every other request for that string's inference) and
  `prefetch_misses` (`llm_redact_ner_prefetch_misses_total`: strings a request's
  precomputed NER results did not cover, run inline instead).
- The shipped Grafana dashboard gains an "NER coverage" row (strings by backend and outcome,
  strings skipped as longer than `max_chars`, windows, entities dropped), and
  `deploy/prometheus-alerts.yml` a `LlmRedactNerSkippingLongStrings` warning for a backend
  that keeps skipping strings longer than `[detection.ner] max_chars` for 30 minutes.
- A startup WARNING for each `[detection.ner] entities` entry no active NER backend can ever emit (a
  typo, a label the model lacks, an override that drops it), naming the entity, the backends and
  their models; the labels come from an `hf` model's `id2label`, a spaCy pipeline's `ner` component
  and the entities Presidio supports (GLiNER and GLiNER2 are zero-shot and can emit any label;
  Stanza's labels are not read, so neither is checked). Logged after every detector build,
  `serve --check` included.
- `llm-redact doctor` has a `models` area while NER is on with the `gliner`, `gliner2` or `hf`
  backend: each model, its pin and where the pin comes from, and whether every file its load reads
  is in the local Hugging Face cache at that pin (a GLiNER model's base model included) or in its
  folder. It WARNs while `allow_download` or (for `hf`) `allow_pickle_weights` is on and for a model
  or GLiNER base model nothing pins, and FAILs, naming `llm-redact models pull`, when a model the
  startup needs is missing while downloads are off. It never loads or downloads a model.
- The model catalog's facts are shown wherever a model is: `/status`
  `detection.ner.backends.BACKEND` carries each model's `source` (`hub` or `local`), `model_id`,
  `revision`, `pinned`, catalog status (`catalog`) and `license` (all null for spaCy, Presidio and
  Stanza models, which are not Hub snapshots); a model the catalog lists as restricted logs a
  startup WARNING (`[detection.ner] BACKEND model 'ID' has model catalog status "restricted": …`,
  neutral facts with the card's link and check date) and a `doctor` WARN under `models`; `doctor`
  names each model's catalog status and license (a caution model with its reason) and FAILs when an
  installed library is older than the catalog says a model needs (transformers 4.48 for the
  Knowledgator `-edge` and `-small` models). docs/detection.md "The model catalog" lists the vetted,
  caution and restricted models (kept equal to the catalog by a test). The catalog still never
  refuses a model.
- A Free `-ner` container image (`<version>-ner`, `latest-ner`): the stock image plus the `hf` and
  `gliner` NER extras (no `gliner2`, `stanza`, spaCy or Presidio) with a CPU-only torch on amd64 and
  arm64 (`Dockerfile` `NER_EXTRAS`; torch at its locked version from the PyTorch CPU index,
  hash-checked against the CPU wheels' recorded SHA-256, every other package hash-checked from
  uv.lock, and the build fails if a CUDA or triton package got in), built, attested and
  cosign-signed like the stock image, with its closure as `llm-redact-ner-image.cdx.json` on the
  Release. Every image, the stock one included, sets the Hugging Face cache (`HF_HOME`) to
  `/data/huggingface`, on the data volume. The CI `container-ner` job builds it and, with no network
  and a read-only root filesystem, checks the closure, doctor's NER rows and `serve --check` with
  models the image pulled with `models pull --to`. docs/deployment.md documents carrying the image
  (`docker save` / `docker load`) and an offline wheelhouse install (hash-checked `pip download`,
  `pip install --no-index`), which the CI `airgap` job runs inside a network namespace with no
  route.
- The Helm chart takes NER models from a volume: `models.volume` (any volume source, such as a
  PersistentVolumeClaim holding `llm-redact models pull --to` folders) is mounted read-only at
  `/models` and sets `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`; `image.variant: ner` selects
  the `-ner` image tag. Both default off; an unknown variant or a `models.volume` that is not a
  volume source fails the render, and NOTES warns about a models volume on the stock image. A
  `helm upgrade --reuse-values` from a release made before these keys renders with both off. A new
  guide, docs/air-gapped.md, walks through running with NER models in an enclave with no internet
  route: what to carry in, offline verification (`models verify --dir`, the manifest's checksum
  carried separately, pulled as your own user into a folder only you can write), Docker, Helm
  and systemd settings (an egress limit through the host firewall or a system unit you write:
  `IPAddressDeny=` has no effect in the user unit `service install` writes), and the provider
  as the only egress.
- A model-load policy seam for plugin packages: `Registry.build_model_policy(config, tier)`
  builds a `plugin_api.ModelPolicy` once at startup (the Free default builds none, so nothing
  changes without a plugin), and every detector build — the startup, a reload, the config
  editor's dry run, `llm-redact preview`, which resolves the license to build its own policy — asks
  it about each NER backend's model after the model's files are resolved and before its weights
  load. It is shown a `plugin_api.ModelLoad` (backend, configured model, Hub id and commit, every
  file the load reads, the catalog's status, license, lineage tags and attribution); a refusal fails
  the build with `[detection.ner] BACKEND model 'MODEL' refused by the model-load policy: REASON`,
  and an exception or any answer but None or a reason refuses too. `model_sources.model_load`
  computes the same facts without loading anything (for a plugin's doctor rows). The core holds no
  policy; llm-redact-pro's `[models]` section is one.
- The NER bench, `python -m llm_redact.bench.ner` (docs/ner-bench.md): scores the regex
  rules plus the configured NER backends on a labelled dataset — per-type exact and
  overlap-typed precision, recall and F1, the character-leak and over-redaction rates, and
  a structured-regression check (a model must not cost a regex rule its exact match) —
  and with `--check` gates the result against `bench/ner_thresholds.toml` (recall floors,
  leak and over-redaction ceilings per config and dataset; a run with nothing recorded
  fails). Reports carry counts only; `--dump-errors` writes the text of misses to a
  mode-0600 file outside any git work tree and refuses real-data datasets unless
  `--allow-real-data-dump` is given. The deterministic `python -m llm_redact.bench --check`
  gate is unchanged.
- The NER bench's default dataset, `synthetic`: 1,200 samples generated from the seed at
  run time (never committed) in agent-traffic shapes — prose, chat, JSON tool results,
  code comments, log lines, git output — labelled with names, street addresses, dates of
  birth, usernames and account numbers (plus emails and phone numbers for the
  structured-regression check), and hard negatives with no personal data (UUIDs, commit
  hashes, identifiers named after tools such as Jenkins, paths, stack traces,
  timestamps). `--dataset rules` runs the regex bench's generated positives and decoys instead
  (structured values only: it shows what a model costs the rules).
- NER false-positive ceilings: `python -m llm_redact.bench.ner --fp-corpus bench/fp_corpus
  --check` counts the detections NER adds to every negatives-corpus file (scanned in
  message-sized chunks) and gates them against per-file, per-type maximum counts and a
  hits-per-100-KB ceiling in `bench/ner_ceilings.toml`. The corpus gains four
  agent-traffic files with no personal data (tool results as JSON, git output, a CI log, a
  Python module), pinned to zero regex detections in its manifest.
- The NER bench also reports the character-leak rate per type, and
  `type_leak_max = { TYPE = ceiling }` gates it: the type-agnostic rate counts every type a
  configuration does not request (about 38% of the synthetic corpus's gold characters for the
  `PERSON`-only defaults), so the baselines gate `PERSON` leakage on its own.
- Published datasets for the NER bench: `--dataset openpii` (OpenPII 1.5M, CC BY 4.0,
  Ai4Privacy / Ai Suisse SA; `--language` filters it) and `--dataset nemotron`
  (Nemotron-PII, CC BY 4.0, NVIDIA), downloaded at run time at a pinned revision into
  `${XDG_CACHE_HOME:-~/.cache}/llm-redact/bench-datasets` (never inside a git work tree,
  never committed) and used for evaluation only. A new `bench-data` extra
  (`huggingface_hub`, `pyarrow>=14.0.1`) carries the download and parquet reading. Rows
  whose gold spans do not match their text are skipped and counted; every report
  repeats the dataset's license and attribution, and `--list-datasets` lists them.
- More NER bench datasets: `privy` (beki/privy, MIT: PII inside JSON, SQL, HTML and XML
  payloads; values it marks non-PII count as over-redaction), `pupa` (PUPA, MIT: 901 real
  user prompts with LLM-extracted PII units, scored by the leak metric only; real data)
  and `mapa` (MAPA, CC BY 4.0: human-annotated EUR-Lex legal text in 21 languages,
  `--language` filters it; real data). Empty gold spans are dropped rather than failing
  their row.
- `--dataset creddata --data-dir DIR` measures the secret rules on real code: a local
  CredData checkout (Samsung; labels Apache-2.0, code under its projects' licenses),
  prepared with CredData's own download script and never vendored; each labelled true
  credential is scored by the leak metric, lines of false look-alikes by over-redaction.
- `python -m llm_redact.bench.ner --latency` times NER: p50/p95 per string at 50, 500,
  2,000 and 10,000 characters for each NER backend and model and for the full pipeline,
  plus a 20,000-string body redacted end to end; the report names the CPU model.
  Report-only unless `[<config>.latency]` ceilings are recorded in
  `bench/ner_thresholds.toml`.
- `--dataset agent-eval --path FILE` scores the NER bench on the private, hand-verified
  agent-traffic evaluation set (docs/ner-bench.md): the file is read by path, never
  committed, checked against the SHA-256 in its `FILE.manifest.json`, and marked as real
  data. `scripts/pii_corpus/review.py` is the verification tooling: `review` shows each
  generated row on the reviewer's terminal (input and output must both be a terminal) for
  accept, edit (in `$EDITOR`, grounded again and taken as written; a failing editor only
  skips the edit; a hard negative's edit may hold no tag) or reject, resumably, optionally
  one `--share K/N` per reviewer; `freeze` validates the verified rows of one or more review
  outputs (a hard negative with spans and an id in two files refused) and writes the frozen
  set with a value-free provenance manifest (teachers and digests, seeds, reviewers,
  counts).
  Labeling rules: `scripts/pii_corpus/GUIDELINES.md`.
- Real NER models in CI (docs/ner-bench.md, "CI"): a `ner-models` job pulls the model of every
  `bench/configs/*.toml` and `tests/real_model_configs/*.toml` at its catalog pin (GLiNER base
  models included) into a cached Hugging Face directory, runs `pytest -m real_model` — where
  `LLM_REDACT_TEST_REAL_MODELS_REQUIRED=1` turns a skipped real-model test into a failure — and
  gates every `bench/configs/*.toml` with the NER bench: synthetic-corpus floors and ceilings,
  false-positive ceilings on the negatives corpus, and a latency report. A weekly `ner-eval`
  workflow scores the same configurations on 2,000-row slices of OpenPII 1.5M and Nemotron-PII,
  report only. Both install the locked extras with `scripts/ner_ci_env.sh`, every wheel checked
  against its sha256 (the lock's, and for the CPU-only torch wheel the CPU wheels' SHA-256 that
  `scripts/cpu_torch.py` records: one CPU-torch recipe for these jobs, the `airgap` job, the `-ner`
  image and the offline wheelhouse). Baselines for `dslim/bert-base-NER` and
  `urchade/gliner_small-v2.1` are recorded in `bench/ner_thresholds.toml` and
  `bench/ner_ceilings.toml`, with the date, revisions and measured values.
- A CI smoke test of `openai/privacy-filter`: the `ner-models` job pulls it at its catalog pin
  (`tests/real_model_configs/hf-openai-privacy-filter.toml`) and a `real_model` test builds it
  offline through the proxy's own build, Viterbi decoder and calibration file included, and
  checks a name, an address and an account number in a short sentence and inside a JSON string,
  and that an empty and a blank string yield nothing. Its bench configuration stays manual. The
  job removes the model from the Hugging Face cache after the tests (it is pulled again on every
  run, never saved in the 10 GB actions cache) and first frees disk by removing preinstalled
  toolchains it does not use.
- CI proves an air-gapped start: the `airgap` job pulls the default `hf` and GLiNER
  models (with the GLiNER base model) and Knowledgator's `gliner-pii-edge-v1.0` with `llm-redact
  models pull --to`, then — inside a network namespace with no route, the folders mounted
  read-only at `/models` and an empty Hugging Face cache — runs `models verify --dir`, `serve
  --check` and a Presidio email check, each under a wrapper that fails on any attempt made
  through Python's `socket` module to resolve a host or open a connection (native code that
  connects by itself is stopped by the namespace, not seen by the wrapper); an empty folder must
  fail with the `models pull` hint. A unit test
  (`tests/test_airgap_guard.py`) builds every NER backend under a socket guard.
  `scripts/cpu_torch.py` writes the pinned requirement files for a CPU-only install of the locked
  NER extras (torch at its locked version from the PyTorch CPU index, checked against the CPU
  wheels' SHA-256 the script records for that version, everything else hash-checked from uv.lock,
  without the CUDA and triton packages) and checks the installed environment afterwards.
- Dev-only corpus tooling in `scripts/pii_corpus/` (not in the wheel): `generate.py` asks a
  local Ollama teacher for coding-agent artifacts (tool-call JSON, diffs, logs, configs,
  commit messages) with invented, inline-tagged personal data, keeps only rows whose every
  span is grounded, and writes them with a run manifest to a mode-0600 file outside any
  git work tree. Teachers are Apache-2.0 models only, by exact name and size tag (Gemma 4,
  Apache-2.0 Mistral models), with the Llama, Qwen, DeepSeek, Gemma 1 to 3n and Mistral
  research/non-production models refused by name and the license re-checked on the server;
  the server is loopback unless `--allow-remote-server` (https only) is given. A tag of any
  catalog type is kept (the teacher is asked to tag every personal value), a repeat of a
  value inside another span (`jdoe` in `jdoe@acme.com`) is left to that span, and tags with
  JSON-escaped quotes inside a JSON string ground like plain ones. Corpus files are written
  with `\n` line ends on every platform (no CRT text-mode translation on Windows).
  `audit.py` has the same teacher read `bench/fp_corpus` beside the detectors and lists
  candidate misses and false positives (file, offsets as file positions — a CRLF line end
  counts two —, type, reason; no text) for a human; it never edits `MANIFEST.toml` or
  `bench/ner_ceilings.toml`.
- A student-model training recipe, documentation and a skeleton only
  (`scripts/pii_corpus/TRAINING.md`, dev-only): `train_student.py plan` checks each
  requested source against the data manifest `training_sources.toml` (license, attribution,
  pinned revision and lineage per dataset), refuses evaluation-only sources (PUPA, MAPA,
  CredData) and unverified corpus rows, refuses an agent-corpus share that shares a row id,
  a text or a generator run (teacher and seed) with the frozen `agent-eval` set (named with
  `--agent-eval FROZEN`, required), refuses OpenPII 1.5M until a maintainer commit records
  AI4Privacy's written confirmation in `training_sources.toml` (and then only with
  `--openpii-confirmation REF` repeating it), and writes the run's data manifest and a model card
  from `MODEL_CARD_TEMPLATE.md`. Nothing is downloaded or trained; `train` refuses.
- docs/ner-landscape.md consolidates the decision record for the PII-specific open models the
  NER bench measured: a verdict table with one row per measured configuration (and a row for each
  catalogued model not measured; license and training data, catalog status, `PERSON` recall,
  character leak, agent-traffic false positives per 50 KB, p50 per 500 characters, and what each
  is good for), a per-type table of recall and leak for addresses, dates of birth, usernames and
  account numbers, the bar items for weight provenance (pinned, safetensors or ONNX, no repository
  code, offline) and long-text coverage (windows and counters), and the decisions in plain words:
  the `hf` default stays `dslim/bert-base-NER` in 1.x, and the `gliner` default stays
  `urchade/gliner_small-v2.1` (it finds more names on published data; the Knowledgator models stay a
  configurable catalog option). Its section on LLM-based extractors now gives four reasons
  (threat-model inversion, latency, no portable recall guarantee, and prompt injection: the scanned
  text can instruct the detector) and describes the out-of-band roles built: the corpus teacher and
  the student-model recipe.
- docs/threat-model.md: "Contextual values: rules and models" (addresses, dates of birth,
  usernames, account numbers and passport and driver's-licence numbers stay outside the rules;
  a PII model adds best-effort coverage, measured on a generated corpus and published slices,
  never a guarantee), "Long text and what a model does not read", and residual-risk rows for
  contextual values, long text and the model supply chain (ONNX, offline loads, carried
  folders and their manifest, neutral catalog facts, the model-load policy seam).
- docs/troubleshooting.md entries for the `[detection.allowlist_by_type]` unknown-type error
  and the INFO line that renames NER keys, and for the NER bench: a crossed recall floor or
  leak ceiling or a structured regression, a malformed gate file, a missing `--config`, an
  unknown dataset or split.
- The README, docs/detection.md and config.example.toml describe the optional NER models for
  contextual types (the `hf` and `stanza` backends, a PII model example) and the bench that
  measures them; docs/quickstart.md and the user guide point to `llm-redact models pull`;
  docs/editions.md lists the NER backends and the free `models` commands in the core row;
  docs/dashboard.md names the `/status` `detection.ner` block and the NER gaps
  `llm-redact status` prints; docs/SBOM.md names the `hf` extra's transformers 4.56 floor.
- docs/playground-plan.md: a proposal, nothing built yet, for public online playgrounds linked from
  each repository: the llm-redact proxy running entirely in the visitor's browser under Pyodide, and
  a private, short-lived sandbox per visitor for llm-redact-pro, both with rule-category toggles.
  Its appendix lists detection gaps found while preparing samples (`belgian_nn`, `swiss_ahv` and
  `ipv6` miss a value that ends a sentence; `iban` misses the spaced paper format).
- docs/how-it-works.md shows NER off the event loop in a new animated `ner-prefetch`
  diagram; the `sequence-chat` and `security-gates` diagrams and the gate ⑤ row of
  docs/security-dataflows.md include it.
- docs/detection.md "How NER runs" walks one string through an NER backend (the
  `max_chars` gate, windows, the label policy, the type guard, part merging, rule toggles,
  overlap resolution) beside a new `ner-pipeline` diagram.
- docs/ner-bench.md gains the `ner-bench` diagram (datasets → adapters and label maps → the
  full pipeline → metrics → recorded gates → the CI jobs, beside the unchanged deterministic
  gate), and docs/CONTRIBUTING.md an "Adding an NER model or backend" checklist: license and
  lineage facts, catalog entry and pins, bench configuration, baselines, CI, admission,
  docs, troubleshooting entries, extras and diagrams.
- Docs: a `model-supply-chain` diagram (docs/detection.md "Model sources", docs/threat-model.md)
  shows where NER model weights come from — the model catalog's pins, `llm-redact models pull` or an
  opt-in startup download, the local cache, the offline checks, the model-load policy step (a
  plugin's `Registry.build_model_policy`, asked once a model's files are resolved and before its
  weights load; none in the Free core) and the load — and, beside it, the air-gap path of portable
  folders with a SHA-256 manifest verified inside the enclave, where the policy step runs too. The
  `architecture` diagram shows the local NER model files, the opt-in, startup-only Hugging Face Hub
  download and a dashed Pro box for llm-redact-pro's offline model bundles with their AI bill of
  materials and `[models]` policy (Team and above); docs/editions.md has a row for them; the README
  and docs/dashboard.md describe the box. docs/deployment.md gains "Provisioning NER models"
  (`models pull`, folders for read-only deployments, `allow_download`, the systemd unit's
  `ProtectHome=read-only`, the container's read-only root filesystem), and docs/troubleshooting.md
  the missing NER extra and spaCy/Stanza/Presidio model messages.

### Changed
- The `/llm-redact:status` agent command lists the NER posture lines (strings no model read
  because they were longer than `max_chars`, entities no backend can emit) among those it
  reports verbatim; the checked-in Claude Code plugin is re-rendered.
- `[detection.ner] score_threshold`, when present, must be a finite number greater than 0 and at
  most 1. A configuration error naming the key refuses 0 or a negative value, a value above 1,
  `nan`, `inf`, `true` or `false`, and text that is not a number (a number written as a string,
  `"0.5"`, is read as that number). At 0 every candidate span was redacted, and above 1 or at `nan`
  NER silently found nothing. A file with `score_threshold = 0`, which an llm-redact-pro editor
  older than 0.17.0 writes for an emptied field, now fails `serve --check`: see Upgrading.
- The `hf` backend decodes a BIO model whose tokenizer does not mark word pieces (SentencePiece,
  byte-level BPE: DeBERTa-v3, XLM-R, RoBERTa, ModernBERT) itself, word by word, instead of the
  transformers pipeline's token-level aggregation, which made every piece its own value
  (`kalyan-ks/ettin-68m-nemotron-pii` tags every piece `B-`: "Zbigniew Brzezinski" became one value
  per piece). WordPiece models (`dslim/bert-base-NER`, the default) keep the transformers pipeline,
  with word-level aggregation and windows (see Security). docs/ner-landscape.md has the
  measurements.
- The word decoder of the `hf` backend reads the text's own words: they are cut at blanks, quotes,
  brackets and `, ; : = | / \`, and each character of a script written without spaces (Chinese,
  Japanese kana, Thai, …) is a word of its own. A span also takes in the characters beside it that
  no word holds and that the model tags with its entity (a password's edge symbols, a MAC address's
  colons), but never a blank, a quote or a bracket: a quote inside a value goes upstream between the
  placeholders of its two parts (a residual, docs/threat-model.md). docs/detection.md "How NER runs"
  has the details.
- The `hf` backend loads every model in float32, whatever precision its checkpoint stores
  (transformers' default keeps it). On a CPU, `openai/privacy-filter`'s bfloat16 checkpoint loaded
  in float32 needed 28% less time per string (738 against 1,025 ms per 500 characters for the
  model alone), but float32 takes twice a 16-bit checkpoint's stored size in memory — about 6 GB
  of RAM for `openai/privacy-filter`'s 2.8 GB of weights, so a container or Helm memory limit sized
  for bfloat16 is too small. The one load serves the transformers pipeline and the llm-redact tagger
  alike. The `gliner` and `gliner2` backends are unchanged.
- The `hf` extra requires transformers 4.56 or newer (was 4.40): the float32 load passes
  the pipeline's `dtype`, which older versions refuse. The startup (`serve`, `serve
  --check`) and `llm-redact doctor` refuse an older installed transformers by name
  (`[detection.ner] backend = "hf" needs transformers >= 4.56 …`) instead of failing the
  model load with a bare `TypeError`.
- NER no longer runs on the event loop: for a JSON request body, a multipart upload (an
  upload inspector's extracted texts included) and a realtime client frame the proxy collects the
  strings a request's redaction will scan, runs the NER models over them on a worker
  thread (one request's batch at a time, each model locked per string), then redacts
  synchronously with those results, so other requests (and `/__llm-redact/healthz`) are
  answered while a large NER request is detected. What is sent upstream is unchanged
  byte for byte; a string the precomputed results lack is detected inline and counted
  (`inline_calls`, `prefetch_misses`). A detector that runs a model opts in with the optional
  attribute `heavy = True`, which every NER backend sets (`Detector` in `detection/base.py`).
- NER models are no longer downloaded unless `[detection.ner] allow_download = true`, and then
  only at startup (`serve`, `serve --check`). With the default `false` the `gliner`, `gliner2` and
  `hf` backends load from the local Hugging Face cache or a model folder, set the libraries' offline
  switches (`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`) before importing them, and a model that is not
  cached stops the startup with an error naming the model, its revision and
  `llm-redact models pull`. A reload, the dashboard editor's dry run and `llm-redact preview` never
  download: a reload naming an uncached model is refused and the running configuration kept. Model
  downloads were never listed among what leaves the machine (docs/privacy.md), so this fixes
  behaviour the documentation never allowed; docs/privacy.md and the per-channel table of
  docs/security-dataflows.md now list them (opt-in, startup only, the model id and revision, never
  request content), and docs/threat-model.md the NER model supply chain. Pinned revisions and
  caches: see Upgrading.
- NER model labels become placeholder types through one label policy for every backend
  (`detection/labels.py`, documented in docs/detection.md "Placeholder types from NER
  models"): labels are normalized (`B-PER` → `PER`, `"street address"` →
  `STREET_ADDRESS`) and synonyms fold into one type (`PER`, `FIRST_NAME`, `SURNAME` … →
  `PERSON`; `EMAIL_ADDRESS` → `EMAIL`), so one value gets one token whichever backend
  finds it. An `entities` entry that names a placeholder type (`PERSON`, `ADDRESS`,
  `EMAIL`, …) requests that type from every backend. Entries that name a model's own
  label (`PER`, `"job title"`) keep emitting that label, as before.
- The spaCy, Stanza and Presidio backends use the same label policy (spaCy and Stanza pipelines that
  label people `PER`: see Security). Presidio is asked for the entities that fold into a requested
  type (`EMAIL` asks for `EMAIL_ADDRESS`) and only for entities its analyzer supports;
  `PRESIDIO_TYPE_MAP` keeps its five pairs.
- A name or address an NER backend reports in parts ("Jane" `first_name`, "Doe"
  `last_name`) becomes one span when the parts are separated by one or two spaces, tabs
  or no-break spaces only, so a full name gets one `PERSON` token instead of two.
- GLiNER is prompted in natural language for a type request: `PERSON` sends "person",
  `ADDRESS` "street address", `EMAIL` "email address" (previously the type name itself).
  Other entries are still sent as written. Detections keep their type. A model the catalog records
  prompts for is sent those instead: Knowledgator's GLiNER-PII models are asked for "name",
  "location address", "dob", … (the int8 `-edge` model found 0.77 of the synthetic corpus's names
  with "name" and 0.27 with "person"), and a model folder takes the prompts of the model its
  `llm-redact-model.json` names.
- A model label that cannot be a placeholder type (it starts with a digit, or is longer
  than 28 characters) is no longer emitted: its tokens could never be restored.

### Deprecated
- An `[detection.ner] entities` entry naming a model's own label rather than a placeholder
  type keeps its own type in 1.12 but will fold into the shared type in 2.0.0 (`PER` →
  `PERSON`, `"phone number"` → `PHONE`, `EMAIL_ADDRESS` → `EMAIL` outside Presidio). Each
  affected entity logs a startup WARNING (`serve --check` included) and shows a `doctor`
  WARN row naming both types; write the type now (`entities = ["PERSON"]`) or keep the old
  one for good with `[detection.ner.labels] PER = "PER"`.

### Fixed
- docs/ner-landscape.md said the bench gates in-process overhead at about 1 ms.
  `python -m llm_redact.bench --latency --check` gates four deliberately generous p50 smoke ceilings
  (about ten times the healthy numbers) and reports the rest; docs/assurance.md says so.
- The `hf` NER backend's spans took in the blank before a word when the model's tokenizer is a
  SentencePiece or byte-level BPE one (DeBERTa-v3, ModernBERT): the placeholder swallowed the space
  before the value. Span edges now leave blanks out.
- `[detection.allowlist_by_type]` accepts the types NER entities are emitted as (`JOB_TITLE`
  for the GLiNER entity `"job title"`, which it refused) and reads a key that names an
  entity as written as the type NER emits for it (a `"job title"` key never matched).
  Every key valid before stays valid.
- A Presidio `entities` list naming nothing the analyzer supports failed every request
  (Presidio raises when asked only for unknown entities); it now stops the startup with
  an error naming what the analyzer supports, and unsupported entries beside supported
  ones are left out of the request.
- `[detection.ner] score_threshold` survives `llm-redact config show` and every config
  rewrite when `hf` is the only backend that emits confidences: the emitter wrote it only
  for `gliner` and `presidio`, while the parser accepts it for `hf` too (one shared
  `CONFIDENCE_BACKENDS` list now). An `hf`-only threshold was silently dropped, and the
  dashboard editor's round-trip check refused every save of such a configuration. The
  `[detection.ner]` `model` and `score_threshold` comments in config.example.toml and
  docs/detection.md left out the `hf` backend; they cover it now.
- A failed `hf` model load names its cause instead of always suggesting network access and
  disk space: `torch is not installed; install the hf extra` when torch is missing (it
  cannot run a model without it), else the model id and the exception type.
- The `hf` NER backend maps the exact text the request carried (`text[start:end]`), never
  the pipeline's decoded `word`, which can differ (casing, spacing, unknown-token marks):
  a restored value is always the one the user sent. An entity whose offsets fall outside
  the scanned string is skipped.
- The `hf` extra installs torch: transformers declares torch only as its own extra, so
  `uv sync --extra hf` used to install a backend that could not run any model. The extra now lists
  `torch>=2.6` beside transformers. `llm-redact doctor` FAILs an enabled `gliner`, `gliner2`,
  `stanza` or `hf` NER backend whose torch is missing, with the install hint. A CPU-only install
  takes torch from the PyTorch CPU index (docs/dependencies.md).
- The container image's `org.opencontainers.image.licenses` label names `AGPL-3.0-only`, the license
  `pyproject.toml` declares (it still said `MIT`), in the `Dockerfile` and in the release workflow
  (the published image carried metadata-action's GitHub-detected `AGPL-3.0`); a test keeps all three
  equal.
- `deploy/k8s-sidecar.yaml` named an image tag that was never published, so a pod applied from it
  could not pull its image; it now names this release's tag, and a test keeps it equal to
  `__version__`.
- A config dry run (`ProxyState.validate_config`, which the llm-redact-pro config editor runs
  before every save) no longer builds the detectors when `[detection]` did not change: the
  apply keeps the live ones, so the dry run loaded a second copy of every NER model per save.

## [1.11.0] - 2026-10-05

Access-control seams for role- and attribute-based policies. The access gate can now
authorize every request and realtime connection on its facts (provider, route, the model
the upstream runs, a Live setup frame's model), tighten detection per requester, decide
again after redaction on the value types a request carries, report posture lines in
`llm-redact status`, and reload its own policy files on SIGHUP. The policies themselves
(roles, Cedar and OPA/Rego) are llm-redact-pro's; llm-redact-pro 0.16 requires this release.

**Upgrading:** nothing changes for an unchanged configuration. Every new seam is optional
and inert without an access gate that implements it.

### Added
- Optional access-gate seam `authorize_content(request, content: plugin_api.ContentFacts)`
  (sensitivity-aware authorization; the policy is llm-redact-pro's): asked once for every
  forwarded HTTP request AFTER its redaction and BEFORE the `[audit] required` START row,
  the upstream authorizer, a routed plan's `begin()` and any upstream contact, with the
  same `AuthorizationRequest` `authorize_request` got (built alike without it) and the
  request's own value types and counts — `scanned` (False for pass-through, `detection =
  false` and body-less requests), `detected`, `warned`, `unscanned_parts`, `overridden`,
  `overridden_types` (the types and distinct-value counts an approved refusal override let
  through RAW, which `detected`/`warned` never show) and `exempt_blocks` (MCP blocks to a
  `[detection.mcp] exempt_servers` server, sent unscanned; 0 on realtime); never a value or
  a placeholder. On realtime: per client frame, after its redaction and
  before its send (the frame's own counts; the latest model-checked request on a Live or
  `session.update`-checked connection). A refusal is a recorded 403 / close 1008 (kind
  `authorization`); a fault, timeout or nonsense answer refuses with the core's text
  (bookkeeping stage `authorization`). A refused request's placeholders stay in the vault;
  a one-time refusal override it used is handed back. `/status` `access.authorizes_content`.
- Optional access-gate seams `reload(config)` and `validate_reload(candidate)`: every applied
  configuration reload (SIGHUP and a dashboard edit, even one that changed nothing) calls
  `reload` once, after the swap is live and stale realtime relays were revoked, so the gate
  re-reads its own policy files. A reason (the gate kept its previous policy) is logged at
  WARNING (escaped, cut to 200 characters), a fault or nonsense answer by type; both count
  under the new bookkeeping stage `gate_reload` and never fail the reload. The dashboard
  editor's dry run (`validate_config`) asks `validate_reload` and refuses an edit the gate
  refuses (or whose check fails). `/status` `access.reloads_policy`.
- `plugin_api.AuthorizationRequest.model_in_frame` (default False): a Gemini or Vertex Live
  upgrade, whose model the setup frame names, is asked about with `model=None,
  model_in_frame=True`; with the access gate's `authorize_request`, the core then asks again
  with the model the setup frame names (`models/{m}` as `m`, Vertex as the publisher model's
  id or `endpoints/{e}`, as the HTTP adapters report it) and `model_in_frame` False, before
  the frame reaches the session router's frame check, redaction or the upstream. The first
  client frame must be a setup naming a model and every later setup is checked alike; a
  refusal, a failed check, a setup naming none or a frame that is not JSON closes the
  connection 1008 (row 403, kind `authorization`), nothing of the frame sent. A connection
  revoked (reload, access) while an awaited answer runs forwards nothing more. Without the
  member nothing changes. On OpenAI and Azure realtime connections a `session.update` whose
  `session` carries `model` is checked the same way (a non-empty string asked about as
  `model`; any other value closes 1008); every other frame goes as before.
- An access gate's `status()` may report a `posture` list in the `/status` `users` block:
  short lines it wants shown as posture warnings (llm-redact-pro: roles in audit mode).
  `llm-redact status` prints each in its posture block (`--json` shows the list). The core
  sanitizes them: at most 8 non-empty strings, every non-printable character escaped, each
  cut to 200 characters; anything else is dropped, a `posture` that is not a list too.
- Two optional access-gate seams for role- and attribute-based access control (the policy
  itself is llm-redact-pro's; the core holds no user, role or group logic):
  - `authorize_request(request: plugin_api.AuthorizationRequest)`: the gate is handed the
    facts of every forwarded HTTP request (matched or pass-through) and every realtime
    upgrade — surface, provider, adapter, routing kind, method, path, the `model` the upstream
    runs as the matched adapter reads it (a body `model` only where the upstream reads it;
    the path's on Azure deployments, Gemini, Vertex, Claude on Vertex and Bedrock; a Gemini
    model always as its bare id, `models/` dropped, on the OpenAI-compatible surface too; on a custom
    provider the body's only when the client adds nothing before the OpenAI endpoint but an
    optional `/v1`, since a base path, deployment or router prefix it adds reaches the upstream
    and may select the model — such a base belongs in `upstream_base_url`; on realtime the
    `model` or Azure preview `deployment` query parameter; None when unknown),
    whether a credential the proxy holds is spent —
    after the routing plan, the scanned-body rule and the stored-object check (an
    unrecognized route before its body is read; a routing layer's local answer before it is
    given), and before the session, redaction, the `[audit] required` START row, the
    upstream authorizer and any upstream contact. A string refuses with that reason (a recorded provider-shaped
    403; realtime: close 1008); an exception, a timeout (5 s for an awaitable) or any other
    answer refuses with the core's own text. Without the member nothing is asked and no
    await is added; a member that is present but cannot be called refuses every request.
    With the member, a pass-through request carrying an HTTP method override is refused
    (400, like a matched route): the method the gate is told must be the one the upstream
    runs.
  - `detection_overlay() -> plugin_api.DetectionOverlay | None`: per-requester rule modes
    and extra deny strings that can only TIGHTEN the configured policy (warn < redact <
    block), applied to everything the request's redaction does (JSON bodies, uploads and
    their inspected text, every frame of a realtime connection): every character the
    configured policy redacts stays redacted and every configured block still refuses. An
    extra deny string is detected apart from the configured detectors: where it overlaps a
    value the configured policy redacts or denies, their union is redacted as one
    placeholder; it beats only a value the policy forwards as sent (warn mode, an approved
    refusal override). A block the overlay adds past the configured mode is final: no refusal
    override is consulted or used for it, and its refusal carries no code. Per detector type
    the stricter of the configured mode and the overlay's applies: an entry that is not
    stricter has no effect (logged once per distinct overlay, rule names and modes only) —
    never a refusal, so a reload that tightens `[detection]` cannot turn a role's former
    tightening into refused requests. An unknown rule name or a malformed value refuses the
    request (403 / 1008) instead of being dropped. Each distinct overlay is built once (at
    most 64 kept; a reload that changes `[detection]` drops them).
  - New local refusal kind `authorization` (`llm_redact_local_refusals_total`) and
    bookkeeping stage `authorization`; `/status` `access` reports `authorizes_requests` and
    `detection_overlays`.

## [1.10.0] - 2026-10-02

Observability, document extraction in the free core, and stricter upload reading.
The proxy now counts every response it generates itself and its own overhead apart from
the provider's time; document extraction moved here from llm-redact-pro and needs no
key; shared-database vaults give read-your-writes across replicas; refusal overrides
arrive, off by default; and uploads are read by content, with every part read one way
only. llm-redact-pro 0.15 requires this release.

**Upgrading** (behaviour that changed for an unchanged config):
- A BINARY file upload (PDF, image, archive) sent with the client's own key is now
  forwarded unscanned and counted (`unscanned_uploads_total`) instead of refused. Set
  `[detection] binary_uploads = "refuse"` to keep refusing them, or enable
  `[extraction]` to read them first. Under a credential the proxy holds they are still
  refused unless an inspection clears them.
- Uploads the proxy cannot read one way are refused `400` wherever redaction applies:
  ambiguous multipart part headers or boundaries, and a Gemini upload whose metadata
  part is not JSON. A recognized route carrying an HTTP method override
  (`X-HTTP-Method-Override` and similar) is refused `400`.
- Anthropic Files and Gemini Files uploads larger than `max_body_bytes` (default 10 MiB)
  are refused `413`; raise `max_body_bytes` for larger files.
- Shared-database vaults (`postgresql`, `mysql`, `oracle`, `dbapi`) default to
  `[vault] map_writes = "before_answer"`: an answer that records a Responses id, a
  stored-object owner or a Live handle waits for that write, at most
  `map_write_wait_seconds` (default 5). Set `map_writes = "background"` for the previous
  behaviour.
- `deploy/prometheus-alerts.yml`: `LlmRedactHighLatencyP95` is replaced by
  `LlmRedactHighProxyOverheadP95`, and `LlmRedactLocalFaultRefusals` is new; update
  routes or silences that name the old rule.
- Helm chart: the pod's `terminationGracePeriodSeconds` defaults to 90 in both modes,
  and standalone mode adds a 5 s preStop delay (`preStopSleepSeconds`).
- `[extraction]` is now a core section. Use llm-redact-pro 0.15 or later with this
  release.

### Added
- `llm_redact_local_refusals_total{kind,provider}`: every response the proxy generates ITSELF
  instead of forwarding the request (or, realtime, the connection or a frame) is counted once,
  under one of a fixed set of kinds (`metrics.LOCAL_REFUSAL_KINDS`, documented in
  docs/observability.md: `blocked_value`, `scanned_body`, `vault_fault`, `audit_unavailable`,
  `request_origin`, `upstream_fault` …); an upstream's own answer never is. Every
  `record_request` call states its `refusal=` (pinned by an AST test), conftest checks every
  request of the suite (through its answer's sending, a stream's finalizer included) and every
  realtime connection for at most one refusal with a status its kind answers, and a test
  enumerates each kind's end-to-end assertion. `/status` `local_refusals_total` (by kind),
  `llm-redact status` prints them.
- `llm_redact_proxy_overhead_seconds{provider}`: the proxy's own time per HTTP request — the
  request duration minus the waits on the upstream (send, answer headers and body, each
  streamed chunk, a routed retry delay) and on the client (its body, a stream's consumer).
- `llm_redact_audit_sink_batches_total{sink}` / `llm_redact_audit_sink_rows_dropped_total{sink}`
  (the sinks' existing counters), `llm_redact_map_write_queue_depth` (the vault's optional
  `map_writes_pending()`, new on the sqlite and RDBMS managers and `MapWriter.pending()`),
  `llm_redact_map_write_wait_timeouts_total{cause}` (`bound` / `stuck`; the bookkeeping stage
  `map_write_wait` is kept) and the info gauge `llm_redact_map_writes_mode{mode}`. `/status`
  `vault.map_writes_pending`, `vault.map_write_wait_timeouts_total`.
- `[vault] map_write_wait_seconds` (above 0, at most 60, default 5; restart-only with
  `[vault]`): the bound of a `map_writes = "before_answer"` wait, previously the fixed
  `MAP_WRITE_WAIT_SECONDS` (kept as the default). Parsed, emitted when not the default, in
  `/status` and doctor. A request-path wait: the Helm shutdown budget is unaffected.
- A plugin's own gauges: the access gate's OPTIONAL `metrics_samples()` (plugin_api, pinned in
  OPTIONAL_MEMBERS) is rendered on `/__llm-redact/metrics` under shape rules (an
  `llm_redact_` name no core family uses, at most 4 labels from `[a-z0-9_]` with no
  id-like run of 8+ hexadecimal characters holding a digit, a finite value, at most 256
  samples; keeping label values to fixed sets is the plugin's obligation), read in a worker thread bounded at 2 s, never two calls at once
  (scrapes arriving together share the call in flight until its bound, so an HA pair of
  Prometheus servers never loses the gauges or counts a fault);
  faults, timeouts and invalid samples count under the bookkeeping stage `plugin_metrics`.
  llm-redact-pro reports users and seats through it.
- The Helm chart sets the pod's `terminationGracePeriodSeconds` (new value
  `terminationGracePeriodSeconds`, default 90, both modes; in sidecar mode it covers the
  whole pod, the tool container included). Kubernetes' default of 30 s could SIGKILL the
  proxy while the off-machine audit sinks were still doing their final flush (up to 45 s),
  before the audit database and the vault closed — losing the sinks' in-memory START/AMEND
  rows. 90 s = the proxy's bounded shutdown steps after the request drain (57 s: map-write
  drain, sink flush deadline + cancel grace, the vault close's drain and thread join) plus
  33 s for requests still running; the pod still goes away as soon as the proxy exits. The
  render fails on anything but a non-negative integer; an absent value (`helm upgrade
  --reuse-values` from a release made before it existed) renders the default 90, so such
  an upgrade still renders and never falls back to 30 s. NOTES warns below 57 s. The
  chart test recomputes the budget from the proxy's constants. docs/deployment.md and
  docs/resilience.md ("Shutdown order") now quote the budget (drain plus ~60 s, was ~50 s).
  The plain manifest `deploy/k8s-sidecar.yaml` sets the same 90 s. In standalone mode the
  chart also renders a `preStop` delay (new value `preStopSleepSeconds`, default 5, 0 = no
  hook, validated like the grace period, absent = 5): the proxy keeps serving while the
  Service's endpoints stop routing new connections to a terminating pod, so a rolling
  update no longer refuses a few connections; it counts against the grace period, and the
  NOTES warning counts it.
- `[vault] map_writes = "background" | "before_answer"` restores cross-replica
  read-your-writes for the durable maps. With `"before_answer"` — the default for the
  shared-database backends (`postgresql`, `mysql`, `oracle`, `dbapi`) — an answer whose
  bookkeeping recorded a Responses chain, a stored-object owner or a Live resumption
  handle waits until that write landed before the client gets the id: a buffered
  answer before it is returned, a stream before the event (SSE), line (NDJSON) or frame
  (eventstream) that recorded it, a realtime server frame (a Live handle) before it is
  sent. The write still runs on the vault's writer thread; the proxy awaits its
  completion future (`vault_writer.awaited_writes`), so the event loop and every other
  request carry on, and only answers that recorded something wait. The wait is bounded
  (5 s): past it the bytes go out anyway — only lag, never a wrong value — counted under
  the new bookkeeping stage `map_write_wait` and logged once per episode (never an id);
  while the write a timed-out wait gave up on is still stuck in the writer (a hung
  database), later answers are sent at once (counted), so one answer per episode pays
  the bound;
  a failed write releases it at once; an overflowed write is not waited for.
  `"background"` (the default for sqlite and memory) keeps the previous behaviour. The
  effective mode is in `/status` (`vault.map_writes`; `"synchronous"` for the in-memory
  vault, which has no background writer), `llm-redact status` and `llm-redact doctor`; restart-only with the rest of `[vault]`. Deployment docs and the
  Helm NOTES no longer ask for session affinity on a shared RDBMS vault.
- The vault's durable maps are written off the event loop: the Responses chain rows,
  stored-object owner records and Live resumption handles the proxy (and
  llm-redact-pro) records after the provider answered go to one background writer
  thread per sqlite / RDBMS vault manager (`vault_writer.MapWriter`, its own
  connection, submission order), so a slow disk or a remote database round trip never
  stalls other requests. Until a write lands every lookup answers from the writer's
  in-process overlay (a `previous_response_id` or a Live resumption right after the
  answer is served as before); a whole-session delete erases its sessions' queued
  and in-flight writes without ever waiting for the writer; a failed write reads as unknown, counted under its stage (`response_id`,
  `object_ids`, `handle_map`) and logged once per outage by exception type; at most
  10,000 writes wait (past that a record is kept in memory only, counted — after a
  restart it reads as unknown, refused or sealed, never a wrong value); shutdown waits
  up to 5 s for queued writes before the vault closes and counts what is left, logging
  its number only. Read-your-writes holds within one process: replicas sharing a vault
  see a record once its write landed (normally milliseconds; a follow-up reaching
  another replica sooner is refused or sealed — docs/deployment.md and the Helm NOTES
  recommend session affinity). New OPTIONAL vault-manager members `write_maps_in_background()` and
  `drain_map_writes(timeout)` (documented on `plugin_api.VaultManager`). See
  docs/resilience.md "Durable map writes off the event loop".
- A durable Live resumption handle map for plugins: the sqlite and RDBMS vault managers
  offer the OPTIONAL members `record_handle_session(handle_digest, session_id, *,
  replaces=())` and `lookup_handle_session(handle_digest)` (documented on
  `plugin_api.VaultManager`; llm-redact-pro uses them so a Gemini / Vertex AI Live
  resumption handle survives a restart and works on every replica sharing the vault).
  Only the plugin's digest of a handle is stored, never a handle. A new table
  (sqlite `handle_sessions`, RDBMS `llm_redact_handle_sessions`) is created on open; an
  RDBMS user that may not create it refuses to start naming the table, its DDL and the
  privileges it needs (`SELECT, INSERT, DELETE`: every whole-session delete empties it;
  each missing RDBMS table's refusal now names its grants).
  Rows are trimmed in insertion order (a 64-bit counter), never by timestamp: each
  session keeps its newest 1,024, and beyond 10,000 rows in all only rows of sessions
  holding no mappings go, so another session's traffic never strands a live session's
  newest handles; the
  `replaces` digests (the same connection's superseded handles, same session only) are
  deleted in the write's own transaction. Every whole-session delete (TTL prune, `POST
  /__llm-redact/sessions/prune`, `llm-redact sessions prune`, `SessionStore.forget`)
  removes the session's rows in its own transaction, so a handle into a
  pruned-and-recreated session is unknown. A fault is contained: a failed write records
  nothing, a failed read answers None (counted as `bookkeeping_errors_total{stage=
  "handle_map"}`, logged once per outage by exception type; reads and writes are separate
  outages, so failing writes beside working reads never log a false recovery). The
  in-memory manager keeps no durable map (its members record nothing and answer None).
- `WriteAheadAudit` (re-exported from `plugin_api`) documents an OPTIONAL member
  `amend(token, entry) -> None`, read once at startup via `getattr`. With `[audit]
  required`, an upload whose binary parts go to the upload inspector writes its START row
  before the inspection; when the redaction then finds values (or the request passes on
  an approved override), a log with `amend` has that START row amended with the counts
  and the marker before any upstream contact, instead of a second START row: the
  request keeps one START row, which its END row finalizes. An amendment that cannot be
  committed refuses the request with the same provider-shaped 503 as a START row that
  cannot be committed, before anything is sent, and its row ends the START row. The
  member is synchronous: one answering an awaitable (an `async def amend`) is closed
  unrun and refused the same way, never taken as a durable amendment. A log
  without the member keeps the previous two-START-row behaviour. `ProxyState.amend_audit`
  is the capability a plugin can probe.
- Document extraction is now part of the free core: `[extraction]` (docs/extraction.md)
  reads binary uploads — PDFs, Office/OpenDocument files, markup, RTF — as text in an
  isolated, resource-limited worker process per file, so the proxy scans them before
  anything is sent (a value found refuses the upload; a complete clean reading sends the
  file byte-identical). It moved here from llm-redact-pro unchanged in behavior; the
  Pro-tier requirement is gone. A core config section (restart-only, emitted by `config
  show`), built through `Registry.build_upload_inspector` (a plugin may still replace
  it; an enabled section for which the registered factory builds no inspector refuses
  to start). PDFs need the new `extract` extra (`pip install
  "llm-redact-proxy[extract]"`, pypdf); doctor gains value-free `extraction` rows.
- Cloud OCR services for `[extraction]`: AWS Textract (`kind = "textract"`, SigV4 with
  the core's own signer, credentials from named env vars), Google Document AI
  (`documentai`: an access token from a named env var, or a service-account key file —
  RS256 JWT with the `crypto` extra), Azure AI Document Intelligence
  (`azure_docintel`: `:analyze` then its operation polled, bounded by the service's
  timeout). Each requires `trusted = true` and https; any failure is no reading. A
  cloud reading counts as complete only when the pages it analyzed equal the file's
  own page count (a PDF the local extractor opened; one for a single-image PNG, JPEG
  or BMP) — Azure's free tier silently reads only the first two pages.
- Convert mode, opt-in (`[extraction] convert = true` or a list of classes): an
  upload whose binary file holds values to redact, read completely, is sent as its
  REDACTED extracted text (`text/plain`, file name `.txt`) instead of being refused —
  on routes whose provider takes a text file for the upload (OpenAI/Azure/custom Files
  with purpose `assistants` or `user_data`, container files, Anthropic Files), under a
  credential the proxy holds only with `proxy_credential`. The model sees text, not the
  original file. New outcomes `converted`/`converted_refused`; a `status` posture line.
- The container image ships the `extract` extra, so `[extraction]` with its default
  formats (pdf included) runs in it.
- `plugin_api.UploadPart.extension` (the file name's lower-cased extension, `""` when
  the part's names disagree) and `plugin_api.Inspection.convert_text`; the extractors
  treat an extension naming another format than the file's bytes as incomplete.
- Refusal overrides (`docs/overrides.md`), **off by default**: an operator
  opts in with `[overrides] enabled = true` (restart-only). With them on, a
  detection refusal carries a single-use code:
  `to allow: llm-redact override CODE --once | --always`.
  The refusals that carry one are a block-mode value (HTTP 400, and a
  realtime close 1008 with the code in the reason), values found in an
  inspected binary upload, a verbatim identifier field that would be
  redacted, a plain-text body (never one a JSON reader could take for a
  request: invalid UTF-8, a body opening with `{` or `[`, multipart or form
  data carry no code), and a binary upload part under
  `binary_uploads = "refuse"` (the last two only with the client's own key).
  The requester approves it:
  - `llm-redact override CODE --once|--always` shows the refusal and reads a
    confirmation typed on the controlling terminal (never stdin; it refuses
    without a terminal);
  - or the llm-redact-pro dashboard's buttons, through the new guarded
    endpoints `GET /__llm-redact/overrides` and
    `POST /__llm-redact/overrides/approve|revoke`. The POSTs need a person
    signed in to the dashboard through the access gate's browser sign-in
    (`AccessGate.browser_signed_in`, below); an API key or per-user key the
    gate admits is not one, and without a browser sign-in they answer 403.

  The terminal confirmation guards against an accidental approval, not
  against local software: an agent with a shell running as the operator can
  type the confirmation into a pseudo-terminal it opens.

  `--once` passes the next matching request of the same requester, consumed
  atomically. `--always` is an allowlist entry for the exact values and
  types (a route rule for the body kinds) until `llm-redact override revoke`.
  `llm-redact override list` shows pending codes and rules without values.
  Approvals are bound to the requester: the access gate's admitted subject,
  else the local operator. A named user's refusal carries a code only when
  the gate's new optional `AccessGate.approves_overrides(subject)` says they
  can approve (in the dashboard); its hint then names the dashboard. An approved value is FORWARDED unredacted, like
  warn mode. Every use is marked `override: once|always` on the recent,
  events and audit rows (new `AuditRecord.override` field). Uses are counted
  in `/status` `overrides` and `llm_redact_overrides_used_total{kind}`, a
  `status` posture line and a `doctor` WARN.

  Deny strings, access control, request origin, target checks, anything under a credential
  the proxy holds, framing refusals, size caps and vault faults never carry
  a code. The store is a 0600 sqlite file (`$XDG_DATA_HOME/llm-redact/overrides.db`)
  that holds HMACs of values and hashes of codes, never either in the clear.
  New restart-only `[overrides]` section (`enabled`, default `false`; `ttl_minutes`;
  `path`).

  Off (the default), every detection refusal is final — no code and no override
  hint (HTTP and realtime close reasons, the local operator and named users alike),
  the proxy opens and writes no override store, and approvals a store kept from an
  earlier opt-in are inert (never applied; they apply again once overrides are turned
  back on). `/__llm-redact/overrides*` answer a local 404 naming `[overrides] enabled`;
  `llm-redact override CODE` exits 1 naming the setting and touches nothing;
  `override list` still prints what the store holds (value-free) with a line saying a
  proxy on that config applies none of it, and exits 1; `override revoke ID` still
  drops the record (a revocation only narrows: clearing an inert rule never needs a
  window with every kept rule live) and exits 1 the same way — each names the config
  file it read (or that it found none) and points at `--config PATH`, never claiming
  what a proxy started with another file does; a config the command cannot parse
  exits 2; `/status` reports `{"enabled": false}`; `doctor` prints an informational
  line, or a WARN while the store still holds approvals.
  - A verbatim field is now checked with `Redactor.scan_text` (detection
    only). A refused field no longer issues placeholders or counts detections
    for the value it refuses.
  - New `providers.base.UnscannedBinaryFile`, the `UnredactableRequest`
    subclass for an unscannable binary part.
  - `Redactor.with_overrides`.
- Upload inspection seam (`plugin_api.UploadInspector`, `UploadPart`, `Inspection`;
  `Registry.build_upload_inspector(config, tier)`, Free default None): a plugin
  (llm-redact-pro's document extractors) reads each BINARY file part of an upload as
  text, awaited before redaction on every upload route the core redacts (OpenAI,
  Azure, custom and container `…/files`, Anthropic's and the Gemini API's Files
  uploads), bounded by the core (16 parts, 4 at a time, the inspector's size limit,
  one deadline capped at 300 s; what still runs is cancelled). The extracted text is
  scanned with the live detectors without issuing placeholders
  (`Redactor.scan_text`: allowlists, modes and deny strings apply): a block-mode
  value blocks, any value that would be redacted refuses the upload (400, naming its
  types — the file cannot be rewritten), a warn-mode value is counted and forwarded.
  A COMPLETE reading that scans clean sends the file byte-identical — with the
  client's own key always, under a credential the proxy holds only when the
  inspection allows it; anything else (no text, an incomplete clean reading, a
  timeout, a fault) keeps the unscanned-binary rules. New `/status`
  `inspected_uploads_total` and `upload_inspector`,
  `llm_redact_inspected_uploads_total{provider,outcome}` (`clean` counts only parts
  of an upload handed to the upstream; a clean part of an upload refused before that
  is `clean_refused`), a `llm-redact status` posture line for clean forwards. Every
  part's headers (file names, transfer encodings, charsets, a header block every
  reader finds) and every scanned part's format (a form field that is not UTF-8 text,
  a JSONL line nesting too deep, the Gemini upload's metadata) are checked before any
  part is inspected, so an upload the redaction would refuse for its form is never
  handed to the inspector; with a rule in block mode, so is every string the
  redaction will scan (file names, form fields, text and JSONL files, the Gemini
  metadata) for a block-mode value, read-only and under its own `max_body_strings`
  count. What needs the redaction itself — `max_body_strings` without a block-mode
  rule, a sealed session, placeholder exhaustion, a vault fault — the upstream
  authorizer and a routing budget refusal can still follow the inspection; no upstream
  configured, a routing layer's local refusal and the `[audit] required` START row come
  before it (see Changed). A clean scan covers the extracted text only.
- `[detection] binary_uploads = "forward" | "refuse"` (default `"forward"`, hot):
  `"refuse"` keeps refusing binary uploads under the client's own key too. Forwarded
  binaries are surfaced: /status `unscanned_uploads_total`,
  `llm_redact_unscanned_uploads_total{provider}` (Grafana panel), a `llm-redact
  status` posture line when nonzero, and a doctor line stating the setting.
- Optional `SessionRouter.response_observer(context) -> ResponseObserver | None`
  (`plugin_api.ResponseContext`, `plugin_api.ResponseObserver`): a plugin observes
  upstream answers read-only and provider-neutrally. Told the adapter, method, path,
  status, content type, the request body as sent upstream, the session and whether a
  proxy-held credential was spent, its callable receives each JSON value of the
  answer as the PROVIDER sent it (placeholders only, each its own parse): a buffered
  JSON body once, SSE per event, NDJSON per line, AWS eventstream per frame (realtime
  is not observed). Faults are contained as bookkeeping stage `response_observer`
  (type-only log, the answer delivered unchanged); a router without the member costs
  one attribute test per answer.
- Open realtime relays and dashboard live-events streams now end when their admission
  ends. An access gate may close them at once through the optional
  `AccessGate.bind_connections(control)` (`plugin_api.ConnectionControl`:
  `close(subject=, grant=, reason=)`, thread-safe), and the core re-checks each open
  connection's optional `Admission.recheck` every `recheck_interval` seconds (gate
  member, 5..3600, default 30), failing closed: a check that raises, times out or
  answers anything but a bool, None or a string closes the connection. A WebSocket
  closes 1008 with the gate's reason (upstream 1000); an events stream ends.
  `Admission.grant` is an opaque key the core never logs or reports. New `/status`
  `connections` block, `llm_redact_connections_closed_total{cause}`, bookkeeping
  stage `recheck`. Streaming HTTP answers are not cut (each answers a request that
  was admitted).
- Optional `SessionRouter.realtime_frame_refusal(adapter_name, path, frame, *,
  identity, session_id) -> str | None`: the realtime twin of `object_access_refusal`.
  A router with it is asked, synchronously, for every client frame of a realtime
  connection that parses as JSON (text or binary; OpenAI Realtime, Azure, Gemini
  Live, Vertex Live; every mode; `detection = false` included) before the frame is
  redacted, numbered or sent, in the connection's own context. A string closes the
  connection 1008 with that fixed reason (cut to 123 bytes), recorded as a 403 —
  nothing of the frame reaches the upstream or the vault; an exception or a malformed
  answer closes it 1008 with the core's reason, counted as bookkeeping stage
  `realtime_frame` (type-only log). While a router checks frames, a frame nesting
  JSON too deep is refused on every connection, a non-JSON one under the proxy's own
  identity even with `detection = false`, and `detection = false` sends the checked
  value re-serialized. Each frame is still parsed once. A router without the member
  costs one attribute test per connection.
- Optional `SessionRouter.realtime_server_frame(adapter_name, path, frame, *,
  identity, session_id) -> None`: the server-side twin of `realtime_frame_refusal`.
  A router with it is handed, synchronously, every UPSTREAM frame of a realtime
  connection that parses as JSON within the proxy's JSON bound (all four realtime
  adapters, text or binary, every mode, `detection = false` included) as its own
  parse of the provider's bytes — placeholders, never a restored value — BEFORE the
  frame is restored or sent to the client, in the connection's own context. It is
  read-only: the return value is ignored and nothing it does to its parse reaches
  the client; an exception is contained (bookkeeping stage `realtime_server_frame`,
  type-only log) and the frame delivered. llm-redact-pro uses it to record whose
  Gemini/Vertex Live session a `sessionResumptionUpdate` handle belongs to. A router
  without the member costs one attribute test per connection and no parse.
- The Gemini API's Batch Mode beyond the create is recognized, so a credential the
  proxy holds (a routed operator key) may reach it: a batch's status
  (`GET /v1beta/batches/{id}`, the name the create answers with) and the batch list
  restore the display name and a finished batch's INLINED responses; cancel and
  delete are redact-only; `models/{m}:asyncBatchEmbedContent` is redact-only and
  tracked like `:batchGenerateContent`. No batch route carries the system note.
- The Gemini API's Files API is recognized: the single-request upload
  (`X-Goog-Upload-Protocol: multipart`, a `multipart/related` body) and the
  metadata-only create are redacted part by part: the upload's first part, the file's
  metadata, as the create's JSON body (see Fixed), every other part with the OpenAI
  Files upload's content policy (read as a file by its content; a binary file forwarded
  unscanned only with the client's own key under `binary_uploads = "forward"`,
  counted in `unscanned_uploads`); a file's metadata and the file list restore each
  `displayName`; the download (`…:download`, `/download/v1beta/…:download`) is
  restored like an OpenAI file download; delete is redact-only. A RESUMABLE upload's
  start is refused (403) under a credential the proxy holds — its upload URL would
  carry the file's data to Google unread, as the proxy's principal — and an
  `X-Goog-Upload-URL` answer header is never relayed there; data chunks and the raw
  protocol stay pass-through (the client's own key only).
- Anthropic's Files API (beta, a request carrying `anthropic-version` alone) is
  recognized: the upload uses the OpenAI Files upload unchanged, every file object's
  echoed filename is restored (upload answer, list, metadata), a file's content is
  restored like an OpenAI file download, delete is redact-only.
- Optional adapter hooks: `listing_item_id` (a listed item's id: `id`, Gemini
  `name`), `multipart_boundary` (a route reading another multipart type),
  `proxy_credential_refusal` (a recognized protocol never served with a proxy-held
  credential: recorded 403) and `capability_response_headers` (never relayed under
  one). `openai.rehydrate_text_file` is the one file-download restoration.
- OpenAI fine-tuning jobs, vector stores and code interpreter containers are
  recognized (OpenAI, both Azure families — containers on the v1 API only — and
  custom providers), so a routed operator key or cloud identity may reach them.
  Fine-tuning: job `metadata` redacted and restored in every echo, event messages
  restored, checkpoints recognized. Vector stores: `name`, `description`,
  `metadata`, file `attributes` (a caller-keyed map, now walked like `metadata`),
  search queries and filter values redacted; echoes, search results and a file's
  parsed content restored. Containers: `name` redacted and restored, container
  file uploads read by content like `/v1/files` uploads, downloads restored like a
  Files API download. New adapter hooks `verbatim_fields` and `label_fields` with
  `providers.base.prepare_route_request` as the proxy's redaction entry point:
  identifier fields the provider uses exactly as sent (a fine-tune `suffix`, which
  becomes part of the model name; training/validation file ids; W&B
  `integrations`; the file ids of a store, attach, file batch or container; a
  search filter's attribute `key`) are scanned but never rewritten — a value that
  would be redacted there refuses the request (400); label fields under a
  structural key (a store's or container's `name`) are redacted and restored.
  Created stores, containers and container files are reported to a session router
  (so is the container a Responses code interpreter call ran in), and the job,
  store and container lists are listings it attributes per item. Checkpoint
  permissions stay pass-through, and the Uploads API stays unrecognized (a part is
  an opaque byte range; documented in docs/api-coverage.md).

### Changed
- `deploy/prometheus-alerts.yml`: `LlmRedactHighLatencyP95` read the END-TO-END request
  duration — which includes the provider's own time and a stream's length — and fired on
  ordinary LLM traffic. It is replaced by `LlmRedactHighProxyOverheadP95` (p95 of
  `llm_redact_proxy_overhead_seconds` above 0.25 s for 10 minutes); new
  `LlmRedactLocalFaultRefusals` (critical) pages on `audit_unavailable`/`vault_fault`
  refusals. The Grafana dashboard relabels the duration panel as end-to-end and adds proxy
  overhead, local refusals by kind and the map writer panels. docs/observability.md
  wrongly said the duration excluded upstream time; it now says what each measures.

- The Helm chart's NOTES no longer say Kubernetes needs a Team-tier license (the FOSS
  core is ungated there, as everywhere: a license key matters only to llm-redact-pro
  subsystems), nor that a non-loopback bind is Pro; values.yaml's license and
  ServiceAccount comments say the same.
- Shutdown drains the audit trail in order: the off-machine audit sinks' final flush now
  runs while the audit database is still open (after the server has drained its
  in-flight requests), so the END rows spooled since the last upload ship at shutdown
  instead of waiting for the next start; the audit database closes after it and the
  vault last. The flush is bounded: both sinks share one 45 s deadline (above the sinks'
  own 30 s upload timeout, so a slow but working store is never cut short), a flush still
  running is cancelled (its unshipped rows stay in the database for the next start)
  and one ignoring the cancellation is abandoned after a second, so a hanging store
  never keeps the databases from closing (the process exit still waits for such a
  flush until the supervisor's kill: the event loop's teardown awaits it). A failing
  final flush, a router or access gate whose close fails, or a sink flush loop that
  had died, is logged by exception type and no longer cuts the rest of the shutdown
  short (docs/resilience.md, "Shutdown order").
- `serve` ends the dashboard's open `/__llm-redact/events` streams as shutdown starts:
  the server waits for every open response before the application's shutdown runs,
  and that stream never ends on its own, so an open dashboard kept a SIGTERM from
  ever reaching the audit sinks' final flush and the database closes (the supervisor
  killed the process instead).
- CI: a new `rdbms` job runs the RDBMS vault's real-server tests (the store battery,
  the Live resumption handle map and the background map writer) against PostgreSQL 16 and MySQL 8.4 service
  containers; before, no DSN was set anywhere and those env-gated tests always skipped.
  `LLM_REDACT_TEST_REAL_DB_REQUIRED` makes a missing DSN fail the job instead of
  skipping it.
- Docs and the `llm-redact status` posture line now describe the required-mode audit
  sinks as llm-redact-pro ships them: END, interrupted and classic rows spool from
  the audit database and are never dropped, while the START and AMEND rows the sinks
  also ship travel through a bounded in-memory buffer (lost on a crash, a kill or a
  failed final upload; past 10,000 queued rows dropped oldest-first, counted in
  `rows_dropped`, which the posture line now calls "not uploaded in time"). The
  `browser_signed_in` contract and docs/overrides.md say a gate may count an
  administrator's browser-presented client certificate as a person's sign-in.
- `llm-redact override revoke ID` exits 0 when it revoked the record while refusal
  overrides are off in the config it read (it still prints the off note on stderr); it
  exits 1 only when nothing was revoked (an unknown id, a missing store) or on an error.
  `override list` and `override CODE` keep exiting 1 while overrides are off.
- The refusal-override hint names the proxy's config file when the proxy was started
  with an explicit one (`serve --config PATH`, or `LLM_REDACT_CONFIG`) that the CLI's
  default search (the XDG file, else `/etc/llm-redact/config.toml`) would not find:
  `to allow: llm-redact override --config PATH CODE --once | --always` (absolute,
  shell-quoted), so the command reads the same config file as the running proxy (the
  same override store when that file's `[overrides] path` is absolute; an unset, `~` or
  relative path resolves against each process's own home or working directory). A
  realtime close reason carries the path only when the reason still fits 123 bytes (else
  the plain hint); a path that is not UTF-8 is never put in a hint. Logs are unchanged.
- `redactor._resolve_overlaps` finds each candidate's deny-span overlap with
  `bisect_right` over the chosen deny spans' ends (same results): the old forward walk
  had a mutant that never terminated, costing the mutation job about half an hour.
- docs/extraction.md says what a Document AI service configured with `token_env`
  does when its static token expires (it is never refreshed): that service fails
  closed — no reading — until the operator rotates the token and restarts the proxy.
- An upload whose binary parts go to the upload inspector is now refused BEFORE the
  inspection — never after it — for what refuses it whatever the redaction finds: a
  provider with no upstream configured (the 502), a routing layer's local refusal, and
  a `[audit] required` write-ahead START row that cannot be committed (the 503). For
  such an upload the START row is written right before the inspection (with no
  detections; the END row carries the request's own). When the redaction then finds
  values — warn-mode values are forwarded — a second START row carrying the counts is
  committed before any upstream contact and the early row is ended (status none, no
  detections), so the record durable before contact always says what leaves (its
  failure refuses 503); such a request has two START rows. Every refusal after the
  inspection — a value found in the file, a block, the upstream authorizer, a routing
  budget, a send that fails — is its END row; a way out that records nothing still
  closes it, so START and END rows stay paired. The upstream authorizer stays after
  the inspection (it signs the final, redacted bytes). Requests without an inspector,
  and uploads with no binary part to inspect, keep the previous order. These refusals
  no longer count an inspected part as `clean_refused`: nothing is inspected.
- The stored-object check (`SessionRouter.object_access_refusal`, llm-redact-pro's named
  users) now sees the METADATA part of the Gemini API's single-request upload
  (`POST /upload/v1beta/files`, a `multipart/related` body): it is handed that part's
  JSON object — what Google reads as the create's body, a chosen `file.name` included —
  exactly as it is handed the metadata-only JSON create's body, before anything is
  sent, under the client's own key and a credential the proxy holds alike. It is read
  like a JSON body (strict UTF-8, repeated keys last-wins, at most 128 levels deep); a
  metadata part repeating a key is sent re-serialized, exactly as checked (only its JSON
  text is rewritten: an empty header block's CRLF, whitespace and a byte-order mark
  around it stay, so the part keeps its shape). Metadata the
  check cannot read (lenient or non-UTF-8 JSON, a transfer encoding, a foreign charset,
  no JSON metadata first) is refused 400 under a credential the proxy holds and, with
  the client's own key, wherever redaction applies; only with `detection = false` and
  the client's own key does it go out unchecked, as an unparseable JSON body does.
  New adapter hook `ProviderAdapter.upload_metadata_boundary`.
- Multipart part headers are read with one reading only: a header line carrying a
  bare CR or LF (or any other control but a tab) is refused like any other ambiguous
  header, since a reader accepting a bare LF as a line break ends the header block
  there and reads what follows as the part's content — a Gemini upload's metadata (a
  chosen file name) the stored-object check never saw, or file lines redaction never
  scanned. Such an upload is refused 400 wherever redaction applies and under a
  credential the proxy holds, on every multipart route. So is a part with no header
  block that does not open with an empty one (see Fixed).
- A multipart request's boundary is read only when its Content-Type has one reading:
  a repeated `boundary` parameter (`boundary=a; boundary=b`, which a reader taking
  the last one parses with `b`), a quoted value holding `;` or an escape (which a
  naive split reads differently), a control, or a boundary outside the RFC 2046
  characters now leaves the body unreadable, so it is refused 400 wherever redaction
  applies and under a credential the proxy holds, like any other multipart body the
  proxy cannot parse. A non-ASCII boundary used to be read with its non-ASCII
  characters dropped. Applies to form uploads and the Gemini API's multipart/related
  upload alike.
- The Gemini API upload's metadata part is read as JSON only when it declares
  `application/json` (parameters allowed) or no type at all: a first part declaring
  another type is metadata the check cannot read (a server parsing by the declared type
  could read a form-encoded `file.name=…` out of a strict-JSON string), and a
  `multipart/related` naming its root part with `start` (the metadata then need not be
  the first part) is a body llm-redact cannot read. Both are refused 400 wherever
  redaction applies (the metadata is redacted as the value the check reads — see
  Fixed) and under a credential the proxy holds; with `detection = false` there, the
  declared type only where a session router's stored-object check reads the upload
  (llm-redact-pro).
- File uploads (OpenAI/Azure/custom `…/files`) are read by CONTENT
  (`upload_content.classify_file`): JSONL is redacted per line as before, any other
  text file (UTF-8, or UTF-16/32 with a BOM) is redacted as one text and re-encoded as
  it came, and a BINARY file (a PDF, image or archive — a known signature or a NUL
  byte means binary even when the bytes decode) is no longer refused under the
  client's own key: it is forwarded UNSCANNED, its file name still redacted, and
  counted. Under a credential the proxy holds (cloud identity, a routed operator key)
  a binary file is still refused 400 — unless an upload inspector cleared it (see
  Added: only when the inspection allows that credential). Downloads of text files
  (`GET …/files/{id}/content`) are restored line by line; binary downloads are
  untouched.
- Recognized upload routes are capped by `max_body_bytes` (default 10 MiB):
  Anthropic Files and Gemini Files uploads over the cap sent with the client's own
  key used to pass through unscanned and are now refused 413 — raise
  `max_body_bytes` for larger files.

### Fixed
- `[audit] required`: the write-ahead log's `begin` and `finalize` are synchronous, like
  `amend`. An `async def begin` returned a coroutine that counted as a valid START-row
  token, so the request reached the upstream with no START row ever written. A member
  declared `async def` (`begin`, `finalize` or `amend`) now refuses `[audit] required`
  at startup (a ConfigError naming it, reported by `serve --check`); an awaitable
  answer from a synchronous `begin` is closed unrun and refuses the request with the
  provider-shaped 503 of a START row that cannot be committed (HTTP, and realtime
  accept-then-close 1011, recorded, before any upstream contact). An awaitable answer
  from `finalize` is closed unrun and logged CRITICAL by type like any other END-row
  fault (no "never awaited" warning). A pending asyncio Task or Future answered by
  either is cancelled, so its write never lands after the refusal (an orphan START row
  for a request that never left) or after the CRITICAL line. docs/resilience.md and the
  `WriteAheadAudit` docstring say so.
- Document extraction on macOS and Windows: macOS ignores the worker's address-space
  limit (`RLIMIT_AS`) and Windows has no resource limits (the worker also failed to
  start there: no `resource` module, no `SYSTEMROOT` in its scrubbed environment), so
  a large file was read with unbounded memory. Where the limit is
  not enforced, the worker is now never handed a file larger than a quarter of
  `[extraction] worker_memory_mb` (counted `memory_unenforced`, nothing read: the
  file keeps the unscanned-binary rules).
- An upload refused for a form field that is not UTF-8 text or a JSONL line nesting
  too deep had its binary parts handed to the upload inspector first (which may send
  them to an extraction service): those format checks now run before the inspection,
  with the header checks. The CHANGELOG and docs claimed more than that: they now state
  which refusals can still follow an inspection (see Added).
- An upload refused for a block-mode value in another part or in a file name (an
  address in a PDF's name, a text file or form field beside it) had its binary parts
  handed to the upload inspector first. With a rule in block mode, every string the
  redaction will scan is now checked for one before any part is inspected, exactly as
  the redaction reads it (a batch line's request walk included), with nothing issued or
  counted and its own `max_body_strings` count (`Redactor.blocked_type`,
  `PartsReading.require_unblocked`).
- An inspected upload part that scanned clean was counted `clean` ("forwarded after a
  clean scan") as soon as redaction returned, even when the proxy then refused the
  request without contacting the upstream (no upstream configured, the upstream
  authorizer failing, the `[audit] required` START row failing, a routed budget
  refusal); binary parts were likewise counted in `unscanned_uploads_total` and logged
  as forwarded. Both now count only once the request is handed to the upstream (a
  send that then fails in transit included); a refused upload's clean parts are
  `clean_refused`. And a request whose extracted texts ran out of `max_body_strings`
  no longer drops its parts' outcomes: the part that ran the budget out and every
  later one count `incomplete`.
- A text file upload redacted as one text was remembered for its download (restored
  raw, by digest, newest 1024) as soon as redaction returned, even when the proxy then
  refused the request without contacting the upstream (no upstream configured, the
  upstream authorizer, the `[audit] required` START row, a routed refusal): such
  refusals could evict what sent uploads recorded, and that download then came back
  restored escape-aware instead of byte-exact. It is now remembered only once the
  request is handed to the upstream.
- An upload's request row (log line, `/recent`, `/events`, audit rows and sinks, OTel)
  counted the redactions and warn-mode forwards of every OTHER request that ran while
  the upload inspector read its binary parts: the per-request count diff spanned that
  await. The window now restarts once the inspector returns, so a row counts only its
  own request (the extracted texts' warn-mode values included). Process-wide totals
  were never affected.
- The Gemini API upload's metadata part (`POST /upload/v1beta/files`, the first part of
  the `multipart/related` body) was shown to the stored-object check as a JSON body but
  redacted as a FILE: on one line it was parsed as JSON, pretty-printed it was redacted
  as raw text, so a JSON-escaped value (`\u0040` in an address, `ensure_ascii` escapes
  of a name) went out unredacted and the provider decoded it. The part is now read and
  redacted as the one JSON value the check reads (`upload_view.read_metadata_part`:
  declared `application/json` or undeclared, strict UTF-8, escapes resolved, every
  string redacted, keys never; only the JSON text's span rewritten, and only when a
  value changed or a key repeats). Metadata that reading refuses (lenient or non-UTF-8
  JSON, another declared type, a foreign charset, the media first) is refused 400
  wherever redaction applies, with or without a session router, as a JSON body the
  proxy cannot read is; it used to be redacted as a file and forwarded.
- A multipart part with no header/body separator (no CRLF CRLF) was redacted as a
  plain field with no header at all, while a reader accepting a bare LF as a line
  break finds headers in it: a file name, a `Content-Transfer-Encoding` (a
  quoted-printable address no detector matches, base64 hiding a binary file) or a
  charset the proxy never read. Such a part is now refused 400 wherever redaction
  applies (whatever the credential) and wherever the stored-object check reads the
  upload, on every multipart route and every part — the Gemini API upload's media
  too — before any part is handed to an upload inspector. An empty part, or one
  opening with an empty header block (CRLF), is still read.
- A realtime client frame holding JSON the parser refuses for anything but its syntax
  (an integer longer than Python's 4300-digit limit) counted as "not JSON", so under
  the client's own key it was relayed as sent — neither redacted nor put to the session
  router's frame check. It is now refused like a frame nesting too deep: closed 1008,
  recorded 400 (the HTTP twin's answer). Upstream frames the proxy cannot read are
  still forwarded as they came.
- An upload refused part way through no longer records its text parts in the bounded
  memory of text uploads whose downloads are restored byte-exact, so refused requests
  cannot evict what accepted uploads recorded. That memory is per process: a JSON text
  upload downloaded through another replica, another `llm-redact run` proxy or after a
  restart is restored as valid JSON with every value, but a value whose source held an
  escape comes back escaped once more (documented in docs/providers.md).
- A downloaded JSONL file restores EVERY value of its lines, under `id`, `name`,
  `type`, `data` and the other request-body structural names too, as the upload now
  redacts them (the download kept the request-body skip set, so a data file came back
  with placeholders under those keys). A batch output's tool-call `arguments` is still
  restored as JSON source.
- A downloaded text file that is one JSON document (a JSON file a model or code wrote
  around a placeholder, served as `application/json` or not) stays valid JSON: each
  restored value is JSON-escaped where it lands, keys included and formatting kept (a
  PEM key's newlines once landed raw inside a string). Raw restoration is kept for the
  files it is right for: every text upload this process redacted as one text is now
  remembered (by digest, newest 1024) and comes back byte-exact. A JSON text upload
  no longer remembered (a restart) is read like a model-written file.
- A connection re-check that swallows its own cancellation can no longer hold the
  periodic re-check pass open (and so stop every later re-check): the pass stops
  waiting at the timeout, closes the connection and abandons the check, instead of
  waiting for it to finish cancelling as `asyncio.wait_for` does.
- A buffered file download served as JSON Lines under a JSON content type
  (`application/jsonl` contains `application/json`) is restored through the
  adapter's file-download restoration instead of being left unrestored.
- The app lifespan tolerates `add_signal_handler` raising `ValueError` (uvloop off the
  main thread) alongside `NotImplementedError` and `RuntimeError`; SIGHUP reload is
  then unavailable, as on Windows.
- An uploaded text file whose first bytes happen to spell a media format's name
  (a CSV row opening `ID3,`, a note opening `RIFF` or `GIF89a`, a word `ftyp` at
  byte 4) is redacted as text again instead of being classified binary and
  forwarded unscanned. Only `%PDF-` and control-byte signatures still mark
  decodable bytes as binary; real files of the other formats fail the strict
  text decode on their own.
- With a session router that checks stored-object access, a UTF-16/32 text upload
  whose first line parsed as JSON repeating a key was rewritten in mixed encodings
  by the check's re-reading, then read as binary and forwarded unscanned. The
  check now reads file lines only as UTF-8 text and rewrites a line only in a
  UTF-8 file; an upload whose re-reading would change what a file part is gets a
  400.
- A downloaded text file (not JSON Lines) is restored as one text, the way it was
  redacted on upload: a line that parses as JSON only once it holds a placeholder
  no longer gets its restored value JSON-escaped, so the file round-trips byte for
  byte. JSON Lines files are still restored line by line as JSON.
- Holding a route's verbatim fields out of redaction (vector store search filter
  keys, file batch file ids) costs time linear in the body: a request with many
  such fields used to block the proxy's event loop for tens of seconds.
- A fine-tuning job create's reinforcement grader names (nested multi-grader
  names included) are redacted like other user-written labels and restored in
  every echo of the job; they were forwarded as sent, now under a credential the
  proxy holds too.
- A request on a recognized route that carries an HTTP method override (the
  `X-HTTP-Method-Override`, `X-HTTP-Method` or `X-Method-Override` header, or a
  `_method`/`$httpMethod`-style query parameter) is refused (400) before its body
  is read, and those headers are never forwarded on a recognized route or a
  realtime relay: an upstream honoring one ran another method than the one the
  request was redacted, restored and checked as (a file create served as the file
  list). Unrecognized pass-through traffic forwards them as sent. A Gemini file
  create's answer reports only its own file, never a `files` array.
- An access gate's awaitable re-check that ends in a cancellation (a shared lookup
  another path cancelled) now closes its connection like any failed check; it used
  to end the re-check backstop for good, leaving later revocations only a re-check
  could see unapplied. A backstop task that ended anyway is started again.
- An Anthropic Messages answer's code execution container (buffered, and streamed
  in `message_start` / `message_delta`) is reported to a session router as the
  requester's, like the files the run wrote, so a later request reusing the
  container can be checked against its creator; a container the request itself
  named is never reported.
- An uploaded JSON Lines data file (OpenAI Files of a purpose other than batch or
  fine-tuning, container files, Anthropic Files, Gemini uploads) has every value
  redacted, including values under keys such as `id`, `name`, `type` or `data`,
  which were skipped as request protocol fields and forwarded as sent. Only a
  batch line's request body and a fine-tuning example's conversation keep the
  request reading, and only those get the system note.
- With a session router that checks stored-object access, reading an upload for
  the check no longer parses every line: blank lines, prose and other lines that
  cannot hold a JSON object cost one scan, and the lines it does parse are
  counted against `max_body_strings` (an upload over it is refused 413 under a
  credential the proxy holds). A 10 MiB upload of blank lines used to block the
  proxy for about a minute.
- A downloaded file (OpenAI, Azure and custom-provider files and container files,
  Anthropic Files, Gemini downloads) is restored per file whatever Content-Type the
  provider serves it with. A JSON file served as `application/json` used to be
  walked as one JSON body, leaving placeholders in its keys and under names such
  as `id` or `data` and re-serializing the whole file; JSON Lines and event-stream
  media types took the streaming readings.
- A text file uploaded redacted as one text that reads as JSON Lines only once
  redacted (a line holding the secret was not valid JSON before, such as an
  unescaped backslash in a Windows account name) is restored on download exactly
  as it was uploaded, instead of line by line as JSON with the restored value
  JSON-escaped and the line re-spaced. The proxy remembers such uploads by a
  digest of the bytes it sent, for the newest 1024 in the running process.
- Holding a route's verbatim fields out of redaction no longer costs time per
  level of nesting for each field, and each field found counts against
  `max_body_strings` at once: a deeply nested vector store search with too many
  filter keys is refused as fast as any over-budget body, instead of blocking the
  proxy for tens of seconds first.
- Stopping the connection re-check backstop while an access re-check is pending no
  longer lets that check's later exception be logged at shutdown as an
  unretrieved task exception (with its message); its outcome is discarded, as a
  timed-out check's already was.
- A connection already closed for access (an events stream whose client stopped
  reading stays open until its socket closes) is no longer re-checked every
  interval, logging and counting a failed re-check each time, nor reported as
  open. A connection whose earlier re-check is still running after being
  abandoned is not asked again, and at most 64 abandoned re-checks may run at
  once (further awaitable re-checks count as failed without being started).
- A realtime relay revoked (by a config reload or the access gate) while the proxy
  was dialling its upstream is closed without being served: the client no longer
  receives the upstream's opening frame, and the refusal is recorded (503 for a
  reload, 403 for an access revocation). An open relay revoked by the gate no
  longer sends the client upstream frames that arrive after the revocation.
- Refusal overrides applied under a credential the proxy holds, though the docs said
  they never do: a block-mode value, a verbatim field or values in an inspected binary
  upload refused on a route authorized with the proxy's own identity (or a routed
  plan's operator key) carried a code, and an approval — or an every-time rule
  approved on another route — then sent the value upstream unredacted under the
  proxy's credential; a realtime connection under identity likewise. Every refusal
  under such a credential is now final: no code, no pending record, no approved rule
  consulted.
- A request that passed a refusal on a one-time override and was then refused before
  reaching the upstream (no upstream configured, the authorizer, the `[audit] required`
  START row, a routed budget refusal) handed its grant back but its recent, events and
  audit row still said `override: once`. A row is now marked only once the request is
  handed to the upstream; the write-ahead START row, written right before the send,
  still says which override is about to be used.
- With `[audit] required`, an upload whose binary part is inspected writes its START row
  before the inspection; when the file then went out byte-identical on an approved
  override (nothing counted), only the END row said so, so a lost END row left no
  durable record that an override let content leave. Such a request now commits a
  second START row carrying the override marker before the send, like one whose
  redaction found values.
- An upload refused for values in one binary part also put the values of a part that
  `[extraction] convert` redacts (converts) to the requester's overrides: the refusal's
  code covered them, so approving it `--always` allowlisted values the proxy had
  redacted, and a later binary file holding only those went out byte-identical; a
  one-time grant matching such a value was used up too. A convertible reading's values
  are now redacted, never put to an approval (only a block-mode value there is), and
  a deny string in a binary part or verbatim field makes the refusal final (no code
  it could never honour). `Redactor.scan(text, redactable=)` returns a `TextScan`.
- A binary upload part that read clean only because an approved override let its
  values through was counted `clean` in `inspected_uploads_total` and reported by
  `llm-redact status` as "forwarded after a clean scan". It is now its own outcome,
  `overridden` (`overridden_refused` when the upload was then refused), with its own
  posture line.
- `llm-redact override CODE` printed a refused request's route as the request named it:
  an escape sequence in a path (erase-line, cursor-up, a bidi override) could rewrite or
  hide the kind and types the confirmation prompt asks a person to check. The route and
  the requester are now shown with every non-printable character escaped (`\x1b`,
  `‮`) in the prompt, `override list` (text and JSON) and the dashboard listing.
  A long printable route could still push the real kind and types off the screen and
  end the prompt in the requester's own text: a listed route or requester is now cut
  to 120 characters with its length named, and the line answered with `allow`
  repeats the kind and types.
- Refusal overrides asked the access gate's `approves_overrides` for every forwarded
  request and every realtime client frame (llm-redact-pro answers from its user
  registry on the event loop), though the answer matters only when a refusal mints a
  code. The gate is now asked only once a refusal is being decided. An upload under
  `binary_uploads = "refuse"` (with the client's own key) also looked up its
  requester's `binary_upload` route rule, asking the gate, before it was read, for
  every upload of text too; it now looks it up only once the upload holds a binary
  part it would refuse.
- A named user's override records were keyed by their display name, so after a rename
  (or a revocation) whoever later took the name inherited that user's every-time rules
  and pending codes. A new optional `AccessGate.override_subject(subject)` names a
  stable id the records are kept under (`id:…`); a gate that cannot answer gives no
  override and no code. Without the member records stay keyed by the name.
- The 256-code bound on pending refusal codes was global, so one requester retrying a
  refused request dropped other requesters' codes before they could approve them. The
  bound is now per requester (256), with a 4096-code bound on the whole file.
- The refusal-override approve and revoke POSTs accepted any dashboard admission
  carrying a subject, so an agent holding its user's API key (which an access gate
  admits to the dashboard too) could fetch the CSRF token and approve its own refusal
  with no person involved. They now need a browser sign-in: a new optional
  `AccessGate.browser_signed_in(conn, subject)` must say the connection rests on the
  gate's browser sign-in session; without it (or with an older gate) the POSTs answer
  403 and approval stays with the CLI.
- The local PDF extractor read a file as complete when a value sat only where no viewer
  shows it: a JavaScript action (an OpenAction or a page's /AA), a URI or submit-form
  action, private application data or any other key's string, a page's (or an
  image's, a font's) metadata stream, a content stream's comment or a string no text
  operator shows, or a stream nothing references. With `binary_uploads = "refuse"` such
  a PDF scanned clean and went out byte-identical. Every string of every object, every
  metadata and script stream and those content-stream asides are now scanned (never
  shown in convert mode's display text), and a stream the reader neither reads nor
  renders with (an unreferenced one, private data, a page thumbnail — one without
  `/Subtype /Image` was missed before) keeps the reading incomplete; font programs,
  colour profiles, functions, shadings, halftones, glyph procedures and a linearized
  file's hint streams are rendered with, and their bytes are not read for text
  (docs/extraction.md, "Limits").
- A cloud OCR service declared `complete = true` (as the docs' Textract example did)
  completed any file whose page count it matched, discarding every reason the local
  extractor had found it incomplete: a PDF with an attached file (a Factur-X
  invoice's XML), an XFA form or a script, or a PNG/JPEG whose text chunks, Exif, XMP
  or comment held a value, then scanned clean on the OCR text alone and went out
  byte-identical. An OCR reading now completes a PDF only when the worker left unread
  nothing but what OCR of the rendered pages reads (images its pages draw, page text
  that reads as nothing), and a picture only when it holds nothing but the picture
  (counted `unseen_content` otherwise). The docs' Textract example and the meaning of
  `complete` for cloud services are corrected. A picture header padded past its
  specified size (an oversized PNG `tIME` or `pHYs` chunk, a JPEG APP14, quantization
  or Huffman table segment longer than its tables) does not count as holding nothing
  but the picture either. The same JPEG drawn as a PDF page's image did, though: a page's
  drawn images were all OCR's to read whatever their data held. Now each drawn image
  (inline ones too) must hold pixels only — Flate, LZW, run-length, ASCII or CCITT
  coded, or a JPEG or JBIG2 image of picture headers or segments only — with no
  metadata stream, optional content, OPI version or alternates of its own, in a file
  without optional content; a JPEG 2000 image is never completed by OCR. A page with
  an inline image is no longer read as an error where Pillow is not installed.
- Docs: the restart-only list in docs/troubleshooting.md now names `extraction` and
  `overrides` (and is pinned to `RESTART_ONLY_KEYS` like README.md and
  docs/deployment.md); docs/dashboard.md and the ops-surface gate in
  docs/security-dataflows.md list the refusal-override POSTs; the threat model's
  opt-out list and the README's name refusal overrides (with the local-agent residual);
  docs/observability.md documents `llm_redact_overrides_used_total`; docs/extraction.md
  states that on Windows the extraction worker runs with no resource limit of its own.

## [1.9.0] - 2026-09-29

Hardening of the request path. Web pages can no longer use the proxy; a request
goes only to a provider it is positively attributed to; a recognized route forwards
only a body the proxy read; a placeholder can no longer be given a second meaning;
and a config reload reaches open realtime connections. llm-redact-pro 0.14 requires
this release: without the new request-path seams its paid tiers and identity
providers refuse to start.

**Upgrading** (a request 1.8 forwarded may now be refused):
- There is no Anthropic default any more. A request no route matches is forwarded
  only to a provider it can be attributed to (a path family, or headers only one
  provider's clients send); anything else is a recorded `404`. `OPENAI_BASE_URL`
  must end in `/v1` (`http://127.0.0.1:8787/v1`); without it OpenAI-shaped requests
  get a `404` that names the fix. `llm-redact run`, `init` and the deploy manifests
  now export it with `/v1`.
- A path with an empty segment (`//`, often a base URL ending in `/`) is refused
  `400`. Another spelling of a recognized route (a trailing `/`, other case, or what
  a front end that normalizes paths reads as the route: `\` or `%5C` for `/`, a
  segment's `;params`, trailing spaces, tabs or dots, `%uXXXX` escapes or a second
  percent-encoding, Unicode compatibility forms) is a recorded `400`; a recognized
  route without its `/v1`, or under an extra prefix such as `/v1/v1/…`, is a
  recorded `404`.
- Requests from web pages are refused. A browser request (one carrying `Origin` or
  a `Sec-Fetch-*` header) from another origin or site, or addressed to a host name
  the proxy does not answer to, gets a recorded `403` (WebSocket: close `1008`).
  List a browser app you trust with your restored values in the new
  `allowed_origins`. A request that spends a credential the proxy holds (`auth =
  "identity"`, a routed operator key) over plain HTTP must name a host the proxy
  answers to; list aliases such as a compose service or a Kubernetes Service in the
  new `allowed_hosts`.
- Where redaction applies (`detection` on, the default; the client's own key
  included), a recognized route refuses a body it cannot read with a recorded `400`
  instead of forwarding it unredacted: non-JSON bytes, invalid UTF-8, bytes after
  the JSON value, a top-level JSON array or scalar, JSON nesting deeper than 128
  levels of objects and arrays (an uploaded JSONL line's too), whitespace only,
  multipart on a route that does not redact multipart or outside the canonical form,
  and a repeated `Content-Type`. A `Content-Encoding` other than `identity` gets
  `415` with `Accept-Encoding: identity`: send request bodies uncompressed.
- Uploads must be readable in full: a `/v1/files` upload (OpenAI, Azure, custom
  providers) of a file that is not JSONL, such as a PDF, text, CSV or image file,
  is refused `400`, and so is a form field that is not UTF-8, a multipart preamble
  or epilogue, a part header with more than one reading, a
  `Content-Transfer-Encoding` other than 7bit/8bit/binary, or a declared charset
  other than UTF-8/US-ASCII. Image-edit and video media parts are still sent as
  they are. `[providers.NAME] detection = false` restores verbatim forwarding for
  that provider (with the client's own key).
- New `max_body_strings` (default 100,000): a redactable request with more strings
  to redact (JSON strings, form fields, file names, uploaded JSONL lines) or more
  multipart parts gets the same `413` as `max_body_bytes`; a realtime client frame
  over it closes `1009`. Raise it together with `max_body_bytes` for large batch
  uploads.
- An upstream redirect (a 3xx with `Location`) is relayed only for an unrouted
  request that is pass-through or has no body, is not signed with the proxy's
  identity, carries no credential for the proxy itself and is not addressed to a
  custom upstream; anything else gets a recorded `502` naming the status.
- With llm-redact-pro routing, a route llm-redact does not recognize is refused
  `403` before its body is read when the plan would send it with an operator key
  (or none): vector stores, fine-tuning, moderations, assistants/threads, uploads,
  Anthropic and Gemini Files, stored-completion list/update/delete and Ollama model
  management need the client's own key.
- With llm-redact-pro's per-conversation sessions or named users, a Responses
  compaction (`POST /v1/responses/compact`) or input-token count
  (`/v1/responses/input_tokens`) that carries a value to redact is refused `403`
  until llm-redact-pro resolves the two routes: it reads `compact` and
  `input_tokens` as the id of a Response it has no record of. Both used to be
  forwarded unredacted; the default static session is unaffected.
- A config reload that changes an open realtime connection's provider settings,
  its authorizer or `[detection]` closes it with `1012` (reconnect).
- The `realtime` extra requires websockets 15.0 or newer.
- A server RDBMS vault creates the `llm_redact_retired` table at startup; a
  database user that may not create it gets a startup error naming the table and
  its DDL.

### Security

- **Web pages could read the vault back and spend the proxy's credentials.** A page
  in the operator's browser could send requests through the local proxy. With its
  own provider key it could have the model repeat a placeholder and read the real
  value the proxy restored, because the CORS preflight was forwarded and the
  provider's CORS answer relayed; realtime WebSockets get no CORS check at all, and
  a DNS-rebound page is same-origin. A cross-site "simple" POST, a rebound page or a
  WebSocket could also spend the proxy's own cloud identity or a routed operator
  key. Every HTTP request and WebSocket upgrade bound for an upstream is now checked
  before any credential fetch or upstream contact: browser markers (`Origin`, any
  `Sec-Fetch-*`) require a host name the proxy answers to (its loopback names, the
  bind host, `allowed_hosts`, the access gate's public origin), the request's own
  origin (port-exact) and a `Sec-Fetch-Site` of `same-origin` or `none`, or an
  `Origin` listed in `allowed_origins`; a request that would spend a credential the
  proxy holds needs such a host name even without browser markers, unless it
  arrived over TLS. Refusals are a recorded, provider-shaped `403` (WebSocket:
  close `1008`, checked first), counted by kind in `/status`
  `request_origin_refusals_total` and logged by kind only.
- **Requests went to the wrong provider.** An unrecognized request was forwarded to
  the Anthropic upstream by default: with the documented
  `OPENAI_BASE_URL=http://127.0.0.1:8787`, an OpenAI client's API key and
  unredacted prompt went to api.anthropic.com, and an Anthropic SDK's
  `GET /v1/models` went to OpenAI with its `x-api-key`. Requests are now attributed
  positively: an explicit path family first (`/v1beta/`, `/v1/projects/`,
  `/v1/publishers/`, `/openai/`, `/model/`, `/api/`, `/v2/`, `/v1/messages`, …),
  then headers only one provider's clients send (`anthropic-version`, a Google API
  key or any `x-goog-*` header, `openai-*` headers, the Cohere SDK's
  `x-fern-sdk-name`), then OpenAI for a non-Anthropic `Bearer sk-` key or an OpenAI
  resource path (`/v1/containers`, `/v1/evals`, `/v1/chatkit` and
  `/v1/organization` added). Anything else, or markers of two providers, is a
  recorded `404`.
- **Misaddressed routes were forwarded unredacted.** Trailing-slash, doubled-slash
  and case spellings of recognized routes, the spellings front ends normalize to
  them (`/v1/chat%5Ccompletions` reached api.openai.com unredacted, and so did
  `…/chat/completions;x` and `…/chat/completions%20`: IIS and API Management read
  `\` as `/`, Tomcat and Jetty drop `;params`, IIS trims trailing spaces and dots),
  a recognized route missing `/v1` or under an extra prefix, and OpenAI-compatible
  endpoints under a base path without `/v1` (custom upstreams such as
  `/custom/NAME/inference/…` or `…/api/paas/v4/…`, and the Gemini API's
  `/v1beta/openai/` surface) all reached their upstream unredacted. They are now
  refused as above, or matched on the endpoint's tail and redacted. Routing a path
  costs time linear in its length, and the misaddressing check runs only for a
  request the request-origin rule and the access gate admit: the tail search tries
  tails of at most eight segments after `/v1` (every OpenAI endpoint has four or
  fewer) and the one at the first OpenAI resource name, and an extra prefix is
  looked for up to eight segments deep.
- **Responses compaction and input-token counts were forwarded unredacted.**
  `POST /v1/responses/compact` and `POST /v1/responses/input_tokens` take a
  responses.create body, and neither was matched: the whole `input` went out in
  clear text — for a compaction (Codex CLI compacts long sessions) the entire
  conversation, restored values included. A compaction is now a chat route: its
  window is redacted, the system note joins its `instructions` (the compacted state
  must carry every token exactly), and the compacted window it answers is restored
  (the encrypted compaction item goes back as sent). The count is redact-only,
  redacted with the note like the request it counts. Both are matched on OpenAI,
  Azure (`/openai/v1/…` and `/openai/…`), custom providers and the Gemini API's
  OpenAI surface; neither creates a stored object.
- **Recognized routes forward only a body the proxy read.** Wherever redaction
  applies, and whatever `detection` says when a request spends a credential the
  proxy holds, the bodies listed under Upgrading are refused before the
  stored-object check, the session, redaction, any credential fetch, the routing
  plan's first hop, the audit START row and any upstream contact. They used to be
  forwarded verbatim, and lenient upstreams (Ollama, Express, Jackson) decoded them
  unredacted; under `auth = "identity"` or a routed operator key they were signed
  with the proxy's credential. On an identity realtime connection a non-JSON frame
  closes the connection `1008`, unsent (recorded as `400`).
- **A repeated JSON key bypassed redaction.** The parser keeps the last occurrence
  of a repeated key, so earlier ones were never scanned, and a body with nothing
  else to redact was forwarded as its original bytes, earlier occurrences
  included; an upstream that keeps the first occurrence received the unredacted
  value. A body or uploaded JSONL line that repeats a key at any depth is now
  always re-serialized from the scanned object (with `detection = false` too), and
  a Bedrock `count-tokens` blob that repeats a key is refused `400`.
- **Upload filenames and form fields are redacted.** A multipart part's `filename`
  and RFC 8187 `filename*` are redacted on every auth mode (only the value bytes
  change) and restored where the provider echoes them: the upload response, the
  file list and a file's metadata (OpenAI `/v1/files`, Azure `/openai/files` and
  `/openai/v1/files`, custom providers). Plain form fields are scanned as text, so a
  `user` field holding an email is redacted like its JSON twin. A part carrying
  only `filename*` is treated as a file, so its JSONL lines are redacted.
- **Batch `metadata` was forwarded unredacted** (OpenAI and Azure) and echoed on
  every batch read. Batch create, retrieve and cancel now redact it, and every batch
  echo, the batch list included, restores it in the request's own session (OpenAI,
  Azure and custom providers). With llm-redact-pro's named users only the reader's
  own batches are restored.
- **Values under caller-chosen keys named like protocol fields** (`id`, `name`,
  `type`, `data`, …) are redacted and restored: `metadata` and `requestMetadata`
  anywhere, Responses/Realtime `prompt.variables`, and a `:predict` body's
  `instances`/`parameters`. Tool results and documents nested under such keys
  (Gemini/Vertex `functionResponse`, Vertex Live `toolResponse`, Bedrock Converse
  `toolResult`, Cohere `documents`, realtime events) are redacted too; only scalar
  values of structural keys are skipped now.
- **Values written with non-ASCII digits were not redacted.** The prefilters tested
  ASCII literals, so nine rules (My Number, SSN, SIN, TFN, NINO, CPF, Belgian NN,
  personnummer, phone) skipped values written with full-width, Arabic-Indic or
  Devanagari digits, and case-insensitive rules missed `İ`, `ı` and `ſ`. The
  prefilters now see text as the patterns do.
- **A new value could reuse a placeholder its own request already carried.** A
  session numbers its tokens from 001, so a compacted history forked into a fresh
  session, an answer pasted from another conversation or a token from another proxy
  could be issued again for a different value, and the echo restored the wrong
  one. New values are now numbered above every placeholder the request carries
  (canonical, fuzzy-mangled and JSON-escaped forms; the whole upload; the Bedrock
  `count-tokens` blob; a running floor per realtime connection). Numbers stop at
  999999999: past that the request is refused `400`.
- **A deleted session's numbers could be issued again.** After a whole-session
  delete (the TTL prune, `POST /__llm-redact/sessions/prune`, `llm-redact sessions
  prune`, an access gate's purge), a re-created session could issue a deleted
  value's number again for a new value, and another instance's cache or an open
  realtime connection then restored one value where the other was meant. Every
  delete now retires the session's highest number (`retired_numbers`, RDBMS
  `llm_redact_retired`), new values are numbered above it, and views re-check at
  most once a second. The prune's idle check and its delete are one transaction. A
  re-check that cannot read the database keeps the view's cache (a cached token only
  ever restores its own value) and runs again a second later, counted as
  `bookkeeping_errors{stage="vault_check"}` and logged once per outage by exception
  type: restoring a cached token never needs the database.
- **A config reload did not reach open realtime connections.** A reload that
  withdrew the proxy's identity (`auth` back to `passthrough`, the provider
  disabled, its upstream moved) kept spending it on the live upstream session, and
  a reload that tightened redaction never applied to new frames. Such a reload now
  closes the connection on both sides (`1012`, reconnect) in the same step that
  swaps the configuration in; a connection still being authorized is never dialled
  (recorded `503`).
- **A reload during a body read changed the request's authorization.** `handle()`
  reads the provider's authorizer and upstream once, before the body, so a request
  admitted as pass-through is never signed.
- **Redirects are never followed with protected data.** The realtime relay no
  longer follows a WebSocket handshake redirect (a failed dial: `1011`). An HTTP
  upstream redirect is a recorded `502` naming only the status (the `Location` is
  never relayed or logged) wherever a following client would re-send a redacted
  body or a credential; a routed hop's redirect is a hop fault the router can fail
  over from.
- **A routed operator key is treated like the proxy's own identity.** A route
  llm-redact does not recognize is refused `403` before its body is read when a
  plan would send it with an operator key (or none), and the stored-object check
  runs after the routing plan and applies its identity policy to such requests
  (`RoutePlan.proxy_credential`; a plan without it counts as the proxy's). An upload
  or body the check cannot read is refused under a proxy-held credential.
- Request paths with `.`/`..` segments (including `%2E` and backslash forms) are
  refused with 400 (WebSocket: 1011) before any upstream contact.
- Under `auth = "identity"`:
  - more credential query and header variants are stripped (`$key`, `userProject`,
    `quotaUser`, `subscription-key`, `password`, `passwd`, `oauth_token`, and the
    matching headers);
  - only the `realtime` and `openai-beta.*` WebSocket subprotocols are forwarded;
  - the signed URL must be exactly the base URL plus the request path;
  - an `http://` upstream on a non-loopback host is a ConfigError.

### Added

- Optional local Open WebUI text-chat deployment: a standalone Compose
  profile, isolated backend network, synthetic OpenAI-compatible demo,
  installation/privacy guide, and real-WebUI container smoke coverage.
  Core runtime dependencies and default startup are unchanged.
  Follow-up coverage adds actual Chromium login/chat/WebSocket checks,
  a seeded stale-provider database regression, and updated architecture,
  deployment, privacy, operations, testing documentation and diagrams.

- `allowed_origins` (top-level, restart-only, default empty): exact browser origins
  the proxy serves across origins, over HTTP and realtime WebSockets. A listed page
  can read restored values back and spend the proxy's credentials, so `doctor` warns
  with the list, `/status` counts it and `llm-redact status` shows it. Only http(s)
  origins, plain http only on this machine, never `null`; the host rule still holds,
  reserved `/__llm-redact/*` paths never consult the list, and CORS answers come
  from the provider (proxy-generated errors carry no CORS headers).
- `allowed_hosts` (top-level, restart-only, default empty): alias host names clients
  use to reach the proxy. The Helm chart's standalone mode lists its Service names;
  `doctor` reports the names and warns when a plain-HTTP non-loopback bind lends a
  credential without them.
- `max_body_strings` (top-level, hot, default 100,000; see Upgrading), in `/status`,
  `doctor`'s body-cap line, `config show` and the config-edit command.
- Session-router seams for stored-object ownership (llm-redact-pro), optional and
  read via `getattr`, so older routers keep today's behavior:
  - `object_access_refusal(adapter_name, method, path, body, *, identity)` is asked
    for every forwarded HTTP request, routed or not, after the routing plan and
    before the audit START row, redaction, any credential and any upstream contact.
    `identity` is true whenever the request spends a credential the proxy holds. A
    reason, a non-string answer or an exception becomes a recorded,
    provider-shaped `403`. An upload's JSONL lines and form fields are read for it
    before redaction, whether or not the route redacts.
  - `listing_item_session(object_id)` and the batched `listing_item_sessions`: each
    item of a 2xx OpenAI-shaped listing (files, batches, video jobs, stored chat
    completions; OpenAI, Azure and custom prefixes) that the router names is
    restored, from the provider's own bytes, in that existing session (on a vault
    with a durable map, only while the map still records the object there). A
    session that is empty or gone restores nothing; items the router's lookup fails
    for are delivered as the provider sent them (counted); listings never record
    ownership.
  - `sealed(session_id)`: a sealed session is read for rehydration but never
    written. A request that would redact a value into it gets a recorded `403` (a
    string answer is the reason) before any upstream contact, and a realtime
    connection to it is refused.
  - `RoutePlan.proxy_credential`; the vault managers' optional
    `lookup_response_sessions` and `record_object_session` (and the in-memory
    manager's `has_session`); the adapter hooks `redacts_multipart`,
    `lists_objects`/`listing_items` and `object_ids_from_event`/
    `reports_object_ids_once`.
- More stored objects reported to an ownership-tracking router, with their creator:
  stored chat completions (`store: true`, streamed ones too), video create/remix
  jobs, Anthropic Files uploads, completed OpenAI Uploads (not those of purpose
  `batch` or none, whose parts are never read), OpenAI fine-tuning jobs and a job's
  `result_files`, Gemini API files and a finished Gemini batch's output file, Gemini
  batch and Veo operations, Vertex Veo operations and Bedrock async invocations.
  Files a provider tool writes for a request (Anthropic code execution output,
  OpenAI code interpreter container files, streamed or not) are reported as the
  requester's; an id the request itself carries never is. Owner records are bounded
  apart from Responses rows (a `kind` column, 10,000 each); an RDBMS user that may
  not `ALTER` keeps the shared bound, surfaced as `/status`
  `vault.owner_bound_shared`, a `status` posture line and a `doctor` WARN.
- `[users] unrecorded_objects = "refuse" | "allow"`: the config shape of
  llm-redact-pro's unknown-owner policy (restart-only; without the package any
  non-default `[users]` refuses to start).
- `llm_redact_bookkeeping_errors_total{stage}` and `/status`
  `bookkeeping_errors_total`: faults in the proxy's own bookkeeping after the
  upstream answered (`response_id`, `object_ids`, `listing`, `delivery`), vault
  write faults before it (`vault`), and vault staleness checks that could not read
  the database (`vault_check`, contained).
- Realtime: Azure OpenAI Realtime's GA path (`/openai/v1/realtime?model=…`) and the
  Vertex AI Live API (`/ws/google.cloud.aiplatform.{v1,v1beta1}.LlmBidiService/BidiGenerateContent`,
  `[providers.vertex]`) are relayed. With llm-redact-pro, `auth = "identity"` now
  works on these WebSockets instead of being refused: client credentials in the
  upgrade headers, the query and subprotocols are stripped, and the upgrade is
  authorized with the proxy's identity on the exact documented paths only.
- Cloud-provider route coverage. Identity auth forwards only recognized routes, and
  unrecognized routes of key-authorized providers used to be forwarded unredacted:
  - Vertex AI: context caching (`projects/{p}/locations/{l}/cachedContents`; the
    create is redacted on the static session and its cache name tracked;
    get/list/patch/delete recognized), `:computeTokens`, `:embedContent`,
    `:fetchPredictOperation`, publisher-model and Model Registry metadata GETs.
  - Azure OpenAI: legacy completions, image generation/edit prompts and
    text-to-speech input, `/openai/v1/files` upload and content download, the v1
    Conversations store, Responses cancel/delete, batches (user `metadata` redacted
    and restored in the echo), and file/model/deployment listings.
  - Bedrock runtime: `count-tokens`, ApplyGuardrail (rewritten outputs restored),
    StartAsyncInvoke and the async-invoke list/get.
  - `docs/api-coverage.md` gains Vertex AI, Azure OpenAI, Bedrock and realtime
    WebSocket tables, pinned in both directions by `tests/test_api_coverage.py`.
- Newly recognized (redact-only, so a credential the proxy holds may reach them,
  and `/recent` and metrics no longer label them pass-through): `GET /v1/models`
  and `/v1/models/{id}` (Anthropic's only with `anthropic-version`), Anthropic batch
  list/poll/cancel/delete, OpenAI deletes of responses, conversations (and items),
  files and videos, `GET /v1/videos/{id}/content`, Gemini `GET /v1beta/models`, and
  Ollama `/api/tags`, `/api/ps`, `/api/version` and `/api/show`. The Gemini API's
  `/v1beta/openai/` surface is redacted and restored like OpenAI's.

### Changed

- File objects (the upload response, the file list, a file's metadata) and batch
  routes are chat routes so their echoes are restored; they get no system note.
- Stored objects are reported to a router that tracks ownership in every session
  mode, static included (Response ids stay unrecorded in static mode).
- The system note's example token is «EMAIL_000», a number the vault never issues.
- `GET` and `HEAD /` are answered locally (the ollama CLI's heartbeat), after the
  request-origin check.
- Faster redaction of short strings: each string up to 1,024 characters runs only
  the detectors that could match it, with identical detections. A 10 MiB body of
  300,000 tiny messages took 32 s of event-loop time; it now takes 1.3 s (and is
  over `max_body_strings`).
- The sqlite vault writes a request's new values in one transaction, committed
  before anything is forwarded; any refusal or fault rolls it all back and a retry
  gets the same numbers. 10,000 new values: 2.5 s to 0.3 s.
- `llm-redact vault verify` notes numbering gaps (token floors create them) instead
  of failing, and fails a row whose token disagrees with its number or that reuses
  a retired number.
- The in-memory vault manager counts and lists only sessions holding mappings, and
  a forgotten session keeps its numbering.
- The `realtime` extra requires websockets 15.0 or newer: older clients send a
  second User-Agent, and 13.0 cannot refuse handshake redirects.
- Under `auth = "identity"`, any query parameter whose name contains
  `authorization` is stripped as a client credential (HTTP and WebSocket).

### Fixed

- A vault that cannot record a request's placeholders (a failed sqlite write or
  COMMIT, an RDBMS driver error, an RDBMS allocation that kept colliding, now
  `RdbmsAllocationError`), or cannot open the session a request resolves to (a new
  session's view reads its rows), refuses the request with a recorded,
  provider-shaped `503` before any upstream contact, counted as
  `bookkeeping_errors{stage="vault"}` and logged by exception type only; a realtime
  frame, or a connection whose session cannot be opened, closes `1011`. It was an
  unrecorded bare `500`.
- A lone UTF-16 surrogate escape in a body, an answer or a stream no longer causes a
  bare `500`, a `502` or a cut stream: every re-serialization goes through one
  serializer that re-escapes it. Unchanged bodies are still forwarded
  byte-identical.
- A codice fiscale or CURP containing a non-ASCII digit crashed the request with an
  unrecorded `500`; it is now detected and redacted.
- A JSON document nested deeper than the proxy can walk no longer causes a bare,
  unrecorded `500` (`'{"messages":' + '[' * 200000`), a `502` or a cut stream.
  Every document the proxy reads may nest at most 128 levels of objects and arrays:
  a deeper request body, uploaded JSONL line or form field, or Bedrock
  `count-tokens` blob is a recorded `400` (a realtime client frame closes `1008`),
  and a deeper answer, SSE event, NDJSON or JSONL line, event-stream payload or
  realtime frame is forwarded exactly as it came, its placeholders left in place. A
  JWT whose header is too deep to parse is redacted (it was a `500`).
- Faults in post-response bookkeeping (response ids, stored objects, the listing
  restore) are contained and counted, and the answer is delivered; a fault restoring
  a buffered answer is a recorded `502`, and a stream the proxy cuts is recorded as
  `502`.
- `llm-redact status`, `doctor`, `run`, the `plugin install` probe and `vault
  rotate-key`'s liveness check dial a wildcard bind at loopback and bracket an IPv6
  literal; an IPv6-bound proxy was unreachable (`status` and `run` crashed with
  `InvalidURL`). `doctor` probes an IPv6 bind's port with an IPv6 socket, and the
  `serve` banner shows the dialed status URL.
- Gemini and Vertex streaming (SSE and the array form) and Live messages restore
  function-call arguments, generated code and grounding exactly as the buffered
  answer does.
- Bedrock base64 media (`source.bytes`) is no longer scanned.
- The multipart parser is linear; a body of many parts no longer freezes the event
  loop.
- Realtime policy closes (block mode, a refused frame) reach the client as `1008`:
  the upstream's mirrored `1000` used to arrive first. Refusals before the upstream
  dial (the access gate's `403`, a disabled or unconfigured provider's `502`, an
  `[audit] required` START failure's `503`) and failed dials are recorded, and close
  reasons are cut to the protocol's 123-byte limit.
- A malformed `Origin` on the reserved endpoints' guard chain is a `403`, not a
  `500`.
- A routing `no_route` `502` is recorded with the configured static session.
- An empty `XDG_DATA_HOME` or `XDG_CONFIG_HOME` counts as unset (it resolved to a
  relative path).
- Azure JSONL file uploads get the per-line system note on chat-shaped lines (parity
  with OpenAI `/v1/files`); Azure's note is otherwise confined to chat completions.
- Vertex express-mode metadata GETs (`/v1/publishers/…`) reach the Vertex upstream,
  and Gemini file downloads (`/download/v1beta/…`) the Gemini upstream.
- The realtime relay keeps the `upstream_base_url` path (APIM and gateway bases).
- Bedrock `count-tokens` decodes, redacts and re-encodes `input.invokeModel.body`;
  a body that cannot be decoded is refused with 400.
- The `websockets` logger is pinned at WARNING, so it cannot log upgrade URLs.

## [1.8.0] - 2026-09-28

The core side of the proxy authenticating as ITSELF to cloud services, plus two
sign-in additions. Every credential is fetched by llm-redact-pro; the core carries
only config shapes, generic seams, fail-closed defaults and doctor/status surfaces.
A config that asks for one of them without llm-redact-pro is a startup error naming
the package (`[email]`, which does nothing without the package, stays inert).

### Security

- The proxy refuses a request target that is not a path (`400`), over HTTP and realtime alike,
  and checks that the URL it builds keeps the configured upstream's scheme, userinfo, host and
  port. A percent-encoded target such as `%2Fv1%2Fx@host:port/…` used to join onto the base URL
  as `userinfo@host` and send the request (with its credentials) to another host.
- A provider authorized with the proxy's own identity (`[providers.NAME] auth = "identity"`)
  forwards only the API routes llm-redact recognizes. Any other path is a recorded local `403`,
  so a client can't reach the rest of that cloud API as the proxy's principal, unredacted.
  Google's `x-goog-user-project` and legacy IAM selector headers are stripped along with the
  client's credentials.
- Only paths *below* `/__llm-redact/auth/` go to the access gate; the bare prefix stays behind
  dashboard admission.
- `[vault.rdbms] auth = "identity"` requires a verified server certificate off loopback
  (PostgreSQL `sslmode=verify-ca|verify-full`, MySQL `?ssl_ca=`), because the database asks for
  the token in the clear inside TLS. `LLM_REDACT_VAULT_TLS_UNVERIFIED=1` accepts an unverified
  link, surfaced as `vault.tls_unverified` in `/status`, doctor and `llm-redact status`.
  PostgreSQL identity connections always pass an explicit `sslmode` and refuse `service`,
  `hostaddr`, a TCP `host=` override, `PGSERVICE`, `PGSERVICEFILE` and `PGHOSTADDR`.
- `[audit.azure]` with `auth = "sas"` or `"identity"` requires an `https` `endpoint_url` unless the
  host is loopback (both are bearer secrets). `[audit.s3] endpoint_url` and `[audit.azure]
  endpoint_url` refuse userinfo, a query or a fragment, and the S3 one refuses a path (requests
  are signed over `/bucket/key`).
- Version skew fails closed: when a plugin is loaded, a configured sink auth mode, email OAuth or
  `implicit_tls` that it does not advertise in `Registry.config_capabilities` stops startup (and
  is a doctor FAIL), instead of an older llm-redact-pro silently using static credentials.
- An identity provider for which the plugin builds no authorizer is a startup `ConfigError`,
  never a pass-through of the client's credential.
- `serve` (and `serve --check`) warns when identity-authorized providers are served on a
  non-loopback bind with no access gate.
- `[providers.bedrock] region` keeps its 32-character cap and `[vault.rdbms] region` is matched in
  full (a trailing newline used to pass).

### Added

- **Proxy-held provider credentials:** `[providers.bedrock|vertex|azure] auth =
  "identity"` (plus a bedrock-only `region`). The proxy authorizes each request with
  its own cloud identity AFTER redaction: it strips every client credential channel
  (authorization/api-key headers, `x-amz-*`, cookies, and the `key=`,
  `access_token=` and `X-Amz-*` query parameters), hands the plugin the final URL and
  bytes, and sends exactly the bytes it authorized. A credential failure is a
  recorded, provider-shaped 502. Identity providers are never routed, and Realtime
  WebSockets to them are refused (1011). New seam: `plugin_api.UpstreamAuth` /
  `UpstreamAuthError`, `Registry.build_upstream_auth`. `/status providers_auth`, a
  `status` posture line, and `doctor` rows that WARN on a non-loopback bind without
  an access gate that requires an identity.
- **IAM database login:** `[vault.rdbms] auth = "identity"` (plus an aws-only
  `region`), for PostgreSQL and MySQL. It requires `cloud`, forbids `password_env`
  and a DSN password, and enforces TLS (PostgreSQL `sslmode` at least `require`,
  set when absent; MySQL over an SSL context with optional `?ssl_ca=` verification,
  and the cleartext auth plugin only over TLS). New seam:
  `Registry.build_db_password` / `plugin_api.DbPasswordProvider`; the RDBMS store
  asks for the password at every connect and reconnect, because tokens expire.
  `/status vault.auth`; a doctor row.
- **KMS-wrapped vault key:** `[vault.kms]` (provider `aws`, `gcp`, `azure` or
  `hashicorp`, `key_id`, and `wrapped_key_env` or `wrapped_key_file`; HashiCorp also
  takes `address`, `mount`, `auth`, `role`, `auth_mount` and
  `service_account_token_file`). It requires `encryption = "fernet"`, and the key
  then comes ONLY from the KMS: `LLM_REDACT_VAULT_KEY` or `_CMD` set alongside it is a
  startup error. New seam: `Registry.resolve_vault_key` and
  `vault_crypto.resolve_cipher`, the one cipher path shared by the proxy and the
  vault CLI (which now resolves the key from the loaded config, `--config` included).
  `/status vault.key_source` (`kms:<provider>`, `local` or null); doctor posture rows
  that never call the KMS.
- **Audit sink credentials:** `[audit.s3] auth = "keys" | "identity"` and
  `[audit.azure] auth = "key" | "sas" | "identity"` (identity is refused for
  MinIO/Ceph). Doctor checks the credentials each mode needs; `/status` reports the
  mode.
- **Email OAuth:** `[email] auth = "oauth"` with `oauth_provider = "azure" | "google"
  | "refresh_token"`, `oauth_subject`, and the refresh-grant keys (`oauth_token_url`,
  https only; `oauth_client_id`; `oauth_client_secret_env`;
  `oauth_refresh_token_env`; `oauth_scope`). Secrets are named by environment
  variable, never stored in the file, and OAuth refuses cleartext at parse time. New
  `[email] implicit_tls` (SMTPS, port 465). A value-free doctor `email` row.
- **Sign-in paths:** everything under `/__llm-redact/auth/` is dispatched to the
  access gate (`AUTH_PREFIX`), not only the fixed login/callback/logout paths, so a
  sign-in method such as llm-redact-pro's passkeys can serve its own pages and JSON
  endpoints. Host and Origin checks apply (POST included); these paths never need
  dashboard admission and are never forwarded.
- The Gemini adapter reports a created context cache's name (`cachedContents/…`) through the
  optional `SessionRouter.record_object_id` seam, as the OpenAI and Anthropic adapters already do
  for files, batches and conversations. llm-redact-pro uses it to keep a cache with the user who
  created it. Only reported outside static mode; nothing changes without a router that takes it.

### Changed

- The `vault-mysql` extra requires PyMySQL 1.2 or newer. Older releases carry on
  WITHOUT TLS when the server doesn't offer it, even with `ssl=` set, which IAM
  database authentication must never allow.

## [1.7.0] - 2026-09-28

### Security

- Session routers can veto the durable response-session map: `SessionRouter.record_response_id`
  may return `False` (a refused cross-namespace re-home, or a router that never reads the map), and
  the proxy then skips its durable write. Previously the proxy mirrored every mapping, so a
  per-user router that refused to move another user's response id into the reader's namespace was
  overruled by the durable row on its next lookup. Returning `None` keeps the historical behavior.
- The response-id map's size cap (10,000 rows) no longer trims rows of sessions that still hold
  mappings, on sqlite and RDBMS vaults alike. A per-user router reads a missing row as "that
  session was pruned" and resumes the chain in a fresh session, so busy traffic from other users
  could make an idle user's next chained turn reissue `«EMAIL_001»` for a new value while the
  provider's history still meant the old one. Only rows of sessions without mappings (pruned, or
  never redacting anything) are trimmed now; a live session's rows leave with the session.
- The in-memory vault manager no longer hands the session router a durable lookup: its "unknown"
  answer was indistinguishable from "that session was pruned", which orphaned every chained
  Responses turn under llm-redact-pro 0.11.0 and could reissue a placeholder number for a
  different value.

### Added

- Two optional seams for an access-control plugin, read via `getattr` so older plugins keep
  working:
  - `AccessGate.bind_sessions(store)` hands the gate a `plugin_api.SessionStore` over the running
    proxy's vault (`session_ids()`, `forget(ids)`), so a deleted user's vault sessions can be
    dropped through the live vault manager (whole sessions only; the configured static session is
    never forgotten). Every vault manager gains `forget_sessions`.
  - `SessionRouter.record_object_id(object_id, session_id)` receives the ids of objects a provider
    stores for later reads — uploaded files, OpenAI batches (and their output/error files), stored
    conversations, Anthropic message batches — with the session that created them, mirrored in the
    durable map unless the router returns `False`. Only called outside static mode. Adapters
    declare what they track via `tracks_object_ids` / `object_ids_from_body`.
- `llm-redact doctor` shows access-control rows from llm-redact-pro when it is installed (silent
  otherwise).

### Fixed

- The live prune fails safe on a misbehaving router: an `is_durable` that raises keeps the session
  (logged by exception type) instead of answering `POST /__llm-redact/sessions/prune` with a 500,
  and only an explicit `False` releases a session (a `None` from a buggy router used to prune it).
  The compaction-fork check follows the same contract: a raising `is_durable` no longer fails the
  request, and only an explicit `False` lets a session count as a fork.

## [1.6.0] - 2026-09-27

### Added

- Session routers may mark sessions as durable (`SessionRouter.is_durable(session_id)`, an
  optional member read via `getattr`). The live prune — the `session_ttl_days` loop and
  `POST /__llm-redact/sessions/prune` — keeps those sessions like the configured static session,
  because provider-side state (Responses chains, batches) still points into them and a recreated
  session would issue the same placeholder numbers for new values. llm-redact-pro uses it for each
  named user's copy of the static session. Routers without the member are unaffected.

### Fixed

- `compaction_forks` no longer counts a session this process has not seen yet whose vault already
  holds entries — a persisted conversation resumed after a restart owns the placeholders in its
  history — nor a session the router marks durable (llm-redact-pro's per-user copy of the static
  session has no first-message anchor for compaction to fork). The metric, the `/status` field and
  the dashboard pill now reflect only real history-compaction forks.

### Documentation

- The session docs (how-it-works, providers, api-coverage) now say that with llm-redact-pro's named
  users, the flows described as using "the static vault session" — realtime connections, batches,
  the Conversations API, Gemini context caching — use the requesting user's own copy of it.

## [1.5.0] - 2026-09-27

### Security

- `serve` now passes `proxy_headers=False` to uvicorn, so the ASGI client address is always the
  socket peer. uvicorn used to rewrite it from `X-Forwarded-For`, for any peer when
  `FORWARDED_ALLOW_IPS=*`. A client could then claim loopback or a trusted load balancer's address
  to an access gate.
- A WebSocket upgrade under a `/u/<key>/` path that no gate removed is refused without logging
  its path, the same as HTTP. The access-gate refusal line used to log it, key included.

### Added

- `plugin_api.ConfigSection` and `Registry.config_sections`: a plugin can own a top-level config
  table, such as llm-redact-pro's `[auth]`. The core parses it into `Config.extensions`, writes it
  back in `config show` and the config editor, and treats it as restart-only. Without the plugin the
  section is still an unknown key, and startup fails naming llm-redact-pro.
- Under mutual TLS, `serve` passes the verified client certificate to the app as the standard ASGI
  TLS extension (`scope["extensions"]["tls"]`), so an access gate can map certificates to users.
  Nothing in the core reads it.
- Optional access-gate members for browser sign-in and remote administration:
  - `guards_dashboard` makes the core ask the gate to admit every reserved endpoint except the
    monitoring probes. A refused browser GET is redirected only to a same-proxy
    `/__llm-redact/…` page (`Admission.redirect`); anything else is a 403.
  - `public_origin()` lets such a gate name the one `https://host` the proxy is reached at, which
    the Host and Origin checks then accept.
- New gate-only paths, answered by llm-redact-pro and a local 404 without it:
  `/__llm-redact/auth/login|callback|logout` (browser sign-in) and everything under
  `/__llm-redact/scim/v2/` (SCIM 2.0 provisioning, Host-checked but not Origin-checked).

### Changed

- `AccessGate.admit` may return an awaitable, so a gate can check a credential against a directory
  or an identity provider without blocking the event loop. Gates that answer directly keep
  working unchanged.

## [1.4.0] - 2026-09-26

### Removed

- All named-user and client-authentication code, which moves to llm-redact-pro:
  - the `/u/<key>/` and `x-llm-redact-user` key handling
  - the rule that requires a key once two users are verified
  - the `/__llm-redact/users` admin endpoints
  - the `llm-redact users` command and the verification-email sender
  - the `llm_redact.users` module
  - the `users` agent slash command

  With llm-redact-pro 0.8 installed, all of these work as before.

### Added

- A generic admission hook (`plugin_api.AccessGate`, `Registry.build_access_gate`). Before
  routing, it lets llm-redact-pro admit or refuse each HTTP request and WebSocket upgrade, and
  record which user each request belongs to.
- `plugin_api.CliCommand` and `Registry.cli_commands`, so a plugin can supply its own
  `llm-redact` subcommands, including their shell completions.
- `Registry.tool_base_url`, which lets a plugin change the base URL that `llm-redact run`
  passes to wrapped tools.

### Changed

- Every `x-llm-redact-*` request header is now dropped before forwarding, on HTTP and
  WebSocket. Before, only `x-llm-redact-user` was.
- Without llm-redact-pro, a `/u/<key>/…` path is answered locally with a 404. It is never
  forwarded or recorded, so the key cannot leak.
- A reserved `/__llm-redact/…` path reached through a stripped prefix is now answered
  locally. Before, it was forwarded to the provider.
- `/__llm-redact/users*` without llm-redact-pro now returns 404 instead of 403.
- Startup now fails with a clear error when a paid license tier or a `[users]` section
  expects access control that the installed llm-redact-pro does not provide. This happens
  with llm-redact-pro older than 0.8, or without the package.
- Startup also fails when a license key is configured and llm-redact-pro is installed but its
  plugin did not load, as happens with a pre-0.8 llm-redact-pro on this core. Before, the key
  fell back to Free and the proxy served with no access control.
- WebSocket connections are now recorded with the admitted user.
- The editions matrix (`docs/editions.md`) and the README list the llm-redact-pro Team
  deployment kit: a shared mutual-TLS team server on Docker, Podman and Kubernetes, for Team
  and above. This repository's Helm chart and container images stay keyless.
- `scripts/render_diagrams.sh` pins mermaid-cli 11, which reproduces the committed diagrams
  (12.0 changed the layout engine).

## [1.3.0] - 2026-09-25

### Removed

- The retired per-cloud license entitlement is no longer surfaced: `/status`'s `license`
  block, `llm-redact status`, and `llm-redact license show` (text and `--json`) drop the
  `clouds` field, and `ResolvedLicense.clouds` is gone. Nothing gated on it — the core
  enforces no tier. `License.clouds` (now defaulted and ignored) and the `CLOUDS` constant
  remain only so llm-redact-pro 0.4 and earlier keep working against this core.
- `llm_redact.cloud_detect` (best-effort cloud-platform detection via instance metadata
  probes, with the `LLM_REDACT_CLOUD` / `LLM_REDACT_SKIP_CLOUD_DETECT` env vars) is removed.
  It existed for the retired per-cloud license placement check and had no consumer; the
  proxy never called it.

### Changed

- The user guide's dashboard section describes the redesigned llm-redact-pro dashboard
  (sidebar views, picklists and type-ahead in the config editor, the unsaved-changes save
  bar).
- The architecture diagram draws the browser dashboard inside the llm-redact-pro box, and
  the documentation describes the current Free/Pro layout rather than how it came about.

## [1.2.0] - 2026-09-24

### Removed

- **The browser dashboard moved to llm-redact-pro.** The web page at
  `/__llm-redact/` (status pills, totals, upstreams, recent requests,
  sessions, users and routing cards), its config editor
  (`GET/POST /__llm-redact/config`) and its redaction-preview card
  (`POST /__llm-redact/preview`) are now part of the separately-installed
  llm-redact-pro package (Pro tier; 0.4 or newer). Without it those paths
  answer a local 404 that names the package (or the missing key, or a
  plugin that did not register) — still answered before routing, never
  forwarded, still hardened. Everything else stays free: the JSON
  `/status`, Prometheus `/metrics`, `/healthz`, `/readyz`, `/recent`,
  `/events`, `/sessions` (+ prune), `/audit`, `/users` and `/guide`
  endpoints, and every CLI — `llm-redact status`, `llm-redact preview`
  (the local dry run), `llm-redact config show` and the
  `/llm-redact:config-edit` plugin command. The dashboard screenshots and
  `scripts/capture_screenshots.py` moved with it.

### Added

- The dashboard seam: `plugin_api.Dashboard` / `plugin_api.DashboardHost`
  and `Registry.build_dashboard(tier)` (Free default: None). The core
  dispatches only its fixed dashboard paths (`proxy.DASHBOARD_PATHS`) to a
  registered dashboard, so a plugin can never shadow a core endpoint, and
  rebuilds it when a reload changes the resolved license tier.
  `ProxyState` satisfies `DashboardHost`: `config_file_path()`, the guard
  methods, `validate_config(candidate)` (the editor's dry run, extracted
  unchanged) and `preview(text)` (the live-pipeline dry run, extracted
  unchanged).
- `config.RESTART_ONLY_KEYS`: the one list `apply_config` pins and the
  editor shows read-only (it was duplicated in both).

### Fixed

- **A failed hot reload no longer half-applies the provider list.** When a
  reload changed the `[providers.*]` set and then failed in the routing
  factory (for example `[routing] enabled = true` without llm-redact-pro),
  the new adapter list was already installed while the old config stayed:
  a still-configured `[providers.custom.NAME]` upstream lost its adapter and
  its traffic was forwarded unredacted until the next good reload. The
  adapter list is now swapped together with the rest of the config.
- Keyless, `doctor`, `llm-redact status` and the dashboard no longer say
  "nothing gated" when llm-redact-pro is installed: that package runs the
  Free tier without a key and refuses its paid subsystems, so they now say
  its features need a key.
- The routing requires-package messages from `llm-redact routes|spend` and
  `doctor` now say `0.3 or newer`, so an installed llm-redact-pro that
  predates the routing layer is not mistaken for a missing one.

## [1.1.0] - 2026-09-22

### Added

- Routing seam for the llm-redact-pro routing layer: the
  `[upstreams]`/`[routing]`/`[prices]` config shapes, parser invariants and
  emitter (file-only, hot on SIGHUP, preserved by the config editor); the
  `plugin_api` `Router`/`RoutePlan`/`RouteDelivery` contract with
  `Registry.build_router` (the Free default fails closed naming the
  package); the policy-free routed-delivery driver in `proxy.py` (a request
  is routed only when a registered router plans it — the unrouted path is
  byte-identical); `llm_redact_routed_requests_total` /
  `llm_redact_reissues_total`; the `/status` `routing` block; the
  `routes list|test` / `spend` / `doctor --offline` parsers (dispatching to
  the pro package); the `/llm-redact:routes` and `/llm-redact:spend` plugin
  commands; the dashboard routing pill/table; the Anthropic 402/404 error
  types. Every surface reports honestly without the package;
  `[routing] enabled = true` without llm-redact-pro is a startup ConfigError
  naming it.

### Changed

- recent/events rows carry a `route` key (`null` on the unrouted path); the
  legacy delivery tail is the extracted
  `_deliver`/`_fault_response`/`_begin_audit_guarded` (behaviour-identical,
  pinned by the existing suites).

### Removed

- The routing implementation that landed in #31/#32 was reverted (#33) and
  ships in llm-redact-pro 0.3 instead (the owner's directive: routing is a
  Pro feature).

## [1.0.3] - 2026-07-29

### Added

- Plugin-first onboarding: every plugin command's proxy-presence guard
  now offers three PINNED setup tiers when the `llm-redact` CLI is
  missing — an ephemeral `uvx --from llm-redact-proxy llm-redact serve`
  run (nothing lands on PATH), a one-approval install
  (`uv tool install` / `pipx install` + `init --yes` +
  `service install`), or pointing `LLM_REDACT_PROXY_URL` at an existing
  proxy. The package name `llm-redact-proxy` is pinned verbatim in both
  directions by test (agent-improvised install commands are a
  supply-chain vector).
- Per-tool routing honesty in the guards: each tool's rendering states
  ITS routing truth — Claude Code checks `ANTHROPIC_BASE_URL` and names
  the `llm-redact run -- claude` relaunch, Codex/OpenCode check
  `OPENAI_BASE_URL` with their `run --` launch forms, and Cursor states
  plainly that its traffic is NOT protected outside custom-API-key mode
  with the base-URL override. A live proxy is never presented as a
  routed session.
- Claude Code marketplace plugin: `bin/llm-redact-posture` (read-only
  POSIX sh posture check, on the Bash tool's PATH) plus a `SessionStart`
  hook running it with `--quiet-ok` — reports CLI-missing / proxy-down /
  session-unrouted loudly, stays silent when healthy, never installs
  anything, and echoes URLs as scheme://host:port only. Behavioral
  tests drive all four states against a live loopback server
  (`tests/test_plugin_posture.py`).
- `opencode` is now a `TOOL_EXPORTS` entry: `llm-redact init --tools
  opencode` and `llm-redact run -- opencode` route OpenCode via
  `OPENAI_BASE_URL`.
- docs/plugins.md: "Plugin-first onboarding" section (the three tiers,
  the per-tool routing-honesty table, the SessionStart posture check,
  and the OpenCode JS plugin as a documented future option).

## [1.0.2] - 2026-07-19

### Added

- Privacy policy (`docs/privacy.md`): no telemetry or phone-home; what
  stays on the machine and what leaves it.

### Fixed

- Plugin command frontmatter: descriptions containing ": " rendered as
  invalid YAML, so Claude Code silently dropped ALL frontmatter fields
  (description, allowed-tools, disable-model-invocation) for the
  `recent`, `status`, and `config-edit` commands, and
  `claude plugin validate` rejected the plugin. The renderer now quotes
  YAML-unsafe values; the plugin passes official validation.

## [1.0.1] - 2026-07-17

### Added

- Interactive install script `scripts/install.sh`: detects the tools
  available on the machine (uv, pipx, pip, Homebrew, docker, podman),
  prompts for the preferred install method (`--method NAME` for
  non-interactive use), and prints every command before running it. The
  container methods pull `ghcr.io/asanderson/llm-redact:latest` and
  offer a loopback-published run.
- README Install section now shows the prebuilt-container path
  explicitly — `docker pull` / `podman pull` from
  `ghcr.io/asanderson/llm-redact` with the loopback publish spec — and
  links the install script.

## [1.0.0] - 2026-07-17

Initial public release. llm-redact was developed privately before this
debut; the public history starts here, at v1.0.0.

### Added

- **The transparent redaction proxy.** A local proxy sits between an
  agentic tool and its LLM provider: outbound requests are scanned for
  private values, each detected value is replaced with a deterministic
  `«TYPE_NNN»` placeholder whose mapping lives only in a local vault, and
  inbound responses — including streamed ones, even when a token splits
  across chunk boundaries — have the placeholders restored. Streaming is
  handled at the byte level across SSE, NDJSON, AWS eventstream, and
  WebSocket framings; unrecognized traffic passes through verbatim
  (never break the tool), and upstream faults fail closed with
  provider-shaped errors.
- **Detection**: 80+ built-in rules — vendor API keys and tokens
  (prefix-anchored), credit cards/IBANs/phones, checksum-validated
  national identifiers across 20+ countries, PGP/private-key armor, and
  checksum-vetoed crypto wallet addresses — plus user deny strings
  (always-win, tier 0), per-type allowlists, per-rule redact/warn/block
  modes, language scoping, custom rules with named validators, and
  optional person-name NER behind five interchangeable backends (spaCy,
  GLiNER, Presidio, Stanza, Hugging Face). A recall==1.0 benchmark gate
  and a real-world false-positive corpus pin detection quality in CI.
- **Providers**: Anthropic (Messages + Batches), OpenAI (Chat,
  Responses, Conversations, Files/Batches, Realtime WS, images/audio/
  video), Google Gemini (+ Live WS, context caching, batch), AWS
  Bedrock, Azure OpenAI, GCP Vertex (Gemini and Claude), Cohere, Ollama
  native, and any number of named custom OpenAI-compatible upstreams
  (vLLM, LM Studio, OpenRouter, …). Embeddings and file uploads are
  redact-only; the endpoint matrix is pinned by test in both directions.
- **Vault**: deterministic placeholder issuance — the same value always
  gets the same token within a session — with in-memory and persistent
  SQLite backends, session lifecycle CLI, and strict never-restore-
  across-sessions isolation.
- **Ops surface**: a self-contained local dashboard with a guarded
  config editor (validate → atomic write → SIGHUP hot reload), redaction
  preview dry-run, Prometheus metrics, health endpoints, a live SSE
  event feed, structured JSON logs, `doctor` diagnostics, and an honest
  posture block that surfaces every protection opt-out — warn-mode
  rules, disabled providers, MCP exemptions, language scoping — loudly.
- **Agent plugins** for Claude Code, Codex, OpenCode, and Cursor: ten
  slash commands mirroring the dashboard and config editor, with a
  proxy-presence guard and real-output screenshots in the docs.
- **Deployment**: hardened Dockerfile (multi-arch), k8s sidecar
  manifest, a Helm chart with sidecar and standalone modes plus optional
  HPA autoscaling, systemd/launchd service units, shell completions, an
  init wizard, and an env-injecting `run` wrapper. Non-loopback binds
  are fail-closed behind full mutual TLS.
- **Assurance**: split-at-every-offset streaming equivalence sweeps,
  property-based tests, differential codec fuzzing, a red-team boundary
  suite, mutation-testing gates, a complexity-coverage gate (every
  branching function executed by the suite), reproducible builds, SBOMs,
  and signed release artifacts.

### Licensing

- The core is **free and open-source software under GNU AGPL-3.0-only**,
  with nothing gated: no license keys, tiers, or seat caps anywhere in
  this repository. Contributions are accepted under `docs/CLA.md`.
- The separately-installed proprietary `llm-redact-pro` package
  (**coming soon**) will supply additional operational subsystems —
  server RDBMS vaults, vault encryption at rest, the audit log and its
  object-store sinks, OpenTelemetry export, per-conversation sessions,
  and named users. Configuring one of those without the package fails
  closed naming the feature and the package — never a silent downgrade.
