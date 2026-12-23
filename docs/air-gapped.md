# Air-gapped installations

How to run llm-redact, NER models included, inside an enclave that has no
route to the internet. Everything the proxy needs is prepared on a connected
machine and carried in; inside, nothing is downloaded and nothing but your
LLM provider is ever contacted (and, when you enable the opt-in `llm` NER
backend, the model server you name for it, on loopback by default).

With `[detection.ner] allow_download` unset (it defaults to `false`) the
proxy opens no connection to load a model: the Hub backends (`hf`, `gliner`,
`gliner2`) read local folders only, the Hugging Face libraries' own offline
switches are set before they are imported, GLiNER folders carry their base
model's tokenizer and configuration, and Presidio's email check uses the
public suffix list its package ships. The CI `airgap` job proves this on
every change: it runs the steps below inside a network namespace with no
route, where no connection can succeed, and fails on any attempt made
through Python's `socket` module to resolve a host or open a connection
(native code that connects by itself, such as hf-xet's download client, is
not seen by that check; the namespace still stops it)
([`.github/workflows/ci.yml`](../.github/workflows/ci.yml),
[`tests/airgap/`](../tests/airgap)).

![Flowchart of where NER model weights come from and the air-gap path: models pull --to writes portable folders with a SHA-256 manifest on a connected machine; they are carried into the enclave, checked with models verify --dir, put to a plugin's model-load policy when one is installed, and loaded with downloads off](diagrams/model-supply-chain.png)

*Static diagram. [Mermaid source](diagrams/model-supply-chain.mmd).*

## What the enclave needs

1. **The software**: the `-ner` container image
   (`ghcr.io/asanderson/llm-redact:<version>-ner`: the `hf` and `gliner`
   extras on a CPU-only torch), or, without containers, a wheelhouse
   ([deployment.md, "Offline installs"](deployment.md#offline-installs-no-container)).
   On native Windows, each release after 1.13.1 attaches one ready to install
   (without the NER extras:
   [below](#native-windows-the-releases-wheelhouse)); a WSL distribution takes
   the Linux path ([WSL](#wsl)).
2. **The models**: one folder per model, written by `llm-redact models pull
   --to DIR`, with the manifest `llm-redact-models.json` beside them (every
   file's size and SHA-256). Each folder is self-contained: a GLiNER model's
   folder includes its base model's tokenizer and configuration.
3. **A configuration** that loads the folders by their local paths — the
   `[detection.ner.models]` lines `models pull` prints — and leaves
   `allow_download` unset.

spaCy, Presidio and Stanza models are not Hugging Face snapshots: carry the
spaCy model's wheel (for example `en_core_web_sm-3.8.0-py3-none-any.whl`)
or Stanza's resource directory alongside (`llm-redact models list` prints
their install commands). The `-ner` image carries neither spaCy nor
Presidio; use a wheelhouse with `--extra presidio` for those backends.

## What still leaves the enclave

Only your requests to the LLM provider you configure, redacted as everywhere
else ([privacy.md](privacy.md)). The provider can itself be inside the
enclave: a private endpoint (`[providers.NAME] upstream_base_url`), or a
local model server such as Ollama or vLLM (`[providers.ollama]`,
`[providers.custom.NAME]`). The proxy sends no telemetry of its own (the
OpenTelemetry export and the audit sinks are opt-in and point where you
configure them), verifies a license offline, and never downloads a model
unless `allow_download = true` is set — and then only at startup.

## On the connected machine

```bash
# 1. The software: the -ner image (or build a wheelhouse instead).
docker pull ghcr.io/asanderson/llm-redact:<version>-ner
docker buildx imagetools inspect ghcr.io/asanderson/llm-redact:<version>-ner | grep -m1 '^Digest:'   # the <digest>
cosign verify ghcr.io/asanderson/llm-redact@<digest> \
  --certificate-identity-regexp '^https://github\.com/asanderson/llm-redact/\.github/workflows/release\.yml@refs/tags/v[0-9]+\.[0-9]+\.[0-9]+$' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
docker save ghcr.io/asanderson/llm-redact:<version>-ner | gzip > llm-redact-ner.tar.gz

# 2. The models the enclave's configuration will load, named by Hub id.
cat > pull.toml <<'EOF'
[detection.ner]
enabled = true
backends = ["hf", "gliner"]
EOF
mkdir -m 0755 models     # writable by you alone (see below)
docker run --rm --user "$(id -u):$(id -g)" -e HF_HOME=/tmp/hf \
  -v "$PWD/models:/out" -v "$PWD/pull.toml:/cfg/pull.toml:ro" \
  ghcr.io/asanderson/llm-redact:<version>-ner \
  models pull --to /out --as /models --config /cfg/pull.toml
#   -> prints the [detection.ner.models] lines for the folders mounted at /models
#   (an installed llm-redact runs the same: llm-redact models pull --to models --as /models ...)
llm-redact models verify --dir models    # or the same through docker run, as above
sha256sum models/llm-redact-models.json  # note it: compare it inside
tar czf models.tar.gz models
```

In step 1, the `<digest>` is the top-level `Digest:` line that
`imagetools inspect` prints, the image's multi-platform index: only that
digest is signed, not the per-platform images listed under it. The
signature is a Sigstore bundle attached to the index (no `.sig` tag), so it
takes a cosign release that verifies Sigstore bundle signatures: cosign 3
verifies it as shown; cosign 2.6 needs `--new-bundle-format` added.

`models pull` fetches each model at the revision the model catalog pins (or
your `[detection.ner.revisions]` pin), with exactly the files the loader
reads. It needs network access to huggingface.co (and `HF_TOKEN` for a gated
model). The manifest makes `verify --dir` catch a damaged or partial copy;
it travels with the folders, so carry its SHA-256 by a separate channel if
someone on the way could alter both. For the same reason, nobody but you may
be able to write into `models/` before you have noted that SHA-256: whoever
can change a file there can rewrite the manifest to match, and the hash you
note would then vouch for the changed copy. The pull above therefore runs
the container as your own user (`--user`, with its Hugging Face cache in the
container's `/tmp`; rootless Podman: `--userns=keep-id`) into a folder only
you can write, never into a world-writable one.

## Inside the enclave

```bash
docker load < llm-redact-ner.tar.gz
tar xzf models.tar.gz
sha256sum models/llm-redact-models.json  # the value you noted outside

docker run --rm --network none -v "$PWD/models:/models:ro" \
  ghcr.io/asanderson/llm-redact:<version>-ner models verify --dir /models
```

Write the configuration with the lines `models pull` printed (and your
provider settings):

```toml
[detection.ner]
enabled = true
backends = ["hf", "gliner"]

[detection.ner.models]
hf = "/models/hf-OpenMed--OpenMed-PII-SuperClinical-Small-44M-v1"
gliner = "/models/gliner-urchade--gliner_small-v2.1"
```

Check it with no network at all, then run the proxy:

```bash
docker run --rm --network none -v "$PWD/models:/models:ro" \
  -v "$PWD/config.toml:/etc/llm-redact/config.toml:ro" \
  ghcr.io/asanderson/llm-redact:<version>-ner serve --check --config /etc/llm-redact/config.toml

docker run -d --name llm-redact -p 127.0.0.1:8787:8787 --stop-timeout 90 \
  -v llm-redact-data:/data -v "$PWD/models:/models:ro" \
  -v "$PWD/config.toml:/etc/llm-redact/config.toml:ro" \
  ghcr.io/asanderson/llm-redact:<version>-ner serve --config /etc/llm-redact/config.toml
docker exec llm-redact llm-redact doctor
```

`serve --check` builds every detector, models included, exactly as the
startup does. An empty or unmounted `/models` stops it with `… is not a
directory: a model folder must be in place when the proxy starts …`
([troubleshooting](troubleshooting.md)); a folder that is incomplete names
what the loader misses. `doctor` reports under `models` that downloads are
off and that each model loads from its folder.

## Native Windows: the release's wheelhouse

Each release after 1.13.1 attaches `llm-redact-X.Y.Z-wheelhouse-win_amd64.zip`
to its GitHub Release (1.13.1 and the releases before it have none): the
release's wheel and every package `uv.lock` names for
the base install and the crypto, keyring, realtime and extract extras, as
wheels for x64 Windows and Python 3.11 to 3.14, with the `requirements.txt`
the install reads (each package at its locked version, with its SHA-256)
and `SHA256SUMS`. The release workflow builds it on Windows
([`scripts/build_wheelhouse.py`](../scripts/build_wheelhouse.py)), runs the
install below with no index for each of those Pythons (then `pip check`,
`serve --check` and `doctor`), and attaches it with a signed build
provenance attestation.

On the connected machine:

```powershell
gh release download vX.Y.Z --repo asanderson/llm-redact --pattern "llm-redact-X.Y.Z-wheelhouse-win_amd64.zip"
gh attestation verify llm-redact-X.Y.Z-wheelhouse-win_amd64.zip --repo asanderson/llm-redact
(Get-FileHash -Algorithm SHA256 llm-redact-X.Y.Z-wheelhouse-win_amd64.zip).Hash   # note it
```

Carry the zip in, with an installer of Python 3.11 to 3.14 for x64 Windows
(python.org's, which installs the `py` launcher used below), then, inside:

```powershell
(Get-FileHash -Algorithm SHA256 llm-redact-X.Y.Z-wheelhouse-win_amd64.zip).Hash   # the value you noted
Expand-Archive llm-redact-X.Y.Z-wheelhouse-win_amd64.zip -DestinationPath C:\llm-redact\wheelhouse
cd C:\llm-redact\wheelhouse

# Every file as SHA256SUMS lists it, and no file it does not list:
$listed = @{}
foreach ($line in Get-Content SHA256SUMS) {
  $hash, $name = $line -split '  ', 2
  $listed[$name] = $true
  if ((Get-FileHash -Algorithm SHA256 -LiteralPath $name).Hash -ne $hash) { throw "SHA-256 differs: $name" }
}
Get-ChildItem -File | Where-Object { $_.Name -ne 'SHA256SUMS' -and -not $listed[$_.Name] } |
  ForEach-Object { throw "not listed in SHA256SUMS: $($_.Name)" }

py -3.13 -m venv C:\llm-redact\venv      # or -3.11, -3.12, -3.14: the Python you carried in
$python = 'C:\llm-redact\venv\Scripts\python.exe'
& $python -m pip install --no-index --find-links . --no-deps --require-hashes -r requirements.txt
& $python -m pip install --no-index --no-deps llm_redact_proxy-X.Y.Z-py3-none-any.whl
& $python -m pip check
C:\llm-redact\venv\Scripts\llm-redact.exe doctor
```

`doctor` exits 0 when no row FAILs. The attestation vouches for the zip,
the hash you note carries that to the other side, and the `SHA256SUMS`
check shows that the folder holds exactly what the release built.

The wheelhouse carries no NER extra: torch's wheel alone takes hundreds of
megabytes for each Python. For NER on a Windows machine without internet,
run the proxy in a WSL distribution with the `-ner` image or the Linux
wheelhouse ([WSL](#wsl)), or build a wheelhouse of your own on a connected
x64 Windows machine from a checkout of the release, with uv installed: PyPI's
Windows torch wheels are the CPU build, so the script needs no torch split.

```powershell
python scripts\build_wheelhouse.py --wheel llm_redact_proxy-X.Y.Z-py3-none-any.whl --out wheelhouse `
  --python 3.13 --extra crypto --extra keyring --extra realtime --extra extract --extra hf --extra gliner
```

It downloads the locked wheels and runs the same install and checks; carry
the folder in and install it as above.

## WSL

Inside a WSL distribution llm-redact is a Linux install: the `-ner` image
in the distribution's Docker or Podman, or a Linux wheelhouse
([deployment.md, "Offline installs"](deployment.md#offline-installs-no-container),
built on a connected Linux machine of the distribution's CPU architecture
and Python minor version). What differs is bringing WSL and the
distribution in:

1. On the connected machine, take WSL's package for x64 Windows,
   `wsl.<version>.x64.msi` from [WSL's releases](https://github.com/microsoft/WSL/releases),
   and an approved root filesystem as a tar file: one your organization
   publishes, or a distribution you set up in WSL there and wrote with
   `wsl --export <name> rootfs.tar`. Carry both in with the wheelhouse or
   the saved image.
2. Inside, from an administrator's PowerShell, enable the Virtual Machine
   Platform feature, restart, install the package, and import the root
   filesystem:

   ```powershell
   dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart
   # restart Windows, then:
   msiexec /i wsl.<version>.x64.msi
   wsl --import llm-redact C:\WSL\llm-redact rootfs.tar --version 2
   wsl -d llm-redact
   ```

3. In the distribution, install from the wheelhouse with no index, as
   deployment.md shows, or `docker load` the image, and continue with
   [Inside the enclave](#inside-the-enclave).

Keep the vault, the model folders and the wheelhouse on the
distribution's own file system (under `/home` or `/opt`), not under
`/mnt/c`: the proxy refuses a SQLite vault on a Windows drive (its locks do
not hold there), and models load slowly from one; `doctor` names both.

## Model folders on native Windows

`models pull --to` and `models verify --dir` work the same in PowerShell
(`llm-redact models pull --config pull.toml --to D:\models`). The lines
it prints name the folders by their Windows paths; written as TOML literal
strings (`hf = 'D:\models\hf-…'`) the backslashes need no escaping. Three
things differ from Linux:

- The Hugging Face cache `models pull` fills stores each revision's files
  whole when Windows will not let it create symbolic links (without
  Developer Mode or an administrator's rights), so a cache holding several
  revisions of a model takes more disk.
- Replacing a folder a running proxy loaded (`models pull --to` over it)
  needs the proxy stopped: Windows keeps a loaded model's files open, and
  the command says so and leaves the folder whole.
- `scripts/ner_ci_env.sh` and `scripts/cpu_torch.py`, the CI's CPU-torch
  recipe, are Linux tools. On Windows PyPI's torch wheels are already the
  CPU build, so `pip install "llm-redact-proxy[hf,gliner]"` is the whole
  install. A weekly CI job (`ner-windows`, [ner-bench.md](ner-bench.md#ci))
  loads the default models there, from the cache and from the folders.

## Kubernetes (Helm)

Put the model folders on a volume (for example a PersistentVolumeClaim you
fill from `models.tar.gz`) and point the chart at it:

```yaml
image:
  variant: ner          # the -ner image tag
models:
  volume:
    persistentVolumeClaim: { claimName: llm-redact-models, readOnly: true }
extraConfig: |
  [detection.ner]
  enabled = true
  backends = ["hf", "gliner"]
  [detection.ner.models]
  hf = "/models/hf-OpenMed--OpenMed-PII-SuperClinical-Small-44M-v1"
  gliner = "/models/gliner-urchade--gliner_small-v2.1"
```

The chart mounts the volume read-only at `/models` and sets
`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`; the container's root
filesystem stays read-only. Mirror the image into the enclave's registry and
set `image.repository` to it. Check the volume from the pod:
`kubectl exec deploy/<release>-llm-redact -c llm-redact -- llm-redact models verify --dir /models`.

## systemd (native installs)

Install from the wheelhouse ([deployment.md, "Offline installs"](deployment.md#offline-installs-no-container)),
put the folders somewhere the service user can read, write the
configuration with their paths, then `llm-redact service install`. The
generated unit already runs with `ProtectHome=read-only` and writes only
the llm-redact data, config and state directories; models load from the
folders, so it needs no writable cache.

`service install` writes a systemd **user** unit
(`~/.config/systemd/user/llm-redact.service`). systemd's own egress filter,
`IPAddressDeny=` / `IPAddressAllow=`, has **no effect** there: a user
service manager cannot attach the cgroup BPF programs it needs, so systemd
logs `unit configures an IP firewall, but not running as root.` once and
starts the service with no filter at all. To keep the proxy from reaching
anything but your provider (and, with the `llm` NER backend, its model
server: on loopback it needs no rule of its own), use one of these instead:

- **The host's (or the enclave's) firewall**, for the account the proxy
  runs as. Run it under a dedicated account so the rule limits nothing
  else; for example, with nftables and an account named `llm-redact`:

  ```
  table inet llm_redact_egress {
    chain output {
      type filter hook output priority 0; policy accept;
      meta skuid "llm-redact" oif "lo" accept
      meta skuid "llm-redact" ip daddr 10.20.0.15 accept   # your provider
      meta skuid "llm-redact" drop
    }
  }
  ```

- **A system unit you write yourself** (`/etc/systemd/system/`, with
  `User=` a dedicated account and the generated unit's `ExecStart=`), where
  the system manager applies

  ```ini
  [Service]
  IPAddressDeny=any
  IPAddressAllow=localhost
  # your provider's address(es), for example a private endpoint or local model server:
  IPAddressAllow=10.20.0.15/32
  ```

  on a kernel with eBPF control-group support (systemd.resource-control(5));
  check that `journalctl -u llm-redact` shows no `configures an IP
  firewall, but` line.

Either way `localhost` must stay allowed: your tools reach the proxy over
loopback. Treat both as defense in depth beside the enclave's own firewall.

## Troubleshooting

- `… is not a directory: a model folder must be in place …` — the folder
  named in `[detection.ner.models]` is not there: mount or copy it, and
  check it with `models verify --dir`.
- `… is not (completely) in the local Hugging Face cache, and downloads are
  off …` — the configuration names a Hub id instead of a folder: use the
  lines `models pull --to` printed.
- `models verify --dir`: `SHA-256 differs from the manifest`, `missing`,
  `not listed in the manifest` — the copy is damaged or was changed: carry
  the folder again.
- `[detection.ner] backend = "…" but the … extra is not installed` — the
  stock image or an install without the NER extras: use the `-ner` image or
  a wheelhouse with the backend's extra.

Each message has its entry in [troubleshooting.md](troubleshooting.md).
