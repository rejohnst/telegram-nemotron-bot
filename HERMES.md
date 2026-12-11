# Hermes Agent with the local Nemotron NIM

This guide connects a host-installed [Hermes Agent](https://github.com/NousResearch/hermes-agent)
to the Nemotron 3.5 Lightning NIM managed by this repository on a DGX Spark.
Inference stays on the Spark. Hermes may still contact external services for
enabled tools and messaging gateways.

## Architecture

```text
Telegram ──► Hermes gateway ──► Hermes Agent and tools
                                      │
                                      │ OpenAI-compatible API
                                      ▼
                            127.0.0.1:8000
                                      │
                                      ▼
                         Nemotron 3.5 Lightning NIM
```

The Compose configuration publishes NIM as `127.0.0.1:8000:8000`. Docker
services continue to use `http://nim:8000`; the host-loopback binding lets
Hermes reach NIM without exposing inference to the LAN.

## 1. Start and verify NIM

Run these commands from this repository on the Spark:

```bash
MODEL_PRESET=model-presets/nemotron-3.5-lightning.env

./compose-model "$MODEL_PRESET" \
  -p telegram-bot up -d nim

docker compose -p telegram-bot ps
curl -sf http://127.0.0.1:8000/v1/health/ready
curl -sf http://127.0.0.1:8000/v1/models
```

The health request should report `ready`. The models response should include:

```text
nvidia/nemotron-3.5-lightning-30b-a3b
```

If NIM is still loading checkpoint shards, wait for it to become healthy before
configuring or testing Hermes.

## 2. Run the Hermes setup wizard

Install Hermes using its upstream instructions, then run its setup wizard. For
the relevant choices:

1. Choose **Blank Slate**. It installs the minimal agent while still allowing
   capabilities to be enabled later.
2. Choose **NVIDIA NIM** as the provider.
3. Finish the wizard. Some Hermes versions select the provider without asking
   for a local base URL or model; configure those explicitly in the next step.

## 3. Configure local inference

Run these commands as the same Linux user that will run Hermes and its gateway:

```bash
hermes config set NVIDIA_BASE_URL http://127.0.0.1:8000/v1
hermes config set NVIDIA_API_KEY local-nim-no-auth
hermes config set model.provider nvidia
hermes config set model.default nvidia/nemotron-3.5-lightning-30b-a3b
hermes config set model.context_length 131072
```

Local NIM does not require an inference API key. Hermes currently requires a
non-empty credential for its built-in `nvidia` provider, so
`local-nim-no-auth` is a harmless placeholder. Do not give Hermes the NGC key
used by Docker to download NIM images.

Hermes stores configuration and credentials under `~/.hermes/`. Do not add
that directory or its `.env` file to this repository.

## 4. Validate chat and tool calling

First verify a minimal inference request:

```bash
hermes -z "Reply exactly HERMES_OK"
```

Expected response:

```text
HERMES_OK
```

Then start the interactive client:

```bash
hermes
```

Use a harmless tool-call test, for example:

```text
Use the terminal to run uname -a and summarize the result.
```

Do not continue to an unattended gateway until both ordinary inference and a
basic tool call work.

## 5. Configure the Telegram gateway

Run:

```bash
hermes gateway setup
```

Recommended choices:

- Create a separate bot with BotFather. Do not reuse the token consumed by the
  `nemotron-telegram-bot` container; two long-polling clients cannot reliably
  share one Telegram bot token.
- Enter the numeric Telegram user IDs allowed to use Hermes. Do not leave the
  allowlist empty.
- Use your own account as the home channel if desired.
- Install the gateway as a system service if it should start after reboot.

Follow the service name and verification commands printed by Hermes. Service
names can vary between Hermes releases.

## 6. Security considerations

Hermes is an agent, not only a chat interface. Enabled terminal and file tools
can act with the permissions of the Linux account running Hermes.

- Keep NIM bound to `127.0.0.1`; do not change it to `0.0.0.0` without adding
  authentication and network access controls.
- Prefer a sandboxed terminal backend for untrusted tasks. A local terminal
  backend can modify files and execute commands directly on the Spark.
- Treat retrieved web pages and attachments as untrusted input because they can
  contain prompt-injection instructions.
- Restrict the Telegram gateway to explicit user IDs and protect the bot token.
- Start with a small toolset and enable additional capabilities deliberately.
- Periodically review the Hermes gateway logs, sessions, saved skills, and
  scheduled jobs.

## 7. Reboot and recovery check

The NIM service uses Docker's `restart: always`. If the Hermes gateway was
installed as a system service, both components should start automatically after
the Spark reboots. NIM may need several minutes to load before inference is
available.

After a reboot, verify:

```bash
docker compose -p telegram-bot ps
curl -sf http://127.0.0.1:8000/v1/health/ready
hermes -z "Reply exactly HERMES_OK"
```

Also check the gateway service using the exact `systemctl` or journal command
printed during `hermes gateway setup`. If you use self-hosted Firecrawl for web
extraction (section 8), check it too:
`cd ~/firecrawl && docker compose ps`.

## 8. Web search and page extraction (optional)

Without a web backend, Hermes answers that it has no web-search tool. Hermes
splits web access into **search** (`web_search`) and **extract**
(`web_extract`, which fetches a page's text), and each can use a different
backend. The setup below was tested on the Spark on 2026-12-08: DDGS for search
and a self-hosted Firecrawl for extraction, so neither needs an API key and
page fetches stay on the Spark.

### Choosing backends

| Backend | Does | Needs | Notes |
|---|---|---|---|
| DDGS (DuckDuckGo) | search | nothing | Unofficial; can be rate-limited or break when DuckDuckGo changes |
| SearXNG | search | `SEARXNG_URL` | This stack's `searxng` is internal-only; Hermes needs it published on loopback |
| Brave Search | search | `BRAVE_SEARCH_API_KEY` | Free tier, 2,000 queries a month |
| Firecrawl | search + extract | `FIRECRAWL_API_URL` (self-hosted) or `FIRECRAWL_API_KEY` | Self-hosting described below |
| Tavily | search + extract | optional `TAVILY_API_KEY` | Keyless when selected; sends queries and URLs to Tavily |

Hermes also lists Exa, Parallel, Keenable, Perplexity, xAI, OpenAI Codex and the
Nous Tool Gateway; see its
[web search documentation](https://hermes-agent.nousresearch.com/docs/user-guide/features/web-search).
With no backend configured, Hermes falls back to a free keyless ring (Exa,
Parallel, Firecrawl, Keenable). Set `web.keyless_fallback: false` to stop that.
Once a backend is selected, adding another provider's key does not switch to it.

### Search with DDGS

```bash
hermes config set web.search_backend ddgs
```

Hermes installs the `ddgs` Python package on first use. If that fails, Hermes
documents `python -c "import pm; pm.sync_venv(['ddgs'], explicit=True)"`, run
in Hermes' own Python environment.

### Self-hosted Firecrawl for extraction

Firecrawl's self-host stack (API and workers, Playwright, Redis, RabbitMQ,
PostgreSQL and FoundationDB) built and ran on the Spark's ARM64 CPU. It used
about 3.4 GiB at idle; the API and Playwright containers are capped at 8 GiB
and 4 GiB. Run it as its own Compose project outside this repository.

1. Clone the release that
   [Firecrawl's self-hosting guide](https://docs.firecrawl.dev/contributing/self-host)
   targets, and create its `.env`:

   ```bash
   git clone https://github.com/firecrawl/firecrawl.git ~/firecrawl
   cd ~/firecrawl
   git checkout v2.11.162
   cat > .env <<EOF
   USE_DB_AUTHENTICATION=false
   POSTGRES_USER=postgres
   POSTGRES_PASSWORD=$(openssl rand -hex 24)
   POSTGRES_DB=postgres
   EOF
   chmod 600 .env
   ```

2. Pin `nodesig`. In v2.11.162, `apps/api/native/Cargo.toml` takes the
   `nodesig` Rust crate from its Git default branch and the release has no
   `Cargo.lock`. `nodesig` 2.0.0 now requires `kuchikiki 0.8.9-speedreader`,
   which conflicts with this release's `kuchikiki 0.8.2`, so the build fails in
   `pnpm install` with "failed to select a version for `kuchikiki`". Pin
   `nodesig` to the revision recorded just before Firecrawl's own fix
   (`7c16513e6`, v2.11.793):

   ```bash
   REV=$(git show 7c16513e6^:apps/api/native/Cargo.lock | grep -A3 'name = "nodesig"' \
     | sed -n 's/.*nodesig#\([0-9a-f]\{7,40\}\)".*/\1/p')
   echo "nodesig rev: ${REV:?not found}"   # b8ebc4a710810dbc36e189d9a0df87b877702b3c
   sed -i "s|^nodesig = { git = \"https://github.com/firecrawl/nodesig\" }|nodesig = { git = \"https://github.com/firecrawl/nodesig\", rev = \"$REV\" }|" \
     apps/api/native/Cargo.toml
   git diff > ~/firecrawl-nodesig-pin.patch
   ```

   Keep this uncommitted change; `git checkout` or `git stash` removes it. A
   release from v2.11.793 on includes Firecrawl's fix instead, but is newer
   than the guide.

3. Bind the API to loopback and restart the long-running services after a
   reboot. The default API is unauthenticated and published on every
   interface; anything that can reach it can make the Spark fetch any URL,
   including internal addresses. Compose reads this file automatically:

   ```bash
   cat > docker-compose.override.yml <<'EOF'
   services:
     api:
       ports: !override
         - "127.0.0.1:${PORT:-3002}:${INTERNAL_PORT:-3002}"
       restart: unless-stopped
     playwright-service:
       restart: unless-stopped
     nuq-postgres:
       restart: unless-stopped
     rabbitmq:
       restart: unless-stopped
     redis:
       restart: unless-stopped
     foundationdb:
       restart: unless-stopped
   EOF
   docker compose config --format json 2>/dev/null \
     | python3 -c 'import json,sys; s=json.load(sys.stdin)["services"]; print(s["api"]["ports"]); print({k: v.get("restart") for k, v in s.items()})'
   ```

   The API should show only `host_ip` `127.0.0.1`. `foundationdb-init` is a
   one-shot setup job and keeps its own policy. `unless-stopped` brings the
   services back after a reboot unless you stopped them yourself.

   `foundationdb-init` exits 0 with `Database created` on the first start.
   Any later `docker compose up` may re-run it, and it then exits 1 with
   `ERROR: Database already exists!`. That is expected: the database from the
   first run is kept, and the other services are unaffected.

4. Build and start it, then check a scrape. The first build takes a while.
   v2.11.162 has no `/health/readiness` route (404); the root returns 200:

   ```bash
   docker compose up --build -d
   docker compose ps --all
   curl -sS --max-time 75 -X POST http://127.0.0.1:3002/v2/scrape -H 'Content-Type: application/json' \
     -d '{"url":"https://example.com","formats":["markdown"],"timeout":60000}' | head -c 200; echo
   ```

   Expect `"success":true` and the page as markdown. No API key is needed.

### Point Hermes at the backends

Add the Firecrawl URL to `~/.hermes/.env`:

```bash
FIRECRAWL_API_URL=http://127.0.0.1:3002
```

Then select the backends, enable **Web Search & Extract** for both the CLI and
Telegram in `hermes tools` (tools are enabled per platform), and restart:

```bash
hermes config set web.search_backend ddgs
hermes config set web.extract_backend firecrawl
hermes gateway restart
hermes setup
```

Verify end to end, and confirm the fetch reached your Firecrawl rather than a
hosted fallback:

```bash
hermes -z "Search the web for the vLLM Inkling 2 Mini recipe, open the top result, and summarise it in three bullet points."
cd ~/firecrawl && docker compose logs --since 10m api | grep -i "recipes.vllm.ai" | tail -3
```

Web pages are untrusted input (section 6). With terminal and file tools also
enabled, decide deliberately whether the Telegram gateway needs web access.

## Troubleshooting

### `No usable credentials found for provider 'nvidia'`

Set the local placeholder credential and retry:

```bash
hermes config set NVIDIA_API_KEY local-nim-no-auth
```

### Connection refused on `127.0.0.1:8000`

Confirm the container is running and that Compose applied the loopback mapping:

```bash
docker compose -p telegram-bot ps
docker port nemotron-nim 8000
```

The published address should be `127.0.0.1:8000`, not `0.0.0.0:8000`.

### Model not found

Query NIM and use the exact advertised ID:

```bash
curl -sf http://127.0.0.1:8000/v1/models
```

For the preset documented here, the expected ID is
`nvidia/nemotron-3.5-lightning-30b-a3b`.

### Gateway starts before NIM is ready

The gateway can start while NIM is still loading. Wait until the NIM health
endpoint reports `ready`, then retry the Telegram message. If the gateway exits
instead of remaining available, restart its service using the command printed
by the Hermes installer.
