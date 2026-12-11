# Inkling 2 Mini + Hermes Agent LoRA + DSpark on DGX Spark

Configuration checked on 2026-12-07 and first served on the target Spark on
2026-12-08. Checked there: the image build and adapter conversion, startup with
every flag, both model IDs, chat on each, the adapter changing temperature-0
output, the reasoning-effort default, DSpark acceptance, and Hermes tool calls
(a web search and page fetch through `inkling-2-mini-hermes` and the `inkling`
tool-call parser). Still to check before replacing a working deployment
permanently: Telegram replies and `/think`, and memory use under a long
response.

## What runs

| Piece | Source | Pin |
|---|---|---|
| Base model | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (NVFP4 experts, BF16 attention) | `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` |
| DSpark speculator | `mtp.safetensors` in the same checkpoint | same revision |
| LoRA | [`AtomicChat/Inkling-2-Mini-Hermes-Agent-LoRA`](https://huggingface.co/AtomicChat/Inkling-2-Mini-Hermes-Agent-LoRA) (community, Apache-2.0) | `9abe79568bf21dd60ca23ee98b8007c7b766fddc` plus SHA-256 |
| Server | `vllm/vllm-openai:nightly` (vLLM 0.35.0rc1.dev376, torch cu130) | digest `sha256:05721c25…10ae34` |

`compose-model` selects `docker-compose.inkling.yml` automatically for this
preset. Like Bolt, it replaces the `nim` service runtime and keeps its
service/container names, GPU reservation, restart policy, client dependencies
and endpoints. One server publishes two model IDs:

- `thinkingmachines/Inkling-2-Mini`: the base model. The Telegram bot uses it.
- `inkling-2-mini-hermes`: the base plus the LoRA, for Hermes Agent.

Endpoints are unchanged: `http://nim:8000/v1` in Docker and
`http://127.0.0.1:8000/v1` on the Spark.

### The adapter needs converting

The LoRA was trained with Unsloth on a 4-bit Transformers build and names its
tensors `model.language_model.layers.N.self_attn.{q,k,v,o}_proj.linear`. vLLM's
Inkling 2 loader expects the checkpoint's names (`model.llm.layers.N.attn.wq_du`,
`wk_dv`, `wv_dv`, `wo_ud`) and has no mapping between the two; unconverted, the
adapter would load and change nothing. The image build:

1. downloads `adapter_config.json` and `adapter_model.safetensors` at the pinned
   revision and checks the SHA-256 sums the repository publishes;
2. runs `inference/inkling/convert_lora.py`, which renames the 192 tensors and
   checks every name and shape against the base model's dimensions (hidden
   2304, 24 query and 8 key/value heads of 128);
3. sets `lora_alpha` from 32 to 16. The adapter card calibrates the adapter at
   scale 0.5 (scale 1.0 solved 0 of 4 calibration tasks) and vLLM has no
   per-adapter scale, so the scale is folded into `lora_alpha / r`.

The adapter only touches attention, which is BF16 in this checkpoint, so NVFP4
quantization does not round it away. vLLM's LoRA support for Inkling 2's routed
experts needs BF16 experts; this adapter has none.

### Speculative decoding with a LoRA

vLLM's DSpark drafter never applies LoRA adapters. Drafts for
`inkling-2-mini-hermes` therefore come from the base model and are checked by
the adapted model: output is unaffected, but fewer drafts may be accepted than
for the base ID. The recipe's 7 draft tokens are used for both.

### Reasoning

Inkling 2 sets reasoning with `chat_template_kwargs.reasoning_effort`: `none`,
`minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a number from 0 to 0.99.
Without it, the chat template uses 0.9. The server sets the default to `none`,
which is how the adapter was evaluated. `none` is effort level 0, not reasoning
switched off: the model still writes a short reasoning pass, returned
separately in `reasoning_content`. On the Spark, one short question used 83
reasoning tokens at `none` (and with no setting) against 257 at `high`. The bot
sends its own value with every request
(`REASONING_STYLE=inkling`): `none`, or `REASONING_EFFORT` (default `high`) when
`/think` is on. `REASONING_BUDGET` does not apply to Inkling.

### Memory and limits

The server uses 131,072 context tokens (the recipe allows 262,144 on Spark), up
to 4 concurrent sequences and a GPU memory utilization ceiling of 0.5, leaving
unified-memory headroom for the OS and other containers. On the Spark the model
and speculator took 19.04 GiB and the KV cache held 532,950 tokens: 4.07 full
131,072-token requests, so all four sequences fit. With
`INKLING_MAX_MODEL_LEN=524288` and `INKLING_GPU_MEMORY_UTILIZATION=0.6`, the KV
cache took 48.25 GiB and held 1,128,871 tokens: 2.15 full 524,288-token
requests. vLLM's token figure is not linear in memory for this model, so read
it from the `GPU KV cache size` startup line rather than scaling. Override in `.env`
with `INKLING_MAX_MODEL_LEN` and `INKLING_GPU_MEMORY_UTILIZATION`; match
Hermes' context length if you change the cap. NIM and Bolt variables are not
forwarded. No `--trust-remote-code` is needed: vLLM implements Inkling 2
natively. The recipe's `--privileged` flag is not used.

## Deploy on DGX Spark

Prerequisites: the existing `.env`, NVIDIA Container Toolkit and Docker Compose
2.24.4 or newer. `HF_TOKEN` in `.env` is optional; both repositories are public.

First confirm CUDA works on the host. The container health check does not run
anything on the GPU, so a GPU fault can leave a server "healthy" while every
request fails:

```bash
python3 -c 'import ctypes; print("cuInit rc", ctypes.CDLL("libcuda.so.1").cuInit(0))'   # expect 0
```

If it is not 0, check `sudo dmesg -T | grep -E "NVRM|Xid"` and reboot before
continuing.

Build from this repository, keeping the existing project name to retain volumes:

```bash
MODEL_PRESET=model-presets/inkling-2-mini-hermes.env
./compose-model "$MODEL_PRESET" -p telegram-bot --profile web config --quiet
./compose-model "$MODEL_PRESET" -p telegram-bot build nim
```

The build downloads the adapter (about 27 MB) and prints
`Converted LoRA for vLLM`. Model weights download on first startup.

Stop clients and the old inference server before starting Inkling. Do not run
two model servers at once:

```bash
./compose-model "$MODEL_PRESET" -p telegram-bot --profile web stop bot open-webui nim
./compose-model "$MODEL_PRESET" -p telegram-bot up -d nim
./compose-model "$MODEL_PRESET" -p telegram-bot logs --tail=100 -f nim
```

The image pins a vLLM nightly. If startup stops with an argument error, that
build has dropped or renamed a flag in `docker-compose.inkling.yml`; the log
names it. Use Ctrl+C to leave the logs (the container keeps running).

## Validate

Both model IDs should be listed:

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
```

Chat with each ID:

```bash
for model in thinkingmachines/Inkling-2-Mini inkling-2-mini-hermes; do
  curl -fsS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply exactly INKLING_OK\"}],\"max_tokens\":64}"
  echo
done
```

Confirm the adapter changes the output. Ask both IDs the same open question at
temperature 0; identical answers suggest the adapter matched no layers:

```bash
for model in thinkingmachines/Inkling-2-Mini inkling-2-mini-hermes; do
  curl -fsS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$model\",\"temperature\":0,\"max_tokens\":200,\"messages\":[{\"role\":\"user\",\"content\":\"How would you find why a pytest test fails only in CI? Be brief.\"}]}" \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"][:300]); print("---")'
done
```

Check speculative decoding in the server log (vLLM reports acceptance metrics
periodically while generating):

```bash
./compose-model "$MODEL_PRESET" -p telegram-bot logs nim | grep -i -E "spec|accept" | tail -5
```

Then start the clients:

```bash
./compose-model "$MODEL_PRESET" -p telegram-bot --profile web up -d bot open-webui searxng
```

Verify a Telegram reply and `/think` on and off. Check system RAM and swap
during startup and a long response. The separate `inkling-cache` volume keeps
Hugging Face downloads; `nim-cache`, `bolt-cache`, the bot database and the
WebUI volume are preserved. `list-model-profiles` and `/v1/health/ready` are
NIM-only; Inkling uses `/health`.

## Hermes

Keep the endpoint and placeholder credential from [HERMES.md](./HERMES.md).
Select the adapter's ID and the matching context length:

```bash
hermes config set model.default inkling-2-mini-hermes
hermes config set model.context_length 131072
hermes -z "Reply exactly HERMES_OK"
hermes gateway restart
```

Clear any chat-specific model override and start a new Telegram session. Test
a harmless tool call as well as ordinary chat. The adapter card's own runs used
temperature 0.4, top-p 1 and reasoning effort `none`; the server already
defaults to `none`.

The adapter is a small community pilot: the card reports 12 SWE-bench Verified
and 10 Terminal-Bench tasks over two seeds, with mixed results (+2 solves on
one seed, -1 on the other). Compare it with the base ID on your own tasks.

## Restart and rollback

After a reboot Docker restarts the container. For any Compose operation that
creates or recreates services, use this preset and the wrapper again. Plain
`docker compose up` resolves the default NIM configuration instead.

To return to Bolt, stop Inkling before starting it:

```bash
./compose-model model-presets/inkling-2-mini-hermes.env -p telegram-bot --profile web stop bot open-webui nim
./compose-model model-presets/nemotron-3.5-bolt.env -p telegram-bot up -d nim
```

Wait for `http://127.0.0.1:8000/health`, then:

```bash
./compose-model model-presets/nemotron-3.5-bolt.env -p telegram-bot --profile web up -d bot open-webui searxng
hermes config set model.default nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB
hermes gateway restart
```

Never use `down -v` to switch models: it deletes persistent data and caches.

## Updating pins

- **vLLM image:** pull a newer nightly, record its digest, and repeat the
  checks above. Inkling 2 LoRA support lives in `vllm/models/inkling2/nvidia/lora.py`.
- **Base model:** update `INKLING_MODEL_REVISION`. The converter's dimensions
  must still match `config.json`.
- **LoRA:** update `INKLING_LORA_REVISION` and both `--checksum` values in
  `inference/inkling/Dockerfile` from the repository's `SHA256SUMS`. The build
  fails if they disagree.
