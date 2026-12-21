# Mistral 5 Nano (preview) on DGX Spark

`model-presets/mistral-5-nano.env` serves Mistral's
[NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(Mistral 5 Nano) with a 512K context. It runs in place of the `nim` service, on
the same `nim:8000` and `127.0.0.1:8000` endpoints, so the bot, Open WebUI and
Hermes keep their configuration apart from the model ID.

The model is a preview, and so is this runtime: no vLLM release supports it,
Mistral's own fork targets only Hopper and datacenter Blackwell, and the GB10
support comes from community patches that Mistral has not tested. Validate it
on your own tasks before relying on it.

**License.** The weights are under the Mistral 5 Ecosystem Open-Weight License,
a modified MIT license. Companies offering the model as a hosted service, and
organizations with more than $1B in annual revenue, need a separate agreement
with Mistral. Check before using it for work.

## What runs

| Part | Pin |
|---|---|
| Model | `mistralai/NemoChonk-Nano-95B-A7B-Preview` @ `734979ee`: 95.2B total, 6.7B active, 63.3 GB (MXFP4 routed experts, part of the trunk MXFP8, the rest BF16), text and image input |
| Base image | `vllm/vllm-omni:nightly-f6e00877…` @ `sha256:83ed4af2…`: torch 2.14.0+cu132, FlashInfer 0.7.6.post1 with sm121a JIT cache, humming-kernels |
| vLLM | Mistral's fork [`mistral/Mistral5-NemoChonk-Preview`](https://github.com/mistral/Mistral5-NemoChonk-Preview) @ `16916ca8`, on vLLM's precompiled kernels for `5443de9e` (nothing is compiled) |
| GB10 patch | [`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) `patches/all_patches.diff` @ `340d87d6`, vendored in `inference/mistral5/patches/` (see `NOTICE`) |
| Speculative decoding | The checkpoint's own MTP head, 3 draft tokens |

The build steps follow [`leo-dcfa/mistral5-nano-vllm-spark`](https://github.com/leo-dcfa/mistral5-nano-vllm-spark),
which pins the same fork, base image and wheel. Every download in
`inference/mistral5/Dockerfile` is checked by sha256.

### What the patch changes

On SM121 the fork's default expert kernels (FlashInfer CuTe-DSL, which needs
tcgen05) and its compiled FlashMLA sparse-attention kernels do not run. The
patch:

- routes SM12x down the fork's Hopper path: packed MXFP4 experts on the Humming
  backend, sparse attention on its Triton kernels;
- adds a bit-exact Triton kernel for the experts' clamped squared-ReLU, and keeps
  MTP draft steps in one CUDA graph;
- adds opt-in load-time requantization of the dense layers (the variants below),
  and lets `VLLM_DISABLED_KERNELS` keep vLLM off kernels that fail on driver 580.

### Weight variants

`MISTRAL5_VARIANT` in the root `.env` selects one; `inference/mistral5/entrypoint.sh`
sets the patch's switches. The routed experts always stay in the checkpoint's
MXFP4. Figures are the patch author's, on one Spark with MTP 3 (single-user
decode; agreement is top-1 token agreement with stock, whose own run-to-run
noise floor is 97.7%):

| Variant | What changes | Decode | Agreement | GSM8K-300 |
|---|---|---|---|---|
| `E32` (default) | INT4 g32 (MSE-clipped) trunk, shared experts, MTP and lm_head; attention and latent projections stay MXFP8 | 71.5 tok/s | 94.5% | 294 |
| `E` | As E32 with INT4 g16 | 68.1 | 95.4% | — |
| `B` | MXFP8 trunk, latent and lm_head | 52.0 | 96.5% | 293 |
| `A` | As B, BF16 lm_head | 38.5 | 96.8% | — |
| `S2` | Checkpoint weights, MXFP8 trunk on the b12x kernel | 32.7 | — | — |
| `stock` | Checkpoint weights and kernels | 29.3 | — | 291 |

An independent same-harness comparison on the NVIDIA forum (20 Dec 2026) ran E32
at a 540,672-token limit: 59.5 tok/s decode and 1,708 tok/s prefill at 524K, the
best quality score of the stacks it tested, and a pass on a 256K six-fact
retrieval test. A full 512K prompt therefore takes about five minutes to prefill.

### Reasoning and API differences

- Reasoning cannot be turned off. `reasoning_effort` is a top-level request
  field and accepts only `low`, `high` (the default) and `max`. Other values,
  including `none` and `medium`, return HTTP 400, and so does
  `chat_template_kwargs`.
- Reasoning comes back in `message.reasoning`, not `reasoning_content`.
- The bot uses `REASONING_STYLE=mistral`: `/think` off sends `low`, on sends
  `REASONING_EFFORT` (default `high`; an unsupported value falls back to `high`
  with a warning in the bot log).
- The server sets the model card's sampling defaults (temperature 1.0, top-p 1.0,
  min-p 0.005). Clients that send temperature or top-p override those two.

### Memory and limits

- Weights: about 55.6 GiB loaded for E32, 59.8 GiB for stock (with the MTP head).
- Only 8 sparse-attention layers keep a per-token cache (fp8, one KV head); the
  linear-attention layers keep a fixed state per sequence. At the default
  `--gpu-memory-utilization 0.7` (about 85 GiB) the KV pool holds several million
  tokens, far more than four 512K requests need. Lower the setting to leave more
  memory for other work, or raise `MISTRAL5_MAX_MODEL_LEN` to 1048576 for the full
  context.
- `--max-num-seqs 4`, as for Inkling.
- Vision uses `--mm-encoder-attn-backend TORCH_SDPA`: the encoder's precompiled
  FlashAttention needs a newer driver than 580. Image-heavy prompts are untested.
- Marlin kernels fail on driver 580 (`cudaErrorUnsupportedPtxVersion`); the
  variants disable them.
- The quantized lm_head (E32, E, B) supports tensor parallelism 1 only, which is
  all one Spark uses.
- The first start compiles Triton and FlashInfer kernels into the
  `mistral5-cache` volume; later starts reuse them. Allow about 4 minutes after
  the weights are downloaded.

## Spark validation (20 Dec 2026)

One DGX Spark (GB10, driver 580.178.04), variant E32, the settings in
`docker-compose.mistral5.yml` (512K context, `--gpu-memory-utilization 0.7`):

| Check | Result |
|---|---|
| Kernel routing | Routed experts on `HummingIndexedExperts [w=float4e2m1]`, sparse attention on `MISTRAL_SPARSE_MQA [kv_cache=fp8_ds_mla]`, linear attention on `GDN_ATTN`, vision encoder on `TORCH_SDPA`, lm_head via INT4 W4A16 |
| Startup (weights cached) | About 3.5 minutes: weights 49 s, MTP head 8 s, profiling, warm-up and CUDA graphs 102 s |
| Memory | Weights 54.6 GiB; KV cache 26.75 GiB = 4,247,666 tokens, 8.1× concurrency at 524,288 tokens; about 85 GiB reserved in total |
| Model IDs | `mistral-5-nano` and `mistralai/NemoChonk-Nano-95B-A7B-Preview` |
| Reasoning | "17*23" answered `391` at both efforts; reasoning returned in `message.reasoning`, 44 characters at `low` and 188 at `high` |
| Tool calling | One well-formed `get_weather` call with `{"city": "Paris"}` |
| MTP | Mean acceptance length 2.20–2.62; per-position acceptance 0.70–0.85, 0.30–0.46, 0.20–0.31 |
| Speed | 1,500 tokens in 28.0 s = 53.7 tok/s single stream, including prefill and first-request warm-up |

The KV pool is about twice what four 512K requests need; `0.6` would leave about
12 GiB more for the host.

Not yet tested here: the Telegram bot and `/think`, Hermes and its web tools, a
real long-context prompt (the patch author passed needle tests at 131K and 523K),
image input, concurrent requests, and memory during a long response.

## Deploy on DGX Spark

Prerequisites: the existing `.env`, NVIDIA Container Toolkit, Docker Compose
2.24.4 or newer, driver 580 or newer (validated by the recipe authors on
580.178.04), about 45 GB of disk for the image and 63 GB for the weights.
`HF_TOKEN` is optional; the model repository is public.

Confirm CUDA works on the host first:

```bash
python3 -c 'import ctypes; print("cuInit rc", ctypes.CDLL("libcuda.so.1").cuInit(0))'   # expect 0
```

Build with no model serving (the build shares the GB10's memory). It downloads
the base image (about 30 GB), the fork and vLLM's precompiled wheel from
`wheels.vllm.ai`:

```bash
MODEL_PRESET=model-presets/mistral-5-nano.env
./compose-model "$MODEL_PRESET" -p telegram-bot --profile web config --quiet
./compose-model "$MODEL_PRESET" -p telegram-bot --profile web stop bot open-webui nim
./compose-model "$MODEL_PRESET" -p telegram-bot build nim
```

The build ends by printing `vllm 0.35.0rc1.dev1031+nemochonk.16916ca8 /opt/nemochonk/vllm/__init__.py`.
A checksum error means an upstream file changed; do not edit the checksum
without finding out why.

Start the server and follow the log. The first start downloads the weights:

```bash
./compose-model "$MODEL_PRESET" -p telegram-bot up -d nim
./compose-model "$MODEL_PRESET" -p telegram-bot logs --tail=100 -f nim
```

The fork reads the checkpoint from a local directory, so the entrypoint first
downloads the pinned snapshot into the `mistral5-cache` volume (`Fetching
mistralai/NemoChonk-Nano-95B-A7B-Preview@734979ee`) and then starts vLLM on that
path. Later starts find it cached. While the download runs the container is
`starting` or `unhealthy`; Docker does not restart it for that, and the clients
start once it is healthy.

Look for `weight variant E32`, `HummingIndexedExperts`, `MISTRAL_SPARSE_MQA`
and, for E32, `lm_head logits via INT4 W4A16 GEMM`. Use Ctrl+C to leave the logs.

## Validate

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models | python3 -m json.tool | grep '"id"'
```

Both `mistral-5-nano` and `mistralai/NemoChonk-Nano-95B-A7B-Preview` should be
listed. Then chat at low and high effort, and check that reasoning is returned
separately:

```bash
for effort in low high; do
  curl -fsS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"mistral-5-nano\",\"reasoning_effort\":\"$effort\",\"max_tokens\":2048,\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Reply with the number only.\"}]}" \
    | python3 -c 'import json,sys; m=json.load(sys.stdin)["choices"][0]["message"]; print(repr(m["content"]), len(m.get("reasoning") or ""), "reasoning chars")'
done
```

A tool call:

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "mistral-5-nano", "reasoning_effort": "low", "max_tokens": 1024,
  "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
  "tools": [{"type": "function", "function": {"name": "get_weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
}' | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"].get("tool_calls"))'
```

Check MTP acceptance and decode speed in the log while generating:

```bash
./compose-model "$MODEL_PRESET" -p telegram-bot logs nim | grep -i -E "spec|accept|throughput" | tail -5
```

Optionally verify the downloaded weights against the checksums both recipes
publish (this reads 63 GB and takes a few minutes):

```bash
docker exec nemotron-nim sh -c 'cd /opt/mistral5/cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2 && sha256sum -c' <<'EOF'
f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e  consolidated-00001-of-00004.safetensors
6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e  consolidated-00002-of-00004.safetensors
c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5  consolidated-00003-of-00004.safetensors
259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54  consolidated-00004-of-00004.safetensors
9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c  consolidated.safetensors.index.json
71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297  params.json
27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c  tekken.json
EOF
```

Then start the clients:

```bash
./compose-model "$MODEL_PRESET" -p telegram-bot --profile web up -d bot open-webui searxng
```

Verify a Telegram reply and `/think` on and off. Watch system RAM and swap during
startup and during a long response (`free -g`, `docker stats`).

To compare variants, set `MISTRAL5_VARIANT` in the root `.env` and recreate the
server; the image does not change:

```bash
./compose-model "$MODEL_PRESET" -p telegram-bot up -d --force-recreate nim
```

## Hermes

Keep the endpoint and placeholder credential from [HERMES.md](./HERMES.md).

**Model ID.** Use `mistral-5-nano`. Unlike Inkling's two IDs (base model and
LoRA), both IDs here are the same model with no adapter;
`mistralai/NemoChonk-Nano-95B-A7B-Preview` exists only for clients that expect
the Hugging Face name.

```bash
hermes config set model.default mistral-5-nano
hermes config set model.context_length 524288
hermes -z "Reply exactly HERMES_OK"
hermes gateway restart
```

**Reasoning effort.** Mistral 5 accepts only `low`, `high` and `max`; any other
value, including the `medium` Hermes showed with Inkling, returns HTTP 400. Set
Hermes' reasoning effort (shown in its banner) before use:

| Effort | Use |
|---|---|
| `high` (recommended) | The model's default and the right setting for agent work: multi-step tool calls, web research, code changes. In validation it reasoned about 4× as much as `low` on a trivial question, a few seconds per turn at ~54 tok/s. |
| `low` | Quick chat and simple lookups where latency matters most. It still reasons briefly: Mistral 5 cannot turn reasoning off. |
| `max` | Occasional hard problems (debugging, planning, long analysis). Reasoning can run very long, and one review saw it reach a 32K-token budget, so do not make it the default. |

Test a harmless tool call and a web search as well as ordinary chat. Hermes must
read reasoning from `reasoning`, not only `reasoning_content`; if replies show
the model's thinking or come back empty, report it here.

## Restart and rollback

After a reboot Docker restarts the container. For any Compose operation that
creates or recreates services, use this preset and the wrapper again.

To return to Inkling, stop Mistral 5 Nano before starting it:

```bash
./compose-model model-presets/mistral-5-nano.env -p telegram-bot --profile web stop bot open-webui nim
./compose-model model-presets/inkling-2-mini-hermes.env -p telegram-bot up -d nim
```

Wait for `http://127.0.0.1:8000/health`, then:

```bash
./compose-model model-presets/inkling-2-mini-hermes.env -p telegram-bot --profile web up -d bot open-webui searxng
hermes config set model.default inkling-2-mini-hermes
hermes gateway restart
```

The `mistral5-cache` volume keeps the weights and compiled kernels for the next
switch. Never use `down -v` to switch models: it deletes persistent data and
caches. To reclaim the 63 GB, remove the volume deliberately with
`docker volume rm telegram-bot_mistral5-cache` while the server is stopped.

## Updating pins

- **Fork:** the patch is a diff against fork commit `16916ca8`. A new fork commit
  needs a patch made for it; `git apply --check` stops the build if it does not
  apply. Update the tarball URL and checksum together.
- **Patch:** replace `inference/mistral5/patches/all_patches.diff` with the new
  upstream file, review it, and update its sha256 in `NOTICE` and
  `tests/test_mistral5_image.py`.
- **Base image and wheel:** the fork requires the exact torch and FlashInfer in
  `constraints.txt`. Change the base digest, the wheel and the constraints only
  together.
- **Model:** update `MISTRAL5_MODEL_REVISION` and the checksums above.
- **Upstream:** once vLLM merges Mistral 5 support with SM121 (vllm-project/vllm#75326
  was open on 18 Dec 2026), this patched fork can be replaced by a vLLM image.
