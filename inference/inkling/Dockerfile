# vLLM nightly with Inkling 2 Mini, DSpark and Inkling 2 LoRA support, pinned by
# digest (verified on the target Spark: ARM64, vLLM 0.35.0rc1.dev376, torch cu130).
FROM vllm/vllm-openai:nightly@sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34

# AtomicChat/Inkling-2-Mini-Hermes-Agent-LoRA. The checksums are the ones the
# repository publishes in SHA256SUMS at this revision: change both together.
ARG LORA_REVISION
ADD --checksum=sha256:a1fcce81d41f6a149accb21885bb05f6bbc5cd980384521124cd40ecc78577d3 \
    https://huggingface.co/AtomicChat/Inkling-2-Mini-Hermes-Agent-LoRA/resolve/${LORA_REVISION}/adapter_config.json \
    /opt/inkling/lora-source/adapter_config.json
ADD --checksum=sha256:90f6dc07a309d2ca2b7f19fd81efc9d6712d00248b0f511491c7da857e82b325 \
    https://huggingface.co/AtomicChat/Inkling-2-Mini-Hermes-Agent-LoRA/resolve/${LORA_REVISION}/adapter_model.safetensors \
    /opt/inkling/lora-source/adapter_model.safetensors

# Rename the Unsloth tensors to vLLM's Inkling 2 names and fold in scale 0.5.
COPY convert_lora.py /opt/inkling/convert_lora.py
RUN python3 -I /opt/inkling/convert_lora.py /opt/inkling/lora-source /opt/inkling/lora

ENTRYPOINT ["vllm", "serve"]
