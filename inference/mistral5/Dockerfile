# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on GB10 / sm_121. No vLLM release
# serves it yet, and Mistral's fork targets only Hopper and datacenter Blackwell, so:
#   base   vllm-omni nightly, pinned by index digest: Python 3.12, torch 2.14.0+cu132,
#          FlashInfer 0.7.6.post1 with its sm121a JIT cache and humming-kernels, the
#          versions the fork asks for (aarch64).
#   fork   mistral/Mistral5-NemoChonk-Preview at one commit, patched for sm_12x and the
#          load-time weight variants (patches/all_patches.diff, see NOTICE).
#   wheel  vLLM's precompiled kernels for the fork's base commit (aarch64, CUDA 13.2).
#          The fork changes only Python on top of them, so nothing is compiled here.
# Every download is checked by sha256; change a pin and its checksum together.
FROM vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1@sha256:83ed4af2c538c67cb594874f64ab6eec0dcdde577f084cc99193a55d3d2c8c71

ADD --checksum=sha256:0dec3ad4ea08560fcd8283fc4952249267978dc712033d2f99f2f1d0f07729ea \
    https://codeload.github.com/mistral/Mistral5-NemoChonk-Preview/tar.gz/16916ca8d880553d3fa46e40715654c1b6d2f2c3 \
    /tmp/fork.tar.gz
ADD --checksum=sha256:580cdc7b90b56f04fa707fa7a9bd03b9415faa99655034de06d788d24af5f65a \
    https://wheels.vllm.ai/5443de9e975463966b139b7d0432f074b3f0cfc2/vllm-0.35.0rc1.dev1031%2Bg5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl \
    /tmp/whl/vllm-0.35.0rc1.dev1031+g5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl
COPY constraints.txt /tmp/constraints.txt
COPY patches/ /opt/mistral5/patches/

# The image's own vLLM and its plugins go; the fork replaces them. The constraints
# keep pip from touching the image's torch, FlashInfer, Triton and CUDA packages.
# vLLM's setup.py places the precompiled kernels only into a source tree, so the fork
# is installed editable.
RUN set -eux; \
    mkdir -p /opt/nemochonk; \
    tar -xzf /tmp/fork.tar.gz -C /opt/nemochonk --strip-components 1; \
    rm /tmp/fork.tar.gz; \
    command -v git >/dev/null || { apt-get update; apt-get install -y --no-install-recommends git; rm -rf /var/lib/apt/lists/*; }; \
    cd /opt/nemochonk; \
    git apply --check /opt/mistral5/patches/all_patches.diff; \
    git apply /opt/mistral5/patches/all_patches.diff; \
    python3 -m pip uninstall -y vllm vllm-omni lmcache >/dev/null 2>&1 || true; \
    python3 -m pip install --no-cache-dir -c /tmp/constraints.txt setuptools-rust; \
    SETUPTOOLS_SCM_PRETEND_VERSION=0.35.0rc1.dev1031+nemochonk.16916ca8 \
    VLLM_USE_PRECOMPILED=1 \
    VLLM_PRECOMPILED_WHEEL_LOCATION=/tmp/whl/vllm-0.35.0rc1.dev1031+g5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl \
      python3 -m pip install --no-cache-dir --no-build-isolation -c /tmp/constraints.txt -e .; \
    rm -rf /tmp/whl /tmp/constraints.txt /root/.cache; \
    test -f /opt/nemochonk/vllm/_C_stable_libtorch.abi3.so; \
    cd /; \
    python3 -c "import vllm; print('vllm', vllm.__version__, vllm.__file__); assert vllm.__file__.startswith('/opt/nemochonk/')"

# No plugins: nothing outside the fork loads into the server. No usage statistics.
# Kernel caches live under the mounted volume, so Triton and FlashInfer JIT output
# survives restarts (the first start compiles them).
ENV VLLM_PLUGINS="" \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    TRITON_CACHE_DIR=/opt/mistral5/cache/triton \
    VLLM_CACHE_ROOT=/opt/mistral5/cache/vllm \
    FLASHINFER_WORKSPACE_BASE=/opt/mistral5/cache/flashinfer \
    TORCHINDUCTOR_CACHE_DIR=/opt/mistral5/cache/inductor \
    CUDA_CACHE_PATH=/opt/mistral5/cache/nv

# Last, so changing it does not repeat the install above.
COPY --chmod=0755 entrypoint.sh /opt/mistral5/entrypoint.sh
ENTRYPOINT ["/opt/mistral5/entrypoint.sh"]
