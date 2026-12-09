#!/bin/sh
# Build the release binaries and stage them in /out/opt/llama.
# Usage (from the source root): build.sh <backend cmake args...>
# BUILD_SHARED_LIBS (env) selects shared (default) or static libs.
set -eu

# CPU flags: AVX2/FMA/F16C/BMI2, no AVX-512. This is the common set of the
# deploy hosts (nagi, taki, hina) and the CI runners, so the result does not
# depend on which runner builds it.
cmake -S . -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS="${BUILD_SHARED_LIBS:-ON}" \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
    -DGGML_NATIVE=OFF \
    -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
    -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF \
    "$@"

targets="llama-server llama-cli llama-bench llama-perplexity test-backend-ops"
cmake --build build -j"$(nproc)" --target $targets

out=/out/opt/llama
mkdir -p "$out"
for t in $targets; do
    cp -a "build/bin/$t" "$out/"
done
find build/bin -maxdepth 1 -name '*.so*' -exec cp -a {} "$out/" \;
if [ -f scripts/moe-cache-tune.py ]; then
    cp scripts/moe-cache-tune.py "$out/"
fi
git rev-parse HEAD > "$out/COMMIT" 2>/dev/null || true
ls -la "$out"
