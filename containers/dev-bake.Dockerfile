# syntax=docker/dockerfile:1.7
ARG RENDER_IMAGE

FROM node:22.22.3-bookworm-slim AS optimizer-runtime
WORKDIR /optimizer
COPY --from=optimizer /package.json /package-lock.json ./
RUN npm ci --omit=dev
COPY --from=optimizer /scripts ./scripts
COPY --from=optimizer /src ./src

# The measured gltfpack and toktx binaries need glibc 2.34. Keep their loader
# and libraries under /opt so the Ubuntu 20.04 render image stays unchanged.
FROM ubuntu:22.04 AS web-tool-runtime
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6

FROM ${RENDER_IMAGE}
USER root
RUN apt-get update && apt-get install -y --no-install-recommends rsync time \
    && rm -rf /var/lib/apt/lists/*

ENV EDITOR_BAKE_DIR=/opt/editor-bake \
    RENDER_REPO=/app \
    BAKE_ENGINE_BLEND=/app/common/engine/REALISTIC-ENGINE.blend \
    BAKE_ROOT=/data/scene-bake \
    BAKE_BASE_ENV=/opt/editor-bake/config/dev-worker.env \
    SCENE_BAKE_PYTHON=/opt/scene-bake-python/bin/python \
    EB_LOD_TOOL=/opt/glb-lod-optimizer

COPY --from=optimizer-runtime /usr/local/bin/node /opt/scene-bake-node/bin/node
COPY --from=optimizer-runtime /optimizer /opt/glb-lod-optimizer
RUN /usr/local/bin/python3.11 -m venv /opt/scene-bake-python \
    && /opt/scene-bake-python/bin/pip install --no-cache-dir \
        boto3==1.43.6 pika==1.3.2 numpy==2.2.6 scipy==1.15.3 Pillow==12.2.0 \
    && ln -s /opt/scene-bake-node/bin/node /opt/scene-bake-python/bin/node

COPY --from=web-tool-runtime /lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 /lib/x86_64-linux-gnu/libc.so.6 /lib/x86_64-linux-gnu/libm.so.6 /lib/x86_64-linux-gnu/libgcc_s.so.1 /usr/lib/x86_64-linux-gnu/libstdc++.so.6 /opt/scene-bake-web/runtime/
COPY --from=webtools /gltfpack /opt/scene-bake-web/gltfpack.bin
COPY --from=webtools /ktx/bin/toktx /opt/scene-bake-web/ktx/bin/toktx.bin
COPY --from=webtools /ktx/lib/libktx.so.4.4.2 /opt/scene-bake-web/ktx/lib/libktx.so.4
COPY --chmod=755 containers/run-web-tool /opt/scene-bake-web/run-tool
RUN ln -s /opt/scene-bake-web/run-tool /opt/scene-bake-web/gltfpack \
    && ln -s /opt/scene-bake-web/run-tool /opt/scene-bake-web/ktx/bin/toktx \
    && /opt/scene-bake-web/gltfpack -v \
    && /opt/scene-bake-web/ktx/bin/toktx --version

COPY --from=bake_luts / /opt/scene-bake-viewer/lut/
RUN test -s /opt/scene-bake-viewer/lut/luts.json \
    && test -s /opt/scene-bake-viewer/lut/AgX_AgX_High_Contrast.bin

COPY --chmod=755 containers/blender-bake /opt/scene-bake-blender/blender
COPY containers/check-blender-addons.py /opt/scene-bake-blender/check-addons.py
RUN mkdir -p /opt/scene-bake-blender/config \
    && config_dir="$("${BLENDER_BIN}" --background --python-expr 'import bpy; print("RENDER_CONFIG=" + bpy.utils.user_resource("CONFIG"))' | sed -n 's/^RENDER_CONFIG=//p')" \
    && cp "${config_dir}/userpref.blend" /opt/scene-bake-blender/config/userpref.blend

# The licensed UVPackmaster archive and engine are supplied by the build operator.
# BuildKit secrets are capped at 500 KiB (engine installer is ~15 MB), so the
# operator passes a named build context instead. A bind mount is never written
# to an image layer: only the installed add-on and engine are.
RUN --mount=type=bind,from=uvpackmaster,target=/tmp/uvpackmaster \
    unzip -q /tmp/uvpackmaster/uvpackmaster4-addon-4.1.4.zip -d "${BLENDER_USER_SCRIPTS}/addons" \
    && bash /tmp/uvpackmaster/uvpm-engine-pro-4.1.4-linux-x86_64.run --accept --noexec --nox11 --target /opt/uvpackmaster4 \
    && /opt/scene-bake-blender/blender --background --python-exit-code 1 \
        --python /opt/scene-bake-blender/check-addons.py

COPY . /opt/editor-bake/
RUN test -s "${BAKE_ENGINE_BLEND}" && test -s "${BAKE_BASE_ENV}" \
    && bash -n /opt/editor-bake/tools/bake_project.sh \
    && "${SCENE_BAKE_PYTHON}" -c 'import boto3, numpy, pika, PIL, scipy' \
    && "${SCENE_BAKE_PYTHON}" /opt/editor-bake/tools/scene_bake_consumer.py --help \
    && cd "${EB_LOD_TOOL}" \
    && /opt/scene-bake-python/bin/node --input-type=module -e 'import {MeshoptSimplifier} from "meshoptimizer"; await MeshoptSimplifier.ready' \
    && /opt/scene-bake-python/bin/node /opt/glb-lod-optimizer/src/cli.js doctor
