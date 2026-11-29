# syntax=docker/dockerfile:1
# quantdesk-gap-hunter: decision logic only. No broker key, no network but the engine network, runs as uid 10030.
# Build with the pinned core checkout as a named context:  docker build --build-context core=../quantdesk-core .
# The builder stage makes a virtualenv; the final image copies only that: no wheels, no requirements files, no pip.
FROM python:3.12-slim AS build
WORKDIR /src
COPY requirements-build.txt requirements.txt ./
RUN python -m venv /opt/venv \
 && pip install --no-cache-dir --require-hashes -r requirements-build.txt \
 && grep -v '^quantdesk-core @' requirements.txt > /tmp/hashed.txt \
 && /opt/venv/bin/pip install --no-cache-dir --require-hashes -r /tmp/hashed.txt
COPY --from=core / /core
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY config ./config
COPY contracts ./contracts
COPY jobs.yaml ./
RUN pip wheel --no-cache-dir --no-deps --no-build-isolation -w /wheels /core . \
 && /opt/venv/bin/pip install --no-cache-dir --no-deps /wheels/*.whl \
 && /opt/venv/bin/pip uninstall -y pip

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TZ=UTC PATH=/opt/venv/bin:$PATH
COPY --from=build /opt/venv /opt/venv
RUN pip uninstall -y pip \
 && useradd --system --uid 10030 --no-create-home --shell /usr/sbin/nologin qd
USER 10030:10030
HEALTHCHECK --interval=60s --timeout=10s --start-period=5s --retries=3 CMD ["python", "-I", "-m", "quantdesk_gap_hunter", "health"]
ENTRYPOINT ["python", "-I", "-m", "quantdesk_gap_hunter"]
CMD ["health"]
