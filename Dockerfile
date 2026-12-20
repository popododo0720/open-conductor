FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/popododo0720/open-conductor"

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY contracts ./contracts
COPY overlays/example ./overlays/example

RUN pip install --no-cache-dir . \
    && groupadd --gid 10001 conductor \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin conductor \
    && mkdir -p /var/lib/open-conductor \
    && chown -R 10001:10001 /var/lib/open-conductor /app

USER 10001:10001

ENTRYPOINT ["open-conductor"]
