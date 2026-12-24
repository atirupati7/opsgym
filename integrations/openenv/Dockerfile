# opsgym OpenEnv server. Build from the repository root:
#   docker build -f integrations/openenv/Dockerfile -t opsgym-openenv .
#   docker run --rm -p 8000:8000 opsgym-openenv
FROM python:3.12-slim

WORKDIR /opt/opsgym
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[openenv]" \
    && useradd --create-home --uid 1000 opsgym

USER opsgym
ENV HOST=0.0.0.0 PORT=8000
EXPOSE 8000
CMD ["python", "-m", "opsgym.integrations.openenv"]
