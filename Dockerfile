FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY gpusched ./gpusched
RUN pip install --no-cache-dir . && useradd -r -u 10001 gpusched
USER 10001
EXPOSE 8070
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8070/healthz')"
# Set GPUSCHED_TOKEN (e.g. from a secret): the service refuses non-loopback addresses without a token.
ENTRYPOINT ["gpuplan-serve", "--host", "0.0.0.0", "--port", "8070"]
