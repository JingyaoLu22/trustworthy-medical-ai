FROM python:3.12-slim
WORKDIR /app
COPY constraints.txt ./
# The CPU build of PyTorch keeps the image several gigabytes smaller. It has the pinned version, so
# the next step does not replace it.
RUN pip install --no-cache-dir -c constraints.txt torch torchvision \
    --extra-index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -c constraints.txt ".[ollama,openai,anthropic]" \
    && useradd --create-home app && mkdir /data && chown app /data
USER app
EXPOSE 8000
HEALTHCHECK --start-period=30s CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"]
CMD ["medai", "serve", "--host", "0.0.0.0"]
