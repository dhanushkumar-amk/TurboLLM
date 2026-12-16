FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TURBOLLM_HOST=0.0.0.0 \
    TURBOLLM_PORT=8000

COPY requirements-ml.txt pyproject.toml README.md ./
RUN pip install --no-cache-dir -r requirements-ml.txt && pip install --no-cache-dir --no-deps -e .

COPY turbo_llm ./turbo_llm

EXPOSE 8000

ENTRYPOINT ["turbollm", "serve"]
CMD ["Qwen/Qwen2.5-0.5B-Instruct", "--host", "0.0.0.0", "--port", "8000"]
