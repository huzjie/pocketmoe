# The image is deliberately boring: a stdlib-only wheel on a slim base. There is no
# CUDA, no model download, no build step. `doctor` is the healthcheck because it
# verifies the accounting, not just that the process is alive.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY pocketmoe ./pocketmoe
COPY configs ./configs

RUN pip install --no-cache-dir .

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD python -m pocketmoe doctor --fast --soft || exit 1

ENTRYPOINT ["python", "-m", "pocketmoe"]
CMD ["serve", "--config", "configs/phone-3gb.yaml", "--host", "0.0.0.0", "--port", "8080"]
