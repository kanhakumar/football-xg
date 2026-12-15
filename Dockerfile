FROM python:3.12-slim

# LightGBM needs OpenMP at run time.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# Mount or copy a trained model directory here; without one the service serves the fallback formula.
ENV XG_MODEL_DIR=/app/models/latest
EXPOSE 8070
USER nobody
CMD ["python", "-m", "football_xg", "serve", "--model", "/app/models/latest", "--host", "0.0.0.0", "--port", "8070"]
