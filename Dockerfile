FROM python:3.12-slim

# libglib2.0-0 is needed by OpenCV at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src ./src
COPY tests ./tests
COPY sample_data ./sample_data
COPY tools ./tools

ENV PYTHONPATH=/app/src

# Default: run the test suite, then the batch demo on the sample
# images (1 accepted, the rest rejected with reasons in the report).
CMD ["sh", "-c", "python -m pytest -v && python -m image_quality_pipeline.cli --batch sample_data reports/batch --expected-size 256 256"]
