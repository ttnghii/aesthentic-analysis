# Aesthetic Analysis

## Docker

Log levels can be controlled with:

```bash
export AESTHETIC_LOG_LEVEL=DEBUG
export AESTHETIC_LOG_FILE=./logs/aesthetic-analysis.log
```

Supported levels follow Python logging conventions such as `DEBUG`, `INFO`, `WARNING`, `ERROR`.

Build image:

```bash
DOCKER_BUILDKIT=1 docker build -t aesthetic-analysis .
```

Run container:

```bash
docker run --rm -p 8501:8501 aesthetic-analysis
```

If you build on Apple Silicon and hit dependency issues caused by packages that only ship `linux/amd64` wheels, build and run with:

```bash
DOCKER_BUILDKIT=1 docker build --platform=linux/amd64 -t aesthetic-analysis .
docker run --rm --platform=linux/amd64 -p 8501:8501 aesthetic-analysis
```
