FROM python:3.12-slim
WORKDIR /app
COPY src ./src
COPY tests ./tests
CMD ["python3", "-m", "src.cli", "demo"]
