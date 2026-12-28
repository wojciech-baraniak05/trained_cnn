FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Installed before the code, so editing app.py does not reinstall everything
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY app.py .
COPY model/*.onnx model/

RUN useradd --system api
USER api

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
