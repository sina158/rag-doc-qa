FROM python:3.12-slim

# Keep Python output unbuffered and skip .pyc files in the image.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Install dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application and sample documents.
COPY app ./app
COPY docs ./docs

EXPOSE 8000

# Optional: mount your own corpus at /app/docs to override the samples.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
