FROM python:3.13-slim@sha256:e123d49d13f666b842ae2b925bf30703910481c67c89edc0a6b42e09d2b2168d
ENV PYTHONDONTWRITEBYTECODE=1 HOME=/tmp TMPDIR=/tmp
WORKDIR /app
COPY requirements.txt requirements-http.txt ./
RUN pip install --no-cache-dir --only-binary=:all: --require-hashes -r requirements.txt
COPY app.py backend.py scheduler.py ./
USER 10001:10001
EXPOSE 8080
CMD ["python", "-B", "app.py"]
