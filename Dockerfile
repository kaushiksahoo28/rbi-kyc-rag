FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The two search models, about 196 MB. This step runs again only if rag/models.py changes.
COPY rag/__init__.py rag/models.py rag/
RUN python -m rag.models

COPY rag rag
COPY data data
RUN python -c "from rag.search import Searcher, load_records; Searcher(load_records()).warm_up()"

# Run as an ordinary user, who may write only the saved replies.
RUN useradd --no-create-home app && mkdir cache && chown app cache
USER app
EXPOSE 8000
CMD ["python", "-m", "rag.web", "--host", "0.0.0.0"]
