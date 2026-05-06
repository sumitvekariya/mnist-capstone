# MNIST Capstone

End-to-end MNIST digit classifier built with PyTorch, Streamlit, PostgreSQL, and Docker Compose.

## Features

- Train a handwritten digit classifier on MNIST (`train_model.py`)
- Draw digits in a Streamlit UI and run inference (`app.py`, `inference.py`)
- Log predictions and user-provided true labels to PostgreSQL (`db.py`)
- Run app + database together with Docker Compose (`docker-compose.yml`)

## Tech Stack

- Python 3.11
- PyTorch / Torchvision
- Streamlit + streamlit-drawable-canvas
- PostgreSQL + psycopg2
- Docker / Docker Compose

## Project Structure

```text
.
├── app.py
├── inference.py
├── train_model.py
├── db.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── mnist_model.pth
```

## Local Setup (without Docker)

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. (Optional) Retrain model:

```bash
python train_model.py
```

4. Start Streamlit app:

```bash
streamlit run app.py
```

5. Open:

`http://localhost:8501`

Note: If you want DB logging locally, ensure PostgreSQL is running and set:
`PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER`, `PGPASSWORD`.

## Run with Docker Compose (recommended)

```bash
docker compose up -d --build
```

This starts:
- `web` on port `8501`
- `db` (PostgreSQL) on port `5432`

Open:
`http://localhost:8501`

To stop:

```bash
docker compose down
```

To stop and remove DB volume:

```bash
docker compose down -v
```

## Database Logging

Each prediction logs:
- timestamp
- predicted digit
- true label

Table is auto-created as `predictions` if it does not already exist.

## Troubleshooting

- If model fails to load, ensure `mnist_model.pth` exists in project root.
- If DB logging fails, verify Postgres container is healthy and `PG*` variables are correct.
- If app is unreachable, confirm port `8501` is not blocked/in use.
