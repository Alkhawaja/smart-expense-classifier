# Smart Expense Classifier

Classify expenses into categories using a lightweight ML model. Includes a FastAPI backend, a simple HTML form UI, and MySQL storage.

## Features
- Classify expenses by description + merchant
- Store expenses in MySQL
- Train a TF-IDF + Logistic Regression model from CSV
- Simple HTML UI and JSON API

## Tech Stack
- Python, FastAPI
- MySQL, SQLAlchemy
- scikit-learn, pandas

## Quick Start
1) Create a virtual environment and install dependencies:
```
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

2) Create a `.env` file from the example:
```
copy .env.example .env
```

3) Update `.env` with your database credentials.

4) (Optional) Train the model:
```
python -m train --data data/expenses.csv
```

The training script prints accuracy and a classification report, then saves the model to `models/`.

5) Start the API:
```
uvicorn app.main:app --reload
```

Open http://localhost:8000 in your browser.

## API
- `POST /api/classify` -> classify an expense
- `POST /api/expenses` -> classify + store an expense
- `GET /api/expenses` -> list recent expenses

## CSV Format
The training CSV should include these columns:
- `description`
- `merchant`
- `category`

A sample dataset is available at `data/expenses.csv`.

## Notes
- MySQL is required for storage. The app will create tables on startup.

## License
MIT
