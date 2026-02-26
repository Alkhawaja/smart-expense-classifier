from fastapi import Depends, FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.database import Base, SessionLocal, engine
from app.models import Expense
from app.schemas import ClassifyRequest, ClassifyResponse, ExpenseCreateRequest, ExpenseResponse
from app.services.classifier import ExpenseClassifier


app = FastAPI(title="Smart Expense Classifier")
classifier = ExpenseClassifier()


templates = Jinja2Templates(directory="templates")


def get_db() -> Session:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.on_event("startup")
def startup() -> None:
    Base.metadata.create_all(bind=engine)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/classify", response_class=HTMLResponse)
def classify_form(
    request: Request,
    description: str = Form(...),
    merchant: str = Form(...),
    amount: float = Form(...),
    db: Session = Depends(get_db),
):
    category = classifier.predict(description, merchant)

    expense = Expense(
        description=description,
        merchant=merchant,
        amount=amount,
        predicted_category=category,
    )
    db.add(expense)
    db.commit()

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "category": category,
            "description": description,
            "merchant": merchant,
            "amount": amount,
        },
    )


@app.post("/api/classify", response_model=ClassifyResponse)
def classify_api(payload: ClassifyRequest) -> ClassifyResponse:
    category = classifier.predict(payload.description, payload.merchant)
    return ClassifyResponse(category=category)


@app.post("/api/expenses", response_model=ExpenseResponse)
def create_expense(payload: ExpenseCreateRequest, db: Session = Depends(get_db)) -> ExpenseResponse:
    category = classifier.predict(payload.description, payload.merchant)
    expense = Expense(
        description=payload.description,
        merchant=payload.merchant,
        amount=payload.amount,
        predicted_category=category,
    )
    db.add(expense)
    db.commit()
    db.refresh(expense)
    return expense


@app.get("/api/expenses", response_model=list[ExpenseResponse])
def list_expenses(db: Session = Depends(get_db)) -> list[ExpenseResponse]:
    rows = db.query(Expense).order_by(Expense.created_at.desc()).limit(50).all()
    return rows
