from datetime import datetime

from sqlalchemy import Column, DateTime, Integer, Numeric, Text

from app.database import Base


class Expense(Base):
    __tablename__ = "expenses"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    description = Column(Text, nullable=False)
    merchant = Column(Text, nullable=False)
    amount = Column(Numeric(12, 2), nullable=False)
    predicted_category = Column(Text, nullable=False)
