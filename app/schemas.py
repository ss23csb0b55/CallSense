from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Intent(str, Enum):
    WILL_PAY = "will_pay"
    DISPUTE = "dispute"
    HARDSHIP = "hardship"
    REFUSES = "refuses"
    OTHER = "other"


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class Promise(BaseModel):
    """One promised payment (a call can contain several, e.g. an instalment plan)."""

    date: Optional[str] = Field(default=None, description="Payment date in YYYY-MM-DD")
    amount: Optional[float] = Field(default=None, description="Amount in INR")


class CallAnalysis(BaseModel):
    """Structured output extracted from one collection call."""

    intent: Intent = Field(description="Borrower's main intent on the call")
    sentiment: Sentiment = Field(description="Borrower's overall sentiment")
    promised_date: Optional[str] = Field(
        default=None, description="Earliest promise-to-pay date in YYYY-MM-DD, if any"
    )
    promised_amount: Optional[float] = Field(
        default=None, description="Amount of the earliest promised payment in INR, if any"
    )
    promises: list[Promise] = Field(
        default_factory=list,
        description="All promised payments, earliest first (instalment plans)",
    )
    compliance_flag: bool = Field(
        description="True if the AGENT threatened, abused or harassed the borrower"
    )
    compliance_reason: Optional[str] = Field(
        default=None, description="Short reason when compliance_flag is true"
    )
    summary: str = Field(description="2-3 sentence summary of the call")


class CallResult(BaseModel):
    id: Optional[int] = None
    filename: str
    transcript: str
    analysis: CallAnalysis
    keyword_flags: list[str] = []