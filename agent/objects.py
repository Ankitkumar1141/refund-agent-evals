from pydantic import BaseModel, Field


class Answer(BaseModel):
    answer: str = Field(description="Customer-facing reply")
    conversation: bool = Field(description="True if more user input is needed", default=True)


class PurchaseItem(BaseModel):
    name: str = Field(description="Exact item name in the purchase history")
