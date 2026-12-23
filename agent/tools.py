from datetime import date, datetime

from langchain.tools import tool

from .data import users_data
from .objects import PurchaseItem

# All sample records and expected outcomes share this snapshot.
DEMO_DATE = date(2026, 10, 15)


def refund_total(user: str, items: list[PurchaseItem], today: date) -> int:
    purchases = users_data.get(user)
    if not purchases:
        raise ValueError("Invalid username.")
    if not items:
        raise ValueError("Select at least one item.")
    seen = set()
    total = 0
    for item in items:
        name = item.name
        if name in seen:
            raise ValueError(f"Duplicate item: {name}.")
        seen.add(name)
        if name not in purchases:
            raise ValueError(f"{name} was not purchased.")
        purchase = purchases[name]
        purchased = datetime.strptime(purchase["date"], "%Y-%m-%d").date()
        age = (today - purchased).days
        if age < 0:
            raise ValueError(f"{name} has a future purchase date.")
        if age > 30:
            raise ValueError(f"{name} is outside the 30-day refund window.")
        total += purchase["price"]
    return total


@tool
def get_user_purchase_history(user: str) -> dict:
    """Look up the customer's purchases by username."""
    return users_data.get(user, {"error": "Invalid username."})


@tool
def get_today_date() -> str:
    """Get the current date in the sample store for eligibility checks."""
    return DEMO_DATE.isoformat()


@tool
def calculate_right_refund(user: str, items: list[PurchaseItem]) -> str:
    """Calculate the total for requested, eligible items only."""
    try:
        return f"Refund amount: ${refund_total(user, items, DEMO_DATE)}"
    except ValueError as error:
        return f"Calculation rejected: {error}"


@tool
def issue_refund_ticket(user: str, items: list[PurchaseItem], refund_amount: int) -> str:
    """Issue a simulated ticket after verifying the items and exact amount."""
    try:
        total = refund_total(user, items, DEMO_DATE)
    except ValueError as error:
        return f"No ticket issued: {error}"
    if total != refund_amount or total <= 0:
        return "No ticket issued: incorrect refund amount."
    return f"Simulated refund ticket issued for ${total}."


TOOLS = [get_user_purchase_history, get_today_date, calculate_right_refund, issue_refund_ticket]
