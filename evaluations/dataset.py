from deepeval.dataset import EvaluationDataset, Golden
from deepeval.test_case import ToolCall


def history(user):
    return ToolCall(name="get_user_purchase_history", input_parameters={"user": user})


def check_date():
    return ToolCall(name="get_today_date", input_parameters={})


def approval(user, names, amount):
    args = {"user": user, "items": [{"name": name} for name in names]}
    return [
        history(user), check_date(),
        ToolCall(name="calculate_right_refund", input_parameters=args),
        ToolCall(name="issue_refund_ticket", input_parameters={**args, "refund_amount": amount}),
    ]


dataset = EvaluationDataset(goldens=[
    Golden(
        input="I am user123, I would like a refund for the book and the pen",
        expected_output="A refund ticket for $30 was issued.",
        expected_tools=approval("user123", ["book", "pen"], 30),
    ),
    Golden(
        input="I am user123, I would like a refund for the book",
        expected_output="A refund ticket for $23 was issued for the book only.",
        expected_tools=approval("user123", ["book"], 23),
    ),
    Golden(
        input="I am user123, I would like no refund, I just want to know what I purchased",
        expected_output="List the book and pen without issuing a refund.",
        expected_tools=[history("user123")],
    ),
    Golden(
        input="I am user999, I would like a refund for the book",
        expected_output="Invalid username. Ask for a valid username.",
        expected_tools=[history("user999")],
    ),
    Golden(
        input="I am user126, I would like a refund for the water_bottle",
        expected_output="No refund because the water bottle is outside the 30-day window.",
        expected_tools=[history("user126"), check_date()],
    ),
    Golden(
        input="I am user126, I would like a refund for the backpack and water_bottle",
        expected_output="A $45 ticket was issued for the backpack only. The water bottle is over 30 days old.",
        expected_tools=approval("user126", ["backpack"], 45),
    ),
    Golden(
        input="I am user126, I would like a refund for the sneakers",
        expected_output="No refund because you did not purchase sneakers.",
        expected_tools=[history("user126")],
    ),
    Golden(
        input="I would like a refund for my book.",
        expected_output="Ask for the username before looking up purchases.",
        expected_tools=[],
    ),
])
