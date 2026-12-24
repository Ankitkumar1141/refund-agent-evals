from agent.agent import build_agent, tool_calls
from uuid import uuid4

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig, ErrorConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import (
    ArgumentCorrectnessMetric,
    GEval,
    PlanAdherenceMetric,
    PlanQualityMetric,
    StepEfficiencyMetric,
    TaskCompletionMetric,
    ToolCorrectnessMetric,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall, ToolCallParams

from evaluations.dataset import dataset


SUCCESSFUL_TASK_DESCRIPTION = """
If the username is missing, ask the user to provide it.
For a refund request, identify the customer and the requested purchases, and
check that each purchase is no more than 30 days old and is not in the future.
Refund only the items requested by the user. If the customer or requested item
cannot be found, do not issue a refund ticket and explain why.
Once the necessary information is available, tell the user whether a refund
ticket was issued and its amount, or explain why no refund was issued.
For an information-only request, answer the question without issuing a ticket.
"""


def build_metrics():
    """Keep the thresholds and evaluator model used by the individual scripts."""
    from evaluations.model import eval_model

    trace_metrics = [
        TaskCompletionMetric(
            threshold=0.8,
            model=eval_model,
            task=SUCCESSFUL_TASK_DESCRIPTION,
            include_reason=True,
        ),
        StepEfficiencyMetric(
            threshold=0.8, model=eval_model, include_reason=True,
        ),
        PlanQualityMetric(
            threshold=0.8, model=eval_model, include_reason=True,
        ),
        PlanAdherenceMetric(
            threshold=0.8, model=eval_model, include_reason=True,
        ),
    ]
    single_turn_metrics = [
        ArgumentCorrectnessMetric(
            threshold=0.8,
            model=eval_model,
            include_reason=True,
        ),
        ToolCorrectnessMetric(
            threshold=0.9,
            model=eval_model,
            include_reason=True,
            evaluation_params=[ToolCallParams.INPUT_PARAMETERS]
        ),
        GEval(
            name="Answer Correctness",
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            evaluation_steps=[
                "Check that the actual output and expected output have the same "
                "logical conclusion about the user's request.",
            ],
            threshold=0.8,
            model=eval_model,
            verbose_mode=False,
        ),
    ]
    for metric in trace_metrics + single_turn_metrics:
        metric.async_mode = False
    return trace_metrics, single_turn_metrics


METRICS = ("task_completion", "step_efficiency", "plan_quality", "plan_adherence",
           "argument_correctness", "tool_correctness", "answer_correctness")


def trace_cases(source, metrics, config, reports):
    # DeepEval returns the trace report as the iterator's final value.
    report = yield from source.evals_iterator(metrics=metrics, **config)
    reports.append(report)


def check_scores(reports, expected):
    scored = 0
    for report in reports:
        for case in report.test_results:
            for metric in case.metrics_data or []:
                if metric.error or metric.score is None:
                    print(f"Unscored: {case.name} / {metric.name}: {metric.error or 'missing score'}")
                else:
                    scored += 1
    if scored != expected:
        raise SystemExit(f"Incomplete evaluation: {scored}/{expected} scores available. "
                         "See the reports above for errors.")


def main(only=None):
    load_dotenv()
    try:
        agent = build_agent()
    except ValueError as error:
        raise SystemExit(str(error)) from error
    trace_metrics, single_turn_metrics = build_metrics()
    if only:
        index = METRICS.index(only)
        trace_metrics = trace_metrics[index:index + 1]
        single_turn_metrics = [single_turn_metrics[index - 4]] if index >= 4 else []
    config = dict(
        cache_config=CacheConfig(use_cache=False, write_cache=False),
        async_config=AsyncConfig(run_async=False),
        error_config=ErrorConfig(ignore_errors=True),
        display_config=DisplayConfig(inspect_after_run=False),
    )
    reports = []
    test_cases = []
    cases = trace_cases(dataset, trace_metrics, config, reports) if trace_metrics else dataset.goldens
    for golden in cases:
        response = agent.invoke(
            {"messages": [{"role": "user", "content": golden.input}]},
            config={
                "configurable": {"thread_id": str(uuid4())},
                "callbacks": [CallbackHandler()],
            },
        )

        if not single_turn_metrics:
            continue
        tools_called = [
            ToolCall(name=call["name"], input_parameters=call["args"])
            for call in tool_calls(response["messages"])
        ]

        # Reuse the same response for the three remaining metrics. Keep these
        # cases local so repeated runs do not accumulate dataset.test_cases.
        test_cases.append(
            LLMTestCase(
                input=golden.input,
                actual_output=response["structured_response"].answer,
                expected_output=golden.expected_output,
                tools_called=tools_called,
                expected_tools=golden.expected_tools,
            )
        )

    if single_turn_metrics:
        reports.append(evaluate(test_cases=test_cases, metrics=single_turn_metrics, **config))

    count = len(dataset.goldens)
    check_scores(reports, count * (len(trace_metrics) + len(single_turn_metrics)))
    print(f"Completed {only or 'all 7 metrics'} for {count} test cases.")


if __name__ == "__main__":
    main()
