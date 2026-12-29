# Refund agent

Chat with a support agent and see how it decides which purchases qualify for a refund. The demo uses sample orders and simulated tickets. No money moves.

## Start the app

1. Install [uv](https://docs.astral.sh/uv/) and open a terminal in the project folder.
2. Run `uv sync --locked` to install the dependencies.
3. Get a key from [NVIDIA Build](https://build.nvidia.com/). Create a file named `.env` in the project folder and add these lines. Keep your key private.

```dotenv
NVIDIA_API_KEY=your_key_here
NVIDIA_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
```

4. Start Streamlit.

```powershell
uv run streamlit run app.py
```

## Try a refund

Enter **I am user126. Can I return my backpack and water bottle?**

The agent should issue a $45 ticket for the backpack and explain why the water bottle is too old. Purchases qualify for up to 30 days. The sample store uses October 15, 2026 so the examples stay consistent.

- **Tool trace** shows each action and its result.
- **Evaluation overview** shows the eight test requests and expected answers.
- **NVIDIA chat model** lets you switch between Nemotron Super and GLM-5.3 Flash. Switching starts a new conversation.

## Run tests

| Command | What it does |
|---|---|
| `uv run python -m unittest -v` | Runs local tests without using your API key |
| `uv run refund-agent-evals` | Runs eight live scenarios and prints DeepEval scores for seven metrics |

The live suite checks task completion, efficiency, planning, plan adherence, tool selection, arguments and answer correctness. Chat and live evaluations send data to NVIDIA and may use API credits. Use sample data only.

## If a request times out

Chat and refund tools use an agent with a 45-second timeout per model call and no automatic retries. If chat times out, try a different model in the sidebar.

DeepEval scores one metric at a time. Each judge request has a 120-second timeout and one retry. If a score still fails, the run continues and reports missing scores at the end. A full run expects 56 scores. To rerun just task completion across the eight examples, use `uv run python -m evaluations.task_completion`.

The sidebar changes chat only. To change the default for both chat and evaluations, edit `NVIDIA_MODEL` in `.env` and restart the app. For GLM, use `z-ai/glm-5.3-flash`.
