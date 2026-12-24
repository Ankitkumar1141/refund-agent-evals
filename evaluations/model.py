import json

from deepeval.models import DeepEvalBaseLLM
from agent.models import MODEL, chat_model


class NvidiaJudge(DeepEvalBaseLLM):
    def load_model(self):
        # Judges read full execution traces. Retry only the scoring request,
        # never the refund tools or the entire conversation.
        return chat_model(timeout=120, retries=1)

    def get_model_name(self):
        return MODEL

    def _request(self, prompt, schema):
        if schema is None:
            return self.model, prompt
        return (
            self.model.bind(response_format={"type": "json_object"}),
            f"{prompt}\nReturn only JSON matching this schema: {json.dumps(schema.model_json_schema())}",
        )

    def generate(self, prompt, schema=None, **kwargs):
        client, request = self._request(prompt, schema)
        text = client.invoke(request).content
        return schema.model_validate_json(text) if schema else text

    async def a_generate(self, prompt, schema=None, **kwargs):
        client, request = self._request(prompt, schema)
        text = (await client.ainvoke(request)).content
        return schema.model_validate_json(text) if schema else text


eval_model = NvidiaJudge(model=MODEL)
