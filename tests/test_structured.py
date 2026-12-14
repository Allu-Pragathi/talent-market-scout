import unittest

from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel

from scout.structured import MalformedStructuredOutputError, invoke_structured


class Result(BaseModel):
    value: str


class Runnable:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = 0

    def invoke(self, _messages):
        self.calls += 1
        output = next(self.outputs)
        if isinstance(output, Exception):
            raise output
        return output


class StructuredOutputTests(unittest.TestCase):
    def test_malformed_output_is_retried_once_then_validated(self):
        runnable = Runnable([OutputParserException("malformed"), {"value": "ok"}])
        result = invoke_structured(runnable, Result, [], stage="test stage")
        self.assertEqual(result.value, "ok")
        self.assertEqual(runnable.calls, 2)

    def test_two_malformed_outputs_raise_a_clear_error(self):
        runnable = Runnable([OutputParserException("bad one"), {"value": 42}])
        with self.assertRaisesRegex(
            MalformedStructuredOutputError,
            "malformed structured output for test stage after one retry",
        ):
            invoke_structured(runnable, Result, [], stage="test stage")
        self.assertEqual(runnable.calls, 2)


if __name__ == "__main__":
    unittest.main()
