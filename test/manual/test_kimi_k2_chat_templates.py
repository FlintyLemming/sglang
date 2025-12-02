import os
import unittest

from jinja2 import Template


class TestKimiK2ChatTemplates(unittest.TestCase):
    """Sanity checks for the Kimi-K2 tool chat templates."""

    @classmethod
    def setUpClass(cls):
        base_path = os.path.join(
            os.path.dirname(__file__), "..", "..", "examples", "chat_template"
        )
        cls.templates = {
            "instruct": "tool_chat_template_kimi_k2.jinja",
            "thinking": "tool_chat_template_kimi_k2_thinking.jinja",
        }
        for key, filename in cls.templates.items():
            with open(os.path.join(base_path, filename), "r") as f:
                cls.templates[key] = Template(f.read())

    def _render(self, variant, messages, tools=None, add_generation_prompt=True):
        template = self.templates[variant]
        ctx = {
            "messages": messages,
            "tools": tools,
            "add_generation_prompt": add_generation_prompt,
            "bos_token": "",
        }
        return template.render(**ctx)

    def test_tool_block_shape(self):
        messages = [
            {"role": "user", "content": "Need weather and stock info."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "New York", "unit": "celsius"},
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "get_stock",
                            "arguments": '{"symbol":"NVDA"}',
                        },
                    },
                ],
            },
        ]

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "unit": {"type": "string"},
                        },
                    },
                },
            }
        ]

        for variant in ["instruct", "thinking"]:
            rendered = self._render(variant, messages, tools)
            compact = rendered.replace("\n", "").replace(" ", "")
            self.assertIn(
                "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0"
                "<|tool_call_argument_begin|>{\"city\":\"NewYork\",\"unit\":\"celsius\"}"
                "<|tool_call_end|>",
                compact,
                f"{variant} template should emit Kimi-K2 tool-call markers",
            )
            self.assertIn(
                "<|tool_call_begin|>functions.get_stock:1"
                "<|tool_call_argument_begin|>{\"symbol\":\"NVDA\"}"
                "<|tool_call_end|><|tool_calls_section_end|>",
                compact,
                f"{variant} template should support multiple tools",
            )

    def test_thinking_guidance_present(self):
        rendered = self._render(
            "thinking",
            [{"role": "user", "content": "hi"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "demo",
                        "description": "demo",
                        "parameters": {"type": "object"},
                    },
                }
            ],
            add_generation_prompt=False,
        )
        self.assertIn(
            "Think privately inside <think>...</think>",
            rendered,
            "Thinking template should nudge models to keep reasoning private",
        )


if __name__ == "__main__":
    unittest.main()
