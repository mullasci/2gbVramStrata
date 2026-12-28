"""tool_choice "none" keeps the tools in the prompt, so that the request goes on from the chat's cache, and the reply
holds no call all the same (Service.hide_calls).

    python -m unittest serve.test_tool_choice_none
"""
import json
import threading
import unittest
import urllib.request
from pathlib import Path

from serve.frontend import OutputParser
from serve.server import ByteTokenizer, ChatTemplate, MockEngine, Service, StrataEngine, serve

CALL = "<tool_call>\n<function=search>\n<parameter=q>\n2+2\n</parameter>\n</function>\n</tool_call>"
SCHEMA = {"type": "object", "properties": {"q": {"type": "string"}}}
CHAT = [{"type": "function", "function": {"name": "search", "description": "search the web", "parameters": SCHEMA}}]
MESSAGES = [{"name": "search", "description": "search the web", "input_schema": SCHEMA}]
RESPONSES = [{"type": "function", "name": "search", "description": "search the web", "parameters": SCHEMA}]


class Tokens(ByteTokenizer):
    """With the call's opening as one token, as Qwen's vocabulary has it."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<tool_call>"]
    ALWAYS = ("<tool_call>",)


OPEN = 256 + Tokens.SPECIALS.index("<tool_call>")


class Engine(MockEngine):
    """Answers every prompt with `text`, and keeps the prompts and the keys of their GEN lines."""

    def __init__(self, tok, text):
        super().__init__(tok, text, max_context=16384)
        self.prompts, self.keys, self.info = [], [], {"ban": 1}

    def generate(self, ids, max_new, sampling, *a, **kw):
        self.prompts.append(list(ids))
        self.keys.append(StrataEngine.sampling_keys(sampling or {}))
        yield from super().generate(ids, max_new, sampling, *a, **kw)


class ToolChoiceNone(unittest.TestCase):
    ROUTES = {"/v1/chat/completions": (CHAT, "none", {"messages": [{"role": "user", "content": "2+2?"}],
                                                      "reasoning_effort": "none"}),
              "/v1/messages": (MESSAGES, {"type": "none"}, {"messages": [{"role": "user", "content": "2+2?"}],
                                                            "thinking": {"type": "disabled"}}),
              "/v1/responses": (RESPONSES, "none", {"input": "2+2?", "reasoning": {"effort": "none"}})}

    def setUp(self):
        self.tok = Tokens()
        self.engine = Engine(self.tok, "It is 4. " + CALL)
        self.svc = Service(self.engine, self.tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, "127.0.0.1", 0)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, **body):
        self.engine.prompts = []
        req = urllib.request.Request(self.base + path, data=json.dumps({"model": "m", **body}).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode()

    def test_the_prompt_is_the_one_with_the_tools_and_no_call_comes_back(self):
        marks = ('"tool_calls": [', '"tool_calls":[', '"tool_use"', '"function_call"')
        for path, (tools, none, body) in self.ROUTES.items():
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    raw = self.post(path, tools=tools, stream=stream, **body)
                    prompt = self.engine.prompts[0]
                    self.assertIn("search the web", self.tok.decode(prompt))
                    self.assertNotIn(" ban=", self.engine.keys[-1])
                    self.assertTrue(any(m in raw for m in marks), raw[-600:])        # without "none" it is a call
                    raw = self.post(path, tools=tools, tool_choice=none, stream=stream, **body)
                    self.assertEqual(self.engine.prompts[0], prompt)                  # the same prompt, token for token
                    self.assertIn(f" ban={OPEN}", self.engine.keys[-1] + " ")
                    self.assertFalse(any(m in raw for m in marks), raw[-600:])
                    if not stream:                    # streamed, the text comes in pieces
                        self.assertIn("It is 4. <tool_call>", raw.replace("\\u003c", "<"))

    def test_without_tools_the_prompt_names_none(self):
        self.post("/v1/chat/completions", tool_choice="none", **self.ROUTES["/v1/chat/completions"][2])
        self.assertNotIn("# Tools", self.tok.decode(self.engine.prompts[0]))

    def test_an_engine_that_cannot_ban_a_token_gets_the_prompt_without_the_tools_as_before(self):
        self.engine.info = {}
        for path, (tools, none, body) in self.ROUTES.items():
            self.post(path, tools=tools, tool_choice=none, **body)
            self.assertNotIn("search the web", self.tok.decode(self.engine.prompts[0]))

    def test_a_family_with_calls_of_another_form_goes_without_the_tools_as_before(self):
        req = {"tool_choice": "none"}
        self.svc.call_format = "gemma"
        self.assertEqual(self.svc.hide_calls(req, MESSAGES), (None, None))
        self.assertEqual(req, {"tool_choice": "none"})

    def test_a_client_cannot_set_the_mark(self):
        req = {"_no_calls": True}
        self.assertEqual(self.svc.hide_calls(req, MESSAGES), (MESSAGES, MESSAGES))
        self.assertEqual(req, {})

    def test_the_parser_gives_the_call_as_text_at_every_split(self):
        for step in (1, 2, 7, 1000):
            text = "Plan.\n</think>\n\nIt is 4. " + CALL + " Done."
            p = OutputParser(thinking=True, stream_tools=True, no_calls=True)
            ev = [e for k in range(0, len(text), step) for e in p.feed(text[k:k + step])] + p.finish()
            self.assertEqual({e.kind for e in ev}, {"reasoning", "content"})
            self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "It is 4. " + CALL + " Done.")


if __name__ == "__main__":
    unittest.main()
