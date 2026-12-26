"""Qwen4's template writes '<think>' + reasoning + '</think>' + content: no line break after the tag, so its model
ends its thinking the same way, often right after a quote ('"Die Katze sitzt auf der Matte."</think>Die Katze ...').
#537's rule (a </think> after a quote and before anything but a line break is quoted text) took that end for a quote
and the whole answer stayed in the reasoning.

It also writes the tools in a system turn of its own and the request's system prompt in a second one: "warm_start" kept
the first alone, or nothing, and an agent's system prompt was read again in every new chat.

Run: python3 -m unittest serve.test_qwen4_think"""
import json
import tempfile
import threading
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate, OutputParser, think_end_glued
from serve.server import Service, start_end
from serve.test_server import ByteTokenizer, MockEngine

REPLY = 'The user wants German. One sentence only.\n\n"Die Katze sitzt auf der Matte."</think>Die Katze sitzt auf der Matte.'
QWEN4 = "{{- '<think>' + reasoning + '</think>' + content -}}"
TURNS = ("{{- '<|im_start|>system\\nReasoning effort is set to high.' -}}{%- if tools -%}{{- '\\n\\n' + (tools | tojson) -}}"
         "{%- endif -%}{{- '<|im_end|>\\n' -}}{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}"
         "{%- endfor -%}{{- '<|im_start|>assistant\\n<think>' -}}")
QWEN36 = "{{- '<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}"


def parts(glued, size):
    p = OutputParser(thinking=True, glued_end=glued)
    evs = [e for i in range(0, len(REPLY), size) for e in p.feed(REPLY[i:i + size])] + p.finish()
    return ("".join(e.text for e in evs if e.kind == "reasoning"), "".join(e.text for e in evs if e.kind == "content"))


class GluedEnd(unittest.TestCase):
    def test_which_templates_glue_it(self):
        self.assertTrue(think_end_glued(QWEN4))
        self.assertFalse(think_end_glued(QWEN36))
        self.assertFalse(think_end_glued("no thinking here"))

    def test_the_end_after_a_quote_ends_the_thinking(self):
        for size in (1, 5, len(REPLY)):
            with self.subTest(size=size):
                reasoning, content = parts(True, size)
                self.assertEqual(content, "Die Katze sitzt auf der Matte.")
                self.assertTrue(reasoning.endswith('"Die Katze sitzt auf der Matte."'))

    def test_without_it_the_quote_rule_stands(self):
        self.assertEqual(parts(False, len(REPLY))[1], "")


class KeptStart(unittest.TestCase):
    TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file.", "parameters": {"type": "object", "properties": {}}}}]

    def kept(self, *turns, tools=TOOLS):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "chat_template.jinja").write_text(TURNS, encoding="utf-8")
            tok = ByteTokenizer()
            svc = Service(MockEngine(tok, "ok", max_context=1 << 20), tok, ChatTemplate(Path(d) / "chat_template.jinja"))
            svc.config_path, svc.warm_start = str(Path(d) / "strata-m.json"), True
            ids = svc.encode_prompt([{"role": r, "content": c} for r, c in turns], tools, {})
            list(svc.run(ids, False, tools, 4, {}, threading.Event()))
            path = svc.warm_path()
            return (tok.decode(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else None), tok.decode(ids)

    def test_the_tools_and_the_system_prompt_are_kept(self):
        kept, text = self.kept(("system", "You are an agent. " * 200), ("user", "So: hi"))
        self.assertTrue(text.startswith(kept))
        self.assertTrue(kept.endswith("You are an agent. <|im_end|>\n"))
        self.assertTrue(text[len(kept):].startswith("<|im_start|>user\nSo: hi"))

    def test_a_long_chat_keeps_no_more(self):
        kept, text = self.kept(("system", "S" * 3000), ("user", "hi"), ("assistant", "yes"), ("system", "note"), ("user", "go on"))
        self.assertTrue(text[len(kept):].startswith("<|im_start|>user\nhi"))

    def test_without_a_system_prompt_the_tools_are(self):
        kept, text = self.kept(("user", "hi"), tools=self.TOOLS * 30)
        self.assertTrue(text[len(kept):].startswith("<|im_start|>user\nhi"))
        self.assertIsNone(self.kept(("user", "hi" * 2000))[0])   # a short start, whatever follows it

    def test_the_engine_is_told_where_both_system_turns_end(self):
        tok = ByteTokenizer()
        ids = tok.encode("<|im_start|>system\n" + "T" * 300 + "<|im_end|>\n<|im_start|>system\n" + "S" * 300 + "<|im_end|>\n"
                         "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>", parse_special=True)
        at = start_end(ids, {ids[0]})
        self.assertTrue(tok.decode(ids[at:]).startswith("<|im_start|>user\nhi"))


if __name__ == "__main__":
    unittest.main()
