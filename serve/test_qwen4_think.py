"""Qwen4's template writes '<think>' + reasoning + '</think>' + content: no line break after the tag, so its model
ends its thinking the same way, often right after a quote ('"Die Katze sitzt auf der Matte."</think>Die Katze ...').
#537's rule (a </think> after a quote and before anything but a line break is quoted text) took that end for a quote
and the whole answer stayed in the reasoning.  Run: python3 -m unittest serve.test_qwen4_think"""
import unittest

from serve.frontend import OutputParser, think_end_glued

REPLY = 'The user wants German. One sentence only.\n\n"Die Katze sitzt auf der Matte."</think>Die Katze sitzt auf der Matte.'
QWEN4 = "{{- '<think>' + reasoning + '</think>' + content -}}"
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


if __name__ == "__main__":
    unittest.main()
