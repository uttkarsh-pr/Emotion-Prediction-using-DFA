"""
Tests for the DFA engine, the emotion logic and the web server.

Run from the project folder:   python -m unittest discover -s tests -v
(Only Python's built-in unittest is needed.)
"""

import http.client
import json
import os
import sys
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_server  # noqa: E402
from dfa import DFA, PatternMatcher, normalize_text  # noqa: E402
from emotions import EMOTIONS, analyze_text  # noqa: E402


def spans(raw_matches):
    return [(m.pattern, m.start, m.end) for m in raw_matches]


class RawDFATests(unittest.TestCase):
    def test_classic_overlapping_patterns(self):
        # "she" contains "he"; "hers" overlaps both.
        dfa = DFA(["he", "she", "his", "hers"])
        found = spans(dfa.scan("ushers"))
        self.assertEqual(found, [("she", 1, 4), ("he", 2, 4), ("hers", 2, 6)])

    def test_repeated_characters_overlap(self):
        dfa = DFA(["aa"])
        self.assertEqual(spans(dfa.scan("aaaa")), [("aa", 0, 2), ("aa", 1, 3), ("aa", 2, 4)])

    def test_failure_link_recovers_after_partial_match(self):
        dfa = DFA(["abcd"])
        self.assertEqual(spans(dfa.scan("ababcd")), [("abcd", 2, 6)])

    def test_unknown_characters_reset_to_start(self):
        dfa = DFA(["ab"])
        self.assertEqual(spans(dfa.scan("a#b")), [])
        self.assertEqual(dfa.step(1, "#"), 0)

    def test_transition_table_is_complete(self):
        dfa = DFA(["he", "she"])
        for table in dfa.transitions:
            self.assertEqual(set(table), set(dfa.alphabet))

    def test_empty_pattern_rejected(self):
        with self.assertRaises(ValueError):
            DFA([""])

    def test_empty_text(self):
        self.assertEqual(DFA(["a"]).scan(""), [])


class NormalizationTests(unittest.TestCase):
    def test_positions_map_back_to_original(self):
        norm = normalize_text("Hi, YOU")
        for i in range(len(norm.chars)):
            self.assertLessEqual(norm.starts[i], norm.ends[i])
        # sentinel space + "hi" + two spaces (comma run) + "you" + sentinel space
        self.assertEqual(norm.chars, " hi  you ")

    def test_curly_apostrophe(self):
        self.assertEqual(normalize_text("I’m").chars, " i'm ")

    def test_quotes_are_punctuation(self):
        self.assertEqual(normalize_text("'hi'").chars.split(), ["hi"])


class PatternMatcherTests(unittest.TestCase):
    def setUp(self):
        self.matcher = PatternMatcher(["I am happy", "happy", "gross", "I can't believe it"])

    def test_case_insensitive_and_positions(self):
        text = "WOW. I AM HAPPY!!!"
        found = self.matcher.find_all(text)
        self.assertEqual([(m.pattern, text[m.start:m.end]) for m in found],
                         [("I am happy", "I AM HAPPY"), ("happy", "HAPPY")])
        self.assertEqual((found[0].start, found[0].end), (5, 15))

    def test_whole_words_only(self):
        self.assertEqual(self.matcher.find_all("That is grossly unfair"), [])
        self.assertEqual(len(self.matcher.find_all("so gross")), 1)

    def test_punctuation_does_not_hide_word(self):
        self.assertEqual(len(self.matcher.find_all("(gross)")), 1)
        self.assertEqual(len(self.matcher.find_all("gross,gross")), 2)

    def test_phrase_does_not_cross_punctuation(self):
        names = [m.pattern for m in self.matcher.find_all("I am, happy")]
        self.assertEqual(names, ["happy"])

    def test_phrase_spans_newlines_and_extra_spaces(self):
        names = [m.pattern for m in self.matcher.find_all("I   am\n happy")]
        self.assertEqual(names, ["I am happy", "happy"])

    def test_curly_apostrophe_matches(self):
        found = self.matcher.find_all("I can’t believe it")
        self.assertEqual(found[0].pattern, "I can't believe it")

    def test_repeated_occurrences(self):
        self.assertEqual(len(self.matcher.find_all("gross gross gross")), 3)

    def test_unicode_text_keeps_positions(self):
        text = "café \U0001F600 gross"
        match = self.matcher.find_all(text)[0]
        self.assertEqual(text[match.start:match.end], "gross")


class EmotionLogicTests(unittest.TestCase):
    def test_example_from_spec(self):
        text = "I'm extremely happy because I got amazing results, but I'm also nervous."
        result = analyze_text(text)
        self.assertEqual(result["primary"], "happiness")
        self.assertEqual(result["secondary"], "fear")
        highlighted = [s["text"] for s in result["segments"] if s["emotion"]]
        self.assertEqual(highlighted, ["happy", "amazing", "nervous"])

    def test_neutral(self):
        result = analyze_text("The meeting starts at three o'clock.")
        self.assertEqual(result["predicted_label"], "Neutral")
        self.assertEqual(result["matches"], [])

    def test_each_listed_pattern_is_detected(self):
        for key, info in EMOTIONS.items():
            for phrase in info["patterns"]:
                result = analyze_text("Honestly, " + phrase + ".")
                self.assertEqual(result["primary"], key, "%r should give %s" % (phrase, key))

    def test_phrase_scores_higher_than_word_and_no_double_count(self):
        phrase = analyze_text("I am happy")
        word = analyze_text("happy")
        self.assertEqual(phrase["ranking"][0]["score"], 1.5)
        self.assertEqual(word["ranking"][0]["score"], 1.0)
        self.assertEqual([m["counted"] for m in phrase["matches"]], [True, False])

    def test_mixed_emotions(self):
        result = analyze_text("I am so scared but also excited")  # 1.0 vs 1.0
        self.assertTrue(result["is_mixed"])
        self.assertEqual(set(result["mixed_emotions"]), {"fear", "happiness"})
        self.assertTrue(result["predicted_label"].startswith("Mixed"))

    def test_clearly_stronger_emotion_is_not_mixed(self):
        result = analyze_text("I am scared but also excited")  # 1.5 vs 1.0 -> below 75%
        self.assertFalse(result["is_mixed"])
        self.assertEqual((result["primary"], result["secondary"]), ("fear", "happiness"))

    def test_segments_rebuild_original_text(self):
        text = "  <b>WOW</b>!  I am happy, truly\nfurious & gross  "
        result = analyze_text(text)
        self.assertEqual("".join(s["text"] for s in result["segments"]), text)

    def test_overlapping_matches_across_emotions(self):
        result = analyze_text("I hate this, no way")
        self.assertEqual({m["emotion"] for m in result["matches"]}, {"anger", "surprise"})


class ServerTests(unittest.TestCase):
    """Starts the real server on a free port and talks to it over HTTP."""

    @classmethod
    def setUpClass(cls):
        cls.server = create_server("127.0.0.1", 0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
            return response.status, response.read(), response
        finally:
            conn.close()

    def post_json(self, payload):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        status, data, _ = self.request("POST", "/api/analyze", body,
                                       {"Content-Type": "application/json"})
        return status, json.loads(data)

    def test_home_page_and_static_files(self):
        status, data, _ = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"Emotion Predictor", data)
        self.assertNotIn(b"{{", data)          # every placeholder was filled in
        self.assertIn(b"--c-happiness", data)
        self.assertEqual(self.request("GET", "/static/style.css")[0], 200)
        self.assertEqual(self.request("GET", "/static/script.js")[0], 200)

    def test_static_path_traversal_is_blocked(self):
        for path in ("/static/../app.py", "/static/..%2fapp.py", "/static/", "/static/nope.css",
                     "/static/%2e%2e/emotions.py"):
            self.assertEqual(self.request("GET", path)[0], 404, path)

    def test_analyze_ok(self):
        status, data = self.post_json({"text": "I am furious"})
        self.assertEqual(status, 200)
        self.assertEqual(data["primary"], "anger")

    def test_empty_text(self):
        for body in ({"text": ""}, {"text": "   \n"}):
            status, data = self.post_json(body)
            self.assertEqual(status, 400)
            self.assertIn("error", data)

    def test_invalid_requests(self):
        self.assertEqual(self.post_json(b"nope")[0], 400)
        self.assertEqual(self.post_json(b"\xff\xfe")[0], 400)
        self.assertEqual(self.post_json(["x"])[0], 400)
        self.assertEqual(self.post_json({"text": 5})[0], 400)
        self.assertEqual(self.post_json({})[0], 400)
        self.assertEqual(self.request("GET", "/api/analyze")[0], 405)
        self.assertEqual(self.request("POST", "/nowhere", b"{}")[0], 404)

    def test_too_long(self):
        self.assertEqual(self.post_json({"text": "a " * 5000})[0], 400)

    def test_huge_body_rejected(self):
        status, _, _ = self.request("POST", "/api/analyze", b"x" * (70 * 1024))
        self.assertEqual(status, 413)

    def test_html_in_input_is_returned_as_plain_data(self):
        payload = "<script>alert(1)</script> I am happy"
        status, data = self.post_json({"text": payload})
        self.assertEqual(status, 200)
        self.assertEqual("".join(s["text"] for s in data["segments"]), payload)


if __name__ == "__main__":
    unittest.main()
