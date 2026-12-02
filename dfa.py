"""
dfa.py - A hand-written DFA string matcher (no regex, no `in`, no `find()`).

This module has three parts:

1. DFA            - builds a deterministic finite automaton from a list of
                    patterns and scans a string with it (Aho-Corasick style).
2. normalize_text - turns user text into a lowercase, punctuation-aware string
                    while remembering where every character came from.
3. PatternMatcher - glues the two together: it normalises text, runs the DFA
                    and translates the matches back to positions in the
                    ORIGINAL, untouched input.

HOW THE DFA IS BUILT
--------------------
Step 1 - Trie:   every pattern is inserted into a tree of states.  State 0 is
                 the start state.  The state that ends a pattern is
                 "accepting" for that pattern.
Step 2 - Failure links: if we are in state S and the next character does not
                 continue any pattern, we must fall back to the longest proper
                 suffix of what we have read that is still a prefix of some
                 pattern.  That fallback state is S's failure link.  Accepting
                 information is inherited along failure links, so overlapping
                 patterns (e.g. "he" inside "she") are reported as well.
Step 3 - Full transition table: using the failure links, we pre-compute
                 transitions[state][char] for EVERY state and EVERY character of
                 the alphabet.  After this step the automaton is a true DFA:
                 reading a character is exactly one table lookup and we never
                 need to "backtrack" while scanning.  Any character that is not
                 in the alphabet sends the DFA back to the start state.
"""

from collections import deque, namedtuple

# A match found by the raw DFA. `end` is exclusive: text[start:end] is the match.
RawMatch = namedtuple("RawMatch", ["pattern", "start", "end"])

# A match translated back to the original user text.
Match = namedtuple("Match", ["pattern", "start", "end", "text"])


class DFA:
    """Deterministic finite automaton that finds many patterns in one pass."""

    START_STATE = 0

    def __init__(self, patterns):
        # Remove duplicates but keep the original order.
        self.patterns = []
        seen = set()
        for pattern in patterns:
            if not pattern:
                raise ValueError("Patterns must not be empty.")
            if pattern not in seen:
                seen.add(pattern)
                self.patterns.append(pattern)

        # The alphabet is every character that appears in at least one pattern.
        self.alphabet = sorted({ch for pattern in self.patterns for ch in pattern})

        # Trie: _trie[state] maps a character to the next state.
        self._trie = [{}]
        # accepting[state] lists the patterns that end when we reach `state`.
        self.accepting = [[]]

        self._build_trie()

        # Filled in by _build_automaton():
        self.failure = []      # failure link of every state
        self.transitions = []  # complete transition table: state -> {char: state}
        self._build_automaton()

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    def _build_trie(self):
        """Step 1: insert every pattern into a trie of states."""
        for pattern in self.patterns:
            state = self.START_STATE
            for ch in pattern:
                next_state = self._trie[state].get(ch)
                if next_state is None:
                    next_state = len(self._trie)      # brand new state
                    self._trie.append({})
                    self.accepting.append([])
                    self._trie[state][ch] = next_state
                state = next_state
            self.accepting[state].append(pattern)     # pattern ends here

    def _build_automaton(self):
        """
        Steps 2 and 3: compute failure links and the complete transition table
        in a single breadth-first pass (shallow states before deep states).
        """
        state_count = len(self._trie)
        self.failure = [0] * state_count
        self.transitions = [{} for _ in range(state_count)]

        queue = deque([self.START_STATE])
        while queue:
            state = queue.popleft()
            fallback = self.failure[state]  # already known: it is shallower

            for ch in self.alphabet:
                if ch in self._trie[state]:
                    # A real trie edge: follow it.
                    child = self._trie[state][ch]
                    self.transitions[state][ch] = child

                    # The child's failure link is where the fallback state
                    # would go on the same character (root's children fall
                    # back to the root).
                    if state == self.START_STATE:
                        self.failure[child] = self.START_STATE
                    else:
                        self.failure[child] = self.transitions[fallback][ch]

                    # Inherit patterns that end at the failure state. This is
                    # what makes overlapping matches ("he" inside "she") work.
                    self.accepting[child].extend(self.accepting[self.failure[child]])
                    queue.append(child)
                elif state == self.START_STATE:
                    # No pattern starts with this character: stay at the start.
                    self.transitions[state][ch] = self.START_STATE
                else:
                    # No trie edge: behave like the failure state would.
                    self.transitions[state][ch] = self.transitions[fallback][ch]

    # ------------------------------------------------------------------ #
    # Execution
    # ------------------------------------------------------------------ #
    @property
    def state_count(self):
        return len(self.transitions)

    def step(self, state, ch):
        """Read one character: exactly one table lookup.

        Characters outside the alphabet cannot be part of any pattern, so they
        reset the automaton to the start state.
        """
        return self.transitions[state].get(ch, self.START_STATE)

    def scan(self, text):
        """
        Run the DFA over `text` and return every (possibly overlapping) match
        as RawMatch(pattern, start, end), sorted by position.
        """
        matches = []
        state = self.START_STATE
        for index, ch in enumerate(text):
            state = self.step(state, ch)
            for pattern in self.accepting[state]:
                end = index + 1
                matches.append(RawMatch(pattern, end - len(pattern), end))
        matches.sort(key=lambda m: (m.start, m.end, m.pattern))
        return matches


# ---------------------------------------------------------------------- #
# Text normalisation that keeps track of original positions
# ---------------------------------------------------------------------- #
NormalizedText = namedtuple("NormalizedText", ["chars", "starts", "ends"])

_APOSTROPHES = "'’"      # straight and curly apostrophe
_SOFT_SEPARATORS = "-"        # a hyphen acts like a space ("feeling-down")


def _is_word_char(text, index):
    """True if text[index] is part of a word (letter, digit or inner apostrophe)."""
    ch = text[index]
    if ch.isalnum():
        return True
    if ch in _APOSTROPHES:
        # Only an apostrophe BETWEEN two alphanumerics belongs to a word
        # (I'm, can't). Quote marks around a word are punctuation.
        return (
            0 < index < len(text) - 1
            and text[index - 1].isalnum()
            and text[index + 1].isalnum()
        )
    return False


def normalize_text(text):
    """
    Convert `text` into the form the DFA reads, and remember where each
    normalised character came from in the original text.

    Rules:
      * letters/digits are lower-cased, so "HAPPY" == "happy"
      * a curly apostrophe becomes a straight one ("I’m" == "I'm")
      * a run of spaces/newlines/hyphens becomes ONE space
      * a run that contains punctuation (. , ! ? ; : ...) becomes TWO spaces.
        Patterns only ever contain single spaces, so a multi-word pattern can
        never match across a comma or full stop, while single words still can.
      * one space is added at the very start and end, so that every word has a
        space on both sides. Patterns are wrapped in spaces too, which gives us
        whole-word matching ("gross" will not match inside "grossly").

    Returns NormalizedText(chars, starts, ends) where, for every normalised
    character i, text[starts[i]:ends[i]] is the original text it represents.
    """
    chars = [" "]
    starts = [0]
    ends = [0]

    index = 0
    length = len(text)
    while index < length:
        if _is_word_char(text, index):
            ch = text[index]
            if ch in _APOSTROPHES:
                lowered = "'"
            else:
                lowered = ch.lower()
                if len(lowered) != 1:      # a few characters change length when lower-cased
                    lowered = ch
            chars.append(lowered)
            starts.append(index)
            ends.append(index + 1)
            index += 1
        else:
            # Consume the whole run of non-word characters.
            run_start = index
            has_punctuation = False
            while index < length and not _is_word_char(text, index):
                ch = text[index]
                if not ch.isspace() and ch not in _SOFT_SEPARATORS:
                    has_punctuation = True
                index += 1
            for _ in range(2 if has_punctuation else 1):
                chars.append(" ")
                starts.append(run_start)
                ends.append(index)

    chars.append(" ")
    starts.append(length)
    ends.append(length)
    return NormalizedText("".join(chars), starts, ends)


def _pattern_key(phrase):
    """Normalise a pattern the same way as text, wrapped in single spaces."""
    words = normalize_text(phrase).chars.split()
    if not words:
        raise ValueError("Pattern %r contains no letters or digits." % phrase)
    return " " + " ".join(words) + " "


class PatternMatcher:
    """
    Finds whole-word / whole-phrase patterns in text, case-insensitively, and
    reports their exact positions in the original text.
    """

    def __init__(self, phrases):
        self._display_by_key = {}
        for phrase in phrases:
            key = _pattern_key(phrase)
            self._display_by_key.setdefault(key, phrase)
        self.dfa = DFA(list(self._display_by_key.keys()))

    @property
    def state_count(self):
        return self.dfa.state_count

    def find_all(self, text):
        """Return a list of Match(pattern, start, end, text) in the original text."""
        normalized = normalize_text(text)
        results = []
        for raw in self.dfa.scan(normalized.chars):
            # raw.start is the padding space before the pattern and raw.end - 1
            # is the padding space after it. The real content lies in between.
            first_char = raw.start + 1
            last_char = raw.end - 2
            start = normalized.starts[first_char]
            end = normalized.ends[last_char]
            results.append(
                Match(self._display_by_key[raw.pattern], start, end, text[start:end])
            )
        return results
