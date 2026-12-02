"""
emotions.py - Emotion pattern lists, DFA construction and the scoring logic.

Nothing here uses machine learning. Every emotion owns a hand-written list of
words and phrases; one DFA per emotion is generated from that list; the
decision about the dominant emotion is a small, transparent scoring rule.
"""

from dfa import PatternMatcher

MAX_INPUT_CHARS = 2000

# ---------------------------------------------------------------------- #
# 1. Predefined patterns (manually defined, easy to extend)
# ---------------------------------------------------------------------- #
EMOTIONS = {
    "happiness": {
        "label": "Happiness",
        "color": "#f2b705",
        "patterns": [
            "I am happy", "I'm happy", "happy", "happiness", "I love this",
            "I love it", "wonderful", "amazing", "excited", "feeling great",
            "I feel great", "delighted", "thrilled", "overjoyed", "joyful",
            "fantastic", "awesome", "so proud", "grateful", "cheerful",
            "glad", "over the moon", "best day ever",
        ],
    },
    "sadness": {
        "label": "Sadness",
        "color": "#4a8fd6",
        "patterns": [
            "I am sad", "I'm sad", "sad", "feeling down", "disappointed",
            "heartbroken", "feeling low", "depressed", "miserable", "unhappy",
            "crying", "lonely", "hopeless", "devastated", "feeling blue",
            "I feel empty", "lost all hope", "grief",
        ],
    },
    "anger": {
        "label": "Anger",
        "color": "#e0524a",
        "patterns": [
            "I hate this", "I hate it", "I hate you", "furious", "makes me angry",
            "absolutely ridiculous", "frustrated", "angry", "annoyed",
            "outraged", "irritated", "infuriating", "fed up", "livid",
            "enraged", "can't stand this", "so mad",
        ],
    },
    "fear": {
        "label": "Fear",
        "color": "#9a6fd1",
        "patterns": [
            "I am scared", "I'm scared", "scared", "terrified", "afraid",
            "worried", "feeling nervous", "nervous", "anxious", "panic",
            "frightened", "petrified", "uneasy", "freaking out", "dread",
        ],
    },
    "surprise": {
        "label": "Surprise",
        "color": "#f08a24",
        "patterns": [
            "unbelievable", "I can't believe it", "can't believe", "unexpected",
            "what just happened", "shocked", "surprised", "astonished",
            "stunned", "speechless", "wow", "out of nowhere",
            "didn't see that coming", "no way", "amazed",
        ],
    },
    "disgust": {
        "label": "Disgust",
        "color": "#4caf6a",
        "patterns": [
            "disgusting", "gross", "revolting", "makes me sick",
            "absolutely horrible", "horrible", "disgusted", "nauseating",
            "repulsive", "vile", "yuck", "sickening", "appalling", "nasty",
            "makes my stomach turn",
        ],
    },
}

NEUTRAL = {"label": "Neutral", "color": "#8a8f98"}

# The order is used to break ties in a predictable way.
EMOTION_ORDER = list(EMOTIONS.keys())


def _check_no_duplicate_patterns():
    """A pattern may belong to only one emotion, otherwise results are ambiguous."""
    owner = {}
    for key, info in EMOTIONS.items():
        for pattern in info["patterns"]:
            normalized = " ".join(pattern.lower().split())
            if normalized in owner and owner[normalized] != key:
                raise ValueError(
                    "Pattern %r is listed under both %s and %s."
                    % (pattern, owner[normalized], key)
                )
            owner[normalized] = key


_check_no_duplicate_patterns()

# ---------------------------------------------------------------------- #
# 2. One DFA per emotion, generated from the pattern lists
# ---------------------------------------------------------------------- #
AUTOMATA = {key: PatternMatcher(info["patterns"]) for key, info in EMOTIONS.items()}

# ---------------------------------------------------------------------- #
# 3. Scoring rules (simple and transparent)
# ---------------------------------------------------------------------- #
WORD_WEIGHT = 1.0       # a single word such as "happy" is worth 1 point
PHRASE_WEIGHT = 1.5     # a multi-word phrase such as "I am happy" is worth 1.5
COMPARABLE_RATIO = 0.75  # an emotion scoring >= 75% of the top score is "comparable"

DISCLAIMER = (
    "This is only a prediction based on predefined text patterns. "
    "It does not represent the user's actual psychological state."
)


def get_emotion_list():
    """Emotion keys, labels and colours for the user interface (Neutral last)."""
    items = [
        {"key": key, "label": info["label"], "color": info["color"]}
        for key, info in EMOTIONS.items()
    ]
    items.append({"key": "neutral", "label": NEUTRAL["label"], "color": NEUTRAL["color"]})
    return items


def _weight_for(pattern):
    """Phrases are more specific than single words, so they score slightly higher."""
    return PHRASE_WEIGHT if len(pattern.split()) > 1 else WORD_WEIGHT


def _mark_contained_matches(matches):
    """
    "I am happy" and "happy" both match the same text. To avoid counting the
    same words twice, a match that sits completely inside a LONGER match of the
    same emotion is still reported, but flagged counted=False so it adds no score.
    """
    for inner in matches:
        for outer in matches:
            if (
                outer is not inner
                and outer["emotion"] == inner["emotion"]
                and outer["start"] <= inner["start"]
                and inner["end"] <= outer["end"]
                and (outer["end"] - outer["start"]) > (inner["end"] - inner["start"])
            ):
                inner["counted"] = False
                break


def _build_segments(text, matches):
    """
    Split the ORIGINAL text into consecutive pieces so the page can highlight
    matches without rebuilding the sentence. Joining every piece's text gives
    back exactly the original input.

    Where matches of different emotions overlap, the longest match decides the
    colour of the overlapping piece.
    """
    boundaries = {0, len(text)}
    for match in matches:
        boundaries.add(match["start"])
        boundaries.add(match["end"])
    points = sorted(boundaries)

    pieces = []
    for left, right in zip(points, points[1:]):
        covering = [m for m in matches if m["start"] <= left and right <= m["end"]]
        if covering:
            winner = max(covering, key=lambda m: m["end"] - m["start"])
            emotion = winner["emotion"]
            patterns = []
            for m in covering:
                if m["pattern"] not in patterns:
                    patterns.append(m["pattern"])
        else:
            emotion, patterns = None, []
        pieces.append({"text": text[left:right], "emotion": emotion, "patterns": patterns})

    # Merge neighbouring pieces that have the same emotion.
    merged = []
    for piece in pieces:
        if merged and merged[-1]["emotion"] == piece["emotion"]:
            merged[-1]["text"] += piece["text"]
            for pattern in piece["patterns"]:
                if pattern not in merged[-1]["patterns"]:
                    merged[-1]["patterns"].append(pattern)
        else:
            merged.append(piece)
    return merged


def _quoted(patterns):
    return ", ".join('"%s"' % p for p in patterns)


def _unique_counted_patterns(matches, emotion):
    found = []
    for m in matches:
        if m["emotion"] == emotion and m["counted"] and m["pattern"] not in found:
            found.append(m["pattern"])
    return found


def analyze_text(text):
    """
    Scan `text` with every emotion's DFA and decide the dominant emotion.

    Scoring:
      1. every counted match adds its weight (1.0 for a word, 1.5 for a phrase)
      2. matches inside a longer match of the same emotion add nothing
      3. the highest total wins
      4. any other emotion with at least 75% of the top score makes the
         result "Mixed"; otherwise the runner-up (if any) is the secondary one
      5. no matches at all -> Neutral
    """
    # --- scan with each emotion's DFA ----------------------------------
    matches = []
    for key in EMOTION_ORDER:
        for found in AUTOMATA[key].find_all(text):
            matches.append({
                "emotion": key,
                "emotion_label": EMOTIONS[key]["label"],
                "pattern": found.pattern,
                "text": found.text,
                "start": found.start,
                "end": found.end,
                "weight": _weight_for(found.pattern),
                "counted": True,
            })

    _mark_contained_matches(matches)
    matches.sort(key=lambda m: (m["start"], -(m["end"] - m["start"]), EMOTION_ORDER.index(m["emotion"])))

    # --- add up the scores ---------------------------------------------
    scores = {key: 0.0 for key in EMOTION_ORDER}
    for m in matches:
        if m["counted"]:
            scores[m["emotion"]] += m["weight"]

    ranked = sorted(
        [(score, key) for key, score in scores.items() if score > 0],
        key=lambda item: (-item[0], EMOTION_ORDER.index(item[1])),
    )
    ranking = [
        {"emotion": key, "label": EMOTIONS[key]["label"], "score": score}
        for score, key in ranked
    ]

    # --- decide ----------------------------------------------------------
    primary = secondary = None
    mixed = []
    if not ranked:
        predicted_label = NEUTRAL["label"]
        badge_emotion = "neutral"
        explanation = (
            "No emotional words or phrases from the predefined lists were found, "
            "so the text is predicted as Neutral."
        )
    else:
        top_score, primary = ranked[0]
        mixed = [key for score, key in ranked if score >= COMPARABLE_RATIO * top_score]
        badge_emotion = primary
        primary_label = EMOTIONS[primary]["label"]
        if len(ranked) > 1:
            secondary = ranked[1][1]

        if len(mixed) > 1:
            labels = [EMOTIONS[key]["label"] for key in mixed]
            predicted_label = "Mixed: " + " + ".join(labels)
            parts = ["%s (%g)" % (EMOTIONS[key]["label"], scores[key]) for key in mixed]
            explanation = (
                "%s have comparable scores (each is at least %d%% of the top score), "
                "so the text is reported as mixed emotions, led by %s. "
                % (", ".join(parts), round(COMPARABLE_RATIO * 100), primary_label)
            )
            explanation += "Matched patterns for %s: %s." % (
                primary_label, _quoted(_unique_counted_patterns(matches, primary)))
        else:
            predicted_label = primary_label
            count = sum(1 for m in matches if m["emotion"] == primary and m["counted"])
            explanation = (
                "%s scored highest (%g) from %d matched pattern%s: %s."
                % (primary_label, top_score, count, "" if count == 1 else "s",
                   _quoted(_unique_counted_patterns(matches, primary)))
            )
            if secondary:
                explanation += " %s was also detected (%g) but scored lower, so it is the secondary emotion." % (
                    EMOTIONS[secondary]["label"], scores[secondary])
            else:
                explanation += " No other emotions were detected."

    return {
        "predicted_label": predicted_label,
        "badge_emotion": badge_emotion,
        "primary": primary,
        "secondary": secondary,
        "is_mixed": len(mixed) > 1,
        "mixed_emotions": mixed if len(mixed) > 1 else [],
        "ranking": ranking,
        "explanation": explanation,
        "matches": matches,
        "segments": _build_segments(text, matches),
        "disclaimer": DISCLAIMER,
        "dfa_states": {key: AUTOMATA[key].state_count for key in EMOTION_ORDER},
    }
