// Emotion Predictor - front-end logic (vanilla JavaScript).
//
// SECURITY: user text is never inserted as HTML. Every piece of text goes into
// the page through textContent / createTextNode, which the browser treats as
// plain text, so input such as "<script>" is displayed literally.

(function () {
  "use strict";

  const form = document.getElementById("analyze-form");
  const input = document.getElementById("text-input");
  const analyzeButton = document.getElementById("analyze-btn");
  const charCount = document.getElementById("char-count");
  const errorBox = document.getElementById("error-message");
  const resultsSection = document.getElementById("results");

  // Emotion labels (key -> label), read from the legend the server rendered.
  const emotionLabels = {};
  document.querySelectorAll(".legend li").forEach(function (item) {
    const swatch = item.querySelector(".swatch");
    const key = swatch.getAttribute("style").match(/--c-([a-z]+)/)[1];
    emotionLabels[key] = item.textContent.trim();
  });

  // Colour an element with an emotion's colour (the CSS variable --c-<emotion>).
  function setEmotionColour(node, emotion) {
    node.style.setProperty("--c", "var(--c-" + (emotion || "neutral") + ")");
  }

  function showError(message) {
    errorBox.textContent = message;
    errorBox.hidden = false;
  }

  function clearError() {
    errorBox.textContent = "";
    errorBox.hidden = true;
  }

  function updateCharCount() {
    charCount.textContent = input.value.length + " / " + input.getAttribute("maxlength");
  }

  async function requestAnalysis(text) {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: text }),
    });
    let data = null;
    try {
      data = await response.json();
    } catch (ignored) {
      // The body was not JSON; fall through to the generic message below.
    }
    if (!response.ok) {
      throw new Error((data && data.error) || "The server returned an error (" + response.status + ").");
    }
    return data;
  }

  function renderResult(result) {
    // 1. Predicted emotion (+ secondary emotion when there is one)
    const badge = document.getElementById("result-badge");
    badge.textContent = result.predicted_label;
    setEmotionColour(badge, result.badge_emotion);

    const secondary = document.getElementById("result-secondary");
    secondary.textContent =
      result.secondary && !result.is_mixed ? "Secondary: " + emotionLabels[result.secondary] : "";

    // 2. The original text, with matched parts highlighted. The server sends the
    //    text already split at the exact match positions, so nothing is rebuilt.
    const highlighted = document.getElementById("highlighted");
    highlighted.replaceChildren();
    result.segments.forEach(function (segment) {
      if (!segment.emotion) {
        highlighted.appendChild(document.createTextNode(segment.text));
        return;
      }
      const mark = document.createElement("mark");
      mark.className = "hl";
      mark.textContent = segment.text;
      mark.title = emotionLabels[segment.emotion] + ": " + segment.patterns.join(", ");
      setEmotionColour(mark, segment.emotion);
      highlighted.appendChild(mark);
    });

    // 3. Disclaimer
    document.getElementById("result-disclaimer").textContent = result.disclaimer;

    resultsSection.hidden = false;
  }

  form.addEventListener("submit", async function (event) {
    event.preventDefault();
    clearError();

    const text = input.value;
    if (!text.trim()) {
      showError("Please enter a sentence or short paragraph to analyze.");
      input.focus();
      return;
    }

    analyzeButton.disabled = true;
    try {
      renderResult(await requestAnalysis(text));
      resultsSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (error) {
      resultsSection.hidden = true;
      showError(error.message || "Something went wrong. Please try again.");
    } finally {
      analyzeButton.disabled = false;
    }
  });

  // Ctrl+Enter / Cmd+Enter submits from the text box.
  input.addEventListener("keydown", function (event) {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      form.requestSubmit();
    }
  });

  input.addEventListener("input", updateCharCount);
  updateCharCount();
})();
