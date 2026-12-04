import os
from typing import Any, Tuple

import keras
import numpy as np
from flask import Flask, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ANN.pkl")

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ANN Model Inference Dashboard</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet" />
  <style>
    :root {
      --bg-primary: #070b14;
      --bg-secondary: #0e1629;
      --card-bg: rgba(17, 25, 46, 0.82);
      --card-border: rgba(148, 163, 184, 0.16);
      --text-primary: #f1f5f9;
      --text-secondary: #94a3b8;
      --accent-1: #6366f1;
      --accent-2: #06b6d4;
      --success: #10b981;
      --warning: #f59e0b;
      --danger: #f43f5e;
      --input-bg: rgba(7, 11, 20, 0.72);
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      background:
        radial-gradient(circle at 12% 15%, rgba(99, 102, 241, 0.22), transparent 42%),
        radial-gradient(circle at 88% 10%, rgba(6, 182, 212, 0.18), transparent 38%),
        radial-gradient(circle at 50% 95%, rgba(139, 92, 246, 0.14), transparent 45%),
        var(--bg-primary);
      color: var(--text-primary);
      min-height: 100vh;
      line-height: 1.5;
      padding: 2rem 1rem 3rem;
    }

    .container {
      max-width: 1080px;
      margin: 0 auto;
    }

    .hero {
      text-align: center;
      margin-bottom: 2rem;
      animation: fadeDown 0.5s ease-out;
    }

    .badge {
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      padding: 0.35rem 0.85rem;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      letter-spacing: 0.03em;
      color: #a5f3fc;
      background: rgba(6, 182, 212, 0.12);
      border: 1px solid rgba(6, 182, 212, 0.3);
      margin-bottom: 0.9rem;
    }

    h1 {
      font-size: clamp(1.75rem, 4vw, 2.5rem);
      font-weight: 700;
      letter-spacing: -0.025em;
      background: linear-gradient(135deg, #ffffff 10%, #a5b4fc 55%, #67e8f9 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin-bottom: 0.5rem;
    }

    .subtitle {
      color: var(--text-secondary);
      max-width: 680px;
      margin: 0 auto;
      font-size: 0.96rem;
    }

    .meta-strip {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 0.85rem;
      margin-bottom: 1.75rem;
    }

    .meta-chip {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 14px;
      padding: 0.85rem 1rem;
      backdrop-filter: blur(12px);
      transition: transform 0.2s ease, border-color 0.2s ease;
    }

    .meta-chip:hover {
      transform: translateY(-2px);
      border-color: rgba(99, 102, 241, 0.45);
    }

    .meta-label {
      font-size: 0.73rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-secondary);
      margin-bottom: 0.2rem;
    }

    .meta-value {
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.92rem;
      font-weight: 500;
      color: var(--text-primary);
    }

    .grid-layout {
      display: grid;
      grid-template-columns: 1.45fr 1fr;
      gap: 1.5rem;
      align-items: start;
    }

    @media (max-width: 860px) {
      .grid-layout {
        grid-template-columns: 1fr;
      }
    }

    .card {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 20px;
      padding: 1.5rem;
      backdrop-filter: blur(14px);
      box-shadow: 0 20px 45px rgba(0, 0, 0, 0.35);
      animation: fadeUp 0.5s ease-out;
    }

    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 1.25rem;
      padding-bottom: 0.85rem;
      border-bottom: 1px solid var(--card-border);
      gap: 0.75rem;
      flex-wrap: wrap;
    }

    .card-title {
      font-size: 1.1rem;
      font-weight: 600;
    }

    .features-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 1rem;
    }

    @media (max-width: 540px) {
      .features-grid {
        grid-template-columns: 1fr;
      }
    }

    .field-group {
      display: flex;
      flex-direction: column;
      gap: 0.38rem;
    }

    label {
      font-size: 0.84rem;
      font-weight: 500;
      color: #cbd5e1;
      display: flex;
      justify-content: space-between;
    }

    .dtype-tag {
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.72rem;
      color: var(--text-secondary);
    }

    input[type="number"] {
      width: 100%;
      padding: 0.68rem 0.8rem;
      border-radius: 11px;
      border: 1px solid rgba(148, 163, 184, 0.22);
      background: var(--input-bg);
      color: var(--text-primary);
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.9rem;
      transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }

    input[type="number"]:focus {
      outline: none;
      border-color: var(--accent-2);
      box-shadow: 0 0 0 3px rgba(6, 182, 212, 0.2);
    }

    .actions {
      display: flex;
      gap: 0.75rem;
      margin-top: 1.35rem;
      flex-wrap: wrap;
    }

    .btn {
      border: none;
      border-radius: 12px;
      padding: 0.78rem 1.35rem;
      font-size: 0.92rem;
      font-weight: 600;
      cursor: pointer;
      transition: transform 0.15s ease, box-shadow 0.2s ease, opacity 0.2s ease;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 0.45rem;
    }

    .btn:active {
      transform: scale(0.98);
    }

    .btn-primary {
      flex: 1;
      min-width: 170px;
      color: #ffffff;
      background: linear-gradient(135deg, var(--accent-1), var(--accent-2));
      box-shadow: 0 8px 24px rgba(79, 70, 229, 0.35);
    }

    .btn-primary:hover {
      box-shadow: 0 10px 28px rgba(6, 182, 212, 0.42);
      transform: translateY(-1px);
    }

    .btn-secondary {
      color: #cbd5e1;
      background: rgba(148, 163, 184, 0.12);
      border: 1px solid rgba(148, 163, 184, 0.22);
    }

    .btn-secondary:hover {
      background: rgba(148, 163, 184, 0.2);
    }

    .alert-error {
      background: rgba(244, 63, 94, 0.12);
      border: 1px solid rgba(244, 63, 94, 0.4);
      color: #fda4af;
      border-radius: 14px;
      padding: 0.95rem 1.1rem;
      margin-bottom: 1.1rem;
      font-size: 0.9rem;
    }

    .result-box {
      background: linear-gradient(160deg, rgba(99, 102, 241, 0.14), rgba(6, 182, 212, 0.08));
      border: 1px solid rgba(129, 140, 248, 0.32);
      border-radius: 16px;
      padding: 1.25rem;
      margin-bottom: 1.15rem;
      animation: fadeUp 0.35s ease-out;
    }

    .result-class {
      font-size: 2rem;
      font-weight: 700;
      font-family: 'JetBrains Mono', monospace;
      color: #67e8f9;
      margin: 0.25rem 0 0.5rem;
    }

    .prob-bar-track {
      width: 100%;
      height: 10px;
      border-radius: 999px;
      background: rgba(15, 23, 42, 0.85);
      overflow: hidden;
      margin: 0.65rem 0 0.4rem;
      border: 1px solid rgba(148, 163, 184, 0.15);
    }

    .prob-bar-fill {
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--accent-1), var(--accent-2));
      transition: width 0.4s ease;
    }

    .stat-row {
      display: flex;
      justify-content: space-between;
      font-size: 0.86rem;
      color: var(--text-secondary);
      margin-top: 0.4rem;
      font-family: 'JetBrains Mono', monospace;
    }

    .arch-list {
      list-style: none;
      display: flex;
      flex-direction: column;
      gap: 0.65rem;
      margin-top: 0.5rem;
    }

    .arch-item {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 0.65rem 0.85rem;
      border-radius: 11px;
      background: rgba(7, 11, 20, 0.55);
      border: 1px solid rgba(148, 163, 184, 0.1);
      font-size: 0.84rem;
    }

    .arch-name {
      font-family: 'JetBrains Mono', monospace;
      color: #e2e8f0;
    }

    .arch-spec {
      font-family: 'JetBrains Mono', monospace;
      color: #93c5fd;
      font-size: 0.8rem;
    }

    .note-box {
      margin-top: 1.1rem;
      padding: 0.85rem 1rem;
      border-radius: 12px;
      background: rgba(245, 158, 11, 0.08);
      border: 1px solid rgba(245, 158, 11, 0.25);
      color: #fcd34d;
      font-size: 0.82rem;
    }

    .empty-state {
      text-align: center;
      padding: 2rem 1rem;
      color: var(--text-secondary);
      font-size: 0.92rem;
    }

    @keyframes fadeDown {
      from { opacity: 0; transform: translateY(-10px); }
      to { opacity: 1; transform: translateY(0); }
    }

    @keyframes fadeUp {
      from { opacity: 0; transform: translateY(10px); }
      to { opacity: 1; transform: translateY(0); }
    }
  </style>
</head>
<body>
  <div class="container">
    <header class="hero">
      <div class="badge">Keras Sequential · Sigmoid Binary Classifier</div>
      <h1>ANN Inference Console</h1>
      <p class="subtitle">
        Live inference interface for <strong>ANN.pkl</strong> with dynamic feature inputs,
        input validation, and real-time probability output.
      </p>
    </header>

    <section class="meta-strip">
      <div class="meta-chip">
        <div class="meta-label">Input Features</div>
        <div class="meta-value">{{ num_features }} (float32)</div>
      </div>
      <div class="meta-chip">
        <div class="meta-label">Input Shape</div>
        <div class="meta-value">(None, {{ num_features }})</div>
      </div>
      <div class="meta-chip">
        <div class="meta-label">Output Shape</div>
        <div class="meta-value">(None, 1)</div>
      </div>
      <div class="meta-chip">
        <div class="meta-label">Model Status</div>
        <div class="meta-value" style="color: {{ '#34d399' if model_loaded else '#fb7185' }};">
          {{ 'Loaded' if model_loaded else 'Error' }}
        </div>
      </div>
    </section>

    <main class="grid-layout">
      <section class="card">
        <div class="card-header">
          <h2 class="card-title">Input Features ({{ num_features }})</h2>
          <button type="button" class="btn btn-secondary" onclick="clearInputs()">Clear All</button>
        </div>

        {% if error_message %}
        <div class="alert-error" role="alert">
          <strong>Validation / Inference Error:</strong> {{ error_message }}
        </div>
        {% endif %}

        <form method="POST" action="/" novalidate>
          <div class="features-grid">
            {% for name in feature_names %}
            <div class="field-group">
              <label for="{{ name }}">
                <span>{{ name }}</span>
                <span class="dtype-tag">float32</span>
              </label>
              <input
                type="number"
                step="any"
                name="{{ name }}"
                id="{{ name }}"
                value="{{ form_values.get(name, '') }}"
                placeholder="Enter float32 value"
                required
              />
            </div>
            {% endfor %}
          </div>

          <div class="actions">
            <button type="submit" class="btn btn-primary" {% if not model_loaded %}disabled{% endif %}>
              Run Prediction
            </button>
          </div>
        </form>
      </section>

      <aside class="card">
        <div class="card-header">
          <h2 class="card-title">Prediction Output</h2>
        </div>

        {% if prediction_result %}
        <div class="result-box">
          <div class="meta-label">Predicted Class (Threshold 0.50)</div>
          <div class="result-class">Class {{ prediction_result.predicted_class }}</div>
          <div class="prob-bar-track">
            <div class="prob-bar-fill" style="width: {{ prediction_result.probability_pct }}%;"></div>
          </div>
          <div class="stat-row">
            <span>Sigmoid Probability</span>
            <span>{{ prediction_result.probability_formatted }} ({{ prediction_result.probability_pct }}%)</span>
          </div>
          <div class="stat-row">
            <span>Raw Output Shape</span>
            <span>{{ prediction_result.output_shape }}</span>
          </div>
        </div>
        {% else %}
        <div class="empty-state">
          Enter all {{ num_features }} numeric feature values and click <strong>Run Prediction</strong> to see model output.
        </div>
        {% endif %}

        <div class="card-header" style="margin-top: 0.75rem; margin-bottom: 0.6rem;">
          <h3 class="card-title" style="font-size: 0.98rem;">Loaded Architecture</h3>
        </div>
        <ul class="arch-list">
          <li class="arch-item">
            <span class="arch-name">input_layer (InputLayer)</span>
            <span class="arch-spec">shape=(None, 10)</span>
          </li>
          <li class="arch-item">
            <span class="arch-name">dense (Dense)</span>
            <span class="arch-spec">8 units · relu</span>
          </li>
          <li class="arch-item">
            <span class="arch-name">dense_1 (Dense)</span>
            <span class="arch-spec">10 units · relu</span>
          </li>
          <li class="arch-item">
            <span class="arch-name">dense_2 (Dense)</span>
            <span class="arch-spec">1 unit · sigmoid</span>
          </li>
        </ul>

        <div class="note-box">
          <strong>Preprocessing Note:</strong> No scaler or feature names are embedded in
          <code>ANN.pkl</code>. Ensure inputs match the scaling and ordering used during training.
        </div>
      </aside>
    </main>
  </div>

  <script>
    function clearInputs() {
      document.querySelectorAll('input[type="number"]').forEach((el) => {
        el.value = '';
      });
    }
  </script>
</body>
</html>
"""


def load_ann_model(model_path: str) -> Tuple[Any, str | None]:
    """Load the Keras model stored inside ANN.pkl without altering architecture."""
    if not os.path.exists(model_path):
        return None, f"Model file not found at: {model_path}"
    try:
        # Keras 3 Sequential pickles deserialize via keras.saving.load_model or pickle/unpickle
        import pickle

        with open(model_path, "rb") as f:
            loaded_obj = pickle.load(f)

        if not hasattr(loaded_obj, "predict"):
            return None, "Loaded object from ANN.pkl does not expose a .predict() method."
        return loaded_obj, None
    except Exception as exc:
        return None, f"Failed to load ANN.pkl: {exc}"


MODEL, LOAD_ERROR = load_ann_model(MODEL_PATH)


def get_feature_count(model: Any) -> int:
    """Dynamically determine input feature count from the loaded model."""
    if model is not None:
        input_shape = getattr(model, "input_shape", None)
        if isinstance(input_shape, (list, tuple)) and len(input_shape) >= 2 and input_shape[1]:
            return int(input_shape[1])
        layers = getattr(model, "layers", None)
        if layers:
            first_shape = getattr(layers[0], "input_shape", None)
            if isinstance(first_shape, (list, tuple)) and len(first_shape) >= 2 and first_shape[1]:
                return int(first_shape[1])
    return 10


NUM_FEATURES = get_feature_count(MODEL)
FEATURE_NAMES = [f"Feature {i + 1}" for i in range(NUM_FEATURES)]


def preprocess_inputs(raw_values: list[str]) -> np.ndarray:
    """Validate and convert raw string inputs into a (1, NUM_FEATURES) float32 array."""
    if len(raw_values) != NUM_FEATURES:
        raise ValueError(f"Expected exactly {NUM_FEATURES} feature values, got {len(raw_values)}.")

    parsed: list[float] = []
    for idx, val in enumerate(raw_values):
        cleaned = val.strip()
        if cleaned == "":
            raise ValueError(f"{FEATURE_NAMES[idx]} is required.")
        try:
            num = float(cleaned)
        except ValueError as exc:
            raise ValueError(f"{FEATURE_NAMES[idx]} must be a valid number.") from exc
        if not np.isfinite(num):
            raise ValueError(f"{FEATURE_NAMES[idx]} must be a finite number.")
        parsed.append(num)

    arr = np.asarray(parsed, dtype=np.float32).reshape(1, NUM_FEATURES)
    return arr


@app.route("/", methods=["GET", "POST"])
def index():
    error_message = LOAD_ERROR
    prediction_result = None
    form_values: dict[str, str] = {}

    if request.method == "POST":
        raw_inputs = []
        for name in FEATURE_NAMES:
            val = request.form.get(name, "")
            form_values[name] = val
            raw_inputs.append(val)

        if MODEL is None:
            error_message = LOAD_ERROR or "Model is not available."
        else:
            try:
                x_input = preprocess_inputs(raw_inputs)
                raw_pred = MODEL.predict(x_input, verbose=0)
                pred_arr = np.asarray(raw_pred)
                prob = float(pred_arr.reshape(-1)[0])
                predicted_class = int(prob >= 0.5)
                prob_clamped = max(0.0, min(1.0, prob))

                prediction_result = {
                    "predicted_class": predicted_class,
                    "probability_formatted": f"{prob:.6f}",
                    "probability_pct": round(prob_clamped * 100, 2),
                    "output_shape": str(pred_arr.shape),
                }
            except ValueError as ve:
                error_message = str(ve)
            except Exception as exc:
                error_message = f"Prediction failed: {exc}"

    return render_template_string(
        HTML_TEMPLATE,
        num_features=NUM_FEATURES,
        feature_names=FEATURE_NAMES,
        model_loaded=(MODEL is not None),
        error_message=error_message,
        prediction_result=prediction_result,
        form_values=form_values,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
