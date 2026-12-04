import os
import pickle
import numpy as np
import keras
from flask import Flask, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "ANN.pkl")
NUM_FEATURES = 10

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ANN Predictor Dashboard</title>
  <style>
    :root {
      --bg-start: #090d16;
      --bg-end: #111827;
      --card-bg: rgba(17, 24, 39, 0.88);
      --input-bg: #0b101d;
      --border: rgba(148, 163, 184, 0.18);
      --border-focus: #38bdf8;
      --text-main: #f8fafc;
      --text-muted: #94a3b8;
      --accent-1: #38bdf8;
      --accent-2: #818cf8;
      --success: #34d399;
      --warning: #fbbf24;
      --danger: #f87171;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      min-height: 100vh;
      font-family: "Inter", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      color: var(--text-main);
      background: radial-gradient(circle at top left, rgba(56, 189, 248, 0.12), transparent 40%),
                  radial-gradient(circle at bottom right, rgba(129, 140, 248, 0.14), transparent 45%),
                  linear-gradient(145deg, var(--bg-start), var(--bg-end));
      padding: 2.5rem 1rem;
      display: flex;
      justify-content: center;
      align-items: flex-start;
    }

    .container {
      width: 100%;
      max-width: 820px;
      animation: fadeIn 0.45s ease-out;
    }

    @keyframes fadeIn {
      from {
        opacity: 0;
        transform: translateY(10px);
      }
      to {
        opacity: 1;
        transform: translateY(0);
      }
    }

    .header {
      text-align: center;
      margin-bottom: 1.75rem;
    }

    .badge {
      display: inline-block;
      padding: 0.3rem 0.75rem;
      font-size: 0.75rem;
      font-weight: 600;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--accent-1);
      background: rgba(56, 189, 248, 0.12);
      border: 1px solid rgba(56, 189, 248, 0.3);
      border-radius: 999px;
      margin-bottom: 0.75rem;
    }

    .header h1 {
      font-size: clamp(1.6rem, 3vw, 2.25rem);
      font-weight: 700;
      letter-spacing: -0.02em;
      background: linear-gradient(90deg, #f8fafc, var(--accent-1), var(--accent-2));
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin-bottom: 0.4rem;
    }

    .header p {
      color: var(--text-muted);
      font-size: 0.95rem;
    }

    .card {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 1.75rem;
      backdrop-filter: blur(14px);
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
      transition: transform 0.25s ease, border-color 0.25s ease;
    }

    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 1rem;
      margin-bottom: 1.5rem;
    }

    .field {
      display: flex;
      flex-direction: column;
      gap: 0.4rem;
    }

    .field label {
      font-size: 0.82rem;
      font-weight: 500;
      color: var(--text-muted);
    }

    .field input {
      width: 100%;
      padding: 0.7rem 0.85rem;
      font-size: 0.92rem;
      color: var(--text-main);
      background: var(--input-bg);
      border: 1px solid var(--border);
      border-radius: 10px;
      outline: none;
      transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.15s ease;
    }

    .field input:focus {
      border-color: var(--border-focus);
      box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.18);
    }

    .actions {
      display: flex;
      gap: 0.85rem;
      flex-wrap: wrap;
    }

    .btn-primary {
      flex: 1;
      min-width: 180px;
      padding: 0.85rem 1.4rem;
      font-size: 0.95rem;
      font-weight: 600;
      color: #06101d;
      background: linear-gradient(135deg, var(--accent-1), var(--accent-2));
      border: none;
      border-radius: 12px;
      cursor: pointer;
      transition: transform 0.18s ease, box-shadow 0.2s ease, filter 0.2s ease;
    }

    .btn-primary:hover {
      transform: translateY(-1px);
      box-shadow: 0 10px 25px rgba(56, 189, 248, 0.28);
      filter: brightness(1.05);
    }

    .btn-primary:active {
      transform: translateY(0);
    }

    .btn-secondary {
      padding: 0.85rem 1.2rem;
      font-size: 0.92rem;
      font-weight: 500;
      color: var(--text-muted);
      background: transparent;
      border: 1px solid var(--border);
      border-radius: 12px;
      cursor: pointer;
      transition: color 0.2s ease, border-color 0.2s ease, background 0.2s ease;
    }

    .btn-secondary:hover {
      color: var(--text-main);
      border-color: rgba(148, 163, 184, 0.4);
      background: rgba(148, 163, 184, 0.08);
    }

    .result-box {
      margin-top: 1.5rem;
      padding: 1.25rem 1.4rem;
      border-radius: 14px;
      background: rgba(11, 16, 29, 0.85);
      border: 1px solid rgba(56, 189, 248, 0.28);
      animation: fadeIn 0.3s ease-out;
    }

    .result-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 1rem;
      flex-wrap: wrap;
      margin-bottom: 0.6rem;
    }

    .result-label {
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-muted);
    }

    .result-value {
      font-size: 1.35rem;
      font-weight: 700;
      color: var(--success);
    }

    .prob-text {
      font-size: 0.92rem;
      color: var(--text-muted);
    }

    .bar-track {
      width: 100%;
      height: 8px;
      border-radius: 999px;
      background: rgba(148, 163, 184, 0.15);
      overflow: hidden;
      margin-top: 0.5rem;
    }

    .bar-fill {
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--accent-1), var(--accent-2));
      transition: width 0.35s ease;
    }

    .error-box {
      margin-top: 1.25rem;
      padding: 0.9rem 1.1rem;
      border-radius: 12px;
      color: var(--danger);
      background: rgba(248, 113, 113, 0.1);
      border: 1px solid rgba(248, 113, 113, 0.3);
      font-size: 0.9rem;
    }

    .footer {
      text-align: center;
      margin-top: 1.25rem;
      font-size: 0.8rem;
      color: var(--text-muted);
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div class="badge">Keras Sequential • 10 → 8 → 10 → 1</div>
      <h1>Neural Network Inference</h1>
      <p>Enter all 10 feature values below to generate a binary classification prediction.</p>
    </div>

    <div class="card">
      <form method="POST" action="/">
        <div class="grid">
          {% for i in range(num_features) %}
          <div class="field">
            <label for="f{{ i + 1 }}">Feature {{ i + 1 }}</label>
            <input
              type="number"
              step="any"
              id="f{{ i + 1 }}"
              name="feature_{{ i }}"
              value="{{ values[i] if values else '' }}"
              placeholder="0.0"
              required
            />
          </div>
          {% endfor %}
        </div>

        <div class="actions">
          <button type="submit" class="btn-primary">Run Prediction</button>
          <button type="button" class="btn-secondary" onclick="clearForm()">Clear</button>
        </div>
      </form>

      {% if error %}
      <div class="error-box">{{ error }}</div>
      {% endif %}

      {% if prediction is not none %}
      <div class="result-box">
        <div class="result-top">
          <div>
            <div class="result-label">Predicted Class</div>
            <div class="result-value">Class {{ prediction }}</div>
          </div>
          <div class="prob-text">
            Sigmoid Score: <strong>{{ "%.4f"|format(probability) }}</strong> ({{ "%.1f"|format(probability * 100) }}%)
          </div>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width: {{ (probability * 100)|round(1) }}%;"></div>
        </div>
      </div>
      {% endif %}
    </div>

    <div class="footer">Deployed with Flask &amp; Gunicorn on Render</div>
  </div>

  <script>
    function clearForm() {
      document.querySelectorAll('input[type="number"]').forEach((el) => {
        el.value = "";
      });
    }
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    error = None
    values = [""] * NUM_FEATURES

    if request.method == "POST":
        try:
            raw_vals = [request.form.get(f"feature_{i}", "").strip() for i in range(NUM_FEATURES)]
            values = raw_vals
            features = np.array([[float(v) for v in raw_vals]], dtype=np.float32)

            preds = model(features, training=False)
            prob = float(np.asarray(preds).reshape(-1)[0])
            probability = max(0.0, min(1.0, prob))
            prediction = 1 if probability >= 0.5 else 0
        except ValueError:
            error = "Please enter valid numeric values for all 10 features."
        except Exception as exc:
            error = f"Prediction error: {exc}"

    return render_template_string(
        HTML_TEMPLATE,
        num_features=NUM_FEATURES,
        values=values,
        prediction=prediction,
        probability=probability,
        error=error,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
