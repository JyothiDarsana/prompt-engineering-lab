import os, json, time, csv, argparse
from pathlib import Path
from datetime import datetime, timezone
from dotenv import load_dotenv
from openai import OpenAI
import sys
import io

# ─────────────────────────────────────────────
# FIX: Windows UTF-8 safe output
# ─────────────────────────────────────────────
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

load_dotenv()

# ─────────────────────────────────────────────
# CLIENT
# ─────────────────────────────────────────────
CLIENT = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# ─────────────────────────────────────────────
# MODELS
# ─────────────────────────────────────────────
MODELS = [
    {"id": "gpt-5.5",      "label": "gpt-5.5 (frontier)"},
    {"id": "gpt-5.4",      "label": "gpt-5.4 (production-grade)"},
    {"id": "gpt-5.4-mini", "label": "gpt-5.4-mini (fast)"},
]

# ─────────────────────────────────────────────
# TEMPERATURE PER MODEL
# All three models set to temperature=1
# ─────────────────────────────────────────────
MODEL_CONFIG = {
    "gpt-5.5":      1,
    "gpt-5.4":      1,
    "gpt-5.4-mini": 1,
}

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
PROMPTS_DIR = Path("prompts")
OUTPUTS_DIR = Path("outputs")
OUTPUTS_DIR.mkdir(exist_ok=True)

SCORES_FILE = Path("scores.csv")
MAX_TOKENS  = 800

SCORE_DIMENSIONS = [
    "task_completion",
    "output_format",
    "factual_accuracy",
    "instruction_following",
    "conciseness",
]

# ─────────────────────────────────────────────
# AUTO-SCORER PROMPT
# Asks gpt-4o-mini to score any output on 5 dims
# Returns JSON only — fast and cheap
# ─────────────────────────────────────────────
SCORER_SYSTEM = """You are a STRICT, critical evaluator of customer support replies. You are hard to impress.
A score of 5 must be EARNED — it means the reply is near-perfect with no flaws.
Most replies should score 2-4. Reserve 5 only for exceptional outputs. Reserve 1 for genuinely bad ones.
Never give all 5s. Always find something to penalise.

Score on exactly 5 dimensions using integers 1-5:

task_completion (did it fully address complaint + refund + offer choice?):
  1 = ignores complaint or just says sorry with no action
  2 = acknowledges complaint but resolution is vague ("we'll look into it")
  3 = offers refund OR replacement but not both, no timeline
  4 = offers refund with timeline OR replacement, mostly complete
  5 = offers BOTH refund AND replacement with specific timeline, no return needed

output_format (is structure clean and readable?):
  1 = wall of unbroken text, no paragraphs
  2 = some paragraph breaks but chaotic structure
  3 = readable paragraphs, decent flow
  4 = clean structure, easy to scan
  5 = perfectly structured, follows any format instructions exactly

factual_accuracy (no invented policies or fake timelines?):
  1 = invents specific policies or guarantees that are clearly fabricated
  2 = vague promises that could mislead ("refund in 24 hours" without basis)
  3 = mostly safe, one slightly risky claim
  4 = accurate, no harmful claims, minor vagueness
  5 = completely accurate, all claims defensible, no invented facts

instruction_following (did it obey the prompt's explicit rules?):
  1 = ignored all prompt constraints
  2 = followed 1-2 constraints only
  3 = followed about half the constraints
  4 = followed most constraints, 1 minor violation
  5 = followed every single constraint in the prompt perfectly

conciseness (is the reply the right length — 80-120 words ideal?):
  1 = over 200 words, rambling, repetitive
  2 = 150-200 words, padded
  3 = 120-150 words, slightly over
  4 = 80-120 words, tight
  5 = 60-110 words, every word earns its place, nothing wasted

You will receive the ORIGINAL PROMPT and the REPLY. Judge instruction_following against the prompt's rules.
Respond with ONLY valid JSON, no explanation, no markdown, no extra text:
{"task_completion":X,"output_format":X,"factual_accuracy":X,"instruction_following":X,"conciseness":X}"""

def auto_score(reply_text: str, prompt_text: str = "") -> dict:
    """
    Calls gpt-4o-mini to score a reply on 5 dimensions strictly.
    Passes the original prompt so instruction_following is judged accurately.
    Returns dict with integer scores, or all 3s on failure.
    """
    user_msg = (
        f"ORIGINAL PROMPT:\n{prompt_text}\n\n"
        f"REPLY TO SCORE:\n{reply_text}\n\n"
        "Score this reply strictly. Most scores should be 2-4. "
        "Only give 5 if truly exceptional. Always find something to penalise."
    )
    try:
        response = CLIENT.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SCORER_SYSTEM},
                {"role": "user",   "content": user_msg}
            ],
            temperature=0,
            max_completion_tokens=80,
        )
        raw = response.choices[0].message.content.strip()
        # Strip markdown fences if model wraps in ```json
        raw = raw.replace("```json", "").replace("```", "").strip()
        scores = json.loads(raw)
        return {dim: max(1, min(5, int(scores.get(dim, 3)))) for dim in SCORE_DIMENSIONS}
    except Exception as e:
        print(f"  [scorer error: {e}]")
        return {dim: 3 for dim in SCORE_DIMENSIONS}

# ─────────────────────────────────────────────
# PROMPT LOADER
# ─────────────────────────────────────────────
def load_prompt(path: Path):
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("SYSTEM:"):
        parts  = text.split("\nUSER:", 1)
        system = parts[0].replace("SYSTEM:", "").strip()
        user   = parts[1].strip() if len(parts) > 1 else ""
        return system, user
    return None, text


def build_messages(system, user):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    return msgs

# ─────────────────────────────────────────────
# API CALL
# ─────────────────────────────────────────────
def call_model(model_id: str, messages: list):
    t0 = time.time()
    response = CLIENT.chat.completions.create(
        model=model_id,
        messages=messages,
        temperature=MODEL_CONFIG.get(model_id, 0),
        max_completion_tokens=MAX_TOKENS,
    )
    latency = round(time.time() - t0, 3)
    return {
        "text":          response.choices[0].message.content,
        "latency_s":     latency,
        "input_tokens":  response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
        "total_tokens":  response.usage.total_tokens,
        "cost_usd":      0.0,
        "model":         model_id,
        "finish_reason": response.choices[0].finish_reason,
    }

# ─────────────────────────────────────────────
# SAVE OUTPUT JSON
# ─────────────────────────────────────────────
def save_output(prompt_num, model_id, result, messages):
    safe_model = model_id.replace("/", "_")
    fname = OUTPUTS_DIR / f"{safe_model}_prompt_{prompt_num:02d}.json"
    payload = {
        "timestamp":   datetime.now(timezone.utc).isoformat(),
        "model":       model_id,
        "prompt_num":  prompt_num,
        "temperature": MODEL_CONFIG.get(model_id, 0),
        "messages":    messages,
        "result":      result,
    }
    fname.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return fname

# ─────────────────────────────────────────────
# CSV
# ─────────────────────────────────────────────
def init_scores_csv():
    if SCORES_FILE.exists():
        return
    headers = (
        ["prompt_num", "prompt_file", "model",
         "latency_s", "input_tokens", "output_tokens",
         "total_tokens", "cost_usd"]
        + SCORE_DIMENSIONS
        + ["total_score"]
    )
    with SCORES_FILE.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(headers)


def append_scores_row(prompt_num, prompt_file, result, scores: dict):
    total = sum(scores[d] for d in SCORE_DIMENSIONS)
    with SCORES_FILE.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            prompt_num,
            prompt_file,
            result["model"],
            result["latency_s"],
            result["input_tokens"],
            result["output_tokens"],
            result["total_tokens"],
            result["cost_usd"],
            scores["task_completion"],
            scores["output_format"],
            scores["factual_accuracy"],
            scores["instruction_following"],
            scores["conciseness"],
            total,
        ])

# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
def run_all(only_prompt=None, only_model=None):
    prompt_files = sorted(PROMPTS_DIR.glob("prompt_*.txt"))
    if not prompt_files:
        print("ERROR: No prompt files found in prompts/")
        return

    models  = [m for m in MODELS  if only_model  is None or m["id"] == only_model]
    prompts = [p for p in prompt_files
               if only_prompt is None or int(p.stem.split("_")[1]) == only_prompt]

    total      = len(prompts) * len(models)
    done       = 0
    errors     = []
    score_log  = []

    init_scores_csv()

    print("\n" + "=" * 60)
    print("  Prompt Engineering Lab — Customer Support Reply Task")
    print(f"  {len(prompts)} prompts × {len(models)} models = {total} calls")
    print(f"  max_tokens={MAX_TOKENS}  |  auto-scoring: gpt-4o-mini")
    print("  temperature (by model):")
    for m in MODELS:
        print(f"    {m['id']} -> {MODEL_CONFIG.get(m['id'], 0)}")
    print("=" * 60 + "\n")

    for prompt_path in prompts:
        prompt_num = int(prompt_path.stem.split("_")[1])
        system, user = load_prompt(prompt_path)
        messages     = build_messages(system, user)

        for model in models:
            done += 1
            model_id = model["id"]

            print(f"[{done:02d}/{total}] {prompt_path.name} × {model_id} ...", end=" ", flush=True)

            try:
                # Step 1 — generate reply
                result = call_model(model_id, messages)
                save_output(prompt_num, model_id, result, messages)

                # Step 2 — auto-score the reply (pass original prompt for context)
                scores = auto_score(result["text"], prompt_text=user)
                total_score = sum(scores[d] for d in SCORE_DIMENSIONS)
                score_log.append((prompt_num, model_id, scores, total_score))

                # Step 3 — log to CSV
                append_scores_row(prompt_num, prompt_path.name, result, scores)

                print(f"OK  {result['latency_s']}s  {result['total_tokens']} tok  "
                      f"| scores: TC={scores['task_completion']} OF={scores['output_format']} "
                      f"FA={scores['factual_accuracy']} IF={scores['instruction_following']} "
                      f"CO={scores['conciseness']}  TOT={total_score}/25")

            except Exception as e:
                errors.append((prompt_path.name, model_id, str(e)))
                print(f"ERROR: {e}")

    # ── Summary ──────────────────────────────
    print("\n" + "=" * 60)
    print(f"  Done. {done - len(errors)}/{total} successful")
    print(f"  Total data points scored: {len(score_log) * 5} / 150")

    if score_log:
        print("\n  --- SCORE SUMMARY ---")
        print(f"  {'Prompt':<8} {'Model':<15} {'TC':>3} {'OF':>3} {'FA':>3} {'IF':>3} {'CO':>3} {'TOT':>4}")
        print(f"  {'-'*55}")
        for p, m, s, t in score_log:
            print(f"  P{p:02d}     {m:<15} "
                  f"{s['task_completion']:>3} {s['output_format']:>3} "
                  f"{s['factual_accuracy']:>3} {s['instruction_following']:>3} "
                  f"{s['conciseness']:>3} {t:>4}")

        # Model averages
        print("\n  --- MODEL AVERAGES ---")
        for m in [x["id"] for x in MODELS]:
            vals = [t for _, mid, _, t in score_log if mid == m]
            if vals:
                print(f"  {m:<15}: avg {sum(vals)/len(vals):.2f}/25")

        # Technique averages
        print("\n  --- TECHNIQUE AVERAGES ---")
        for p in range(1, 11):
            vals = [t for pid, _, _, t in score_log if pid == p]
            if vals:
                print(f"  P{p:02d}: avg {sum(vals)/len(vals):.2f}/25")

    if errors:
        print(f"\n  Errors ({len(errors)}):")
        for pf, m, e in errors:
            print(f"    {pf} × {m}: {e}")

    print(f"\n  Outputs : {OUTPUTS_DIR}/")
    print(f"  Scores  : {SCORES_FILE}  ({len(score_log) * 5} data points)")
    print("=" * 60 + "\n")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run prompt engineering experiment")
    parser.add_argument("--prompt", type=int, help="Run only prompt number (1-10)")
    parser.add_argument("--model",  type=str, help="Run only this model id")
    parser.add_argument("--no-autoscore", action="store_true",
                        help="Skip auto-scoring, leave score columns blank")
    args = parser.parse_args()

    if args.no_autoscore:
        # Patch auto_score to return blanks
        def auto_score(text):
            return {dim: "" for dim in SCORE_DIMENSIONS}

    run_all(args.prompt, args.model)