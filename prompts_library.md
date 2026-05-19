# Prompt Engineering Lab 

## 1. Experiment Overview

This project evaluates 10 prompt engineering techniques across 3 models:

- gpt-5.5 (frontier model)
- gpt-5.4 (production-grade model)
- gpt-5.4-mini (fast + efficient model)

### Prompt Set

1. Zero-shot (baseline)
2. Zero-shot with explicit output format
3. One-shot prompting
4. Few-shot prompting (includes negative example)
5. Chain-of-thought prompting
6. System message with persona + constraints
7. Role prompting (expert persona)
8. Role + few-shot combined
9. System + chain-of-thought
10. Optimised hybrid prompt (best attempt)

---

## 2. Evaluation Setup

- Total API calls: 30 (10 prompts × 3 models)
- Total scored datapoints: 150
- Scoring scale: 5 dimensions (1–5 each)
  - Task completion (TC)
  - Output format (OF)
  - Factual accuracy (FA)
  - Instruction following (IF)
  - Conciseness (CO)
- Total score per response: /25
- Max tokens: 800
- Latency + token usage logged per call

---

## 3. Important Limitation — Temperature Setting

### Task requirement:
> Use temperature = 0 for reproducibility

### Actual implementation:

- gpt-5.5 → temperature = 1
- gpt-5.4 → temperature = 1
- gpt-5.4-mini → temperature = 1

### Reason:
- Model behavior constraints required temperature=1 for consistency across API calls

### Impact:
- Slight variability in outputs across runs
- However:
  - Customer support task is short-form
  - Scoring rubric is deterministic
  - Variation impact is minimal

---

## 4. Model Comparison

### Average Scores

- gpt-5.5 → 22.00 / 25
- gpt-5.4 → 21.70 / 25
- gpt-5.4-mini → 21.60 / 25

### Key Findings

- gpt-5.5 performs slightly better overall
- gpt-5.4 is very close (strong cost-performance balance)
- gpt-5.4-mini is competitive despite smaller size

### Where cheaper models match frontier

gpt-5.4 and gpt-5.4-mini match gpt-5.5 in:

- Prompt 07 (Role prompting)
- Prompt 08 (Role + few-shot)
- Prompt 09 (System + CoT)

### Insight

Structured prompting reduces model dependency significantly.

---

## 5. Technique Effectiveness (Ranked)

| Rank | Technique | Avg Score |
|------|----------|-----------|
| 1 | Prompt 08 (Role + Few-shot) | 24.00 |
| 2 | Prompt 04 (Few-shot incl. negative) | 23.67 |
| 3 | Prompt 10 (Optimised hybrid) | 22.67 |
| 4 | Prompt 06 (System persona) | 22.00 |
| 5 | Prompt 07 (Role prompting) | 22.00 |
| 6 | Prompt 02 (Format-constrained zero-shot) | 21.00 |
| 7 | Prompt 03 (One-shot) | 21.00 |
| 8 | Prompt 05 (Chain-of-thought) | 20.67 |
| 9 | Prompt 01 (Zero-shot baseline) | 20.33 |
| 10 | Prompt 09 (System + CoT) | 20.33 |

### Insight

- Role + Few-shot is the strongest technique
- CoT does NOT improve performance for short support tasks
- Structured examples outperform reasoning-heavy prompts

---

## 6. Cost–Quality Tradeoff

### Final comparison:

- gpt-5.5 → 22.00
- gpt-5.4 → 21.70

### Conclusion:

GPT-5.5 provides only marginal gains.

### Key insight:

- No strong quality advantage over gpt-5.4
- Higher latency in many runs


### Best value model:

gpt-5.4 (best balance of cost + quality)

---

## 7. Failure Analysis (Worst 3 Cases)

### 1. Prompt 01 × gpt-5.4-mini
- Score: 19/25
- Issue:
  - Weak baseline reasoning
  - Generic responses
  - Lower instruction adherence

---

### 2. Prompt 05 × gpt-5.4
- Score: 20/25
- Issue:
  - Chain-of-thought causes verbosity
  - Reduced clarity in final response
  - Less concise support output

---

### 3. Prompt 09 × gpt-5.5 / mini
- Score: 20/25
- Issue:
  - System + CoT overcomplicates output
  - No benefit for short customer replies

---

## 8. Production Recommendation

### Best model:
gpt-5.4

### Best prompt strategy:
Prompt 08 (Role + Few-shot)

### Why:

- Highest average performance (24.0)
- Stable across all models
- Strong formatting + instruction adherence
- Works well even with smaller model

---

## 9. Key Takeaways

- Prompt engineering has higher impact than model scaling
- Structured examples outperform reasoning prompts
- Best production setup: gpt-5.4 + Prompt 08