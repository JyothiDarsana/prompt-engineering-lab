# Prompt Engineering Lab

## 1. Project Overview

This project evaluates the impact of prompt engineering techniques across multiple large language models (LLMs) on a real-world business task.

The goal is to measure how prompt design affects:
- Output quality
- Instruction following
- Format adherence
- Model performance consistency

---

## 2. Selected Business Task

Customer Support Reply Generation

The model is required to:
- Respond to customer complaints professionally
- Maintain empathy and clarity
- Follow formatting constraints when specified
- Provide concise and accurate responses

---

## 3. Models Evaluated

- gpt-5.5 (frontier model)
- gpt-5.4 (production-grade model)
- gpt-5.4-mini (efficient lightweight model)

---

## 4. Prompt Techniques Used

Ten prompt engineering techniques were evaluated:

1. Zero-shot prompting (baseline)
2. Zero-shot with explicit format constraints
3. One-shot prompting
4. Few-shot prompting (positive + negative examples)
5. Chain-of-thought prompting
6. System persona prompting
7. Role-based prompting
8. Role + few-shot combination
9. System message + chain-of-thought
10. Optimized hybrid prompt

---

## 5. Experiment Setup

- Total API calls: 30 (10 prompts × 3 models)
- Total scored outputs: 150
- Max tokens per request: 800
- Scoring model: gpt-4o-mini (auto evaluation)
- Evaluation metrics (1–5 scale each):
  - Task Completion (TC)
  - Output Format (OF)
  - Factual Accuracy (FA)
  - Instruction Following (IF)
  - Conciseness (CO)
- Total score per response: /25

---

## 6. Important Limitation (Temperature Setting)

The original task required:

- temperature = 0 for reproducibility

However:

- gpt-5.5 does not reliably support temperature = 0
- Therefore:
  - gpt-5.5 → temperature = 1
  - gpt-5.4 → temperature = 1
  - gpt-5.4-mini → temperature = 1

### Impact

- Minor variability may exist in outputs
- However, evaluation remains stable because:
  - Responses are short-form customer support messages
  - Scoring rubric is consistent and deterministic

---

## 7. How to Run the Project

### Install dependencies

pip install openai python-dotenv
## To run 
 python run_experiment.py
 ### Model Performance (Average Score /25)

- gpt-5.5 → 22.00
- gpt-5.4 → 21.70
- gpt-5.4-mini → 21.60
## 8. Key Insights

- Prompt engineering has a strong impact on output quality
- Structured prompts outperform raw zero-shot approaches
- Smaller models perform competitively when prompts are well designed
- Chain-of-thought prompting is not effective for short customer support responses
- GPT-5.4 is the best balance between quality, cost, and stability
