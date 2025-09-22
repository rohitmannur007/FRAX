# src/llm_agent.py
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import pipeline

class LLMAgent:
    def __init__(self, model_name='gpt2', device=-1):
        self.generator = pipeline('text-generation', model=model_name, device=device, max_length=512)

    def explain_edge(self, row_dict, model_pred_prob=None):
        prompt = self._build_prompt(row_dict, model_pred_prob)
        out = self.generator(
            prompt,
            num_return_sequences=1,
            do_sample=True,
            top_p=0.95,
            temperature=0.8,
            max_new_tokens=250
        )
        text = out[0]['generated_text']
        explanation = text[len(prompt):].strip()
        return explanation

    def _build_prompt(self, row_dict, prob=None):
        lines = [
            "You are a fraud investigator. Analyze this transaction for fraud risk and suggest 2 follow-ups.\n",
            "Transaction:",
        ]
        for k, v in row_dict.items():
            lines.append(f"- {k}: {v}")
        if prob is not None:
            lines.append(f"- Fraud Probability: {prob:.3f}")
        lines.append("\nAnalysis (bullet points, 2 follow-ups):")
        prompt = "\n".join(lines) + "\n"
        return prompt