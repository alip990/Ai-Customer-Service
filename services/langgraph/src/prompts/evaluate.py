import json
import os

# Load prompts from JSON file
_prompts_path = os.path.join(os.path.dirname(__file__), 'prompts_fa.json')
with open(_prompts_path, 'r', encoding='utf-8') as f:
    _prompts = json.load(f)

EVALUATE_SYSTEM_PROMPT = _prompts['evaluate']['system_prompt']


def build_evaluate_user_prompt(
    original_question: str,
    reformulated_query: str,
    answer: str,
    doc_excerpts: str,
) -> str:
    return _prompts['evaluate']['user_prompt_template'].format(
        original_question=original_question,
        reformulated_query=reformulated_query,
        answer=answer,
        doc_excerpts=doc_excerpts
    )
