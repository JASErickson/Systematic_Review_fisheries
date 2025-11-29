import pandas as pd
import time
import json
from openai import OpenAI
from tqdm import tqdm
import os
import re
import sys

# ========== File paths ==========
ROOT = '~/Fisheries_SR'
csv_path = os.path.expanduser(os.path.join(ROOT,'savedrecs-7.csv'))
output_path = os.path.expanduser(os.path.join(ROOT,'predictions.csv.gz'))
error_log_path = os.path.expanduser(os.path.join(ROOT,'CP_LLM_errors.txt'))
api_path = os.path.expanduser(os.path.join(ROOT,'OpenAI_API_Key.txt'))
questions_path = os.path.expanduser(os.path.join(ROOT,'CP_LLM_questions.txt'))
role_path = os.path.expanduser(os.path.join(ROOT,'CP_LLM_role.txt'))

# ========== Settings ==========
MODEL = "gpt-4o-mini"
cols = ["ID","Title","Authors","Journal","Year","Abstract","Policies and Governance",
        "Distributional Outcomes","Economics or Policy","Keep",
        "Sector","rationale","prompt_tokens","completion_tokens",
        "total_tokens","cost","error"]
startrow = 7349

# ========== Load API key and initialize client ==========

with open(api_path, 'r') as f:
    key = f.read().strip()

client = OpenAI(api_key=key)

# ========== Load input data ==========
df = pd.read_csv(csv_path, usecols=['UT (Unique WOS ID)','Article Title','Authors','Source Title','Publication Year','Abstract'],encoding='latin1',skiprows =lambda x: x > 0 and x < startrow)
reset_previous_results = True  # Ignore previously processed rows
processed_detail_set = set()
if not reset_previous_results and os.path.exists(output_path):
    processed_detail_set = set(pd.read_csv(output_path)['ID'].dropna().astype(str))

# ========== Prompt setup ==========
with open(role_path, 'r', encoding='latin1') as f:
    system_role = f.read().strip()
with open(questions_path, 'r', encoding='latin1') as f:
    questions_prompt = f.read().strip()

# ========== Containers ==========
results, errors = [], []
seen_detail_texts = set()
all_keys = set()
output_header_written = os.path.exists(output_path) and not reset_previous_results
error_header_written = os.path.exists(error_log_path) and not reset_previous_results
total_prompt_tokens = 0
total_completion_tokens = 0

# ========== Main loop ==========
for i, row in tqdm(df.iterrows(), total=len(df), desc="Processing rows"):
    detail_text = f"ID: {row['UT (Unique WOS ID)']}\nTitle: {row['Article Title']}\nAuthors: {row['Authors']}\nJournal: {row['Source Title']}\nYear: {row['Publication Year']}\nAbstract: {row['Abstract']}"
    if not isinstance(detail_text, str) or not detail_text.strip():
        continue
    if detail_text in seen_detail_texts or detail_text in processed_detail_set:
        continue
    seen_detail_texts.add(detail_text)

    user_prompt = f"{detail_text}\n\n{questions_prompt}"

    parsed = None
    content = ''
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_role},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0
            )
            # Clean Up Output
            content = response.choices[0].message.content.strip()
            content = re.sub(r"^```[a-zA-Z]*\n", "", content)  # remove ```json\n or similar
            content = re.sub(r"\n```$", "", content)

            parsed = json.loads(content)
            usage = response.usage
            total_prompt_tokens += usage.prompt_tokens
            total_completion_tokens += usage.completion_tokens

            # --- Print running totals using tqdm.write so bar isn’t broken ---
            total_tokens = total_prompt_tokens + total_completion_tokens
            cost_input = total_prompt_tokens / 1000000 * 0.15   # gpt-4o-mini input
            cost_output = total_completion_tokens / 1000000 * 0.6
            cost_total = cost_input + cost_output
            tqdm.write(
                f"[Row {i}] Prompt: {usage.prompt_tokens}, "
                f"Completion: {usage.completion_tokens}, "
                f"Running total tokens: {total_tokens}, "
                f"Running cost: ${cost_total:.4f}"
            )

            if isinstance(parsed, dict):
                parsed["prompt_tokens"] = usage.prompt_tokens
                parsed["completion_tokens"] = usage.completion_tokens
                parsed["total_tokens"] = usage.total_tokens
                parsed["cost"] = cost_total
                results.append(parsed)
            else:
                errors.append({
                    "index": i,
                    "attempt": attempt + 1,
                    "error": "Parsed output is not a dict",
                    "raw_response": content,
                    "detail": detail_text
                })
                parsed = None
            break
        except Exception as e:
            errors.append({
                "index": i,
                "attempt": attempt + 1,
                "error": str(e),
                "raw_response": content if content else 'N/A',
                "detail": detail_text
            })
            time.sleep(2 ** attempt)

    if parsed is None:
        results.append({"ID": row['UT (Unique WOS ID)'], "error": "No valid parse"})
        print(f"No parsed value: check API $ balance.")

        # --- Write to file every 10 rows ---
    if len(results) >= 10:
        for r in results:
            all_keys.update(r.keys())
        preferred_order = cols
        sorted_keys = [c for c in preferred_order if c in all_keys] + \
                      [c for c in all_keys if c not in preferred_order]
        for r in results:
            for key in sorted_keys:
                if key not in r or r[key] is None:
                    r[key] = 'N/A'
        to_save = pd.DataFrame(results)[sorted_keys]
        to_save.to_csv(output_path, mode='a', header=not output_header_written, index=False)
        output_header_written = True
        results.clear()

# ========== Final write ==========
if results:
    for r in results:
        all_keys.update(r.keys())
    preferred_order = cols
    sorted_keys = [c for c in preferred_order if c in all_keys] + [c for c in all_keys if c not in preferred_order]
    for r in results:
        for key in sorted_keys:
            if key not in r or r[key] is None:
                r[key] = 'N/A'
    to_save = pd.DataFrame(results)[sorted_keys]
    to_save.to_csv(output_path, mode='a', header=not output_header_written, index=False, compression="gzip")

if errors:
    pd.DataFrame(errors).to_csv(error_log_path, mode='a', header=not error_header_written, index=False)

print("Processing complete.")
print(f"Total prompt tokens: {total_prompt_tokens}")
print(f"Total completion tokens: {total_completion_tokens}")
print(f"Total tokens used: {total_prompt_tokens + total_completion_tokens}")

# Cost estimate for gpt-4o-mini input (input $0.15 / 1M, output $0.6 / 1M)
cost_input = total_prompt_tokens / 1000000 * 0.15
cost_output = total_completion_tokens / 1000000 * 0.6
print(f"Approximate cost: ${cost_input + cost_output:.4f}")