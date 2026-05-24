import re

with open('extracted_results.md') as f:
    content = f.read()

# Load the generated tables
with open('generated_tables.txt') as f:
    tables_text = f.read()

models_tables = tables_text.split('==================== ')
tables = {}
for m in models_tables:
    if not m.strip(): continue
    lines = m.split('\n')
    m_name = lines[0].replace(' ====================', '').strip()
    table_content = '\n'.join(lines[1:]).strip()
    tables[m_name] = table_content

# Split the original content by model headings
model_blocks = re.split(r'(## =+[\r\n]+## (?:LLaMA-2-7B|Mistral-7B-v0\.1|Qwen-2\.5-7B|Yi-1\.5-9B)[\r\n]+## =+)', content)

# The first element is the file header (e.g. # Extracted Pruning Results and Plots...)
header = model_blocks[0].strip()

new_blocks = [header]

for i in range(1, len(model_blocks), 2):
    heading = model_blocks[i]
    block = model_blocks[i+1]
    
    # Identify the model name from the heading
    m_name_match = re.search(r'(LLaMA-2-7B|Mistral-7B-v0\.1|Qwen-2\.5-7B|Yi-1\.5-9B)', heading)
    m_name = m_name_match.group(1)
    
    # Extract the original sections
    s1_match = re.search(r'(### 1\. Layer Drop.*?\n)(?=### 2\.|$)', block, re.DOTALL)
    s2_match = re.search(r'(### 2\. LPRS Predictive.*?\n)(?=### 3\.|$)', block, re.DOTALL)
    s3_match = re.search(r'(### 3\. Experiment D.*?\n)(?=### 4\.|$)', block, re.DOTALL)
    s5_match = re.search(r'(### 5\. Generated Plots.*?\n)(?=\n---|\Z)', block, re.DOTALL)
    
    s1 = s1_match.group(1).strip()
    s2 = s2_match.group(1).strip()
    s3 = s3_match.group(1).strip()
    s5 = s5_match.group(1).strip()
    
    # Retrieve the new table for Section 4
    new_table = tables[m_name]
    
    # Construct the new block for this model
    new_model_block = f"""
{heading.strip()}

{s1}

{s2}

{s3}

### 4. Full Pruning Sweep Summary Table

{new_table}

{s5}
"""
    new_blocks.append(new_model_block.strip())

# Combine everything back with double-dashed separators
final_content = "\n\n---\n\n".join(new_blocks) + "\n\n---\n"

with open('extracted_results.md', 'w') as f:
    f.write(final_content)

print("Assembly complete! Rebuilt extracted_results.md successfully.")
