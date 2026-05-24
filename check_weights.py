import sys
try:
    import torch
    from transformers import AutoModelForCausalLM
    
    m_wiki = AutoModelForCausalLM.from_pretrained('pruned_wiki', device_map='cpu')
    m_gsm = AutoModelForCausalLM.from_pretrained('pruned_gsm8k', device_map='cpu')

    diff_count = 0
    for (n1, p1), (n2, p2) in zip(m_wiki.named_parameters(), m_gsm.named_parameters()):
        if not torch.equal(p1, p2):
            diff_count += 1

    if diff_count == 0:
        print("MODELS ON DISK ARE EXACTLY IDENTICAL!")
    else:
        print(f"MODELS ON DISK DIFFER IN {diff_count} TENSORS.")
except Exception as e:
    print(f"Error: {e}")
