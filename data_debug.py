import os
import torch
import sys

# --- 0. 环境配置 (针对国内网络和 4090 优化) ---
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 国内镜像
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"       # 稳定下载

import torch
from transformers import AutoTokenizer
from datasets import load_dataset

# --- 1. 配置 ---
model_id = "Qwen/Qwen3-8B"  # 或者你的本地路径
data_path = "./data/guwen_data.jsonl"     # 你的数据文件

print(f"🔄 正在加载 Tokenizer: {model_id}")
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.pad_token_id = tokenizer.eos_token_id
tokenizer.padding_side = "right" # SFT 需要右侧补齐

# --- 2. 定义格式化函数 (请确保这里和你 train.py 里的一模一样！) ---
def formatting_prompts_func(example):
    output_texts = []
    for i in range(len(example['instruction'])):
        # 1. 构造标准消息列表
        messages = [
            {"role": "user", "content": example['instruction'][i]},
            {"role": "assistant", "content": example['output'][i]}
        ]
        
        if 'input' in example and example['input'][i]:
            messages[0]["content"] += "\n" + example['input'][i]
            
        # 2. 核心：使用 Tokenizer 自动生成带 EOS 的完整格式
        # 这一步会自动把 <|im_start|>...<|im_end|> 全部加好
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False 
        )
        text = text.strip()
        output_texts.append(text)
    return output_texts

# --- 3. 加载并处理数据 ---
print("📂 加载数据中...")
dataset = load_dataset("json", data_files=data_path, split="train")

# 取前 3 条来看看
raw_examples = dataset.select(range(3))
processed_texts = formatting_prompts_func(raw_examples[:3])

print("\n" + "="*20 + " 数据解剖开始 " + "="*20)

for i, text in enumerate(processed_texts):
    print(f"\n🔍 [样本 {i+1}] 文本内容:")
    print("-" * 20)
    print(text)  # 打印人类可读的文本
    print("-" * 20)
    
    # 把它转成 ID，看看真正的数字是什么
    enc = tokenizer(text, return_tensors="pt", padding=False, add_special_tokens=False)
    input_ids = enc.input_ids[0].tolist()
    
    # 获取 Qwen 的特殊 Token ID
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_id = tokenizer.eos_token_id
    
    print(f"🔢 [Token IDs] 长度: {len(input_ids)}")
    print(f"   开头几个 ID: {input_ids[:5]} ...")
    print(f"   结尾几个 ID: ... {input_ids[-5:]}")
    
    # 核心检查：最后是不是 <|im_end|>
    last_token = input_ids[-1]
    is_eos = (last_token == im_end_id) or (last_token == eos_id)
    
    print(f"🕵️‍♂️ [侦探检查]:")
    print(f"   最后那个数字是: {last_token}")
    print(f"   <|im_end|> 的 ID 是: {im_end_id}")
    
    if is_eos:
        print("✅ 正常！这句话以 EOS 结束，模型知道该闭嘴。")
    else:
        print("❌ 警告！这句话没刹住车！模型会变成复读机！")
        
print("\n" + "="*20 + " 解剖结束 " + "="*20)