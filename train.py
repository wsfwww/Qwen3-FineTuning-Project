import os
import torch
import sys

# --- 0. 环境配置 (针对国内网络和 4090 优化) ---
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 国内镜像
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"       # 稳定下载

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

# --- 1. 参数配置 ---
model_id = "Qwen/Qwen3-8B" 
# data_path = "./data/debug_data.jsonl"
# output_dir = "./output/qwen3-8b-sft"
data_path = "./data/guwen_data.jsonl"
output_dir = "./output/guwen_qwen"

print(f"🚀 [Start] 准备微调模型: {model_id}")

# --- 2. 量化配置 (QLoRA) ---
# 4090 显存 24G，跑 8B 模型绰绰有余
# 甚至可以尝试 load_in_8bit=True 或者不量化(bf16)
# 但为了甚至能跑 Batch Size = 16，我们还是用 4bit
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True, # 进一步节省显存
)

# --- 3. 加载模型与 Tokenizer ---
print("🔄 Loading Tokenizer & Model...")
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.pad_token_id = tokenizer.eos_token_id
tokenizer.padding_side = "right" # SFT 需要右侧补齐
print(f">>> 🔍 [DEBUG] Tokenizer Check: PAD={tokenizer.pad_token_id}, EOS={tokenizer.eos_token_id}")

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    # attn_implementation="flash_attention_2" # 4090 必须开这个！速度快一倍
)

# --- 4. LoRA 配置 ---
print("🔧 Configuring LoRA...")
peft_config = LoraConfig(
    r=64,               # 8B 模型参数量大，秩(rank)可以适当给大一点，比如 32 或 64
    lora_alpha=128,      # 通常设为 2倍
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    # Qwen 系列通用的 Linear 层名称，Qwen3 架构通常沿用
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "embed_tokens", "lm_head"]
)

# --- 5. 数据处理 ---
print("📂 Processing Data...")
dataset = load_dataset("json", data_files=data_path, split="train")

# 格式化函数：把 Alpaca 格式转为 Qwen ChatML 格式
# --- 修改 train.py 中的 formatting_prompts_func ---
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

# --- 6. 训练参数 (针对 RTX 4090 调优) ---
print("⚙️ Setting Arguments...")
training_args = TrainingArguments(
    output_dir=output_dir,
    # 4090 跑 8B + 4bit，单卡 Batch Size 开 8-16 应该没问题
    per_device_train_batch_size=8,  
    gradient_accumulation_steps=2,  # 等效 Batch Size = 16
    learning_rate=3e-4,             # 8B 模型稍微稳健一点，用 1e-4
    num_train_epochs=10,
    logging_steps=1,
    save_strategy="steps",
    save_steps=20,
    save_total_limit=2,
    fp16=False,
    bf16=True,                      # 4090 核心优势
    optim="paged_adamw_32bit",
    report_to="none",               # 关闭 wandb，只看打印
    group_by_length=True,           # 把长度相似的句子拼在一个 batch，训练更快
    # max_steps=100                 # 调试时解开这行，只跑100步验证
)

# --- 7. Data Collator ---
collator = DataCollatorForCompletionOnlyLM(
    instruction_template="<|im_start|>user\n", 
    response_template="<|im_start|>assistant\n", 
    tokenizer=tokenizer, 
    mlm=False
)

# --- 8. Trainer ---
print("🚀 Initializing Trainer...")
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    tokenizer=tokenizer,
    args=training_args,
    formatting_func=formatting_prompts_func
    data_collator=collator
)

# --- 9. 开始 ---
print("🔥 Start Training...")
trainer.train()

print(f"✅ 保存模型至: {output_dir}")
trainer.save_model(output_dir)