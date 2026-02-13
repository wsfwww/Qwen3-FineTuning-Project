import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import StoppingCriteria, StoppingCriteriaList
from peft import PeftModel, PeftConfig

# --- 配置 ---
base_model_id = "Qwen/Qwen3-8B" # 你的底座模型
lora_path = "./output/guwen_qwen"        # 刚才训练保存的 output_dir
device = "cuda"

print("1. 正在加载原始底座模型...")
tokenizer = AutoTokenizer.from_pretrained(
    base_model_id, 
    trust_remote_code=True, 
    local_files_only=True
)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    device_map="auto",
    torch_dtype=torch.bfloat16, # 4090 推荐 bf16
    trust_remote_code=True,
    local_files_only=True
)

# 定义一个推理函数
def chat(model, tokenizer, query):
    # Qwen 标准 Chat 模板
    messages = [
        {"role": "user", "content": query}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    stop_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    
    generated_ids = model.generate(
        input_ids=model_inputs.input_ids,
        attention_mask=model_inputs.attention_mask,
        max_new_tokens=512,
        temperature=0.7,  # 稍微高一点，让它发挥
        do_sample=True,
        # 把默认的 EOS 和 Chat 的 EOS 都加上
        eos_token_id=[tokenizer.eos_token_id, stop_token_id],
        # 💡 可选：防止复读的参数
        repetition_penalty=1.1  # 稍微惩罚一下重复内容
    )
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response

# --- 测试 1: SFT 之前 ---
test_queries = [
    "你好，请问你是谁？",
    "100 加 100 等于多少？",
    "你能帮我写个代码吗？"
]

print("\n" + "="*20 + " SFT 之前 (原始模型) " + "="*20)
for q in test_queries:
    resp = chat(base_model, tokenizer, q)
    print(f"User: {q}")
    print(f"Qwen: {resp}\n")

# --- 加载 LoRA ---
print("\n🔄 正在挂载 LoRA 微调权重...")
# 这里的操作是：在 base_model 上面“套”一层 LoRA
model_with_lora = PeftModel.from_pretrained(base_model, lora_path)
print("检查 LoRA 权重是否加载...")
# 打印第一层 LoRA 的权重均值，如果不为 0 说明加载进去了
print(model_with_lora.base_model.model.model.layers[0].self_attn.q_proj.lora_A.default.weight.mean())

# --- 测试 2: SFT 之后 ---
print("\n" + "="*20 + " SFT 之后 (古风小生) " + "="*20)
for q in test_queries:
    # 注意：这里我们用的是 model_with_lora
    resp = chat(model_with_lora, tokenizer, q)
    print(f"User: {q}")
    print(f"Gufeng Qwen: {resp}\n")