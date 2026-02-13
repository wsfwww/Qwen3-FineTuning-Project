import json
import os

# 1. 构造符合 SFT 格式的假数据
# Qwen SFT 通常需要 "instruction" (用户指令) 和 "output" (助手回答)
dummy_data = [
    {
        "instruction": "请把这句话翻译成英文：你好，世界。",
        "input": "",  #有些数据集有 input 字段，留空即可
        "output": "Hello, world."
    },
    {
        "instruction": "写一个 Python 函数计算两个数的和。",
        "input": "",
        "output": "def add(a, b):\n    return a + b"
    },
    {
        "instruction": "解释什么是强化学习。",
        "input": "",
        "output": "强化学习是一种机器学习方法，通过智能体与环境交互来学习策略。"
    },
    {
        "instruction": "中国的首都是哪里？",
        "input": "",
        "output": "中国的首都是北京。"
    },
    {
        "instruction": "Who is the president of the US in 2020?",
        "input": "",
        "output": "Donald Trump was the president."
    }
]

# 2. 写入 jsonl 文件
file_path = "debug_data.jsonl"
with open(file_path, "w", encoding="utf-8") as f:
    for line in dummy_data:
        # ensure_ascii=False 保证中文正常显示
        f.write(json.dumps(line, ensure_ascii=False) + "\n")

print(f"✅ 成功生成调试数据: {file_path}")
print(f"数据样例: {dummy_data[0]}")