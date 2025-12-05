from openai import OpenAI

def dict_to_structured_text(data, level=1):
    """
    将嵌套字典递归转换为结构化文本格式。
    每一层级用 # 符号和制表符控制缩进。
    """
    lines = []
    prefix = "\t" * (level - 1) + "#" * level

    for key, value in data.items():
        if isinstance(value, dict):
            # 递归处理子字典
            lines.append(f"{prefix}<{key}>:")
            lines.append(dict_to_structured_text(value, level + 1))
        else:
            lines.append(f"{prefix}<{key}>: {value}")

    return "\n".join(lines)

def advice(data, system_prompt,api_key):
    structured_text = dict_to_structured_text(data)
    client = OpenAI(
    # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx",
    api_key=api_key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

    completion = client.chat.completions.create(

    model="qwen-plus",
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": structured_text},
    ],
    
)
    content = completion.choices[0].message.content
    return content