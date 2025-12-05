import torch
from transformers import BertTokenizer, BertModel
import torch.nn as nn
import os
import json
import numpy as np

# =====================
# 1️⃣ 定义模型结构
# =====================
class BertForRegression(nn.Module):
    def __init__(self, model_name, dropout_rate=0.1):
        super(BertForRegression, self).__init__()
        # 使用 from_pretrained 加载 BERT 骨架和配置
        self.bert = BertModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size

        # 简化后的回归器：768 -> 384 -> 1
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2), # 768 -> 384
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(hidden_size // 2, 1) # 384 -> 1
        )

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output  # [batch, 768]

        logits = self.regressor(pooled_output)

        # 推理时不需要计算loss
        return logits.view(-1) # 直接返回预测 logits (标准化值)


def predict_safety_factor(text, model_dir, pretrained_model_name, max_length=128):
    """
    执行单次推理，并加载标准化参数进行反标准化，还原到原始安全系数尺度。
    
    参数说明：
    - text: 待预测的文本输入。
    - model_dir: 包含训练后权重 (model.pt) 和标准化统计文件 (standardization_stats.json) 的目录。
    - pretrained_model_name: BERT预训练模型的路径。
    """

    # === 1️⃣ 自动检测设备 ===
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    # === 2️⃣ 加载标准化参数 ===
    stats_path = os.path.join(model_dir, "standardization_stats.json")
    mean = 0.0
    std = 1.0 

    with open(stats_path, 'r', encoding='utf-8') as f:
        stats = json.load(f)
        # 确保将 NumPy/JSON 的 float 类型转换为 Python 内置 float
        mean = float(stats.get('mean', 0.0)) 
        std = float(stats.get('std', 1.0))
        if std == 0.0: std = 1.0 # 防止除以零导致的错误
            #print(f"✅ 标签标准化参数加载成功: Mean={mean:.4f}, Std={std:.4f}")



    # === 3️⃣ 加载分词器和模型 ===
    # 推荐使用 pretrained_model_name 加载分词器以确保兼容性
    tokenizer = BertTokenizer.from_pretrained(pretrained_model_name)
    model = BertForRegression(pretrained_model_name)

    # 加载已训练参数（支持CPU/GPU自动映射）
    # 注意：如果您的文件名是 'best_model.pt'，请替换为 'best_model.pt'
    model_path = os.path.join(model_dir, "model.pt")
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)

    # 将模型加载到对应设备并设置为评估模式
    model.to(device)
    model.eval()

    # === 4️⃣ 编码文本并放入相同设备 ===
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=max_length
    )

    # 把输入张量移到GPU/CPU
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # === 5️⃣ 推理 ===
    with torch.no_grad():
        output_standardized = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )
        # 提取标准化分数
        score_standardized = output_standardized.squeeze().item()

    # === 6️⃣ 反标准化并返回结果 ===
    # 反标准化公式：Original_Value = Standardized_Value * Std + Mean
    score_original = (score_standardized * std) + mean
    
    #print(f"原始标准化输出 (Logit): {score_standardized:.4f}")
    
    return round(float(score_original), 3)