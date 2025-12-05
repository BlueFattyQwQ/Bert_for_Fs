import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import BertTokenizer, BertModel, AdamW, get_linear_schedule_with_warmup
import pandas as pd
import numpy as np
import json
import os
import time
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from tqdm import tqdm
import matplotlib.pyplot as plt
import logging
from collections import Counter

# =============================
# 全局配置
# =============================
# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training_v3.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# =============================
# 数据集定义 (新增标签标准化功能)
# =============================
class StandardizedSlopeSafetyDataset(Dataset):
    """
    带标签Z-score标准化的边坡安全系数预测数据集。
    在初始化时计算并应用标准化。
    """
    def __init__(self, json_file, tokenizer, max_length=128):
        logger.info(f"加载数据集: {json_file}")
        with open(json_file, 'r', encoding='utf-8') as f:
            self.raw_data = json.load(f)
        self.tokenizer = tokenizer
        self.max_length = max_length

        # 1. 标签标准化
        self.labels = np.array([item['label'] for item in self.raw_data], dtype=np.float32)
        self.mean = np.mean(self.labels)
        self.std = np.std(self.labels)

        # 避免除以0，如果所有标签都相同
        if self.std == 0:
             self.std = 1.0 # 如果std为0，则不进行缩放

        self.standardized_labels = (self.labels - self.mean) / self.std

        logger.info(f"标签标准化参数: Mean={self.mean:.4f}, Std={self.std:.4f}")
        self.analyze_dataset()

    def analyze_dataset(self):
        token_lengths = [len(self.tokenizer.tokenize(item['text'])) for item in self.raw_data]
        logger.info(f"原始标签统计: min={np.min(self.labels):.2f}, max={np.max(self.labels):.2f}, mean={self.mean:.2f}, std={self.std:.2f}")
        logger.info(f"标准化标签统计: min={np.min(self.standardized_labels):.2f}, max={np.max(self.standardized_labels):.2f}")
        logger.info(f"文本长度统计: min={min(token_lengths)}, max={max(token_lengths)}, mean={np.mean(token_lengths):.1f}")

    def __len__(self):
        return len(self.raw_data)

    def __getitem__(self, idx):
        item = self.raw_data[idx]
        text = item['text']
        standardized_label = self.standardized_labels[idx]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(standardized_label, dtype=torch.float)
        }

    def inverse_transform(self, standardized_value):
        """反标准化函数，用于将预测值还原到原始尺度"""
        return standardized_value * self.std + self.mean

# =============================
# 模型定义 (回归器简化)
# =============================
class SimplifiedBertForRegression(nn.Module):
    """简化版 BERT 回归模型（移除复杂残差，使用标准MLP回归头）"""
    def __init__(self, model_name, dropout_rate=0.1):
        super(SimplifiedBertForRegression, self).__init__()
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

        loss = None
        if labels is not None:
            # 使用 Huber Loss 替代 MSELoss
            loss_fct = nn.SmoothL1Loss() # SmoothL1Loss (Huber Loss) 对异常值不敏感
            loss = loss_fct(logits.view(-1), labels.view(-1))
        return {'loss': loss, 'logits': logits}

# =============================
# 模型训练函数 (保持不变)
# =============================
def train_model(model, train_loader, val_loader, device, hyperparams, dataset_stats):
    optimizer = AdamW(model.parameters(), lr=hyperparams['learning_rate'], weight_decay=hyperparams['weight_decay'])
    total_steps = len(train_loader) * hyperparams['num_epochs']
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.05), total_steps)

    best_val_rmse = float('inf') # 优化目标改为RMSE，因为它是与原始尺度最相关的指标
    patience_counter = 0
    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'mae': [], 'rmse': [], 'r2': []}

    for epoch in range(hyperparams['num_epochs']):
        model.train()
        total_train_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs['loss']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        val_loss, mae, rmse, r2 = evaluate_model(model, val_loader, device, dataset_stats)

        logger.info(f"Epoch {epoch+1}: train_loss={avg_train_loss:.6f}, val_loss={val_loss:.6f}, MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}")
        history['epoch'].append(epoch + 1)
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(val_loss)
        history['mae'].append(mae)
        history['rmse'].append(rmse)
        history['r2'].append(r2)

        # 检查RMSE而不是Loss，因为RMSE是在原始尺度上的误差
        if rmse < best_val_rmse:
            best_val_rmse = rmse
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(hyperparams['output_dir'], 'model.pt'))
            logger.info("验证集RMSE改善，已保存模型。")
        else:
            patience_counter += 1
            if patience_counter >= hyperparams['early_stop_patience']:
                logger.info("早停触发，训练结束。")
                break

    return model, history

# =============================
# 验证函数 (新增反标准化)
# =============================
def evaluate_model(model, dataloader, device, dataset_stats):
    model.eval()
    total_loss = 0
    standardized_preds, standardized_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], labels=batch['labels'])
            loss = outputs['loss']
            total_loss += loss.item()
            standardized_preds.extend(outputs['logits'].cpu().numpy().flatten())
            standardized_labels.extend(batch['labels'].cpu().numpy().flatten())

    avg_loss = total_loss / len(dataloader)

    # 反标准化预测值和标签
    preds_np = np.array(standardized_preds)
    labels_np = np.array(standardized_labels)
    
    # 转换为原始尺度
    preds_original = dataset_stats.inverse_transform(preds_np)
    labels_original = dataset_stats.inverse_transform(labels_np)

    # 在原始尺度上计算指标
    mae = mean_absolute_error(labels_original, preds_original)
    rmse = np.sqrt(mean_squared_error(labels_original, preds_original))
    r2 = r2_score(labels_original, preds_original)
    
    return avg_loss, mae, rmse, r2

# =============================
# 主入口
# =============================
def main():
    # 注意：请确保以下路径是您系统中实际存在的路径
    hyperparams = {
        'model_name': r'D:\Anaconda3\envs\models',  # BERT模型路径
        'data_path': r'D:\学习资料\研究生\科研\边坡稳定性分析\微调\V4\unordered_data.json', # 数据路径
        'output_dir': r'D:\code\Bert\checkpoint_v3_huber_standard', # 新的输出目录
        'max_length': 128,
        'batch_size': 64,
        'num_epochs': 20,
        'learning_rate': 2e-5,
        'weight_decay': 0.01, # 轻微减小Weight Decay
        'early_stop_patience': 7, # 增加早停耐心
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }

    os.makedirs(hyperparams['output_dir'], exist_ok=True)
    tokenizer = BertTokenizer.from_pretrained(hyperparams['model_name'])
    
    # 使用新的标准化数据集类
    dataset = StandardizedSlopeSafetyDataset(hyperparams['data_path'], tokenizer, hyperparams['max_length'])
    
    # 保存标准化参数，将numpy类型转换为内置float
    stats = {
        'mean': float(dataset.mean), 
        'std': float(dataset.std)
    }
    
    with open(os.path.join(hyperparams['output_dir'], 'standardization_stats.json'), 'w', encoding='utf-8') as f:
        json.dump(stats, f)
        
    val_size = int(0.2 * len(dataset))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=hyperparams['batch_size'], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=hyperparams['batch_size'])

    # 使用新的简化模型
    model = SimplifiedBertForRegression(hyperparams['model_name'], dropout_rate=0.1).to(hyperparams['device'])
    logger.info(f"模型已加载到设备: {hyperparams['device']}")

    # 传入数据集统计信息给训练/评估函数
    model, history = train_model(model, train_loader, val_loader, hyperparams['device'], hyperparams, dataset)

    pd.DataFrame(history).to_csv(os.path.join(hyperparams['output_dir'], 'training_history_v3.csv'), index=False)
    logger.info("训练完成并保存。")

if __name__ == "__main__":
    main()