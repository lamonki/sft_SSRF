# 1.导入必要的库
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
import os
from datasets import load_dataset, Dataset
from transformers import BitsAndBytesConfig
from peft import get_peft_model, LoraConfig, TaskType, PeftModel
from transformers import TrainingArguments, Trainer, TrainerCallback
import torch
import time
from datetime import datetime

# 2.设置模型和数据路径
model_name = "./Qwen3-1.7B"  # 使用本地Qwen3模型
data_file = "../data/qa_result.jsonl"  # 使用qa_result数据集

print("————————开始加载模型和数据————————")

# 检查模型路径是否存在
if not os.path.exists(model_name):
    raise FileNotFoundError(f"模型路径不存在: {model_name}")

# 检查数据文件是否存在
if not os.path.exists(data_file):
    raise FileNotFoundError(f"数据文件不存在: {data_file}")

# 加载tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("————————Tokenizer加载成功————————")

# 3.数据预处理 - 将qa格式转换为训练格式
def process_qa_data(data_file):
    """将问答格式的数据转换为训练格式"""
    processed_data = []
    
    with open(data_file, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line.strip())
            # 构建prompt和completion格式
            prompt = f"问题：{item['question']}\n答案："
            completion = item['answer']
            
            processed_data.append({
                "prompt": prompt,
                "completion": completion
            })
    
    return processed_data

# 处理数据
processed_samples = process_qa_data(data_file)
print(f"处理完成，共有 {len(processed_samples)} 条数据")

# 创建Dataset对象
dataset = Dataset.from_list(processed_samples)
# 4.划分数据集为训练集和测试集
print("数据的数量为：", len(dataset))

train_test_split = dataset.train_test_split(test_size=0.1, seed=42)  # 9:1划分，设置随机种子
train_dataset = train_test_split["train"]
eval_dataset = train_test_split["test"]

print(f"训练集数量: {len(train_dataset)}")
print(f"验证集数量: {len(eval_dataset)}")
print("——————完成训练数据的准备工作————————")

# 5.编写tokenizer处理工具
def tokenizer_function(examples):
    """处理批量数据的tokenizer函数"""
    # 构建完整的输入文本
    texts = []
    for prompt, completion in zip(examples["prompt"], examples["completion"]):
        # 使用Qwen格式的对话模板
        text = f"<|im_start|>user\n{prompt.replace('问题：', '').replace('答案：', '')}<|im_end|>\n<|im_start|>assistant\n{completion}<|im_end|>"
        texts.append(text)
    
    # tokenize
    model_inputs = tokenizer(
        texts, 
        truncation=True, 
        max_length=1024,  # 增加最大长度以适应更长的对话
        padding="max_length",
        return_tensors=None
    )
    
    # 设置labels
    model_inputs["labels"] = model_inputs["input_ids"].copy()
    
    return model_inputs


# 应用tokenizer处理
print("开始tokenizing...")
tokenized_train_dataset = train_dataset.map(
    tokenizer_function, 
    batched=True, 
    remove_columns=train_dataset.column_names
)
tokenized_eval_dataset = eval_dataset.map(
    tokenizer_function, 
    batched=True, 
    remove_columns=eval_dataset.column_names
)

print("——————完成tokenizing——————")

# 6.量化设置
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)

# 加载模型
print("开始加载模型...")
model = AutoModelForCausalLM.from_pretrained(
    model_name, 
    quantization_config=quantization_config, 
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.float16
)
print("————————完成量化模型的加载————————")

# 7.Lora微调设置 - 针对Qwen3模型优化
lora_config = LoraConfig(
    r=16,  # 增加rank以提高性能
    lora_alpha=32,  # 调整alpha值
    lora_dropout=0.1,
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]  # Qwen3的attention和MLP层
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
print("————————LoRA微调设置完成————————")

# 8.设置训练参数
training_args = TrainingArguments(
    output_dir="./qwen3_finetuned_models",
    num_train_epochs=3,  # 减少epoch数，避免过拟合
    per_device_train_batch_size=1,  # 减小batch size以适应显存
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=16,  # 增加梯度累积步数
    warmup_steps=100,
    learning_rate=2e-4,  # 适合LoRA的学习率
    fp16=True,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    logging_dir="./logs",
    run_name="qwen3-qa-finetune",
    report_to=None,  # 禁用wandb等日志记录
    dataloader_pin_memory=False,
    remove_unused_columns=False
)

print("————————训练超参数设置完毕——————————")

# 9.定义训练器，并进行训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train_dataset,
    eval_dataset=tokenized_eval_dataset,
    tokenizer=tokenizer
)

print("————————开始训练————————")
try:
    trainer.train()
    print("————————训练完成————————")
except Exception as e:
    print(f"训练过程中出现错误: {e}")
    # 清理GPU内存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    raise

# 10.保存模型
# 保存LoRA适配器
lora_save_path = "./qwen3_lora_adapter"
model.save_pretrained(lora_save_path)
tokenizer.save_pretrained(lora_save_path)
print("————————LoRA适配器保存完成————————")

# 保存合并后的完整模型
print("开始合并并保存完整模型...")
try:
    final_save_path = "./qwen3_final_model"
    
    # 重新加载基础模型（不量化）
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # 加载LoRA适配器并合并
    peft_model = PeftModel.from_pretrained(base_model, lora_save_path)
    merged_model = peft_model.merge_and_unload()
    
    # 保存合并后的模型
    merged_model.save_pretrained(final_save_path)
    tokenizer.save_pretrained(final_save_path)
    print("————————完整模型保存完成————————")
    
    # 清理内存
    del base_model, peft_model, merged_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
except Exception as e:
    print(f"保存完整模型时出现错误: {e}")
    print("LoRA适配器已保存，可以稍后手动合并模型")

print("————————所有任务完成————————")