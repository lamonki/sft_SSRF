# ================================
# 微调训练配置参数 - 方便修改
# ================================

# 模型和数据配置
MODEL_NAME = "./Qwen3-1.7B"  # 模型路径
DATA_FILE = "../data/qa_result.jsonl"  # 数据文件路径
MAX_LENGTH = 512  # 进一步降低序列长度，确保显存安全
TRAIN_TEST_SPLIT = 0.1  # 测试集比例
RANDOM_SEED = 42

# LoRA配置 - 速度优化版
LORA_R = 16  # 进一步降低rank，显著提升速度
LORA_ALPHA = 32  # alpha，通常是r的2倍
LORA_DROPOUT = 0.1  # 稍微增加dropout
# 只训练attention层，速度最快
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",  # 只训练attention层
]

# 训练超参数 - 显存安全版
NUM_EPOCHS = 2  # 减少epoch，快速收敛
BATCH_SIZE = 2    # 降低到最小batch size，确保显存安全
GRADIENT_ACCUMULATION_STEPS = 4  # 增加梯度累积
LEARNING_RATE = 1e-4  # 提高学习率，加快收敛
WARMUP_RATIO = 0.05  # 减少warmup
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

# 保存路径
OUTPUT_DIR = "./finetuned_models"
LORA_SAVE_PATH = "lora_adapter"
FINAL_SAVE_PATH = "final_model"

# ================================
# 导入库
# ================================
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, 
    TrainingArguments, Trainer,
    DataCollatorForSeq2Seq,
    TrainerCallback
)
import json
import os
from datasets import Dataset
from transformers import BitsAndBytesConfig
from peft import get_peft_model, LoraConfig, TaskType, PeftModel, prepare_model_for_kbit_training
import torch
import numpy as np
from typing import Dict, List
import time
from datetime import datetime
import matplotlib.pyplot as plt

def main():
    print("=" * 50)
    print("开始微调训练")
    print("=" * 50)
    
    # 检查GPU可用性
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU数量: {torch.cuda.device_count()}")
        print(f"当前GPU: {torch.cuda.current_device()}")
        print(f"GPU名称: {torch.cuda.get_device_name()}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("警告：未检测到GPU，将使用CPU训练（速度会很慢）")
    
    # 检查路径
    if not os.path.exists(MODEL_NAME):
        raise FileNotFoundError(f"模型路径不存在: {MODEL_NAME}")
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"数据文件不存在: {DATA_FILE}")
    
    # 1. 加载tokenizer
    print("加载tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 2. 数据处理 - 关键优化：只对答案部分计算loss
    def process_data_with_mask(data_file):
        """处理数据并创建attention mask，只对答案部分计算loss"""
        processed_data = []
        
        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line.strip())
                question = item['question']
                answer = item['answer']
                
                # 构建对话格式
                user_msg = f"<|im_start|>user\n{question}<|im_end|>"
                assistant_msg = f"<|im_start|>assistant\n{answer}<|im_end|>"
                full_text = user_msg + "\n" + assistant_msg
                
                processed_data.append({
                    "text": full_text,
                    "user_part": user_msg + "\n",
                    "assistant_part": assistant_msg
                })
        
        return processed_data
    
    # 3. 高级tokenizer函数 - 只对答案计算loss
    def advanced_tokenizer_function(examples):
        """高级tokenizer，只对assistant回答部分计算loss"""
        model_inputs = {"input_ids": [], "attention_mask": [], "labels": []}
        
        for text, user_part, assistant_part in zip(
            examples["text"], examples["user_part"], examples["assistant_part"]
        ):
            # tokenize完整文本
            full_tokens = tokenizer(
                text, 
                truncation=True, 
                max_length=MAX_LENGTH,
                padding=False,
                return_tensors=None
            )
            
            # tokenize用户部分（用于确定mask位置）
            user_tokens = tokenizer(
                user_part,
                truncation=True,
                max_length=MAX_LENGTH,
                padding=False,
                return_tensors=None
            )
            
            input_ids = full_tokens["input_ids"]
            attention_mask = full_tokens["attention_mask"]
            
            # 创建labels，只对assistant部分计算loss
            labels = [-100] * len(input_ids)  # -100表示不计算loss
            user_len = len(user_tokens["input_ids"])
            
            # 只对assistant回答部分计算loss
            if user_len < len(input_ids):
                labels[user_len:] = input_ids[user_len:]
            
            model_inputs["input_ids"].append(input_ids)
            model_inputs["attention_mask"].append(attention_mask)
            model_inputs["labels"].append(labels)
        
        return model_inputs
    
    # 处理数据
    print("处理数据...")
    processed_samples = process_data_with_mask(DATA_FILE)
    print(f"数据量: {len(processed_samples)}")
    
    dataset = Dataset.from_list(processed_samples)
    train_test_split = dataset.train_test_split(test_size=TRAIN_TEST_SPLIT, seed=RANDOM_SEED)
    train_dataset = train_test_split["train"]
    eval_dataset = train_test_split["test"]
    
    print(f"训练集: {len(train_dataset)}, 验证集: {len(eval_dataset)}")
    
    # tokenize数据 - 加速版
    print("Tokenizing...")
    tokenized_train = train_dataset.map(
        advanced_tokenizer_function, 
        batched=True, 
        batch_size=1000,  # 增加批处理大小
        num_proc=4,  # 使用多进程
        remove_columns=train_dataset.column_names
    )
    tokenized_eval = eval_dataset.map(
        advanced_tokenizer_function, 
        batched=True, 
        batch_size=1000,
        num_proc=4,
        remove_columns=eval_dataset.column_names
    )

    # 4. 加载模型
    print("加载模型...")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        max_memory={0: "6GB"}
    )

    # 关键修复：为量化模型准备LoRA训练
    print("准备模型用于训练...")
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # 5. LoRA配置 - 修复版
    print("配置LoRA...")
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        task_type=TaskType.CAUSAL_LM,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        inference_mode=False,  # 关键修复
    )

    model = get_peft_model(model, lora_config)

    # 确保LoRA层是可训练的
    for name, param in model.named_parameters():
        if 'lora' in name.lower():
            param.requires_grad = True

    # 验证可训练参数
    model.print_trainable_parameters()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    print(f"✅ 可训练参数: {trainable_params:,} / 总参数: {all_params:,}")
    print(f"✅ 可训练比例: {100 * trainable_params / all_params:.2f}%")

    if trainable_params == 0:
        raise ValueError("❌ 没有可训练的参数！")

    print("\n前10个可训练参数:")
    count = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"  {name}: {param.shape}")
            count += 1
            if count >= 10:
                break
    
    # 6. 数据整理器 - 动态padding
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        return_tensors="pt"
    )

    # 7. 训练参数 - 修复版
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="linear",
        weight_decay=WEIGHT_DECAY,
        max_grad_norm=MAX_GRAD_NORM,
        fp16=True,
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
        # gradient_checkpointing=True,  # 删除这行
        eval_strategy="steps",
        eval_steps=300,
        save_strategy="steps",
        save_steps=600,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=50,
        logging_dir="./logs",
        run_name=f"qwen3-finetune-r{LORA_R}",
        report_to=None,
        skip_memory_metrics=True,
        include_inputs_for_metrics=False,
        remove_unused_columns=False,
        seed=RANDOM_SEED
    )

    # 8. 训练器 - 修复警告
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        processing_class=tokenizer,  # 使用新的参数名
        data_collator=data_collator
    )
    
    # 9. 开始训练
    print("开始训练...")
    try:
        trainer.train()
        print("训练完成!")
        
        # 保存最佳模型
        trainer.save_model(LORA_SAVE_PATH)
        tokenizer.save_pretrained(LORA_SAVE_PATH)
        print(f"LoRA适配器已保存到: {LORA_SAVE_PATH}")
        
        # 可选：保存合并模型
        save_merged_model = input("是否保存合并后的完整模型？(y/n): ").lower() == 'y'
        if save_merged_model:
            print("合并并保存完整模型...")
            base_model = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True
            )
            peft_model = PeftModel.from_pretrained(base_model, LORA_SAVE_PATH)
            merged_model = peft_model.merge_and_unload()
            merged_model.save_pretrained(FINAL_SAVE_PATH)
            tokenizer.save_pretrained(FINAL_SAVE_PATH)
            print(f"完整模型已保存到: {FINAL_SAVE_PATH}")
            
    except Exception as e:
        print(f"训练出错: {e}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise
    
    print("=" * 50)
    print("训练完成!")
    print("=" * 50)

if __name__ == "__main__":
    main()