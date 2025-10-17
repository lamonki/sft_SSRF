# ================================
# 微调训练配置参数 - 完整改进版
# ================================

# 模型和数据配置
MODEL_NAME = "../Qwen3-1.7B"
DATA_FILE = "../data/qa_result.jsonl"
MAX_LENGTH = 512
TRAIN_TEST_SPLIT = 0.1
RANDOM_SEED = 42

# LoRA配置
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.1
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

# 训练超参数
NUM_EPOCHS = 3  # 增加到3，反正有早停
BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

# 学习率调度器
LR_SCHEDULER_TYPE = "cosine"  # 推荐cosine
WARMUP_RATIO = 0.1  # LoRA微调建议10%
NUM_CYCLES = 0.5  # 用于cosine_with_restarts

# 早停配置
EARLY_STOPPING_PATIENCE = 5  # 5次不改进就停止
EARLY_STOPPING_THRESHOLD = 0.001  # 最小改进阈值

# 评估和保存
EVAL_STEPS = 50  # 更频繁评估
SAVE_STEPS = 50
LOGGING_STEPS = 50

# 保存路径
OUTPUT_DIR = "./finetuned_models"
LORA_SAVE_PATH = "./lora_adapter"
FINAL_SAVE_PATH = "./final_model"

# ================================
# 导入库
# ================================
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, Trainer,
    DataCollatorForSeq2Seq,
    TrainerCallback, EarlyStoppingCallback
)
import json
import os
from datasets import Dataset
from transformers import BitsAndBytesConfig
from peft import get_peft_model, LoraConfig, TaskType, PeftModel, prepare_model_for_kbit_training
import torch
import multiprocessing


# ================================
# 自定义回调类
# ================================

class DetailedLoggingCallback(TrainerCallback):
    """详细的训练日志回调"""

    def __init__(self):
        self.best_eval_loss = float('inf')
        self.no_improvement_count = 0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics:
            eval_loss = metrics.get('eval_loss', float('inf'))
            print(f"\n{'=' * 60}")
            print(f"📊 Epoch {state.epoch:.2f} - Step {state.global_step}")
            print(f"📉 Eval Loss: {eval_loss:.4f}")

            if eval_loss < self.best_eval_loss - EARLY_STOPPING_THRESHOLD:
                improvement = self.best_eval_loss - eval_loss
                print(f"✅ 验证loss改进: {improvement:.4f}")
                self.best_eval_loss = eval_loss
                self.no_improvement_count = 0
            else:
                self.no_improvement_count += 1
                print(f"⚠️  验证loss未改进 ({self.no_improvement_count}/{EARLY_STOPPING_PATIENCE})")

            print(f"🏆 当前最佳loss: {self.best_eval_loss:.4f}")

            # 获取当前学习率
            if state.log_history:
                for log in reversed(state.log_history):
                    if 'learning_rate' in log:
                        print(f"📈 学习率: {log['learning_rate']:.2e}")
                        break
            print(f"{'=' * 60}\n")


class LRSchedulerMonitorCallback(TrainerCallback):
    """监控学习率变化"""

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % args.logging_steps == 0 and state.log_history:
            for log in reversed(state.log_history):
                if 'learning_rate' in log:
                    lr = log['learning_rate']
                    print(f"Step {state.global_step}: LR = {lr:.2e}")
                    break


# ================================
# 主函数
# ================================

def main():
    print("=" * 60)
    print("🚀 开始微调训练")
    print("=" * 60)

    # 检查GPU可用性
    print(f"\n💻 CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"🎮 GPU数量: {torch.cuda.device_count()}")
        print(f"🎮 当前GPU: {torch.cuda.current_device()}")
        print(f"🎮 GPU名称: {torch.cuda.get_device_name()}")
        print(f"💾 GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")
    else:
        print("⚠️  警告：未检测到GPU，将使用CPU训练（速度会很慢）")

    # 检查路径
    if not os.path.exists(MODEL_NAME):
        raise FileNotFoundError(f"❌ 模型路径不存在: {MODEL_NAME}")
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"❌ 数据文件不存在: {DATA_FILE}")

    # 1. 加载tokenizer
    print("\n📥 加载tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. 数据处理 - 使用官方聊天模板
    def process_data_with_template(data_file):
        """处理数据，使用tokenizer的聊天模板"""
        processed_data = []
        skipped = 0

        with open(data_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    item = json.loads(line.strip())
                    question = item.get('question', '').strip()
                    answer = item.get('answer', '').strip()

                    # 数据验证
                    if not question or not answer:
                        print(f"⏭️  跳过空数据 (行 {line_num})")
                        skipped += 1
                        continue

                    if len(question) > MAX_LENGTH * 0.8:
                        print(f"⚠️  警告: 问题过长 (行 {line_num}): {question[:50]}...")

                    # 使用官方聊天模板
                    messages = [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer}
                    ]

                    # 生成完整文本
                    full_text = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=False
                    )

                    # 生成用户部分（用于mask计算）
                    user_messages = [{"role": "user", "content": question}]
                    user_text = tokenizer.apply_chat_template(
                        user_messages,
                        tokenize=False,
                        add_generation_prompt=True  # 包含assistant提示
                    )

                    processed_data.append({
                        "text": full_text,
                        "user_text_len": len(user_text)
                    })

                except json.JSONDecodeError:
                    print(f"⏭️  跳过无效JSON (行 {line_num})")
                    skipped += 1
                except Exception as e:
                    print(f"❌ 处理数据出错 (行 {line_num}): {e}")
                    skipped += 1

        print(f"✅ 成功处理: {len(processed_data)}, ⏭️  跳过: {skipped}")
        return processed_data

    # 3. 高级tokenizer函数 - 精确mask
    def advanced_tokenizer_function(examples):
        """使用offset_mapping精确定位mask位置"""
        model_inputs = {"input_ids": [], "attention_mask": [], "labels": []}

        for text, user_text_len in zip(examples["text"], examples["user_text_len"]):
            # tokenize完整文本，获取offset mapping
            encoding = tokenizer(
                text,
                truncation=True,
                max_length=MAX_LENGTH,
                padding=False,
                return_tensors=None,
                return_offsets_mapping=True
            )

            input_ids = encoding["input_ids"]
            attention_mask = encoding["attention_mask"]
            offset_mapping = encoding["offset_mapping"]

            # 创建labels，使用offset_mapping精确定位
            labels = [-100] * len(input_ids)

            for i, (start, end) in enumerate(offset_mapping):
                # 只对assistant回答部分计算loss
                if start >= user_text_len:
                    labels[i] = input_ids[i]

            model_inputs["input_ids"].append(input_ids)
            model_inputs["attention_mask"].append(attention_mask)
            model_inputs["labels"].append(labels)

        return model_inputs

    # 处理数据
    print("\n📋 处理数据...")
    processed_samples = process_data_with_template(DATA_FILE)

    if len(processed_samples) == 0:
        raise ValueError("❌ 没有有效数据！请检查数据文件")

    print(f"📊 数据量: {len(processed_samples)}")

    dataset = Dataset.from_list(processed_samples)
    train_test_split = dataset.train_test_split(test_size=TRAIN_TEST_SPLIT, seed=RANDOM_SEED)
    train_dataset = train_test_split["train"]
    eval_dataset = train_test_split["test"]

    print(f"📚 训练集: {len(train_dataset)}, 📖 验证集: {len(eval_dataset)}")

    # 动态计算进程数
    num_proc = min(4, max(1, multiprocessing.cpu_count() - 1))
    print(f"⚙️  使用 {num_proc} 个进程进行tokenization")

    # tokenize数据
    print("\n🔄 Tokenizing...")
    tokenized_train = train_dataset.map(
        advanced_tokenizer_function,
        batched=True,
        batch_size=1000,
        num_proc=num_proc,
        remove_columns=train_dataset.column_names,
        desc="Tokenizing training data"
    )
    tokenized_eval = eval_dataset.map(
        advanced_tokenizer_function,
        batched=True,
        batch_size=1000,
        num_proc=num_proc,
        remove_columns=eval_dataset.column_names,
        desc="Tokenizing eval data"
    )

    # 4. 加载模型
    print("\n🤖 加载模型...")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )

    # 优化内存配置
    max_memory_config = {0: "5.5GB", "cpu": "8GB"} if torch.cuda.is_available() else None

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        max_memory=max_memory_config
    )

    # 准备模型用于训练
    print("🔧 准备模型用于训练...")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # 5. LoRA配置
    print("🎯 配置LoRA...")
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        task_type=TaskType.CAUSAL_LM,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        inference_mode=False,
    )

    model = get_peft_model(model, lora_config)

    # 启用梯度检查点
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # 确保LoRA层是可训练的
    for name, param in model.named_parameters():
        if 'lora' in name.lower():
            param.requires_grad = True

    # 验证可训练参数
    print("\n" + "=" * 60)
    model.print_trainable_parameters()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    print(f"✅ 可训练参数: {trainable_params:,} / 总参数: {all_params:,}")
    print(f"✅ 可训练比例: {100 * trainable_params / all_params:.2f}%")

    if trainable_params == 0:
        raise ValueError("❌ 没有可训练的参数！")

    print("\n📝 前10个可训练参数:")
    count = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"  • {name}: {param.shape}")
            count += 1
            if count >= 10:
                break
    print("=" * 60)

    # 6. 数据整理器
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        return_tensors="pt"
    )

    # 7. 训练参数 - 完整改进版
    print(f"\n⚙️  配置训练参数...")
    print(f"  • 学习率调度器: {LR_SCHEDULER_TYPE}")
    print(f"  • Warmup比例: {WARMUP_RATIO}")
    print(f"  • 早停耐心值: {EARLY_STOPPING_PATIENCE}")

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

        # 学习率配置 - 改进
        learning_rate=LEARNING_RATE,
        lr_scheduler_type=LR_SCHEDULER_TYPE,
        warmup_ratio=WARMUP_RATIO,
        warmup_steps=0,

        weight_decay=WEIGHT_DECAY,
        max_grad_norm=MAX_GRAD_NORM,

        # 评估和保存策略 - 改进
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=3,

        # 最佳模型配置
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # 其他配置
        fp16=True,
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
        logging_steps=LOGGING_STEPS,
        logging_dir="./logs",
        logging_first_step=True,
        run_name=f"qwen3-finetune-r{LORA_R}-{LR_SCHEDULER_TYPE}",
        report_to=None,
        skip_memory_metrics=True,
        include_inputs_for_metrics=False,
        remove_unused_columns=False,
        seed=RANDOM_SEED,
        gradient_checkpointing=False,  # 已在模型层面启用
    )

    # 8. 创建Trainer - 添加回调
    print("\n🎮 创建Trainer...")

    # 早停回调
    early_stopping = EarlyStoppingCallback(
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        early_stopping_threshold=EARLY_STOPPING_THRESHOLD
    )

    # 自定义回调
    detailed_logging = DetailedLoggingCallback()
    lr_monitor = LRSchedulerMonitorCallback()

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        processing_class=tokenizer,
        data_collator=data_collator,
        callbacks=[early_stopping, detailed_logging, lr_monitor]
    )

    # 9. 检查断点续训
    resume_from_checkpoint = None
    if os.path.exists(OUTPUT_DIR):
        checkpoints = [d for d in os.listdir(OUTPUT_DIR) if d.startswith("checkpoint")]
        if checkpoints:
            latest_checkpoint = sorted(checkpoints, key=lambda x: int(x.split("-")[-1]))[-1]
            resume_from_checkpoint = os.path.join(OUTPUT_DIR, latest_checkpoint)
            print(f"🔄 发现训练断点，从 {resume_from_checkpoint} 续训")

    # 10. 开始训练
    print("\n" + "=" * 60)
    print("🚀 开始训练...")
    print("=" * 60 + "\n")

    try:
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        print("\n" + "=" * 60)
        print("🎉 训练完成!")
        print("=" * 60)

        # 保存最佳模型
        print(f"\n💾 保存LoRA适配器到: {LORA_SAVE_PATH}")
        trainer.save_model(LORA_SAVE_PATH)
        tokenizer.save_pretrained(LORA_SAVE_PATH)
        print(f"✅ LoRA适配器已保存")

        # 可选：保存合并模型
        save_merged_model = input("\n❓ 是否保存合并后的完整模型？(y/n): ").lower() == 'y'
        if save_merged_model:
            print(f"\n🔄 合并并保存完整模型到: {FINAL_SAVE_PATH}")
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
            print(f"✅ 完整模型已保存")

    except KeyboardInterrupt:
        print("\n⚠️  训练被用户中断")
        print("💾 保存当前进度...")
        trainer.save_model(LORA_SAVE_PATH)
        tokenizer.save_pretrained(LORA_SAVE_PATH)
        print("✅ 已保存中断时的模型")

    except Exception as e:
        print(f"\n❌ 训练出错: {e}")
        import traceback
        traceback.print_exc()
        raise

    finally:
        # 清理显存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            print("\n🧹 显存已清理")

    print("\n" + "=" * 60)
    print("✨ 所有任务完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()