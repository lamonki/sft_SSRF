"""
交互式模型测试脚本 - 高级版
支持实时调节生成参数

python advanced_test.py --base_model ./Qwen3-1.7B --lora_path ./lora_adapter
"""
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from datetime import datetime
import json


class AdvancedModelTester:
    """高级模型测试器"""

    def __init__(self, base_model_path: str, lora_path: str = None):
        print("=" * 70)
        print(" " * 25 + "加载模型中...")
        print("=" * 70)

        # 加载tokenizer
        print(f"\n📖 加载Tokenizer: {base_model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_path,
            trust_remote_code=True
        )

        # 加载模型
        print(f"🤖 加载基础模型: {base_model_path}")
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )

        # 加载LoRA
        if lora_path and os.path.exists(lora_path):
            print(f"🔧 加载LoRA适配器: {lora_path}")
            self.model = PeftModel.from_pretrained(self.model, lora_path)
            self.model = self.model.merge_and_unload()
            print("✅ LoRA适配器已合并")

        self.model.eval()
        self.device = next(self.model.parameters()).device

        # 默认生成参数
        self.generation_config = {
            'max_new_tokens': 512,
            'temperature': 0.7,
            'top_p': 0.9,
            'top_k': 50,
            'repetition_penalty': 1.1,
            'do_sample': True
        }

        # 对话历史
        self.conversation_history = []

        print(f"📱 运行设备: {self.device}")
        print("\n✅ 模型加载完成！\n")

    def generate_response(self, question: str) -> tuple:
        """
        生成回答

        Returns:
            (answer, generation_time)
        """
        # 构建prompt
        prompt = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        # 记录生成时间
        start_time = datetime.now()

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.generation_config['max_new_tokens'],
                temperature=self.generation_config['temperature'],
                top_p=self.generation_config['top_p'],
                top_k=self.generation_config['top_k'],
                repetition_penalty=self.generation_config['repetition_penalty'],
                do_sample=self.generation_config['do_sample'],
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id
            )

        generation_time = (datetime.now() - start_time).total_seconds()

        # 解码
        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=False)

        if "<|im_start|>assistant" in full_response:
            answer = full_response.split("<|im_start|>assistant")[-1]
            answer = answer.replace("<|im_end|>", "").strip()
        else:
            answer = full_response.strip()

        # 记录对话
        self.conversation_history.append({
            'timestamp': datetime.now().isoformat(),
            'question': question,
            'answer': answer,
            'generation_time': generation_time,
            'config': self.generation_config.copy()
        })

        return answer, generation_time

    def set_generation_params(self):
        """设置生成参数"""
        print("\n" + "=" * 70)
        print(" " * 20 + "⚙️  生成参数设置")
        print("=" * 70)
        print("\n当前参数:")
        for key, value in self.generation_config.items():
            print(f"  {key}: {value}")

        print("\n输入新参数（直接回车保持默认）:\n")

        try:
            # max_new_tokens
            max_tokens = input(f"最大生成token数 (当前: {self.generation_config['max_new_tokens']}): ").strip()
            if max_tokens:
                self.generation_config['max_new_tokens'] = int(max_tokens)

            # temperature
            temp = input(f"温度 temperature (当前: {self.generation_config['temperature']}): ").strip()
            if temp:
                self.generation_config['temperature'] = float(temp)

            # top_p
            top_p = input(f"核采样 top_p (当前: {self.generation_config['top_p']}): ").strip()
            if top_p:
                self.generation_config['top_p'] = float(top_p)

            # top_k
            top_k = input(f"Top-K采样 (当前: {self.generation_config['top_k']}): ").strip()
            if top_k:
                self.generation_config['top_k'] = int(top_k)

            # repetition_penalty
            rep_penalty = input(f"重复惩罚 (当前: {self.generation_config['repetition_penalty']}): ").strip()
            if rep_penalty:
                self.generation_config['repetition_penalty'] = float(rep_penalty)

            print("\n✅ 参数更新成功！\n")

        except ValueError as e:
            print(f"\n❌ 参数格式错误: {e}")
            print("保持原参数不变\n")

    def show_statistics(self):
        """显示统计信息"""
        if not self.conversation_history:
            print("\n⚠️  暂无对话记录\n")
            return

        print("\n" + "=" * 70)
        print(" " * 25 + "📊 对话统计")
        print("=" * 70)

        total_conversations = len(self.conversation_history)
        avg_time = sum(h['generation_time'] for h in self.conversation_history) / total_conversations

        print(f"\n总对话轮数: {total_conversations}")
        print(f"平均生成时间: {avg_time:.2f}秒")
        print(f"总生成时间: {sum(h['generation_time'] for h in self.conversation_history):.2f}秒")

        print("\n最近5轮对话:")
        for i, conv in enumerate(self.conversation_history[-5:], 1):
            print(f"\n  {i}. [{conv['timestamp']}]")
            print(f"     问: {conv['question'][:50]}...")
            print(f"     答: {conv['answer'][:50]}...")
            print(f"     耗时: {conv['generation_time']:.2f}秒")

        print("\n" + "=" * 70 + "\n")

    def save_conversation(self, filename: str = None):
        """保存对话历史"""
        if not self.conversation_history:
            print("\n⚠️  没有对话记录可保存\n")
            return

        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"conversation_{timestamp}.json"

        # 确保目录存在
        os.makedirs("conversation_logs", exist_ok=True)
        filepath = os.path.join("conversation_logs", filename)

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.conversation_history, f, ensure_ascii=False, indent=2)

        print(f"\n✅ 对话已保存到: {filepath}\n")

    def show_help(self):
        """显示帮助"""
        print("\n" + "=" * 70)
        print(" " * 25 + "📚 帮助信息")
        print("=" * 70)
        print("""
基本命令:
  quit/exit/q      - 退出程序
  clear/cls        - 清屏
  help/?           - 显示此帮助信息

高级命令:
  /params          - 调整生成参数
  /stats           - 查看统计信息
  /save [文件名]   - 保存对话历史
  /reset           - 重置对话历史
  /history [n]     - 查看最近n轮对话（默认5轮）

参数说明:
  temperature      - 控制随机性 (0.1-2.0，越高越随机)
  top_p           - 核采样阈值 (0.1-1.0)
  top_k           - 候选token数量
  max_new_tokens  - 最大生成长度
  repetition_penalty - 重复惩罚 (1.0-2.0)

示例问题:
  - 什么是SSRF漏洞？
  - 如何防御SQL注入攻击？
  - 请详细解释XSS攻击的原理和分类
        """)
        print("=" * 70 + "\n")

    def show_history(self, n: int = 5):
        """显示历史对话"""
        if not self.conversation_history:
            print("\n⚠️  暂无对话记录\n")
            return

        print("\n" + "=" * 70)
        print(f" " * 20 + f"📜 最近{min(n, len(self.conversation_history))}轮对话")
        print("=" * 70)

        for i, conv in enumerate(self.conversation_history[-n:], 1):
            print(f"\n【第 {len(self.conversation_history) - n + i} 轮】")
            print(f"时间: {conv['timestamp']}")
            print(f"问题: {conv['question']}")
            print(f"回答: {conv['answer']}")
            print(f"耗时: {conv['generation_time']:.2f}秒")
            print("-" * 70)

    def interactive_chat(self):
        """交互式对话"""
        print("=" * 70)
        print(" " * 20 + "🎯 高级交互式测试模式")
        print("=" * 70)
        print("\n💡 输入 'help' 查看命令列表\n")
        print("=" * 70 + "\n")

        while True:
            try:
                user_input = input("👤 你: ").strip()

                if not user_input:
                    continue

                # 处理命令
                if user_input.lower() in ['quit', 'exit', 'q']:
                    # 询问是否保存
                    save_choice = input("\n💾 是否保存对话历史？(y/n): ").strip().lower()
                    if save_choice == 'y':
                        self.save_conversation()
                    print("\n👋 再见！")
                    break

                if user_input.lower() in ['clear', 'cls']:
                    os.system('clear' if os.name != 'nt' else 'cls')
                    continue

                if user_input.lower() in ['help', '?']:
                    self.show_help()
                    continue

                if user_input.lower() == '/params':
                    self.set_generation_params()
                    continue

                if user_input.lower() == '/stats':
                    self.show_statistics()
                    continue

                if user_input.lower().startswith('/save'):
                    parts = user_input.split(maxsplit=1)
                    filename = parts[1] if len(parts) > 1 else None
                    self.save_conversation(filename)
                    continue

                if user_input.lower() == '/reset':
                    confirm = input("⚠️  确定要清空对话历史吗？(y/n): ").strip().lower()
                    if confirm == 'y':
                        self.conversation_history.clear()
                        print("\n✅ 对话历史已清空\n")
                    continue

                if user_input.lower().startswith('/history'):
                    parts = user_input.split()
                    n = int(parts[1]) if len(parts) > 1 else 5
                    self.show_history(n)
                    continue

                # 生成回答
                print("\n🤖 AI正在思考...\n")
                answer, gen_time = self.generate_response(user_input)

                print(f"🤖 助手: {answer}\n")
                print(f"⏱️  生成时间: {gen_time:.2f}秒")
                print("-" * 70 + "\n")

            except KeyboardInterrupt:
                print("\n\n👋 再见！")
                break
            except Exception as e:
                print(f"\n❌ 错误: {e}\n")
                import traceback
                traceback.print_exc()
                continue


def main():
    import argparse

    parser = argparse.ArgumentParser(description='高级交互式模型测试')
    parser.add_argument('--base_model', type=str, default='./Qwen3-1.7B', help='基础模型路径')
    parser.add_argument('--lora_path', type=str, default='./lora_adapter', help='LoRA适配器路径')

    args = parser.parse_args()

    # 检查路径
    if not os.path.exists(args.base_model):
        print(f"❌ 错误: 基础模型路径不存在: {args.base_model}")
        return

    if args.lora_path and not os.path.exists(args.lora_path):
        print(f"⚠️  警告: LoRA路径不存在: {args.lora_path}")
        args.lora_path = None

    # 创建测试器
    tester = AdvancedModelTester(args.base_model, args.lora_path)

    # 开始交互
    tester.interactive_chat()


if __name__ == "__main__":
    main()