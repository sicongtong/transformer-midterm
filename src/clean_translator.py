import torch
import yaml
import os
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize
from model import Transformer
from data_loader import get_data_loaders

# 确保 nltk 分词器可用（假设已手动放置资源）
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        raise ImportError("请确保已正确放置 nltk punkt 或 punkt_tab 资源")

class CleanTranslator:
    def __init__(self, checkpoint_path="./checkpoints/best_model.pth", config_path="configs/base.yaml"):
        """初始化翻译器：加载模型、分词器和配置"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.checkpoint_path = checkpoint_path
        self.config_path = config_path
        
        # 核心组件加载
        self.config = self._load_config()
        self.tokenizer, self.vocab_size = self._load_tokenizer()
        self.model = self._load_and_init_model()
        
        # 特殊符号定义（与SpmTok保持一致）
        self.special_tokens = {
            'bos': self.tokenizer.bos_id,
            'eos': self.tokenizer.eos_id,
            'pad': self.tokenizer.pad_id
        }
        
        # 过滤未使用标记
        self.unused_token_ids = self._find_unused_tokens()
        print(f"初始化完成 | 设备: {self.device} | 未使用标记数: {len(self.unused_token_ids)}")

    def _load_config(self):
        """加载配置文件"""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"配置文件不存在: {self.config_path}")
        with open(self.config_path, 'r') as f:
            return yaml.safe_load(f)

    def _load_tokenizer(self):
        """仅加载分词器（不加载完整数据集）"""
        _, _, tokenizer, vocab_size = get_data_loaders(self.config)
        return tokenizer, vocab_size

    def _load_and_init_model(self):
        """加载并初始化模型"""
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"模型文件不存在: {self.checkpoint_path}")
        
        # 初始化模型结构
        model = Transformer(
            src_vocab_size=self.vocab_size,
            tgt_vocab_size=self.vocab_size,
            d_model=self.config['model']['d_model'],
            nhead=self.config['model']['nhead'],
            num_encoder_layers=self.config['model']['num_encoder_layers'],
            num_decoder_layers=self.config['model']['num_decoder_layers'],
            dim_feedforward=self.config['model']['dim_feedforward'],
            dropout=0.0,  # 推理时关闭dropout
            max_seq_length=self.config['model']['max_seq_length'],
            pad_idx=self.tokenizer.pad_id
        ).to(self.device)
        
        # 加载训练好的权重
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()  # 切换到推理模式
        print(f"模型加载成功 | 训练轮次: {checkpoint['epoch']} | 验证损失: {checkpoint['loss']:.4f}")
        return model

    def _find_unused_tokens(self):
        """识别分词器中未使用的标记（适配SpmTok）"""
        unused = []
        for token_id in range(self.vocab_size):
            try:
                token = self.tokenizer.sp.id_to_piece(token_id)
                if token.startswith('[unused'):
                    unused.append(token_id)
            except:
                continue
        return unused

    def _preprocess_input(self, text):
        """预处理输入文本（适配SpmTok的encode参数）"""
        max_len = self.config['model']['max_seq_length']
        encoded = self.tokenizer.encode(
            text=text,
            max_len=max_len,
            add_bos=False,
            add_eos=True
        )
        return torch.tensor(encoded, device=self.device).unsqueeze(0)  # [1, seq_len]

    def greedy_translate(self, text, max_length=50, temperature=1.0):
        """贪心翻译（使用model.forward替代model.decode）"""
        # 1. 编码器部分（仅执行一次，获取memory）
        src = self._preprocess_input(text)  # [1, src_seq_len]
        src_seq_len = src.size(1)
        
        # 生成源序列掩码
        src_pad_mask = self.model.create_padding_mask(src)  # [1, 1, 1, src_seq_len]
        src_mask = src_pad_mask.expand(-1, -1, src_seq_len, -1)  # [1, 1, src_seq_len, src_seq_len]
        
        with torch.no_grad():
            # 仅编码一次，获取memory（编码器输出）
            memory = self.model.encode(src, src_mask)
        
        # 2. 解码器部分（迭代生成目标序列）
        decoder_input = torch.tensor(
            [[self.special_tokens['bos']]],  # 初始输入：[BOS]
            device=self.device
        )
        generated = []
        
        for _ in range(max_length):
            tgt_seq_len = decoder_input.size(1)
            
            # 生成目标序列掩码和交叉注意力掩码
            tgt_causal_mask = self.model.generate_square_subsequent_mask(tgt_seq_len)
            tgt_causal_mask = tgt_causal_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, tgt_seq_len, tgt_seq_len]
            tgt_pad_mask = self.model.create_padding_mask(decoder_input).expand(-1, -1, tgt_seq_len, -1)
            tgt_mask = torch.min(tgt_causal_mask, tgt_pad_mask)
            
            memory_mask = src_pad_mask.expand(-1, -1, tgt_seq_len, -1)  # [1, 1, tgt_seq_len, src_seq_len]
            
            # 关键修改：用model.forward替代model.decode，获取输出logits
            with torch.no_grad():
                # 传入src（虽已编码，但模型forward需要）、当前decoder_input及所有掩码
                output, _ = self.model(
                    src=src,
                    tgt=decoder_input,
                    src_mask=src_mask,
                    tgt_mask=tgt_mask,
                    memory_mask=memory_mask
                )  # output: [1, tgt_seq_len, vocab_size]
            
            # 取最后一个时间步的logits（用于预测下一个token）
            next_token_logits = output[:, -1, :] / temperature
            
            # 过滤未使用标记
            for unused_id in self.unused_token_ids:
                next_token_logits[0, unused_id] = -float('inf')
            
            # 选择下一个token
            next_token_id = torch.argmax(next_token_logits, dim=1).item()
            generated.append(next_token_id)
            
            if next_token_id == self.special_tokens['eos']:
                break
            
            # 更新解码器输入
            decoder_input = torch.cat([
                decoder_input,
                torch.tensor([[next_token_id]], device=self.device)
            ], dim=1)
        
        return self.tokenizer.decode(generated)

    def beam_search_translate(self, text, beam_size=3, max_length=50):
        """束搜索翻译（使用model.forward替代model.decode）"""
        # 1. 编码器部分（仅执行一次）
        src = self._preprocess_input(text)  # [1, src_seq_len]
        src_seq_len = src.size(1)
        
        src_pad_mask = self.model.create_padding_mask(src)
        src_mask = src_pad_mask.expand(-1, -1, src_seq_len, -1)
        
        with torch.no_grad():
            memory = self.model.encode(src, src_mask)
        
        # 2. 束搜索初始化
        beams = [([self.special_tokens['bos']], 0.0)]
        
        for _ in range(max_length):
            new_beams = []
            
            for tokens, score in beams:
                if tokens[-1] == self.special_tokens['eos']:
                    new_beams.append((tokens, score))
                    continue
                
                # 解码器输入
                decoder_input = torch.tensor([tokens], device=self.device)  # [1, seq_len]
                tgt_seq_len = len(tokens)
                
                # 生成掩码
                tgt_causal_mask = self.model.generate_square_subsequent_mask(tgt_seq_len)
                tgt_causal_mask = tgt_causal_mask.unsqueeze(0).unsqueeze(0)
                tgt_pad_mask = self.model.create_padding_mask(decoder_input).expand(-1, -1, tgt_seq_len, -1)
                tgt_mask = torch.min(tgt_causal_mask, tgt_pad_mask)
                
                memory_mask = src_pad_mask.expand(-1, -1, tgt_seq_len, -1)
                
                # 关键修改：用model.forward替代model.decode
                with torch.no_grad():
                    output, _ = self.model(
                        src=src,
                        tgt=decoder_input,
                        src_mask=src_mask,
                        tgt_mask=tgt_mask,
                        memory_mask=memory_mask
                    )  # output: [1, tgt_seq_len, vocab_size]
                
                # 取最后一个时间步的logits
                next_logits = output[:, -1, :]
                for unused_id in self.unused_token_ids:
                    next_logits[0, unused_id] = -float('inf')
                
                # 扩展束
                probs = torch.softmax(next_logits, dim=1)
                top_probs, top_ids = torch.topk(probs, beam_size)
                
                for i in range(beam_size):
                    new_tokens = tokens + [top_ids[0, i].item()]
                    new_score = score + torch.log(top_probs[0, i]).item()
                    new_beams.append((new_tokens, new_score))
            
            # 筛选最优束
            new_beams.sort(key=lambda x: x[1], reverse=True)
            beams = new_beams[:beam_size]
            
            if all(t[-1] == self.special_tokens['eos'] for t, _ in beams):
                break
        
        best_tokens = beams[0][0]
        return self.tokenizer.decode(best_tokens)
    
    def calculate_bleu(self, hypothesis: str, reference: str) -> float:
        """计算单句的 BLEU 分数"""
        # 预处理：分词+小写
        ref_tokens = word_tokenize(reference.lower())
        hyp_tokens = word_tokenize(hypothesis.lower())
        # 平滑函数避免短句子分数为0
        smoother = SmoothingFunction().method4
        # 计算 4-gram BLEU
        return sentence_bleu(
            [ref_tokens],  # 参考译文（列表形式）
            hyp_tokens,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoother
        ) * 100  # 转换为百分比


def test_translation():
    """测试翻译功能"""
    try:
        translator = CleanTranslator()
        
        test_sentences = [
            # 原有基础句
            "Hallo, wie geht es dir?",
            "Das Wetter ist schön heute.",
            "Ich möchte ein Kaffee trinken.",
            "Wo befindet sich das nächste Krankenhaus?",
            "Ich liebe diese Stadt sehr.",
            
            # 新增复杂句
            "Wenn ich morgen Zeit habe, werde ich zu dem Museum gehen, das vor einem Jahr eröffnet wurde.",
            "Obwohl es regnete, haben wir unseren geplanten Spaziergang durch den Park gemacht und uns einen tollen Tag gehabt.",
            "Die Wissenschaftler, die an diesem Projekt arbeiten, glauben, dass ihre Forschung in naher Zukunft eine wichtige Entdeckung hervorbringen wird.",
            "Ich erinnere mich an den Tag, an dem ich zum ersten Mal meine beste Freundin getroffen habe – es war ein sonniger Nachmittag im September vor fünf Jahren.",
            "Um erfolgreich zu sein, muss man nicht nur harte Arbeit leisten, sondern auch lernen, aus seinen Fehlern zu ziehen und sich an wechselnde Umgebungen anzupassen.",
            "Das Buch, das ich letzte Woche begonnen habe, handelt von einer jungen Frau, die durch eine Reise durch Europa ihre wahre Bestimmung findet und viele interessante Menschen trifft.",
            "Wenn die Regierung mehr Investitionen in Bildung und Gesundheit tätigt, wird dies langfristig zu einem stärkeren Wirtschaftswachstum und einem glücklicheren Volk führen.",
            "Ob es möglich ist, den Klimawandel vollständig aufzuhalten, hängt von der globalen Zusammenarbeit und der schnellen Umsetzung nachhaltiger Technologien ab."
        ]
        
        print("\n=== 翻译测试 ===")
        for i, german_sentence in enumerate(test_sentences, 1):
            print(f"\n{i}. 德语原文: {german_sentence}")
            
            greedy_result = translator.greedy_translate(german_sentence)
            print(f"   贪心翻译: {greedy_result}")
            
            beam_result = translator.beam_search_translate(german_sentence, beam_size=3)
            print(f"   束搜索翻译: {beam_result}")
    
    except Exception as e:
        print(f"测试失败: {str(e)}")


def test_translation_with_bleu():
    """测试翻译功能并计算 BLEU 分数"""
    try:
        translator = CleanTranslator()
        
        # 测试句子：德语原文 + 英语参考译文（手动提供，避免依赖 batch.tgt_text）
        test_pairs = [
            # 基础句
            (
                "Hallo, wie geht es dir?",
                "Hello, how are you?"
            ),
            (
                "Das Wetter ist schön heute.",
                "The weather is nice today."
            ),
            (
                "Ich möchte ein Kaffee trinken.",
                "I want to drink a coffee."
            ),
            (
                "Wo befindet sich das nächste Krankenhaus?",
                "Where is the nearest hospital located?"
            ),
            (
                "Ich liebe diese Stadt sehr.",
                "I love this city very much."
            ),
            
            # 复杂句
            (
                "Wenn ich morgen Zeit habe, werde ich zu dem Museum gehen, das vor einem Jahr eröffnet wurde.",
                "If I have time tomorrow, I will go to the museum that opened a year ago."
            ),
            (
                "Obwohl es regnete, haben wir unseren geplanten Spaziergang durch den Park gemacht und uns einen tollen Tag gehabt.",
                "Although it was raining, we took our planned walk through the park and had a great day."
            ),
            (
                "Die Wissenschaftler, die an diesem Projekt arbeiten, glauben, dass ihre Forschung in naher Zukunft eine wichtige Entdeckung hervorbringen wird.",
                "The scientists working on this project believe that their research will make an important discovery in the near future."
            ),
            (
                "Ich erinnere mich an den Tag, an dem ich zum ersten Mal meine beste Freundin getroffen habe – es war ein sonniger Nachmittag im September vor fünf Jahren.",
                "I remember the day I met my best friend for the first time – it was a sunny afternoon in September five years ago."
            ),
            (
                "Um erfolgreich zu sein, muss man nicht nur harte Arbeit leisten, sondern auch lernen, aus seinen Fehlern zu ziehen und sich an wechselnde Umgebungen anzupassen.",
                "To be successful, one must not only work hard but also learn from one's mistakes and adapt to changing environments."
            ),
            (
                "Das Buch, das ich letzte Woche begonnen habe, handelt von einer jungen Frau, die durch eine Reise durch Europa ihre wahre Bestimmung findet und viele interessante Menschen trifft.",
                "The book I started last week is about a young woman who finds her true purpose through a journey across Europe and meets many interesting people."
            ),
            (
                "Wenn die Regierung mehr Investitionen in Bildung und Gesundheit tätigt, wird dies langfristig zu einem stärkeren Wirtschaftswachstum und einem glücklicheren Volk führen.",
                "If the government invests more in education and health care, this will lead to stronger economic growth and a happier people in the long term."
            ),
            (
                "Ob es möglich ist, den Klimawandel vollständig aufzuhalten, hängt von der globalen Zusammenarbeit und der schnellen Umsetzung nachhaltiger Technologien ab.",
                "Whether it is possible to completely stop climate change depends on global cooperation and the rapid implementation of sustainable technologies."
            )
        ]
        
        print("\n=== 翻译测试（含 BLEU 评分） ===")
        total_bleu = 0.0
        
        for i, (german_sentence, english_reference) in enumerate(test_pairs, 1):
            print(f"\n{i}. 德语原文: {german_sentence}")
            print(f"   参考译文: {english_reference}")
            
            # 贪心翻译
            greedy_result = translator.greedy_translate(german_sentence, max_length=100)
            print(f"   贪心翻译: {greedy_result}")
            greedy_bleu = translator.calculate_bleu(greedy_result, english_reference)
            print(f"   贪心 BLEU: {greedy_bleu:.2f}%")
            
            # 束搜索翻译
            beam_result = translator.beam_search_translate(german_sentence, beam_size=3, max_length=100)
            print(f"   束搜索翻译: {beam_result}")
            beam_bleu = translator.calculate_bleu(beam_result, english_reference)
            print(f"   束搜索 BLEU: {beam_bleu:.2f}%")
            
            total_bleu += (greedy_bleu + beam_bleu) / 2  # 平均单句两种方法的 BLEU
        
        avg_bleu = total_bleu / len(test_pairs)
        print(f"\n=== 平均 BLEU 分数: {avg_bleu:.2f}% ===")
    
    except Exception as e:
        print(f"测试失败: {str(e)}")


if __name__ == "__main__":
    # 解决 tokenizers 并行化警告
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    test_translation_with_bleu()
    # test_translation()