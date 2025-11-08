import os
import re
import yaml
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import partial
from typing import List, Tuple, Dict

import sentencepiece as spm
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# ---------------------------
# 1. 自定义分词器（基于SentencePiece）
# ---------------------------
class SpmTok:
    """基于SentencePiece的分词器封装，支持编码/解码"""
    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor(model_file=model_path)
        # 基础属性（原有）
        self.pad_id = self.sp.pad_id()  # 0
        self.bos_id = self.sp.bos_id()  # 1
        self.eos_id = self.sp.eos_id()  # 2
        self.unk_id = self.sp.unk_id()  # 3
        # 添加与训练代码兼容的属性名（关键修改）
        self.pad_token_id = self.pad_id  # 适配训练代码中的 self.tokenizer.pad_token_id
        self.bos_token_id = self.bos_id
        self.eos_token_id = self.eos_id
        self.unk_token_id = self.unk_id

    def encode(self, text: str, max_len: int, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """将文本编码为token id序列，自动截断"""
        ids = self.sp.encode(text.strip(), out_type=int)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids[:max_len]  # 截断到最大长度

    def decode(self, ids: List[int]) -> str:
        """将token id序列解码为文本"""
        if self.eos_id in ids:
            ids = ids[:ids.index(self.eos_id)]  # 截断到EOS
        return self.sp.decode(ids).strip()

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()


def train_or_load_spm(
    work_dir: str,
    data_pairs: List[Tuple[str, str]],
    src_lang: str,
    tgt_lang: str,
    vocab_size: int = 8000
) -> str:
    """
    训练或加载SentencePiece BPE分词器（联合源语言和目标语言训练）
    :param data_pairs: 训练数据对 (src_text, tgt_text)
    :return: 分词器模型路径
    """
    os.makedirs(work_dir, exist_ok=True)
    prefix = os.path.join(work_dir, f"spm_{src_lang}_{tgt_lang}_{vocab_size}")
    model_path = prefix + ".model"

    if os.path.exists(model_path):
        print(f"[分词器] 复用已存在的模型: {model_path}")
        return model_path

    # 构建训练语料（合并源语言和目标语言文本）
    corpus_path = os.path.join(work_dir, f"corpus_{src_lang}_{tgt_lang}.txt")
    with open(corpus_path, "w", encoding="utf-8") as f:
        for src_text, tgt_text in tqdm(data_pairs, desc="构建训练语料"):
            # 清理文本
            src_clean = re.sub(r'\s+', ' ', src_text).strip()
            tgt_clean = re.sub(r'\s+', ' ', tgt_text).strip()
            if src_clean:
                f.write(src_clean + "\n")
            if tgt_clean:
                f.write(tgt_clean + "\n")

    # 训练SentencePiece BPE模型
    print(f"[分词器] 开始训练BPE模型（词汇表大小: {vocab_size}）...")
    spm.SentencePieceTrainer.Train(
        input=corpus_path,
        model_prefix=prefix,
        vocab_size=vocab_size,
        model_type="bpe",  # 使用BPE算法
        character_coverage=1.0,  # 覆盖所有字符
        bos_id=1,
        eos_id=2,
        pad_id=0,
        unk_id=3,
        user_defined_symbols=["<sep>"]  # 可选：添加自定义符号
    )
    print(f"[分词器] 训练完成: {model_path}")
    return model_path


# ---------------------------
# 2. 数据集和批次处理
# ---------------------------
@dataclass
class TranslationBatch:
    """翻译任务的批次结构，适配Encoder-Decoder架构"""
    src_ids: torch.Tensor      # 源语言token ids，形状: (batch_size, src_seq_len)
    tgt_in_ids: torch.Tensor   # 目标语言输入（用于Decoder），形状: (batch_size, tgt_seq_len)，以BOS开头
    tgt_out_ids: torch.Tensor  # 目标语言输出（用于计算损失），形状: (batch_size, tgt_seq_len)，以EOS结尾
    src_pad_mask: torch.Tensor # 源语言padding掩码，True表示padding，形状: (batch_size, src_seq_len)
    tgt_pad_mask: torch.Tensor # 目标语言padding掩码，True表示padding，形状: (batch_size, tgt_seq_len)


class TranslationDataset(Dataset):
    """翻译数据集（适配自定义分词器）"""
    def __init__(
        self,
        data_pairs: List[Tuple[str, str]],
        src_lang: str,
        tgt_lang: str,
        tokenizer: SpmTok,
        max_src_len: int = 64,
        max_tgt_len: int = 64
    ):
        self.data_pairs = data_pairs
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.tokenizer = tokenizer
        self.max_src_len = max_src_len  # 源文本最大长度（含EOS）
        self.max_tgt_len = max_tgt_len  # 目标文本最大长度（含EOS）

    def __len__(self) -> int:
        return len(self.data_pairs)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        src_text, tgt_text = self.data_pairs[idx]

        # 编码源文本（添加EOS，用于Encoder结束标记）
        src_ids = self.tokenizer.encode(
            text=src_text,
            max_len=self.max_src_len,
            add_bos=False,
            add_eos=True
        )

        # 编码目标文本（仅添加EOS，BOS在collate时添加）
        tgt_ids = self.tokenizer.encode(
            text=tgt_text,
            max_len=self.max_tgt_len - 1,  # 预留BOS位置
            add_bos=False,
            add_eos=True
        )

        return {
            "src_ids": src_ids,
            "tgt_ids": tgt_ids,
            "src_text": src_text,
            "tgt_text": tgt_text
        }


def _pad_sequences(sequences: List[List[int]], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    对序列进行padding，统一长度
    :return: (pad后的tensor, padding掩码)，掩码中True表示该位置是pad
    """
    batch_size = len(sequences)
    max_len = max(len(seq) for seq in sequences) if batch_size > 0 else 0

    # 初始化pad后的tensor
    pad_tensor = torch.full((batch_size, max_len), fill_value=pad_id, dtype=torch.long)
    for i, seq in enumerate(sequences):
        pad_tensor[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)

    # 生成padding掩码（True表示pad）
    pad_mask = (pad_tensor == pad_id)
    return pad_tensor, pad_mask


def collate_translation_batch(
    batch_items: List[Dict[str, List[int]]],
    pad_id: int,
    bos_id: int
) -> TranslationBatch:
    """
    自定义批次处理函数，将多个样本整理为模型输入格式
    :param batch_items: 数据集返回的样本列表
    :param pad_id: padding的token id
    :param bos_id: 句首标记的token id
    :return: 整理后的批次数据
    """
    # 提取源序列和目标序列
    src_sequences = [item["src_ids"] for item in batch_items]
    tgt_sequences = [item["tgt_ids"] for item in batch_items]

    # 处理源序列（padding + 生成掩码）
    src_ids, src_pad_mask = _pad_sequences(src_sequences, pad_id)

    # 处理目标序列：
    # tgt_in_ids: 用于Decoder输入，格式为 [BOS] + tgt_ids
    # tgt_out_ids: 用于计算损失，格式为 tgt_ids + [PAD]（长度对齐）
    tgt_in_sequences = [[bos_id] + seq for seq in tgt_sequences]
    tgt_out_sequences = [seq + [pad_id] for seq in tgt_sequences]

    tgt_in_ids, tgt_pad_mask = _pad_sequences(tgt_in_sequences, pad_id)
    tgt_out_ids, _ = _pad_sequences(tgt_out_sequences, pad_id)

    return TranslationBatch(
        src_ids=src_ids,
        tgt_in_ids=tgt_in_ids,
        tgt_out_ids=tgt_out_ids,
        src_pad_mask=src_pad_mask,
        tgt_pad_mask=tgt_pad_mask
    )


# ---------------------------
# 3. 数据加载核心函数
# ---------------------------
def load_iwslt_xml_file(xml_file_path: str) -> List[str]:
    """解析IWSLT XML文件，提取翻译文本"""
    try:
        tree = ET.parse(xml_file_path)
        root = tree.getroot()
        segments = []
        for seg in root.findall('.//seg'):
            text = seg.text.strip() if seg.text else ""
            if text:
                text = re.sub(r'<[^>]+>', '', text)  # 移除XML标签
                text = re.sub(r'\s+', ' ', text).strip()
                segments.append(text)
        print(f"从XML文件 {os.path.basename(xml_file_path)} 解析出 {len(segments)} 个句子")
        return segments
    except Exception as e:
        print(f"解析XML文件失败: {e}")
        return []


def load_iwslt_text_file(text_file_path: str) -> List[str]:
    """加载IWSLT纯文本文件"""
    try:
        with open(text_file_path, 'r', encoding='utf-8') as f:
            lines = []
            for line in f:
                line = line.strip()
                if line and not line.startswith('<'):
                    line = re.sub(r'<[^>]+>', '', line)
                    line = re.sub(r'\s+', ' ', line).strip()
                    if line:
                        lines.append(line)
        print(f"从文本文件 {os.path.basename(text_file_path)} 加载 {len(lines)} 行")
        return lines
    except Exception as e:
        print(f"读取文本文件失败: {e}")
        return []


def load_iwslt2017_de_en(data_dir: str, split: str = 'train') -> List[Tuple[str, str]]:
    """加载IWSLT2017德英翻译数据集，返回 (德语, 英语) 数据对"""
    print(f"\n加载IWSLT2017 {split} 数据集...")

    if split == 'train':
        # 训练集：纯文本文件
        de_file = os.path.join(data_dir, 'train.tags.de-en.de')
        en_file = os.path.join(data_dir, 'train.tags.de-en.en')
        if os.path.exists(de_file) and os.path.exists(en_file):
            de_lines = load_iwslt_text_file(de_file)
            en_lines = load_iwslt_text_file(en_file)
        else:
            raise FileNotFoundError(f"训练集文件不存在: {de_file} 或 {en_file}")

    elif split == 'dev':
        # 开发集：XML文件
        de_file = os.path.join(data_dir, 'IWSLT17.TED.dev2010.de-en.de.xml')
        en_file = os.path.join(data_dir, 'IWSLT17.TED.dev2010.de-en.en.xml')
        if not (os.path.exists(de_file) and os.path.exists(en_file)):
            # 尝试其他可能的文件名
            possible_files = [f for f in os.listdir(data_dir) if 'dev2010' in f and 'de-en' in f]
            de_files = [os.path.join(data_dir, f) for f in possible_files if 'de.xml' in f]
            en_files = [os.path.join(data_dir, f) for f in possible_files if 'en.xml' in f]
            de_file, en_file = de_files[0] if de_files else None, en_files[0] if en_files else None
            if not (de_file and en_file):
                raise FileNotFoundError("开发集XML文件不存在")
        de_lines = load_iwslt_xml_file(de_file)
        en_lines = load_iwslt_xml_file(en_file)

    elif split == 'test':
        # 测试集：XML文件
        possible_files = [f for f in os.listdir(data_dir) if 'tst2010' in f and 'de-en' in f]
        de_files = [os.path.join(data_dir, f) for f in possible_files if 'de.xml' in f]
        en_files = [os.path.join(data_dir, f) for f in possible_files if 'en.xml' in f]
        if not (de_files and en_files):
            print("警告: 测试集文件未找到，使用开发集替代")
            return load_iwslt2017_de_en(data_dir, 'dev')
        de_lines = load_iwslt_xml_file(de_files[0])
        en_lines = load_iwslt_xml_file(en_files[0])

    else:
        raise ValueError(f"不支持的split类型: {split}")

    # 对齐数据对（确保长度一致）
    min_len = min(len(de_lines), len(en_lines))
    data_pairs = [(de_lines[i], en_lines[i]) for i in range(min_len) if de_lines[i] and en_lines[i]]
    print(f"成功加载 {len(data_pairs)} 个 {split} 样本 (德语->英语)")
    return data_pairs


def create_sample_dataset(num_samples: int = 1000) -> List[Tuple[str, str]]:
    """创建虚拟数据集用于测试"""
    data_pairs = []
    for i in range(num_samples):
        de_text = f"Das ist ein deutscher Satz Nummer {i}. Er dient zum Testen des Tokenizers."
        en_text = f"This is an English sentence number {i}. It is used to test the tokenizer."
        data_pairs.append((de_text, en_text))
    print(f"创建了 {len(data_pairs)} 个虚拟样本")
    return data_pairs


def get_data_loaders(config: Dict) -> Tuple[SpmTok, DataLoader, DataLoader, int]:
    """
    获取数据加载器和分词器
    :return: (分词器, 训练加载器, 验证加载器, 词汇表大小)
    """
    # 1. 加载原始数据对
    data_dir = config['data'].get('local_data_dir', './data')
    try:
        train_pairs = load_iwslt2017_de_en(data_dir, split='train')
        val_pairs = load_iwslt2017_de_en(data_dir, split='dev')
        # 处理小验证集
        if len(val_pairs) < 100:
            print(f"验证集过小 ({len(val_pairs)} 样本)，从训练集分割...")
            split_idx = int(0.9 * len(train_pairs))
            val_pairs = train_pairs[split_idx:]
            train_pairs = train_pairs[:split_idx]
    except Exception as e:
        print(f"加载IWSLT数据集失败: {e}，使用虚拟数据测试")
        train_pairs = create_sample_dataset(800)
        val_pairs = create_sample_dataset(200)

    # 2. 训练或加载分词器
    work_dir = config['data'].get('work_dir', './models/spm')
    src_lang = config['data']['source_lang']  # 如 'de'
    tgt_lang = config['data']['target_lang']  # 如 'en'
    vocab_size = config['model'].get('vocab_size', 8000)
    spm_model_path = train_or_load_spm(
        work_dir=work_dir,
        data_pairs=train_pairs,  # 用训练集训练分词器
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        vocab_size=vocab_size
    )
    tokenizer = SpmTok(model_path=spm_model_path)

    # 3. 初始化数据集
    max_src_len = config['model']['max_src_len']
    max_tgt_len = config['model']['max_tgt_len']
    train_dataset = TranslationDataset(
        data_pairs=train_pairs,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        tokenizer=tokenizer,
        max_src_len=max_src_len,
        max_tgt_len=max_tgt_len
    )
    val_dataset = TranslationDataset(
        data_pairs=val_pairs,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        tokenizer=tokenizer,
        max_src_len=max_src_len,
        max_tgt_len=max_tgt_len
    )

    # 4. 创建数据加载器（使用自定义collate函数）
    collate_fn = partial(
        collate_translation_batch,
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config.get('num_workers', 2),
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config.get('num_workers', 2),
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn
    )

    # 5. 打印数据信息
    print(f"\n训练集样本数: {len(train_dataset)}, 验证集样本数: {len(val_dataset)}")
    print(f"词汇表大小: {tokenizer.vocab_size}")
    print("\n样本示例:")
    for i in range(min(3, len(train_pairs))):
        de_text, en_text = train_pairs[i]
        print(f"德语: {de_text[:80]}...")
        print(f"英语: {en_text[:80]}...")
        print("---")

    return train_loader, val_loader, tokenizer, tokenizer.vocab_size


# ---------------------------
# 自测代码
# ---------------------------
# if __name__ == "__main__":
#     # 加载配置
#     with open("configs/base.yaml", "r", encoding="utf-8") as f:
#         config = yaml.safe_load(f)
#     # 调整配置（示例）
#     config['data'] = {'source_lang': 'de', 'target_lang': 'en', 'local_data_dir': './data'}
#     config['model'] = {'max_src_len': 64, 'max_tgt_len': 64, 'vocab_size': 8000}
#     config['training'] = {'batch_size': 32}
#     config['work_dir'] = './models/spm'

#     # 测试数据加载
#     train_loader, val_loader, tokenizer, vocab_size = get_data_loaders(config)

#     # 检查批次结构
#     batch = next(iter(train_loader))
#     print("\n批次结构验证:")
#     print(f"src_ids形状: {batch.src_ids.shape}")
#     print(f"tgt_in_ids形状: {batch.tgt_in_ids.shape}")
#     print(f"tgt_out_ids形状: {batch.tgt_out_ids.shape}")
#     print(f"src_pad_mask形状: {batch.src_pad_mask.shape}")

#     # 测试解码
#     sample_idx = 0
#     src_ids = batch.src_ids[sample_idx].tolist()
#     tgt_in_ids = batch.tgt_in_ids[sample_idx].tolist()
#     print("\n解码示例:")
#     print(f"源文本解码: {tokenizer.decode(src_ids)}")
#     print(f"目标输入解码: {tokenizer.decode(tgt_in_ids)}")