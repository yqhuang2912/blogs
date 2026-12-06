---
title: "LLM from scratch (1): Tokenizer"
slug: llm-from-scratch-1-tokenizer
createdAt: 2026-09-04
categories:
  - "人工智能"
tags:
  - "LLM"
  - "Tokenizer"
draft: false
---

神经网络无法直接处理文字，神经网络的输入是数字，因此是实现LLM的第一步就是将一串文字转换为数字序列，这个过程就是所谓的`Tokenization`，完成这个转换的工具就是`Tokenizer`。
<figure>
  <img src="./images/tokenizer.png" alt="Tokenizer", width=240>
  <figcaption>Tokenizer</figcaption>
</figure>
一个Tokenizer本质上就是一对互逆函数：
$$
\begin{aligned}
&\text{encode: str} \longrightarrow \text{List[int]} \\
&\text{decode: List[int]} \longrightarrow \text{str}
\end{aligned}
$$
其中数字序列中的每个数字的取值范围为：$[0, \text{vocab_size})$。理论上来讲任何一对互逆函数都可以作为Tokenizer，我们唯一需要关心的就是按照什么粒度来划分和转换输入的文字串。简单来说可以选择下面三种方案：

### 1. 字节级：byte-level
一个很自然的想法是按照计算机中存储数据的最小单元`字节(byte)`作为划分的粒度，直接把每个字节$(0\cdots255)$作为token，词表的大小固定时256，永远不会出现OOV。此时Tokenizer可以由下面这互逆函数表达：
$$
\begin{aligned}
&\text{encode: str2bytes}() \\
&\text{decode: bytes2str}()
\end{aligned}
$$

```python
text = "Hello world, 你好世界!"

# encode: str -> bytes
byte_ids = text.encode('utf-8')
print(list(byte_ids))
# [72, 101, 108, 108, 111, 32, 119, 111, 
#  114, 108, 100, 44, 32, 228, 189, 160, 229, 
#  165, 189, 228, 184, 150, 231, 149, 140, 33]

# 编码后的token长度
print(len(list(byte_ids)))
# 26

# decode： bytes -> str
decoded_text = byte_ids.decode('utf-8')
print(decoded_text)
# Hello world, 你好世界!
```
这样做的好处是词表大小固定且非常小，缺点也显而易见，编码之后的token序列会非常长，我们知道ASCII字符占1字节，常用汉字占3字节，所以这种编码方式在中文场景下序列的长度还会膨胀三倍。

### 2. 字符级：char-level
第2种做法就是把每个`字符(char)`作为最小的划分粒度，将每一个字符的Unicode编码作为一个token id。按照Unicode的编码方式，所有的字符数大概是15.5万。此时Tokenizer可以由下面这互逆函数表达：
$$
\begin{aligned}
&\text{encode: str2chars}() \\
&\text{decode: chars2str}()
\end{aligned}
$$

```python
text = "Hello world, 你好世界!"

char_vocab = list(set(text))
char2id = {ch: ord(ch) for ch in char_vocab}
print(char2id)  # 打印字符词表
# {'l': 108, 'o': 111, '世': 19990, '界': 30028, '好': 22909, '你': 20320, 
#  'H': 72, 'r': 114, ' ': 32, 'd': 100, 'w': 119, ',': 44, '!': 33, 'e': 101}
    
# encode: str -> char_ids
char_ids = [char2id[ch] for ch in text]
print(char_ids)  # 打印字符ID列表
# [72, 101, 108, 108, 111, 32, 119, 111, 114, 108, 
#  100, 44, 32, 20320, 22909, 19990, 30028, 33]

# 编码后的token长度
print(len(char_ids))
# 18

# decode: char_ids -> str
decoded_text = ''.join(chr(id) for id in char_ids)
print(decoded_text)  # 打印解码后的字符串
# Hello world, 你好世界!
```
这样做的好处是词表的大小固定，也不会出现OOV。但是问题是字符只是表示形式的独立单元，字符并没有实际的语义，无法建模token之间的语义关系。

### 3. 词级：word-level
另外一种方式就是把句子中的每个`词(word)`作为最小的划分粒度。此时Tokenizer可以由下面这互逆函数表达：
$$
\begin{aligned}
&\text{encode: str2word_ids}() \\
&\text{decode: word_ids2str}()
\end{aligned}
$$

```python
text = "Hello world, 你好世界!"

words = text.split()  # 按空格分词
word_vocab = list(set(words))
word2id = {word: i for i, word in enumerate(word_vocab)}
id2word = {i: word for word, i in word2id.items()}
print(word2id)  # 打印词表
# {'你好世界!': 0, 'Hello': 1, 'world,': 2}
print(id2word)  # 打印ID到词的映射
# {0: '你好世界!', 1: 'Hello', 2: 'world,'}

# encode: str -> word_ids
word_ids = [word2id[word] for word in words]
print(word_ids)  # 打印词ID列表
# [1, 2, 0]

# 编码后的token长度
print(len(word_ids))
# 3

# decode: word_ids -> str
decoded_text = ' '.join(id2word.get(id, '<UNK>') for id in word_ids)
print(decoded_text)  # 打印解码后的字符串
# Hello world, 你好世界!
```
可以看到，将每一个word作为一个token，可以解决字符级tokenizer无法表达语义信息的问题，但是带来的一个新问题是词表的大小不再是确定的，它的大小依赖于生成词表时所使用的语料库中出现的不同词的个数。第二个问题是如果使用词级的tokenizer编码训练数据，训练得到的模型在用到真实世界中时，如果出现一个不在词表中的新词时，就无法encode，这就是所谓的Out of Vocabulary (OOV) 问题。

可以横向对比一下上面提到的三种tokenizer的表达方式：
<table>
<caption>表 1. 三种不同的Tokenizer对比</caption>
<thead>
    <tr>
        <th>方案</th>
        <th>vocab_size</th>
        <th>同一句话编码得到的token个数</th>
    </tr>
</thead>
<tbody>
<tr>
    <td>byte-level</td>
    <td>256</td>
    <td>最长（例子中是26）</td>
</tr>
<tr>
    <td>char-level</td>
    <td>$\sim$15.5万</td>
    <td>较长（例子中是18）</td>
</tr>
<tr>
    <td>word-level</td>
    <td>没有上限</td>
    <td>最短（例子中是3）</td>
</tr>
</tbody>
</table>

## Byte Pair Encoding (BPE)
BPE算法的提出就是为了解决上述几个方案的问题。BPE是一种`贪心的迭代压缩`方法，它的核心思想用一句话概括是：
> 哪些token经常一起出现，就把那些tokens合并成一个新的token，然后重复这个过程，直到词表的大小符合指定的大小

### BPE的训练
BPE算法核心的步骤就4步：
```python
1. 把语料变成字节序列: ids = bytes(corpus), 词表 = 256个原子token
2. 统计所有相邻的token pair出现的次数: count(ids[i], ids[i+1])
3. 把出现频率做高的pair合并成为新的token (id = 256, 256, ...)
4. 回到第2步，直到完成N次合并之后，词表的大小小于等于期望的vocab_size
```
于是词表的结构就变成了：
$$
\text{vocab_size} = \underbrace{256}_{\text{字节原子token数，兜底}} + \underbrace{N}_{\text{学到的合并，超参数}}
$$
这样做有以下一些好处：
1. 词表的大小可控
2. 高频相邻（语义相关）的token被单独表示，可以减少文本token表示的序列长度
3. 没学过的词自动会被拆分成更小的token，最坏情况会被按字节拆分，永远不会出现OOV的问题

下面给出一个toy example介绍下怎么使用BPE算法训练Tokenizer。

#### 1. 将原始语料转为字节序列
```python
corpus = """语言模型的目标是预测下一个词。大语言模型通过在海量文本上训练获得能力。
训练语言模型需要大量文本数据。模型看到的不是文字，而是 token 序列。
A language model predicts the next token. Language models learn from text.
The model sees tokens, not characters. Training a language model needs data.
大模型的训练分为预训练和微调。预训练让模型学会语言，微调让模型学会对话。
词表越大，序列越短。词表越小，序列越长。这是 tokenizer 的基本权衡。
We train the tokenizer before we train the model. The tokenizer defines
what the model can see. 训练 tokenizer 是训练模型之前的第一步。
"""
byte_ids = list(corpus.encode("utf-8"))
print(f"语料：{len(corpus)}字符 -> {len(byte_ids)}字节")
# 语料：425字符 -> 711字节
```

#### 2. BPE的两个原子操作
```python
def get_pair_count(ids):
    """统计序列中每个相邻pair出现的次数"""
    counts = {}
    for a, b in zip(ids, ids[1:]):
        counts[(a, b)] = counts.get((a, b), 0) + 1
    return counts

def apply_merge(ids, pair, new_id):
    """把序列中所有的pair替换成new_id（单遍扫描）"""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i+1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
```

#### 3. 训练循环
```python
VOCAB_SIZE = 320 # 超参数，指定词表的大小
NUM_MERGES = VOCAB_SIZE - 256

ids = list(byte_ids)  # 复制一份byte_ids用于训练
merges = {}
vocab = {i: bytes([i]) for i in range(256)}

for step in range(NUM_MERGES):
    counts = get_pair_count(ids)
    pair = max(counts, key=counts.get) # 选择出现次数最多的pair
    new_id = 256 + step # 新的token id
    ids = apply_merge(ids, pair, new_id) # 替换pair为新的token
    merges[pair] = new_id
    # 新的token的字符串由pair的两个token的字符串拼接而成的
    vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]

    if step < 5 or step % 16 == 0:
        piece = vocab[new_id].decode("utf-8", errors="replace")
        print(f"merge {step}: {pair} -> {new_id} "
              f"频次{counts[pair]:3d} 内容{piece!r}")
print(f"训练完成，词表大小{len(vocab)}, "
        "语料从{len(byte_ids)}字节 -> {len(ids)}token")

""" 输出如下
merge 0: (32, 116) -> 256 频次 14 内容' t'
merge 1: (227, 128) -> 257 频次 10 内容'�'
merge 2: (257, 130) -> 258 频次 10 内容'。'
merge 3: (232, 174) -> 259 频次  9 内容'�'
merge 4: (232, 175) -> 260 频次  8 内容'�'
merge 16: (256, 111) -> 272 频次  7 内容' to'
merge 32: (105, 110) -> 288 频次  5 内容'in'
merge 48: (275, 105) -> 304 频次  4 内容' tokeni'
训练完成，词表大小320, 语料从711字节 -> 366token
"""
```
从上面的打印结果可以看到合并时token的演化过程：
- 最早的合并大多是汉字的字节碎片（�乱码样子的partial bytes），这是因为汉字占3字节，它的前两个字节是语料里最高频的相邻pair；
- 几步之后，碎片拼成完整汉字（如 模、训），再拼成词（如 模型、训练）；
- 英文侧会看到the、token这类高频片段（注意空格常被并进词的开头）。

这就是BPE的层级涌现：$\text{字节}\rightarrow \text{字} \rightarrow \text{词}$，全部由频率驱动，没有任何语言学规则。

下面把学到的64个新词按照内容长度排序看一下：
```python
learned = [(new_id, vocab[new_id]) for new_id in range(256, VOCAB_SIZE)]
learned.sort(key=lambda kv: -len(kv[1]))

for new_id, b in learned[:12]:
    print(f"id {new_id}: {b.decode('utf-8', errors='replace')!r}")

"""
id 308: '语言模型'
id 307: ' tokenizer '
id 306: ' tokenizer'
id 298: 'e model '
id 305: ' tokeniz'
id 280: 'e model'
id 304: ' tokeni'
id 265: '模型'
id 271: '训练'
id 275: ' token'
id 279: 'e mode'
id 292: '语言'
"""
```

### Tokenizer的使用
训练完成之后，`merges`就是Tokenizer
$$
\text{merges}: \{\text{pair}(a, b): \text{id}\}
$$
词表也可以通过merges导出，重建vocab的算法只有下面两步：
```python
# 初始化256个原子
vocab[i] = bytes([i]) for i in range(0, 256)
```
