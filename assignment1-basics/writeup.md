# 2 Byte-Pair Encoding (BPE) Tokenizer

## 2.1 The Unicode Standard

Problem (unicode1): Understanding Unicode (1 point)

(a) '\x00'

(b) \_\_repr\_\_() returns "'\\x00'", print prints nothing.

(c) \_\_repr\_\_() style "'\x00'" is used in REPL mode. Nothing is printed in print.

## 2.2 Unicode Encodings

Problem (unicode2): Unicode Encodings (3 points)

(a) UTF-32 is space-inefficient. So does UTF-16 for Latin characters.

(b) Example:"我"

     Explanation: not all characters takes exactly one byte in UTF-8 representation.

(c) Example:0xfcfc

     Explanation: The bytes cannot start with 1111110.

## 2.5 Experimenting with BPE Tokenizer Training

Problem (train_bpe_tinystories):BPE Training on TinyStories (2 points)

(a) 4 minutes and 25 seconds. 72356 KB. The longest tokens are ' accomplishment', ' disappointment' and ' responsibility'. They all make sense.

(b) train_bpe takes 82 per cent of the time, taking 295.551 seconds out of 360.060 seconds. Match.group takes 41.9 seconds, and finditer 15.7 seconds, max 4.0 seconds.

Problem (train_bpe_expts_owt):BPE Training on OpenWebText (2 points)

(a) 6 minutes and 18 seconds. 20795356 KB. The longest tokens are ["b'ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ'", "b'----------------------------------------------------------------'"]. b'----------------------------------------------------------------' is a separator line common in web pages, and makes sense. b'ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ' is corrupted text, and a tokenizer learning a token for it shows that OpenWebText isn't clean.

(b) In Tinystories, personal names like "Tilly" appear frequently in the vocabulary. In  OWT, there are relatively more demonyms like " Iranians" and toponyms like " Baltimore", and also corrupted bytes like b'ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ'. Using TinyStories' tokenizer on web text makes fewer bytes per token, as the tokenizer would decompose many words into smaller tokens.

# 3 Transformer Language Model Architecture

## 3.5 The Full Transformer LM

Problem (transformer_accounting): Transformer LM resource accounting (5 points)

(a) 2* vocab_size * d_model + 4 * d_model ** 2 * num_layers+ d_model * 2 * num_layers + d_ff * d_model * 3 * num_layers+ d_model = `1640452800`parameters. `6561811200` bytes, namely 6.11GiB.

(b) multi-head attention: (4 * context_length ** 2 * d_model + 8 * context_length * d_model ** 2) * num_layers

    feed-forward: 6* d_ff * d_model * context_length * num_layers

    output embedding: 2 * d_model * vocab_size * context_length

    So the answer is

    multi-head attention:`1328755507200` , 38%

    feed-forward:`2023332249600`, 57%

    output embedding:`164682137600`, 5%

    total:`3516769894400`

(c) feed-forward network

(d) GPT-2 small:

multi-head attention:`96636764160,`33%

feed-forward:`115964116992`, 40%

output embedding:`79047426048`, 27%

GPT-2 medium:

multi-head attention:`309237645312,`37%

feed-forward:`415538085888`, 50%

output embedding:`105396568064`, 13%

GPT-2 large:

multi-head attention:`676457349120,`38%

feed-forward:`960327843840`, 54%

output embedding:`131745710080`, 7%

The feed-forward share keeps increasing and takes most of FLOPs as the model grows larger. The multi-head attention share increases mildly. The output embedding share keeps decreasing.

(e) multi-head attention:`98569499443200` , 74%

    feed-forward:`32373315993600`, 24%

    output embedding:`2634914201600`, 2%

    total:`133577729638400`

Total FLOP count becomes roughly 38 times the original one. multi-head attention takes nearly 3 quarters of total FLOPs.

# 4 Training a Transformer LM

## 4.2 The SGD Optimizer

Problem (learning_rate_tuning):Tuning the learning rate (1 point)

=======================1=========================
32.5851936340332
31.294818878173828
30.41592788696289
29.717557907104492
29.126178741455078
28.607484817504883
28.142234802246094
27.718372344970703
27.327756881713867
26.9646053314209
=======================1e1=========================
26.62459945678711
17.03974723815918
12.56097412109375
9.827620506286621
7.9603729248046875
6.600060939788818
5.5662760734558105
4.7565412521362305
4.107647895812988
3.5782175064086914
=======================1e2=========================
3.1399176120758057
3.1399173736572266
0.5387246608734131
0.012892893515527248
1.616762226670825e-17
1.8019818159268293e-19
6.067906975798477e-21
3.614693953661222e-22
3.100918186203895e-23
3.445464782814479e-24
=======================1e3=========================
4.6544420433656715e-25
1.6802532808460918e-22
2.9020623665051427e-20
3.2282342610930978e-18
2.614869323419442e-16
1.650282083838668e-14
8.472008359607097e-13
3.645020396625398e-11
1.3434768852960133e-09
4.3140538252828264e-08

When lr=1e1, the loss decays faster. When lr = 1e2 or 1e3, it diverges.

## 4.3 AdamW

Problem (adamw_accounting):Resource accounting for training with AdamW (2 points)

(a)
