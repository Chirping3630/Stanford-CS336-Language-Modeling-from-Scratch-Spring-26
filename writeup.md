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
