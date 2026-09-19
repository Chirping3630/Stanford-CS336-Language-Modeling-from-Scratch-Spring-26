from cs336_basics.train_bpe import train_bpe
from cs336_basics.tokenizer import gpt2_bytes_to_unicode
import pathlib
import json
import resource

from cs336_basics.tokenizer import Tokenizer
if __name__ == "__main__":
    STORAGE_PATH = (pathlib.Path(__file__).resolve().parent.parent) / "storage"
    VOCAB_PATH = STORAGE_PATH / "tinystories_vocab.json"
    MERGES_PATH = STORAGE_PATH / "tinystories_merges.txt"


    path = (pathlib.Path(__file__).resolve().parent.parent) / "data" / "TinyStoriesV2-GPT4-train.txt"
    dict_of_tokens, merges = train_bpe(path, 10000, ["<|endoftext|>"])
    gpt2_bytes_to_unicode_encoder = lambda x: "".join([gpt2_bytes_to_unicode()[b] for b in x])
    merges_for_print = [(gpt2_bytes_to_unicode_encoder(k), gpt2_bytes_to_unicode_encoder(v))for k, v in merges]
    with open(VOCAB_PATH, "w", encoding="utf-8") as vocab_path:
        json.dump({gpt2_bytes_to_unicode_encoder(v) : k for k, v in dict_of_tokens.items()}, vocab_path, ensure_ascii=False)
    with open(MERGES_PATH, "w", encoding="utf-8") as merges_path:
        for k, v in merges_for_print:
            merges_path.write(f"{k} {v}\n")
    # test
    # tokenizer = Tokenizer.from_files(str(VOCAB_PATH), str(MERGES_PATH), ["<|endoftext|>"])
    # assert tokenizer.vocab == dict_of_tokens
    # assert tokenizer.merges == merges
    # end of test

    v = dict_of_tokens.values()
    longest_token = max(v, key=len)
    print(f"The longest tokens are {[l.decode() for l in v if len(l) == len(longest_token)]}.")
    print(f"peak memory in kilobytes: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}")
