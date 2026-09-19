from __future__ import annotations
from collections.abc import Iterable, Iterator
from cs336_basics.train_bpe import find_chunk_boundaries
import io
import regex as re
import json
from functools import lru_cache

@lru_cache
def gpt2_bytes_to_unicode() -> dict[int, str]:
    """
    Returns a mapping between every possible byte (an integer from 0 to 255) to a
    printable unicode string character representation. This function is taken
    from the GPT-2 code.

    For example, `chr(0)` is `\x00`, which is an unprintable character:

    >>> chr(0)
    '\x00'
    >>> print(chr(0))

    As a result, this function returns a dictionary `d` where `d[0]` returns `Ā`.
    The bytes that are visually printable keep their original string representation [1].
    For example, `chr(33)` returns `!`, and so accordingly `d[33]` returns `!`.
    Note in particular that the space character `chr(32)` becomes `d[32]`, which
    returns 'Ġ'.

    For unprintable characters, the function shifts takes the integer representing
    the Unicode code point of that character (returned by the Python `ord`) function
    and shifts it by 256. For example, `ord(" ")` returns `32`, so the the space character
    ' ' is shifted to `256 + 32`. Since `chr(256 + 32)` returns `Ġ`, we use that as the
    string representation of the space.

    This function can simplify the BPE implementation and makes it slightly easier to
    manually inspect the generated merges after they're serialized to a file.
    """
    # These 188 integers can used as-is, since they are not whitespace or control characters.
    # See https://www.ssec.wisc.edu/~tomw/java/unicode.html.
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    # now get the representations of the other 68 integers that do need shifting
    # each will get mapped chr(256 + n), where n will grow from 0...67 in the loop
    # Get printable representations of the remaining integers 68 integers.
    n = 0
    for b in range(2**8):
        if b not in bs:
            # If this integer isn't in our list of visually-representable
            # charcters, then map it to the next nice character (offset by 256)
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    characters = [chr(n) for n in cs]
    d = dict(zip(bs, characters))
    return d

class Tokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None):
        """ 
        Construct a tokenizer from a given
        vocabulary, list of merges, and (optionally) a list of special tokens. This function should accept
        the following parameters:
        vocab: dict[int, bytes]
        merges: list[tuple[bytes, bytes]]
        special_tokens: list[str] | None = None
        """
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens
        self.inverse_vocab = {}
        for key in self.vocab:
            value = self.vocab[key]
            self.inverse_vocab[value] = key
        self.word_to_bytes = {}


    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):
        """
        Class method that constructs and returns a Tokenizer from a serialized vocabulary and list of merges (in the
        same format that your BPE training code output) and (optionally) a list of special tokens.
        This method should accept the following additional parameters:
        vocab_filepath: str
        merges_filepath: str
        special_tokens: list[str] | None = None
        """
        gpt2_byte_decoder = {v: k for k, v in gpt2_bytes_to_unicode().items()}
        with open(vocab_filepath, encoding="utf8") as vocab_f:
            gpt2_vocab = json.load(vocab_f)
        gpt2_bpe_merges = []
        with open(merges_filepath, encoding="utf8") as f:
            for line in f:
                cleaned_line = line.rstrip()
                if cleaned_line and len(cleaned_line.split(" ")) == 2:
                    gpt2_bpe_merges.append(tuple(cleaned_line.split(" ")))
        # The GPT-2 tokenizer uses a remapped unicode encoding for bytes. Let's
        # just return the original bytes.
        vocab = {
            gpt2_vocab_index: bytes([gpt2_byte_decoder[token] for token in gpt2_vocab_item])
            for gpt2_vocab_item, gpt2_vocab_index in gpt2_vocab.items()
        }
        # If any of the special tokens don't exist in the vocab, append them to the vocab.
        if special_tokens:
            for special_token in special_tokens:
                byte_encoded_special_token = special_token.encode("utf-8")
                if byte_encoded_special_token not in set(vocab.values()):
                    vocab[len(vocab)] = byte_encoded_special_token

        merges = [
            (
                bytes([gpt2_byte_decoder[token] for token in merge_token_1]),
                bytes([gpt2_byte_decoder[token] for token in merge_token_2]),
            )
            for merge_token_1, merge_token_2 in gpt2_bpe_merges
        ]
        return cls(vocab, merges, special_tokens)

    def encode(self, text: str) -> list[int]:
        """
        Encode an input text into a sequence of token IDs.
        """
        str_stream = io.BytesIO(text.encode())
        delimited_str_by_special_tokens = []
        if self.special_tokens is not None:
            chunk_boundaries = find_chunk_boundaries(str_stream, 2000, self.special_tokens[0].encode())
            str_stream.seek(0)
            token_ids = []
            for i, j in zip(chunk_boundaries[:-1], chunk_boundaries[1:]):
                chunk_binary = str_stream.read(j-i)
                chunk = chunk_binary.decode("utf-8")
                sorted_tokens = sorted(self.special_tokens, key=len, reverse=True)
                pattern = "(" + "|".join([re.escape(d) for d in sorted_tokens]) + ")"
                stripped_of_special_tokens = re.split(pattern, chunk)
                delimited_str_by_special_tokens += stripped_of_special_tokens
        else:
            delimited_str_by_special_tokens = [str_stream.read().decode()]

        token_ids = []
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        for piece in delimited_str_by_special_tokens:
            if self.special_tokens is not None and piece in self.special_tokens:
                token_ids.append(self.inverse_vocab[piece.encode()])
                continue
            for word_match in re.finditer(PAT, piece):
                word = word_match.group()
                if word not in self.word_to_bytes:
                    word_bytes = [bytes([l]) for l in word.encode()]
                    for merge in self.merges:
                        if len(word_bytes) == 1:
                            break
                        token1, token2 = merge
                        if token1 not in word_bytes:
                            continue
                        if token2 not in word_bytes:
                            continue
                        new_word_bytes = []
                        i = 0
                        while i < len(word_bytes):
                            if i < len(word_bytes) - 1 and word_bytes[i] == token1 and word_bytes[i + 1] == token2:
                                new_word_bytes.append(token1 + token2)
                                i += 2
                            else:
                                new_word_bytes.append(word_bytes[i])
                                i += 1
                        word_bytes = new_word_bytes
                    self.word_to_bytes[word] = [self.inverse_vocab[token] for token in word_bytes]
                token_ids += self.word_to_bytes[word]
        return token_ids


    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """
        Given an iterable of
        strings (e.g., a Python file handle), return a generator that lazily yields token IDs. This is
        required for memory-efficient tokenization of large files that we cannot directly load into
        memory.
        """
        for s in iterable:
            for t in self.encode(s):
                yield t

    def decode(self, ids: list[int]) -> str:
        """
        Decode a sequence of token IDs into text.
        """
        byte_string = b""
        if ids:
            for i in ids:
                byte_string += self.vocab[i]
            try:
                return byte_string.decode()
            except UnicodeDecodeError:
                return "\uFFFD" * len(byte_string)
        else:
            return ""