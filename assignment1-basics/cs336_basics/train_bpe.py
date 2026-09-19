import os
from typing import BinaryIO
import regex as re
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import itertools
import time
import heapq

def divide_a_chunk(pair, file_path, special_tokens,PAT):
    with open(file_path, "rb") as file_stream:
        i, j = pair
        file_stream.seek(i)
        chunk_binary = file_stream.read(j-i)
        chunk = chunk_binary.decode("utf-8")
        pattern = "|".join([re.escape(d) for d in special_tokens])
        stripped_of_special_tokens = re.split(pattern, chunk)
        word_count = {}
        for piece in stripped_of_special_tokens:
            for word_match in PAT.finditer(piece):
                word = word_match.group()
                if word in word_count:
                    word_count[word] += 1
                else:
                    word_count[word] = 1
        return Counter(word_count)

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    with open(input_path, "rb") as file_stream:
        vocab_list = [special_token.encode() for special_token in special_tokens] + [bytes([n]) for n in range(256)]
        chunk_boundaries = find_chunk_boundaries(file_stream, 2000, special_tokens[0].encode())
    PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
    with ProcessPoolExecutor(max_workers=32) as executor:
        times = len(chunk_boundaries) - 1
        results = executor.map(divide_a_chunk, zip(chunk_boundaries[:-1], chunk_boundaries[1:]), itertools.repeat(input_path, times), itertools.repeat(special_tokens, times), itertools.repeat(PAT, times))
    word_count_Counter = Counter()
    for c in results:
        word_count_Counter.update(c)
    word_count = dict(word_count_Counter)
    tuple_count = [[tuple(bytes([l]) for l in word.encode()) , number] for (word, number) in word_count.items()]
    num_of_pretokens = len(tuple_count)
    merges = []
    index = {}
    pair_to_collection_index = {}
    for m in range(num_of_pretokens):
        tuple_tokens_and_number = tuple_count[m]
        tuple_tokens = tuple_tokens_and_number[0]
        len_tuple_tokens = len(tuple_tokens)
        i = 0
        while i < len_tuple_tokens - 1:
            token_pair = (tuple_tokens[i], tuple_tokens[i + 1])
            if token_pair in index:
                index[token_pair] += tuple_tokens_and_number[1]
                pair_to_collection_index[token_pair].add(m)
            else:
                index[token_pair] = tuple_tokens_and_number[1]
                pair_to_collection_index[token_pair] = {m}
            i += 1
    key=lambda x:(-x[1], [-l for l in x[0][0]] + [1], [-l for l in x[0][1]] + [1])
    back_to_token = lambda k: bytes([-l for l in k][:-1])
    heap = [key(x) for x in index.items()]
    heapq.heapify(heap)
    min_time = 0
    update_time = 0
    while len(vocab_list) < vocab_size:
        if not index:
            break
        start_time = time.perf_counter()
        while True:
            (count_inversed, token1_inversed, token2_inversed) = heapq.heappop(heap)
            token1 = back_to_token(token1_inversed)
            token2 = back_to_token(token2_inversed)
            count = -count_inversed
            if (token1, token2) in index and index[(token1, token2)] == count:
                break
        end_time = time.perf_counter()
        min_time += end_time - start_time
        start_time = time.perf_counter()
        merges.append((token1, token2))
        vocab_list.append(token1 + token2)
        occurences = pair_to_collection_index[(token1, token2)].copy()
        index_change = {}
        for m in occurences:
            tuple_tokens = tuple_count[m][0]
            len_tuple_tokens = len(tuple_tokens)
            new_list = []
            i = 0
            while i < len_tuple_tokens:
                if i < len_tuple_tokens - 1 and tuple_tokens[i] == token1 and tuple_tokens[i + 1] == token2:
                    new_list.append(token1 + token2)
                    i += 2
                else:
                    new_list.append(tuple_tokens[i])
                    i += 1
            tuple_count[m][0] = tuple(new_list)
            len_new_list = len(new_list)
            token3 = token1 + token2
            i = 0
            while i < len_tuple_tokens - 1:
                if tuple_tokens[i] in (token1, token2, token3) or tuple_tokens[i + 1] in (token1, token2, token3):
                    if (tuple_tokens[i], tuple_tokens[i + 1]) in index_change:
                        index_change[(tuple_tokens[i], tuple_tokens[i + 1])] -= tuple_count[m][1]
                    else:
                        index_change[(tuple_tokens[i], tuple_tokens[i + 1])] = -tuple_count[m][1]
                    if m in pair_to_collection_index[(tuple_tokens[i], tuple_tokens[i + 1])]:
                        pair_to_collection_index[(tuple_tokens[i], tuple_tokens[i + 1])].remove(m)
                i += 1
            i = 0
            while i < len_new_list - 1:
                if new_list[i] in (token1, token2, token3) or new_list[i + 1] in (token1, token2, token3):
                    if (new_list[i], new_list[i + 1]) in index_change:
                        index_change[(new_list[i], new_list[i + 1])] += tuple_count[m][1]
                        pair_to_collection_index[(new_list[i], new_list[i + 1])].add(m)
                    else:
                        index_change[(new_list[i], new_list[i + 1])] = tuple_count[m][1]
                    if (new_list[i], new_list[i + 1]) in pair_to_collection_index:
                        pair_to_collection_index[(new_list[i], new_list[i + 1])].add(m)
                    else:
                        pair_to_collection_index[(new_list[i], new_list[i + 1])] = {m}
                i += 1
        for pair in index_change:
            if pair in index:
                index[pair] += index_change[pair]
            else:
                index[pair] = index_change[pair]
            if index[pair] == 0:
                del index[pair]
                continue
            heapq.heappush(heap, key([pair, index[pair]]))
        end_time = time.perf_counter()
        update_time += end_time - start_time
    print(f"min takes {min_time} seconds, and update takes {update_time} seconds.")
    return(dict(zip(range(len(vocab_list)), vocab_list)), merges)