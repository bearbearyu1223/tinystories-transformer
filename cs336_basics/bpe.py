import regex as re
import os
import multiprocessing as mp
from collections import defaultdict
import psutil

# Simplified GPT-2-style regex pattern for pre-tokenization (using standard re module)
GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def find_chunk_boundaries(f, num_processes, special_token_bytes):
    """
    Find chunk boundaries in a file aligned with special tokens.

    Args:
        f: Open file handle
        num_processes: Number of processes/chunks
        special_token_bytes: Special token as bytes to align boundaries

    Returns:
        List of byte positions for chunk boundaries
    """
    # Get file size
    f.seek(0, os.SEEK_END)
    file_size = f.tell()
    f.seek(0)

    # Calculate approximate chunk size
    chunk_size = file_size // num_processes

    boundaries = [0]

    # Find boundaries aligned with special tokens
    for i in range(1, num_processes):
        # Start at approximate boundary
        target_pos = i * chunk_size
        f.seek(target_pos)

        # Read ahead to find next occurrence of special token
        search_window = min(chunk_size, file_size - target_pos)
        data = f.read(search_window)

        # Find the special token in the data
        idx = data.find(special_token_bytes)

        if idx != -1:
            # Align boundary after the special token
            boundary_pos = target_pos + idx + len(special_token_bytes)
        else:
            # If no special token found, use approximate position
            boundary_pos = target_pos

        boundaries.append(boundary_pos)

    # Add final boundary
    boundaries.append(file_size)

    return boundaries

def process_chunk(args):
    """Process a chunk of the file and return word counts."""
    start, end, input_path, special_tokens = args
    word_counts = defaultdict(int)
    
    with open(input_path, 'rb') as f:
        f.seek(start)
        chunk = f.read(end - start).decode('utf-8', errors='ignore')
        
        # Split on special tokens to prevent merging across boundaries
        if special_tokens:
            pattern = '|'.join(re.escape(token) for token in special_tokens)
            text_segments = re.split(f'({pattern})', chunk)
        else:
            text_segments = [chunk]
        
        for segment in text_segments:
            if segment in special_tokens:
                continue  # Skip special tokens during counting
                
            # Apply GPT-2 regex pattern
            for match in re.finditer(GPT2_SPLIT_PATTERN, segment):
                token_text = match.group()
                token_bytes = tuple(token_text.encode('utf-8'))
                word_counts[token_bytes] += 1
    
    return word_counts


def train_bpe_tokenizer(input_path: str, vocab_size: int, special_tokens: list[str], verbose: bool = True, use_multiprocessing: bool = True) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Train a byte-level Byte Pair Encoding (BPE) tokenizer from a text file.
    
    Args:
        input_path: Path to the input text file containing BPE tokenizer training data
        vocab_size: Maximum size of the final vocabulary (includes initial bytes + special tokens + merges)
        special_tokens: List of special token strings to include in vocabulary
        verbose: Whether to print training progress information
        
    Returns:
        vocab: Complete tokenizer vocabulary mapping token IDs to byte sequences
        merges: Ordered list of BPE merge operations performed during training
    """
    import time
    
    # Initialize profiling
    process = psutil.Process()
    training_start_time = time.time()
    initial_memory = process.memory_info().rss / (1024 * 1024)  # MB
    peak_memory = initial_memory
    
    def update_memory_stats():
        nonlocal peak_memory
        current_memory = process.memory_info().rss / (1024 * 1024)  # MB
        peak_memory = max(peak_memory, current_memory)
        return current_memory
    
    if verbose:
        print(f"=== BPE TRAINING PROFILER STARTED ===")
        print(f"Input file: {input_path}")
        print(f"Target vocab size: {vocab_size:,}")
        print(f"Initial memory usage: {initial_memory:.2f} MB")
        if os.path.exists(input_path):
            file_size = os.path.getsize(input_path)
            print(f"Input file size: {file_size / (1024**3):.2f} GB ({file_size:,} bytes)")
        print(f"Starting time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 60)
    
    # Initialize vocabulary with bytes 0-255
    vocab = {i: bytes([i]) for i in range(256)}
    next_id = 256
    
    # Add special tokens to vocabulary
    for token in special_tokens:
        token_bytes = token.encode('utf-8')
        vocab[next_id] = token_bytes
        next_id += 1
    
    if verbose:
        if use_multiprocessing:
            print("Step 1: Setting up parallel processing...")
        else:
            print("Step 1: Processing file (single-threaded)...")

    # Get chunk boundaries for multiprocessing
    if use_multiprocessing:
        num_processes = mp.cpu_count()
        if verbose:
            print(f"Using {num_processes} processes for parallel tokenization")
    else:
        num_processes = 1
        if verbose:
            print("Using single process (multiprocessing disabled for small file)")
    
    with open(input_path, 'rb') as f:
        if special_tokens:
            # Use first special token for chunking boundaries
            if verbose:
                print(f"Finding chunk boundaries aligned with special token: {special_tokens[0]}")
            boundaries = find_chunk_boundaries(f, num_processes, special_tokens[0].encode('utf-8'))
        else:
            # Use simple chunking without special token alignment
            f.seek(0, os.SEEK_END)
            file_size = f.tell()
            chunk_size = file_size // num_processes
            boundaries = [i * chunk_size for i in range(num_processes + 1)]
            boundaries[-1] = file_size
            if verbose:
                print(f"File size: {file_size:,} bytes, chunk size: {chunk_size:,} bytes")
    
    if verbose:
        print(f"Created {len(boundaries)-1} chunks for processing")
        print("\nStep 2: Pre-tokenizing text corpus...")
        print(f"Starting parallel processing at {time.strftime('%H:%M:%S')}")
    
    # Process chunks in parallel
    chunk_args = []
    total_bytes_to_process = 0
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        chunk_args.append((start, end, input_path, special_tokens))
        total_bytes_to_process += (end - start)
    
    if verbose:
        print(f"Total data to process: {total_bytes_to_process / (1024**2):.2f} MB across {len(chunk_args)} chunks")
        print(f"Average chunk size: {total_bytes_to_process / len(chunk_args) / (1024**2):.2f} MB")
    
    start_time = time.time()
    if use_multiprocessing and num_processes > 1:
        with mp.Pool(processes=num_processes) as pool:
            chunk_results = pool.map(process_chunk, chunk_args)
    else:
        # Single-threaded processing
        chunk_results = [process_chunk(args) for args in chunk_args]
    tokenization_time = time.time() - start_time
    current_memory = update_memory_stats()
    
    if verbose:
        throughput_mb_per_sec = (total_bytes_to_process / (1024**2)) / tokenization_time
        print(f"Pre-tokenization completed in {tokenization_time:.2f} seconds")
        print(f"Throughput: {throughput_mb_per_sec:.2f} MB/s")
        print(f"Memory after tokenization: {current_memory:.2f} MB (peak so far: {peak_memory:.2f} MB)")
    
    # Merge results from all chunks
    if verbose:
        print(f"Merging results from {len(chunk_results)} chunks...")
    
    merge_start_time = time.time()
    word_counts = defaultdict(int)
    total_tokens = 0
    for i, chunk_result in enumerate(chunk_results):
        if verbose and len(chunk_results) > 4 and (i + 1) % max(1, len(chunk_results) // 4) == 0:
            print(f"  Processed {i + 1}/{len(chunk_results)} chunks...")
        for word, count in chunk_result.items():
            word_counts[word] += count
            total_tokens += count
    
    merge_time = time.time() - merge_start_time
    current_memory = update_memory_stats()
    if verbose:
        print(f"Chunk merging completed in {merge_time:.2f} seconds")
        print(f"Found {len(word_counts):,} unique word types")
        print(f"Total token count: {total_tokens:,}")
        print(f"Memory after word counting: {current_memory:.2f} MB (peak so far: {peak_memory:.2f} MB)")
        print(f"Most common words:")
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        for i, (word_bytes, count) in enumerate(sorted_words[:5]):
            try:
                word_str = bytes(word_bytes).decode('utf-8', errors='replace')
                print(f"  {i+1}. '{word_str}' -> {count:,} times")
            except:
                print(f"  {i+1}. {word_bytes} -> {count:,} times")
    
    # Convert to working format for BPE (list of byte values)
    word_freq = {}
    for word_bytes, freq in word_counts.items():
        word_tokens = list(word_bytes)  # Convert to list of ints
        word_freq[tuple(word_tokens)] = freq
    
    merges = []
    pair_index = {}  # Efficient indexing for pair counting
    
    def update_pair_index(word_freq, pair_index):
        """Update the pair index for efficient counting."""
        pair_index.clear()
        for word, freq in word_freq.items():
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                if pair not in pair_index:
                    pair_index[pair] = []
                pair_index[pair].append((word, i, freq))
    
    def count_pairs(pair_index):
        """Count pair frequencies efficiently using the index."""
        pair_counts = defaultdict(int)
        for pair, occurrences in pair_index.items():
            total_count = sum(freq for _, _, freq in occurrences)
            pair_counts[pair] = total_count
        return pair_counts
    
    # BPE training loop
    target_merges = vocab_size - len(vocab)
    
    current_memory = update_memory_stats()
    if verbose:
        print(f"\nStep 3: Training BPE with {target_merges:,} merges...")
        print(f"Initial vocabulary size: {len(vocab)} (256 bytes + {len(special_tokens)} special tokens)")
        print(f"Memory before BPE training: {current_memory:.2f} MB (peak so far: {peak_memory:.2f} MB)")
        print("=" * 60)
    
    bpe_start_time = time.time()
    
    for merge_num in range(target_merges):
        merge_step_start = time.time()
        
        # Update pair index
        update_pair_index(word_freq, pair_index)
        
        # Count pairs efficiently
        pair_counts = count_pairs(pair_index)
        
        if not pair_counts:
            if verbose:
                print(f"No more pairs to merge at step {merge_num + 1}")
            break
            
        # Find most frequent pair (with deterministic tiebreaking)
        # When there's a tie in frequency, use lexicographic comparison of (left_bytes, right_bytes)
        best_pair = max(pair_counts.items(), key=lambda x: (x[1], vocab[x[0][0]], vocab[x[0][1]]))[0]
        best_count = pair_counts[best_pair]
        
        # Create new token for merge
        new_token_id = next_id
        next_id += 1
        
        # Get the byte sequences for the tokens being merged
        left_bytes = vocab[best_pair[0]]
        right_bytes = vocab[best_pair[1]]
        
        # Record merge as byte sequences
        merges.append((left_bytes, right_bytes))
        
        # Update vocabulary - merge the two byte sequences
        vocab[new_token_id] = left_bytes + right_bytes
        
        # Update word frequencies by applying merge
        new_word_freq = {}
        
        for word, freq in word_freq.items():
            new_word = []
            i = 0
            while i < len(word):
                if (i < len(word) - 1 and 
                    word[i] == best_pair[0] and 
                    word[i + 1] == best_pair[1]):
                    new_word.append(new_token_id)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            
            new_word_tuple = tuple(new_word)
            if new_word_tuple in new_word_freq:
                new_word_freq[new_word_tuple] += freq
            else:
                new_word_freq[new_word_tuple] = freq
        
        word_freq = new_word_freq
        merge_step_time = time.time() - merge_step_start
        
        # Update memory stats periodically
        if (merge_num + 1) % 100 == 0:
            update_memory_stats()
        
        # Progress logging
        if verbose:
            if (merge_num + 1) % 100 == 0 or merge_num < 10 or (merge_num + 1) % 1000 == 0:
                current_memory = update_memory_stats()
                try:
                    left_str = left_bytes.decode('utf-8', errors='replace')
                    right_str = right_bytes.decode('utf-8', errors='replace')
                    merged_str = (left_bytes + right_bytes).decode('utf-8', errors='replace')
                    print(f"Merge {merge_num + 1:4d}/{target_merges}: "
                          f"'{left_str}' + '{right_str}' -> '{merged_str}' "
                          f"(freq: {best_count:,}, time: {merge_step_time:.3f}s, mem: {current_memory:.1f}MB)")
                except:
                    print(f"Merge {merge_num + 1:4d}/{target_merges}: "
                          f"{left_bytes} + {right_bytes} -> {left_bytes + right_bytes} "
                          f"(freq: {best_count:,}, time: {merge_step_time:.3f}s, mem: {current_memory:.1f}MB)")
    
    bpe_time = time.time() - bpe_start_time
    total_training_time = time.time() - training_start_time
    final_memory = update_memory_stats()
    
    if verbose:
        print("=" * 60)
        print(f"BPE training completed in {bpe_time:.2f} seconds")
        print(f"Final vocabulary size: {len(vocab)}")
        print(f"Total merges performed: {len(merges)}")
        
        # Show compression statistics
        if word_counts:
            original_tokens = sum(len(bytes(word_bytes)) for word_bytes, count in word_counts.items() for _ in range(count))
            compressed_tokens = sum(len(word) for word, count in word_freq.items() for _ in range(count))
            compression_ratio = original_tokens / compressed_tokens if compressed_tokens > 0 else 1.0
            print(f"Compression ratio: {compression_ratio:.2f}x (from {original_tokens:,} to {compressed_tokens:,} tokens)")
        
        print("=" * 60)
        print("=== PROFILING RESULTS ===")
        print(f"TOTAL TRAINING TIME: {total_training_time / 3600:.4f} hours ({total_training_time:.2f} seconds)")
        print(f"BPE phase time: {bpe_time / 3600:.4f} hours ({bpe_time:.2f} seconds)")
        print(f"Tokenization time: {tokenization_time / 3600:.4f} hours ({tokenization_time:.2f} seconds)")
        print(f"PEAK MEMORY USAGE: {peak_memory / 1024:.3f} GB ({peak_memory:.2f} MB)")
        print(f"Final memory usage: {final_memory / 1024:.3f} GB ({final_memory:.2f} MB)")
        print(f"Memory increase: {(peak_memory - initial_memory):.2f} MB")
        print(f"End time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 60)
    
    return vocab, merges


def save_tokenizer(vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], 
                  vocab_path: str, merges_path: str):
    """Save vocabulary and merges to disk files."""
    import pickle
    
    # Save vocabulary 
    with open(vocab_path, 'wb') as f:
        pickle.dump(vocab, f)
    
    # Save merges
    with open(merges_path, 'wb') as f:
        pickle.dump(merges, f)


def load_tokenizer(vocab_path: str, merges_path: str) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Load vocabulary and merges from disk files."""
    import pickle
    
    with open(vocab_path, 'rb') as f:
        vocab = pickle.load(f)
    
    with open(merges_path, 'rb') as f:
        merges = pickle.load(f)
    
    return vocab, merges