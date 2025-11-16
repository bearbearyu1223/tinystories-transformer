import regex as re
import pickle
from typing import Iterator, Iterable
from cs336_basics.bpe import GPT2_SPLIT_PATTERN

class Tokenizer:
    """BPE Tokenizer that encodes text to integer IDs and decodes back to text."""
    
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] = None):
        """
        Initialize tokenizer with vocabulary, merges, and optional special tokens.
        
        Args:
            vocab: Mapping from token IDs to byte sequences
            merges: List of BPE merge rules (pairs of byte sequences)
            special_tokens: Optional list of special tokens to add to vocabulary
        """
        self.vocab = vocab.copy()
        self.merges = merges.copy()
        self.special_tokens = special_tokens or []
        
        # Create reverse vocab for decoding (bytes -> token_id)
        self.byte_to_id = {v: k for k, v in self.vocab.items()}
        
        # Add special tokens if provided
        if special_tokens:
            next_id = max(self.vocab.keys()) + 1 if self.vocab else 256
            for token in special_tokens:
                token_bytes = token.encode('utf-8')
                if token_bytes not in self.byte_to_id:
                    self.vocab[next_id] = token_bytes
                    self.byte_to_id[token_bytes] = next_id
                    next_id += 1
        
        # Build merge lookup for efficient encoding with merge order priority
        self.merge_rules = {}
        for merge_idx, (left_bytes, right_bytes) in enumerate(self.merges):
            left_id = self.byte_to_id[left_bytes]
            right_id = self.byte_to_id[right_bytes]
            merged_bytes = left_bytes + right_bytes
            merged_id = self.byte_to_id[merged_bytes]
            self.merge_rules[(left_id, right_id)] = (merged_id, merge_idx)
        
        # Create special token regex pattern
        if self.special_tokens:
            # Sort by length descending to match longer tokens first
            sorted_special_tokens = sorted(self.special_tokens, key=len, reverse=True)
            escaped_tokens = [re.escape(token) for token in sorted_special_tokens]
            self.special_pattern = '(' + '|'.join(escaped_tokens) + ')'
        else:
            self.special_pattern = None
    
    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] = None):
        """
        Construct and return a Tokenizer from serialized vocabulary and merges files.
        
        Args:
            vocab_filepath: Path to the serialized vocabulary file
            merges_filepath: Path to the serialized merges file
            special_tokens: Optional list of special tokens
            
        Returns:
            Tokenizer instance
        """
        with open(vocab_filepath, 'rb') as f:
            vocab = pickle.load(f)
        
        with open(merges_filepath, 'rb') as f:
            merges = pickle.load(f)
        
        return cls(vocab, merges, special_tokens)
    
    def _apply_bpe(self, word_tokens: list[int]) -> list[int]:
        """
        Apply BPE merges to a sequence of token IDs.
        
        Args:
            word_tokens: List of token IDs representing a word
            
        Returns:
            List of token IDs after applying BPE merges
        """
        if len(word_tokens) < 2:
            return word_tokens
        
        while True:
            # Find all possible pairs and their positions with merge order
            pairs = []
            for i in range(len(word_tokens) - 1):
                pair = (word_tokens[i], word_tokens[i + 1])
                if pair in self.merge_rules:
                    merged_id, merge_idx = self.merge_rules[pair]
                    pairs.append((i, pair, merged_id, merge_idx))
            
            if not pairs:
                break
            
            # Apply the merge with the lowest index (earliest in training order)
            pairs.sort(key=lambda x: x[3])  # Sort by merge_idx
            pos, pair, merged_id, _ = pairs[0]
            
            # Replace the pair with the merged token
            new_tokens = word_tokens[:pos] + [merged_id] + word_tokens[pos + 2:]
            word_tokens = new_tokens
        
        return word_tokens
    
    def encode(self, text: str) -> list[int]:
        """
        Encode an input text into a sequence of token IDs.
        
        Args:
            text: Input text to encode
            
        Returns:
            List of token IDs
        """
        token_ids = []
        
        # Handle special tokens first
        if self.special_pattern:
            # Split text by special tokens, keeping the special tokens
            parts = re.split(self.special_pattern, text)
            
            for part in parts:
                if not part:  # Skip empty parts
                    continue
                
                # Check if this part is a special token
                if part in self.special_tokens:
                    # Add the special token ID
                    special_bytes = part.encode('utf-8')
                    special_id = self.byte_to_id[special_bytes]
                    token_ids.append(special_id)
                else:
                    # Process regular text with BPE
                    token_ids.extend(self._encode_regular_text(part))
        else:
            # No special tokens, process the entire text
            token_ids.extend(self._encode_regular_text(text))
        
        return token_ids
    
    def _encode_regular_text(self, text: str) -> list[int]:
        """
        Encode regular text (no special tokens) using BPE.
        
        Args:
            text: Regular text to encode
            
        Returns:
            List of token IDs
        """
        token_ids = []
        
        # Apply GPT-2 regex pattern for pre-tokenization
        for match in re.finditer(GPT2_SPLIT_PATTERN, text):
            token_text = match.group()
            token_bytes = token_text.encode('utf-8')
            
            # Convert bytes to initial token IDs (byte-level)
            word_tokens = [self.byte_to_id.get(bytes([b]), b) for b in token_bytes]
            
            # Apply BPE merges
            merged_tokens = self._apply_bpe(word_tokens)
            token_ids.extend(merged_tokens)
        
        return token_ids
    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """
        Given an iterable of strings, return a generator that lazily yields token IDs.
        This is memory-efficient for tokenizing large files.
        
        Args:
            iterable: Iterable of strings (e.g., file handle)
            
        Yields:
            Token IDs one at a time
        """
        for text in iterable:
            token_ids = self.encode(text)
            for token_id in token_ids:
                yield token_id
    
    def decode(self, ids: list[int]) -> str:
        """
        Decode a sequence of token IDs back into text.
        
        Args:
            ids: List of token IDs to decode
            
        Returns:
            Decoded text string
        """
        byte_sequences = []
        for token_id in ids:
            if token_id in self.vocab:
                byte_sequences.append(self.vocab[token_id])
            else:
                # Handle unknown token IDs by treating them as raw bytes
                byte_sequences.append(bytes([token_id]))
        
        # Concatenate all byte sequences and decode to string
        all_bytes = b''.join(byte_sequences)
        return all_bytes.decode('utf-8', errors='replace')