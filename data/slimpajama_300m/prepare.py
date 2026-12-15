import os
import numpy as np
import tiktoken
from datasets import load_dataset

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
VAL_TOKENS = 20_000_000
TRAIN_TOKENS = 310_000_000
TOTAL_TOKENS = VAL_TOKENS + TRAIN_TOKENS
CHUNK_SIZE = 1_000_000


def main():
    print(f"Streaming DKYoon/SlimPajama-6B to {DATA_DIR}...")
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    val_path = os.path.join(DATA_DIR, "val.bin")
    train_path = os.path.join(DATA_DIR, "train.bin")
    if os.path.exists(train_path) and os.path.exists(val_path):
        print("Dataset binaries already exist. Skipping extraction.")
        return

    val_tmp = f"{val_path}.tmp"
    train_tmp = f"{train_path}.tmp"
    dataset = load_dataset("DKYoon/SlimPajama-6B", split="train", streaming=True)

    tokens_written = 0
    buffer = []
    current_target = "val"
    f_out = open(val_tmp, "wb")

    try:
        for example in dataset:
            tokens = enc.encode_ordinary(example["text"])
            tokens.append(eot)
            buffer.extend(tokens)
            while len(buffer) >= CHUNK_SIZE:
                chunk = np.array(buffer[:CHUNK_SIZE], dtype=np.uint16)
                buffer = buffer[CHUNK_SIZE:]
                f_out.write(chunk.tobytes())
                tokens_written += CHUNK_SIZE

                if current_target == "val" and tokens_written >= VAL_TOKENS:
                    f_out.close()
                    os.replace(val_tmp, val_path)
                    print(f"Validation complete: {tokens_written:,} tokens written to val.bin.")
                    current_target = "train"
                    tokens_written = 0
                    f_out = open(train_tmp, "wb")
                    continue

                if current_target == "train" and tokens_written >= TRAIN_TOKENS:
                    break

                if tokens_written > 0 and tokens_written % 10_000_000 == 0:
                    target_total = TRAIN_TOKENS if current_target == "train" else VAL_TOKENS
                    print(f"Target: {current_target} | Tokens written: {tokens_written:,} / {target_total:,}")

            if current_target == "train" and tokens_written >= TRAIN_TOKENS:
                break

        if len(buffer) > 0 and current_target == "train" and tokens_written < TRAIN_TOKENS:
            remainder = np.array(buffer[:(TRAIN_TOKENS - tokens_written)], dtype=np.uint16)
            f_out.write(remainder.tobytes())
            tokens_written += len(remainder)

        if not f_out.closed:
            f_out.close()
        if current_target == "train" and tokens_written >= TRAIN_TOKENS:
            os.replace(train_tmp, train_path)
            print(f"Train complete: {tokens_written:,} tokens written to train.bin.")
        print("SlimPajama extraction complete.")
    finally:
        if not f_out.closed:
            f_out.close()


if __name__ == "__main__":
    main()
