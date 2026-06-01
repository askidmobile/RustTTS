
import sys
import gguf

def inspect_gguf(path):
    print(f"Inspecting {path}...")
    try:
        reader = gguf.GGUFReader(path)
        print("Tensors:")
        for i, tensor in enumerate(reader.tensors):
            print(f"  {tensor.name}  {tensor.data.shape}")
            if i > 100: break
    except Exception as e:
        print(f"Error reading GGUF: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inspect_keys.py <gguf_file>")
    else:
        inspect_gguf(sys.argv[1])
