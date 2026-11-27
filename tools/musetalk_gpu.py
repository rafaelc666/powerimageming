#!/mnt/hd1/_IA/venvs/airllm/bin/python
import sys, json, torch

def main():
    out_path = sys.argv[2]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = {"device": str(device), "cuda": torch.cuda.is_available()}
    with open(out_path, "w") as f:
        json.dump(result, f)
    print("ok", device)

if __name__ == "__main__":
    main()
