import argparse
import pathlib
import sys

def parse_args():
    parser = argparse.ArgumentParser(
        description="Delete all .pt embeddings from datasets/<dataset>/model_evals/"
    )
    parser.add_argument(
        "--dataset", type=str, required=True,
        help="Name of dataset to wipe embeddings from"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Skip confirmation prompt"
    )
    return parser.parse_args()

def main():
    args = parse_args()

    root = pathlib.Path("datasets") / args.dataset / "models_eval"
    
    if not root.exists():
        print(f"[!] Path does not exist: {root}")
        sys.exit(1)

    pt_files = list(root.glob("*.pt"))

    if not pt_files:
        print(f"[✓] No .pt files found in {root}. Nothing to delete.")
        return

    print(f"[i] Found {len(pt_files)} .pt files in: {root}")

    if not args.force:
        confirm = input("Delete all? Type 'yes' to confirm: ")
        if confirm.lower() != "yes":
            print("Aborted.")
            return

    for f in pt_files:
        f.unlink()

    print(f"[✔] Deleted {len(pt_files)} files.")

if __name__ == "__main__":
    main()