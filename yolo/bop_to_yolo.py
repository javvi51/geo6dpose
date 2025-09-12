import argparse
from yolo_utils import generate_folder_tree, generate_yaml, convert_bop

def main():
    parser = argparse.ArgumentParser(description="Convert BOP dataset to YOLO format with optional class filtering.")

    parser.add_argument("--output_dir", type=str, default="yolo/datasets",help="Directory where the YOLO dataset will be created.")
    parser.add_argument("--class_file", type=str, default="bop_generation/models/class_dict_10.txt", help="Path to the class dictionary text file.")
    parser.add_argument("--ignore_classes", type=int, nargs="*", default=[0, 9, 10], help="List of class IDs to ignore (e.g. 0 9 10).")
    parser.add_argument("--train_dir", type=str, default="datasets/three_dof/bop_dataset", help="Path to the training dataset.")
    parser.add_argument("--val_dir", type=str, default="datasets/three_dof/bop_dataset", help="Path to the validation dataset.")

    args = parser.parse_args()

    ignore_classes = set(args.ignore_classes)
    generate_folder_tree(args.output_dir)
    generate_yaml(output_path=f"{args.output_dir}/dataset.yaml", class_file=args.class_file, ignore_classes=ignore_classes)

    convert_bop(args.train_dir, args.output_dir, 'train', ignore_classes)
    convert_bop(args.val_dir, args.output_dir, 'val', ignore_classes)

if __name__ == "__main__":
    main()
