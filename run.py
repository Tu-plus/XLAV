"""Command-line entry points. Importing this file never trains a model."""
import argparse
from experiment import CFG, MODEL_SPECS, run_experiment


def main():
    parser = argparse.ArgumentParser(description="Shared CIFAR experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--models", nargs="+", choices=list(MODEL_SPECS), default=["tiny_cnn"])
    train.add_argument("--seeds", nargs="+", type=int, default=[0])
    train.add_argument("--dataset", choices=["cifar10", "cifar100"], default=CFG["dataset"])
    train.add_argument("--subset", type=int, default=CFG["subset"], help="0 = all training-split images")
    for key in ("epochs", "batch", "num_workers"):
        train.add_argument("--" + key.replace("_", "-"), type=int, default=CFG[key])
    for key in ("lr", "weight_decay", "val_fraction"):
        train.add_argument("--" + key.replace("_", "-"), type=float, default=CFG[key])
    train.add_argument("--split-seed", type=int, default=CFG["split_seed"])
    train.add_argument("--optimizer", choices=["sgd", "adamw"], default=CFG["optimizer"])
    train.add_argument("--no-amp", action="store_true")
    train.add_argument("--data-dir", default=CFG["data_dir"])
    train.add_argument("--out-dir", default=CFG["out_dir"])
    report = commands.add_parser("report")
    report.add_argument("--out-dir", default=CFG["out_dir"])
    cam = commands.add_parser("gradcam")
    cam.add_argument("checkpoint")
    cam.add_argument("--output", default="results/gradcam_cbam.png")
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "train":
        models, seeds = args.pop("models"), args.pop("seeds")
        args["amp"] = not args.pop("no_amp")
        if args["subset"] == 0:
            args["subset"] = None
        for name in models:
            for seed in seeds:
                run_experiment(dict(args, seed=seed), name)
    elif command == "report":
        from reporting import export_report
        print(export_report(args["out_dir"]).to_string(index=False))
    else:
        from visualize_cam import export_gradcam
        print(export_gradcam(args["checkpoint"], args["output"]))


if __name__ == "__main__":
    main()
