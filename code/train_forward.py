"""Entry point: train forward model (param -> S-parameter curves)."""
import argparse
from utils import DEFAULT_DATA_DIR
from training import train_forward


def main():
    parser = argparse.ArgumentParser(description="Train forward model: param -> S11/S21/AR curves")
    parser.add_argument("--arch", choices=["deeponet", "resnetmlp"], default="resnetmlp")
    parser.add_argument("--physics_weight", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    opt = parser.parse_args()
    train_forward(
        suffix="v3", arch=opt.arch, physics_weight=opt.physics_weight,
        epochs=opt.epochs, batch_size=opt.batch_size, lr=opt.lr, data_dir=opt.data_dir,
    )


if __name__ == "__main__":
    main()
