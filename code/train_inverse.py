"""Entry point: train inverse model (S-parameter curves -> design param)."""
import argparse
from utils import DEFAULT_DATA_DIR
from training import train_inverse


def main():
    parser = argparse.ArgumentParser(description="Train inverse model: curve -> design parameters")
    parser.add_argument("--input_mode", choices=["s21_ar", "all"], default="all")
    parser.add_argument("--forward_arch", choices=["deeponet", "resnetmlp"], default="resnetmlp")
    parser.add_argument("--inverse_arch", choices=["mlp", "multibranch_resnet"], default="multibranch_resnet")
    parser.add_argument("--inverse_output", choices=["sigmoid", "linear"], default="linear",
                        help="output activation; default 'linear' (filtered v3), use 'sigmoid' for the old v3")
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    opt = parser.parse_args()
    train_inverse(
        suffix="v3", input_mode=opt.input_mode, forward_arch=opt.forward_arch,
        inverse_arch=opt.inverse_arch, epochs=opt.epochs, batch_size=opt.batch_size,
        lr=opt.lr, dropout=opt.dropout, grad_clip=opt.grad_clip, data_dir=opt.data_dir,
        inverse_output=opt.inverse_output,
    )


if __name__ == "__main__":
    main()
