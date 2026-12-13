"""Entry point: tandem fine-tuning (inverse + frozen forward)."""
import argparse
from utils import DEFAULT_DATA_DIR
from training import train_tandem


def main():
    parser = argparse.ArgumentParser(description="Tandem fine-tuning: inverse + frozen forward")
    parser.add_argument("--input_mode", choices=["s21_ar", "all"], default="all")
    parser.add_argument("--forward_arch", choices=["deeponet", "resnetmlp"], default="resnetmlp")
    parser.add_argument("--inverse_arch", choices=["mlp", "multibranch_resnet"], default="multibranch_resnet")
    parser.add_argument("--inverse_output", choices=["sigmoid", "linear"], default="linear",
                        help="output activation; default 'linear' (filtered v3), use 'sigmoid' for the old v3")
    parser.add_argument("--total_epochs", type=int, default=5000)
    parser.add_argument("--tandem_epochs", type=int, default=None)
    parser.add_argument("--inverse_init_epoch", type=int, default=None)
    parser.add_argument("--lambda_init", type=float, default=0.5)
    parser.add_argument("--lambda_final", type=float, default=0.5)
    parser.add_argument("--warmup_epochs", type=int, default=100)
    parser.add_argument("--use_sensitivity_weighting", action="store_true")
    parser.add_argument("--sensitivity_samples", type=int, default=500)
    parser.add_argument("--sensitivity_curve_stride", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    opt = parser.parse_args()
    train_tandem(
        suffix="v3", input_mode=opt.input_mode, forward_arch=opt.forward_arch,
        inverse_arch=opt.inverse_arch, total_epochs=opt.total_epochs,
        tandem_epochs=opt.tandem_epochs, inverse_init_epoch=opt.inverse_init_epoch,
        lambda_init=opt.lambda_init, lambda_final=opt.lambda_final,
        warmup_epochs=opt.warmup_epochs,
        use_sensitivity_weighting=opt.use_sensitivity_weighting,
        sensitivity_samples=opt.sensitivity_samples,
        sensitivity_curve_stride=opt.sensitivity_curve_stride,
        batch_size=opt.batch_size, lr=opt.lr, dropout=opt.dropout,
        grad_clip=opt.grad_clip, data_dir=opt.data_dir,
        inverse_output=opt.inverse_output,
    )


if __name__ == "__main__":
    main()
