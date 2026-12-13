"""Entry point: plot loss comparison curves."""
import argparse
from analysis import plot_loss_compare


def main():
    parser = argparse.ArgumentParser(description="Plot training loss comparison")
    parser.add_argument("--forward_arch", choices=["deeponet", "resnetmlp"], default="resnetmlp")
    parser.add_argument("--inverse_arch", choices=["mlp", "multibranch_resnet"], default="multibranch_resnet")
    parser.add_argument("--inverse_csv", type=str, default=None)
    parser.add_argument("--tandem_csv", type=str, default=None)
    parser.add_argument("--forward_csv", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--inverse_output", choices=["sigmoid", "linear"], default="linear",
                        help="default 'linear' (filtered v3)")
    parser.add_argument("--smooth_window", type=int, default=61)
    opt = parser.parse_args()
    plot_loss_compare(
        forward_arch=opt.forward_arch, inverse_arch=opt.inverse_arch,
        suffix="v3", inverse_output=opt.inverse_output,
        inverse_csv=opt.inverse_csv, tandem_csv=opt.tandem_csv,
        forward_csv=opt.forward_csv, out_dir=opt.out_dir, smooth_window=opt.smooth_window,
    )


if __name__ == "__main__":
    main()
